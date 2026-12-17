"""GIL-friendly rawpy open.

``rawpy.imread(path)`` performs its file reads inside LibRaw C code while
holding the GIL — measured 40–160ms per open on external volumes. Gallery
worker threads streaming those opens starve the Qt main thread (event loop
stalls; scrolling reads as choppy even though the work is off-thread).

Full in-memory buffering (rawpy.imread(BytesIO(data))) fixed the GIL hold
(max 3ms measured) but regressed hard: it reads the whole ~60MB file where
LibRaw reads sparsely (~2MB), and keeps the bytes resident per open —
measured 1.4GB RSS + system memory-pressure cache shrink + multi-second
thumbnail queue waits on a 2000-file gallery.

``rawpy_imread_warm`` instead pre-reads a bounded head of the file with
Python I/O (which releases the GIL) so LibRaw's metadata/preview reads hit
the OS page cache; the C-side GIL-held work then becomes fast memcpys. No
buffers are retained, cold-I/O amplification is capped at WARM_BYTES.
"""

import ctypes
import os
import re
import sys
import threading
from typing import Any, Dict, Optional


# LibRaw's open/parse reads only the container headers (a few hundred KB), so
# the warm read must stay SMALL. 8MB was ~30x I/O amplification: with several
# workers hitting one external drive it collapsed thumbnail production from
# ~20/s to ~2/s and the gallery read as frozen on BOTH platforms (2026-07-20).
# Measured sweet spot on the same folder: 1MB keeps production at ~18/s while
# holding main-thread stall p95 at 146ms vs 560ms with warming off.
# Tune with RAWVIEWER_RAWPY_WARM_MB (0 disables).
#
# Default ON only for macOS, where the GIL starvation was measured; Windows
# stays off (unverified there) unless explicitly enabled for testing.
def _warm_bytes() -> int:
    default_mb = "1" if sys.platform == "darwin" else "0"
    try:
        mb = float(os.environ.get("RAWVIEWER_RAWPY_WARM_MB", default_mb) or default_mb)
    except ValueError:
        mb = float(default_mb)
    return max(0, int(mb * 1024 * 1024))


def warm_file_head(file_path: str) -> None:
    """GIL-releasing OS page-cache pre-read of the file head.

    Call *before* acquiring ``_rawpy_global_lock`` so external-drive header I/O
    never blocks sibling decode workers waiting on the unpack semaphore.
    """
    limit = _warm_bytes()
    if limit <= 0 or not file_path:
        return
    try:
        with open(file_path, "rb", buffering=0) as f:
            chunk = 4 * 1024 * 1024
            remaining = limit
            while remaining > 0:
                got = f.read(min(chunk, remaining))
                if not got:
                    break
                remaining -= len(got)
    except OSError:
        pass


def rawpy_imread_warm(file_path):
    """rawpy.imread with a GIL-releasing page-cache warm of the file head."""
    import rawpy

    warm_file_head(file_path)
    return rawpy.imread(file_path)


# Runtime LibRaw capability probe (cached).
# ``rawpy.libraw_version`` and ``rawpy.flags`` are compile-time constants baked
# into the ``_rawpy`` Cython extension when the wheel was built. When packaging
# swaps ``libraw_r.*.dylib`` / ``raw_r.dll`` (for OpenMP, Sony ARW6, or LibRaw
# 202611 Nikon HE/HE*), those constants go stale — query the live C library
# instead so capability gates stay accurate.
_LIBRAW_INFO_LOCK = threading.Lock()
_LIBRAW_INFO_CACHE: Optional[Dict[str, Any]] = None

# Bit positions from LibRaw ``enum LibRaw_runtime_capabilities`` (libraw_const.h)
_CAPS_RAWSPEED = 1 << 0
_CAPS_DNGSDK = 1 << 1
_CAPS_GPRSDK = 1 << 2
_CAPS_UNICODEPATHS = 1 << 3
_CAPS_X3FTOOLS = 1 << 4
_CAPS_RPI6BY9 = 1 << 5
_CAPS_ZLIB = 1 << 6
_CAPS_JPEG = 1 << 7
_CAPS_RAWSPEED3 = 1 << 8


def _find_loaded_libraw_path() -> str:
    """Locate the native LibRaw shared library loaded by rawpy."""
    dirs: list[str] = []
    try:
        import rawpy

        rawpy_dir = os.path.dirname(os.path.abspath(rawpy.__file__))
        dirs.append(rawpy_dir)
        dirs.append(os.path.join(rawpy_dir, ".dylibs"))
    except Exception:
        pass
    try:
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                dirs.extend([meipass, os.path.join(meipass, "rawpy")])
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            dirs.extend([exe_dir, os.path.join(exe_dir, "_internal"), os.path.join(exe_dir, "_internal", "rawpy")])
    except Exception:
        pass

    preferred_re = re.compile(r"^(?:raw_r\.dll|libraw_r\.\d+\.dylib|libraw_r\.dylib|libraw_r\.so(?:\.\d+)*)$", re.I)
    fallback_re = re.compile(r"^(?:raw_r|libraw_r).*\.(?:dll|dylib|so)(?:\.\d+)*$", re.I)
    fallback: Optional[str] = None
    seen: set[str] = set()
    for d in dirs:
        if not d:
            continue
        key = os.path.normcase(os.path.abspath(d))
        if key in seen or not os.path.isdir(d):
            continue
        seen.add(key)
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for name in names:
            if name.endswith((".orig", ".omp", ".stock", ".bak")):
                continue
            full = os.path.join(d, name)
            if not os.path.isfile(full):
                continue
            if preferred_re.match(name):
                return full
            if fallback is None and fallback_re.match(name):
                fallback = full
    return fallback or ""


def _probe_libraw_runtime_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "version": "",
        "version_number": 0,
        "capabilities": 0,
        "has_x3ftools": False,
        "has_rpi6by9": False,
        "has_zlib": False,
        "has_jpeg": False,
        "has_dngsdk": False,
        "has_rawspeed": False,
        "lib_path": "",
    }
    lib_path = _find_loaded_libraw_path()
    info["lib_path"] = lib_path
    if lib_path:
        try:
            lib = ctypes.CDLL(lib_path)
            if hasattr(lib, "libraw_version"):
                lib.libraw_version.restype = ctypes.c_char_p
                raw_ver = lib.libraw_version()
                if raw_ver:
                    info["version"] = raw_ver.decode("utf-8", errors="replace")
            if hasattr(lib, "libraw_versionNumber"):
                lib.libraw_versionNumber.restype = ctypes.c_int
                info["version_number"] = int(lib.libraw_versionNumber())
            if hasattr(lib, "libraw_capabilities"):
                lib.libraw_capabilities.restype = ctypes.c_uint
                caps = int(lib.libraw_capabilities())
                info["capabilities"] = caps
                info["has_x3ftools"] = bool(caps & _CAPS_X3FTOOLS)
                info["has_rpi6by9"] = bool(caps & _CAPS_RPI6BY9)
                info["has_zlib"] = bool(caps & _CAPS_ZLIB)
                info["has_jpeg"] = bool(caps & _CAPS_JPEG)
                info["has_dngsdk"] = bool(caps & _CAPS_DNGSDK)
                info["has_rawspeed"] = bool(caps & (_CAPS_RAWSPEED | _CAPS_RAWSPEED3))
        except Exception:
            pass

    if not info["version"]:
        try:
            import rawpy

            ver = getattr(rawpy, "libraw_version", None) or ()
            if ver:
                info["version"] = ".".join(str(int(x)) for x in ver[:3])
                if len(ver) >= 3:
                    info["version_number"] = (int(ver[0]) << 16) | (int(ver[1]) << 8) | int(ver[2])
        except Exception:
            pass

    return info


def libraw_runtime_info() -> Dict[str, Any]:
    """Return cached runtime LibRaw version and capability info."""
    global _LIBRAW_INFO_CACHE
    if _LIBRAW_INFO_CACHE is not None:
        return dict(_LIBRAW_INFO_CACHE)
    with _LIBRAW_INFO_LOCK:
        if _LIBRAW_INFO_CACHE is None:
            _LIBRAW_INFO_CACHE = _probe_libraw_runtime_info()
        return dict(_LIBRAW_INFO_CACHE)


def reset_libraw_runtime_info_cache() -> None:
    """Clear the cached runtime LibRaw probe (for tests)."""
    global _LIBRAW_INFO_CACHE
    with _LIBRAW_INFO_LOCK:
        _LIBRAW_INFO_CACHE = None
