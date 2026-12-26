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
from typing import Any, Dict, NamedTuple, Optional

import numpy as np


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


def read_white_balance(file_path: str) -> Optional[tuple]:
    """The camera's and the daylight white balance: ``((r, g, b), (r, g, b))``.

    rawpy decodes the whole photo before it gives these out (90-500 ms), but LibRaw
    knows them as soon as it has read the header (about 1 ms). A camera that did not
    store its own gives zeros. None if this did not work; then ask rawpy. Opens the file by itself, so no lock is needed.
    """
    lib = _white_balance_library()
    if lib is None:
        return None
    warm_file_head(file_path)
    raw = lib.libraw_init(0)
    if not raw:
        return None
    try:
        if os.name == "nt":
            opened = lib.libraw_open_wfile(raw, str(file_path))
        else:
            opened = lib.libraw_open_file(raw, os.fsencode(file_path))
        if opened != 0:
            return None
        camera = tuple(lib.libraw_get_cam_mul(raw, i) for i in range(3))
        daylight = tuple(lib.libraw_get_pre_mul(raw, i) for i in range(3))
    finally:
        lib.libraw_close(raw)
    return camera, daylight


class RawHeader(NamedTuple):
    camera_wb: tuple  # 4 multipliers
    pattern: np.ndarray  # 2x2 LibRaw channels at the corner of the picture
    black: tuple  # per LibRaw channel
    white: int
    xyz_to_cam: np.ndarray  # 4x3
    cam_to_rgb: np.ndarray  # 3x4, a DNG's own matrix; else zeros
    frame: tuple  # raw height and width, height, width, top and left margin
    mask: np.ndarray  # 8x4, LibRaw's hints on which columns no light reaches


def read_header(file_path: str) -> Optional[RawHeader]:
    """What rawpy only tells after decoding the whole photo, in about 1 ms.

    Black levels and the colour matrix have no function of their own, so they are
    read from LibRaw's memory. Their place is found from the numbers around them
    that do have one; if any of those differ, the answer is None.
    """
    lib = _white_balance_library()
    if lib is None or not hasattr(lib, "libraw_COLOR"):
        return None
    raw = lib.libraw_init(0)
    if not raw:
        return None
    try:
        name = file_path if os.name == "nt" else os.fsencode(file_path)
        if (lib.libraw_open_wfile if os.name == "nt" else lib.libraw_open_file)(raw, name) != 0:
            return None
        cam = np.array([lib.libraw_get_cam_mul(raw, i) for i in range(4)], np.float32)
        pre = np.array([lib.libraw_get_pre_mul(raw, i) for i in range(4)], np.float32)
        rgb_cam = np.array([[lib.libraw_get_rgb_cam(raw, i, j) for j in range(4)] for i in range(3)], np.float32)
        white = int(lib.libraw_get_color_maximum(raw))
        pattern = np.array([[lib.libraw_COLOR(raw, y, x) for x in (0, 1)] for y in (0, 1)], np.int32)
        if not pre[:3].all():
            return None
        # libraw_colordata_t: curve[65536], cblack[4104], black, data_maximum,
        # maximum, linear_max[4], fmaximum, fnorm, white[8][8], cam_mul, pre_mul,
        # cmatrix[3][4], ccm[3][4], rgb_cam[3][4], cam_xyz[4][3], and 30 KB more.
        # It starts within the first 8 KB, so this stays inside LibRaw's object.
        memory = ctypes.string_at(raw, 8192 + 131072 + 16416 + 500)
        at = memory.find(cam.tobytes() + pre.tobytes(), 131072 + 16416)
        if at < 0:
            return None
        levels = at - 128 - 8 - 16
        if (np.frombuffer(memory, np.uint32, 1, levels - 4)[0] != white
                or memory[at + 128 : at + 176] != rgb_cam.tobytes()):
            return None
        xyz_to_cam = np.frombuffer(memory, np.float32, 12, at + 176).reshape(4, 3).copy()
        black = int(np.frombuffer(memory, np.uint32, 1, levels - 12)[0])
        per_channel = np.frombuffer(memory, np.uint32, 4104, levels - 12 - 16416).astype(np.int64)
        cam_to_rgb = np.frombuffer(memory, np.float32, 12, at + 32).reshape(3, 4).copy()
        # A repeating pattern (cblack[4] by cblack[5] levels after those) with one
        # level throughout is as good as none; any other is for LibRaw. The last
        # slot is not a level: for a DNG it is how many the file gives.
        repeats = int(per_channel[4] * per_channel[5])
        if 0 < repeats <= 64 and (per_channel[6 : 6 + repeats] == per_channel[6]).all():
            black += int(per_channel[6])
            per_channel[6 : 6 + repeats] = 0
        if per_channel[6:4103].any() or not np.isfinite(xyz_to_cam).all() or not np.isfinite(cam_to_rgb).all():
            return None
        # libraw_image_sizes_t follows one pointer: raw height and width, height,
        # width, top and left margin, ..., and at 36 mask[8][4].
        frame = tuple(int(v) for v in np.frombuffer(memory, np.uint16, 6, 8))
        mask = np.frombuffer(memory, np.int32, 32, 8 + 36).reshape(8, 4).copy()
        return RawHeader(tuple(float(v) for v in cam), pattern, tuple(int(v) + black for v in per_channel[:4]),
                         white, xyz_to_cam, cam_to_rgb, frame, mask)
    finally:
        lib.libraw_close(raw)


_WB_LIBRARY: Any = False  # False: not looked for yet


def _white_balance_library():
    global _WB_LIBRARY
    if _WB_LIBRARY is False:
        try:
            lib = ctypes.CDLL(_find_loaded_libraw_path() or None)
            lib.libraw_init.restype = ctypes.c_void_p
            lib.libraw_init.argtypes = [ctypes.c_uint]
            lib.libraw_close.restype = None
            lib.libraw_close.argtypes = [ctypes.c_void_p]
            name, text = ("libraw_open_wfile", ctypes.c_wchar_p) if os.name == "nt" else ("libraw_open_file", ctypes.c_char_p)
            getattr(lib, name).argtypes = [ctypes.c_void_p, text]
            for get in (lib.libraw_get_cam_mul, lib.libraw_get_pre_mul):
                get.restype = ctypes.c_float
                get.argtypes = [ctypes.c_void_p, ctypes.c_int]
            if all(hasattr(lib, n) for n in ("libraw_COLOR", "libraw_get_rgb_cam", "libraw_get_color_maximum")):
                lib.libraw_get_rgb_cam.restype = ctypes.c_float
                lib.libraw_get_rgb_cam.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                lib.libraw_COLOR.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                lib.libraw_get_color_maximum.argtypes = [ctypes.c_void_p]
            _WB_LIBRARY = lib
        except (AttributeError, OSError):
            _WB_LIBRARY = None
    return _WB_LIBRARY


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
        dirs.append(rawpy_dir + ".libs")  # Linux wheels
    except Exception:
        pass
    try:
        if getattr(sys, "frozen", False):
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                dirs.extend([meipass, os.path.join(meipass, "rawpy"), os.path.join(meipass, "rawpy.libs")])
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
