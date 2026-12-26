"""ctypes bridge to the metadata library (`rust/rawviewer_meta`).

The library is separate from the pixel core so a bad metadata parse cannot
take down image processing. Paths are UTF-8. Write calls raise on failure.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_TRIED = False


def _lib_name() -> str:
    if sys.platform == "darwin":
        return "librawviewer_meta.dylib"
    if sys.platform.startswith("win"):
        return "rawviewer_meta.dll"
    return "librawviewer_meta.so"


def _candidates() -> list[str]:
    name = _lib_name()
    here = os.path.dirname(os.path.abspath(__file__))
    out = [
        os.path.join(here, "_native", name),
        os.path.join(here, "..", "rust", "rawviewer_meta", "target", "release", name),
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        out.insert(0, os.path.join(meipass, "_native", name))
    return out


def _load() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    with _LOCK:
        if _TRIED:
            return _LIB
        _TRIED = True
        if str(os.environ.get("RAWVIEWER_RUST_META", "1")).strip().lower() in {"0", "false", "no", "off"}:
            return None
        for path in _candidates():
            if not os.path.isfile(path):
                continue
            try:
                lib = ctypes.CDLL(path)
                lib.rv_meta_abi.restype = ctypes.c_uint
                if int(lib.rv_meta_abi()) != 1:
                    continue
                lib.rv_meta_free.argtypes = [ctypes.c_void_p]
                lib.rv_meta_last_error.restype = ctypes.c_void_p
                for name in (
                    "rv_meta_read_exif",
                    "rv_meta_read_xmp",
                    "rv_meta_read_raw_xmp",
                    "rv_meta_read_iptc",
                ):
                    fn = getattr(lib, name)
                    fn.argtypes = [ctypes.c_char_p]
                    fn.restype = ctypes.c_void_p
                for name in ("rv_meta_modify_exif", "rv_meta_modify_xmp", "rv_meta_modify_iptc"):
                    fn = getattr(lib, name)
                    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
                    fn.restype = ctypes.c_int
                _LIB = lib
                logger.info("Loaded metadata library from %s", path)
                return _LIB
            except Exception:
                logger.debug("Could not load %s", path, exc_info=True)
        return None


def available() -> bool:
    return _load() is not None


def _take(ptr: int | None) -> str:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    if not ptr:
        err_ptr = lib.rv_meta_last_error()
        err = ctypes.cast(err_ptr, ctypes.c_char_p).value if err_ptr else b""
        if err_ptr:
            lib.rv_meta_free(err_ptr)
        raise RuntimeError((err or b"metadata read failed").decode("utf-8", "replace"))
    text = ctypes.cast(ptr, ctypes.c_char_p).value or b""
    lib.rv_meta_free(ptr)
    return text.decode("utf-8")


def _path(path: str) -> bytes:
    return os.fsencode(os.fspath(path)) if os.name != "nt" else os.fspath(path).encode("utf-8")


def read_exif(path: str) -> dict[str, str]:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    raw = _take(lib.rv_meta_read_exif(_path(path)))
    data = json.loads(raw or "{}")
    return {str(k): "" if v is None else str(v) for k, v in data.items()}


def read_xmp(path: str) -> dict[str, Any]:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    return json.loads(_take(lib.rv_meta_read_xmp(_path(path))) or "{}")


def read_raw_xmp(path: str) -> str:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    return _take(lib.rv_meta_read_raw_xmp(_path(path)))


def read_iptc(path: str) -> dict[str, Any]:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    return json.loads(_take(lib.rv_meta_read_iptc(_path(path))) or "{}")


def _modify(kind: str, path: str, changes: dict) -> None:
    lib = _load()
    if lib is None:
        raise RuntimeError("metadata library is unavailable")
    payload = json.dumps(changes, ensure_ascii=False).encode("utf-8")
    fn = getattr(lib, "rv_meta_modify_" + kind)
    if int(fn(_path(path), payload)) != 0:
        err_ptr = lib.rv_meta_last_error()
        err = ctypes.cast(err_ptr, ctypes.c_char_p).value if err_ptr else b""
        if err_ptr:
            lib.rv_meta_free(err_ptr)
        raise RuntimeError((err or b"metadata write failed").decode("utf-8", "replace"))


def modify_exif(path: str, changes: dict) -> None:
    _modify("exif", path, changes)


def modify_xmp(path: str, changes: dict) -> None:
    _modify("xmp", path, changes)


def modify_iptc(path: str, changes: dict) -> None:
    _modify("iptc", path, changes)
