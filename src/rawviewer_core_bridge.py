"""Python ctypes bridge to the hybrid Rust compute core (`rust/rawviewer_core`).

Automatically loads `librawviewer_core.dylib` / `rawviewer_core.dll` /
`librawviewer_core.so` from `src/_native/` (or PyInstaller's `_MEIPASS`).
Every exported function releases the Python GIL automatically via `ctypes.CDLL`.

Disable at runtime with `RAWVIEWER_RUST_CORE=0` to force the pure Python/OpenCV
fallback path for A/B benchmarking or troubleshooting.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_EXPECTED_ABI = 1
_LIB_LOCK = threading.Lock()
_LIB_INITIALIZED = False
_LIB: Optional[ctypes.CDLL] = None


def _rust_env_disabled() -> bool:
    return str(os.environ.get("RAWVIEWER_RUST_CORE", "1")).strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


def _candidate_lib_paths() -> list[str]:
    if sys.platform == "darwin":
        name = "librawviewer_core.dylib"
    elif sys.platform.startswith("win"):
        name = "rawviewer_core.dll"
    else:
        name = "librawviewer_core.so"

    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "_native", name),
        os.path.join(here, "..", "rust", "rawviewer_core", "target", "release", name),
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, os.path.join(meipass, "_native", name))
        candidates.insert(1, os.path.join(meipass, name))
    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.rv_core_version.argtypes = []
    lib.rv_core_version.restype = ctypes.c_uint32

    lib.rv_scale_bayer_u16.argtypes = [
        c_u16_p, c_u16_p, ctypes.c_size_t, ctypes.c_size_t,
        c_i32_p, c_u16_p, c_u16_p, c_u16_p, c_u16_p, ctypes.c_uint32,
    ]
    lib.rv_scale_bayer_u16.restype = ctypes.c_int32

    lib.rv_gamma_u16_to_u8.argtypes = [
        c_u16_p, c_u8_p, ctypes.c_size_t, c_u8_p, ctypes.c_uint32,
    ]
    lib.rv_gamma_u16_to_u8.restype = ctypes.c_int32

    lib.rv_bayer_half_decode.argtypes = [
        c_u16_p, ctypes.c_size_t, ctypes.c_size_t,
        c_i32_p, c_f64_p, c_f64_p, c_f32_p, c_u8_p,
        c_u8_p, c_u16_p, ctypes.c_int32, ctypes.c_uint32,
    ]
    lib.rv_bayer_half_decode.restype = ctypes.c_int32

    lib.rv_bayer_sensor_histogram.argtypes = [
        c_u16_p, ctypes.c_size_t, ctypes.c_size_t,
        c_i32_p, c_f64_p, ctypes.c_double,
        c_u64_p, c_u64_p, c_u64_p, c_u64_p,
        ctypes.c_size_t, ctypes.c_uint32,
    ]
    lib.rv_bayer_sensor_histogram.restype = ctypes.c_int32

    lib.rv_encode_dithered_u8.argtypes = [
        c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
        c_u16_p, c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
        c_u8_p, ctypes.c_uint32,
    ]
    lib.rv_encode_dithered_u8.restype = ctypes.c_int32

    lib.rv_encode_bt709_u16.argtypes = [
        c_f32_p, ctypes.c_size_t, c_u16_p, c_u16_p, ctypes.c_uint32,
    ]
    lib.rv_encode_bt709_u16.restype = ctypes.c_int32

    lib.rv_focus_peaking_rgba.argtypes = [
        c_u8_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_float,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        c_u8_p, ctypes.c_uint32,
    ]
    lib.rv_focus_peaking_rgba.restype = ctypes.c_int32

    lib.rv_sharpness_score_u8.argtypes = [
        c_u8_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ]
    lib.rv_sharpness_score_u8.restype = ctypes.c_double

    lib.rv_apply_u8_lut.argtypes = [
        c_u8_p, c_u8_p, ctypes.c_size_t, c_u8_p, ctypes.c_uint32,
    ]
    lib.rv_apply_u8_lut.restype = ctypes.c_int32


def get_rust_core() -> Optional[ctypes.CDLL]:
    """Return the loaded Rust CDLL handle, or None if disabled/unavailable."""
    global _LIB_INITIALIZED, _LIB
    if _rust_env_disabled():
        return None
    if _LIB_INITIALIZED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_INITIALIZED:
            return _LIB
        for path in _candidate_lib_paths():
            if not os.path.isfile(path):
                continue
            try:
                lib = ctypes.CDLL(path)
                _configure_signatures(lib)
                ver = int(lib.rv_core_version())
                if ver != _EXPECTED_ABI:
                    logger.warning(
                        "[RUST] Ignoring %s: ABI version %d != expected %d",
                        path, ver, _EXPECTED_ABI,
                    )
                    continue
                _LIB = lib
                logger.info("[RUST] Loaded rawviewer_core v%d from %s", ver, path)
                break
            except Exception as exc:
                logger.debug("[RUST] Could not load %s: %s", path, exc)
        _LIB_INITIALIZED = True
        return _LIB


def rust_core_available() -> bool:
    return get_rust_core() is not None


def rust_scale_bayer_u16(
    src: np.ndarray,
    pattern: np.ndarray,
    luts: list[np.ndarray],
    *,
    dst: Optional[np.ndarray] = None,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or src.dtype != np.uint16 or src.ndim != 2:
        return None
    s = np.ascontiguousarray(src, dtype=np.uint16)
    out = np.empty_like(s) if dst is None else dst
    pat = np.ascontiguousarray(pattern.reshape(4), dtype=np.int32)
    l0 = np.ascontiguousarray(luts[0], dtype=np.uint16)
    l1 = np.ascontiguousarray(luts[1], dtype=np.uint16)
    l2 = np.ascontiguousarray(luts[2], dtype=np.uint16)
    l3 = np.ascontiguousarray(luts[3], dtype=np.uint16)
    rc = lib.rv_scale_bayer_u16(
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        s.shape[0], s.shape[1],
        pat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        l0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        int(n_threads),
    )
    return out if rc == 0 else None


def rust_gamma_u16_to_u8(
    src: np.ndarray,
    lut: np.ndarray,
    *,
    dst: Optional[np.ndarray] = None,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or src.dtype != np.uint16:
        return None
    s = np.ascontiguousarray(src, dtype=np.uint16)
    out = np.empty(s.shape, dtype=np.uint8) if dst is None else dst
    lt = np.ascontiguousarray(lut, dtype=np.uint8)
    rc = lib.rv_gamma_u16_to_u8(
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s.size,
        lt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n_threads),
    )
    return out if rc == 0 else None


def rust_bayer_half_decode(
    mosaic: np.ndarray,
    pattern: np.ndarray,
    black: np.ndarray,
    scale_mul: np.ndarray,
    rgb_cam: np.ndarray,
    glut: Optional[np.ndarray],
    *,
    return_linear: bool = False,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or mosaic.dtype != np.uint16 or mosaic.ndim != 2:
        return None
    m = np.ascontiguousarray(mosaic, dtype=np.uint16)
    h, w = m.shape
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    pat = np.ascontiguousarray(pattern.reshape(4), dtype=np.int32)
    blk = np.ascontiguousarray(black[:4], dtype=np.float64)
    scl = np.ascontiguousarray(scale_mul[:4], dtype=np.float64)
    mat = np.ascontiguousarray(rgb_cam[:3, :3], dtype=np.float32)

    if return_linear:
        out16 = np.empty((h2, w2, 3), dtype=np.uint16)
        rc = lib.rv_bayer_half_decode(
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            h, w,
            pat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            blk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            scl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,
            None,
            out16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            1,
            int(n_threads),
        )
        return out16 if rc == 0 else None

    if glut is None:
        return None
    lt = np.ascontiguousarray(glut, dtype=np.uint8)
    out8 = np.empty((h2, w2, 3), dtype=np.uint8)
    rc = lib.rv_bayer_half_decode(
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        h, w,
        pat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        blk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        scl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        None,
        0,
        int(n_threads),
    )
    return out8 if rc == 0 else None


def rust_bayer_sensor_histogram(
    mosaic: np.ndarray,
    pattern: np.ndarray,
    black: np.ndarray,
    white: float,
    *,
    step: int = 2,
    n_threads: int = 0,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    lib = get_rust_core()
    if lib is None or mosaic.dtype != np.uint16 or mosaic.ndim != 2:
        return None
    m = np.ascontiguousarray(mosaic, dtype=np.uint16)
    pat = np.ascontiguousarray(pattern.reshape(4), dtype=np.int32)
    blk = np.ascontiguousarray(black[:4], dtype=np.float64)
    hr = np.zeros(256, dtype=np.uint64)
    hg = np.zeros(256, dtype=np.uint64)
    hb = np.zeros(256, dtype=np.uint64)
    stats = np.zeros(9, dtype=np.uint64)
    rc = lib.rv_bayer_sensor_histogram(
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        m.shape[0], m.shape[1],
        pat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        blk.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(white),
        hr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        hg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        hb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        stats.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        max(1, int(step)),
        int(n_threads),
    )
    return (hr, hg, hb, stats) if rc == 0 else None


def rust_encode_dithered_u8(
    display: np.ndarray,
    curve16: np.ndarray,
    tile256: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or display.ndim != 3 or display.shape[2] != 3:
        return None
    d = np.ascontiguousarray(display, dtype=np.float32)
    c16 = np.ascontiguousarray(curve16, dtype=np.uint16)
    t256 = np.ascontiguousarray(tile256, dtype=np.float32)
    out = np.empty(d.shape, dtype=np.uint8)
    rc = lib.rv_encode_dithered_u8(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d.shape[0], d.shape[1],
        c16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        t256.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        t256.shape[0], t256.shape[1],
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n_threads),
    )
    return out if rc == 0 else None


def rust_encode_bt709_u16(
    display: np.ndarray,
    curve16: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None:
        return None
    d = np.ascontiguousarray(display, dtype=np.float32)
    c16 = np.ascontiguousarray(curve16, dtype=np.uint16)
    out = np.empty(d.shape, dtype=np.uint16)
    rc = lib.rv_encode_bt709_u16(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        d.size,
        c16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        int(n_threads),
    )
    return out if rc == 0 else None


def rust_focus_peaking_rgba(
    rgb: np.ndarray,
    *,
    threshold: float = 48.0,
    color: Tuple[int, int, int] = (0, 230, 255),
    max_alpha: int = 210,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    src = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    h, w = src.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    rc = lib.rv_focus_peaking_rgba(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h, w,
        float(threshold),
        int(color[0]), int(color[1]), int(color[2]), int(max_alpha),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n_threads),
    )
    return out if rc == 0 else None


def rust_sharpness_score_u8(
    rgb: np.ndarray,
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[float]:
    lib = get_rust_core()
    if lib is None or rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    src = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    h, w = src.shape[:2]
    if h < 3 or w < 3:
        return 0.0
    if roi is None:
        y0, x0, y1, x1 = 1, 1, h - 1, w - 1
    else:
        y0, x0, y1, x1 = roi
    return float(
        lib.rv_sharpness_score_u8(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            h, w, int(y0), int(x0), int(y1), int(x1),
        )
    )


def rust_apply_u8_lut(
    rgb: np.ndarray,
    lut: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    if lib is None or rgb.dtype != np.uint8:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.uint8)
    lt = np.ascontiguousarray(lut, dtype=np.uint8)
    out = np.empty_like(src)
    rc = lib.rv_apply_u8_lut(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        src.size,
        lt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(n_threads),
    )
    return out if rc == 0 else None
