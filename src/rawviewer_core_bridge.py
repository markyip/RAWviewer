"""Python ctypes bridge to the hybrid Rust compute core (`rust/rawviewer_core`).

Automatically loads `librawviewer_core.dylib` / `rawviewer_core.dll` /
`librawviewer_core.so` from `src/_native/` (or PyInstaller's `_MEIPASS`).
Every exported function releases the Python GIL automatically via `ctypes.CDLL`.

Disable at runtime with `RAWVIEWER_RUST_CORE=0` to force the pure Python/OpenCV
fallback path for A/B benchmarking or troubleshooting.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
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
_THREAD_LIMIT_LOCAL = threading.local()


@contextmanager
def rust_thread_limit(n_threads: int):
    """Limit Rust internal thread count on the current Python thread.

    Used inside banded ThreadPoolExecutor workers so each band runs with
    ``n_threads=1`` instead of spawning ``n_bands × N_cores`` nested threads.
    """
    prev = getattr(_THREAD_LIMIT_LOCAL, "limit", None)
    requested = max(1, int(n_threads))
    _THREAD_LIMIT_LOCAL.limit = min(prev, requested) if prev else requested
    try:
        yield
    finally:
        _THREAD_LIMIT_LOCAL.limit = prev


def _effective_threads(n_threads: int) -> int:
    requested = max(0, int(n_threads))
    lim = getattr(_THREAD_LIMIT_LOCAL, "limit", None)
    return min(lim, requested or lim) if lim else requested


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

    # Optional v1.1+ fused edit-pipeline kernels (guarded so older .dylib/.dll still loads)
    _opt_sigs = {
        "rv_apply_cube_lut_f32": (
            [
                c_f32_p, c_f32_p, ctypes.c_size_t,
                c_f32_p, ctypes.c_size_t, c_f32_p, c_f32_p,
                ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_apply_rgb_lut_u8": (
            [
                c_u8_p, c_u8_p, ctypes.c_size_t,
                c_u8_p, c_u8_p, c_u8_p, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_apply_rgb_lut_u16": (
            [
                c_u16_p, c_u16_p, ctypes.c_size_t,
                c_u16_p, c_u16_p, c_u16_p, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_encode_bt709_u8": (
            [c_f32_p, ctypes.c_size_t, c_u8_p, c_u8_p, ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_vignette_f32": (
            [
                c_f32_p, c_f32_p, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_color_mixer_f32": (
            [
                c_f32_p, c_f32_p, ctypes.c_size_t,
                c_f32_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_chroma_blend_f32": ([c_f32_p] * 7 + [ctypes.c_size_t], ctypes.c_int32),
        "rv_tone_ratio_f32": (
            [c_f32_p] * 5 + [ctypes.c_size_t] + [ctypes.c_float] * 3, ctypes.c_int32,
        ),
        "rv_stack_accumulate_f32": ([c_f32_p] * 4 + [ctypes.c_size_t], ctypes.c_int32),
        "rv_sat_vibrance_f32": (
            [
                c_f32_p, c_f32_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float,
                c_f32_p, c_f32_p, ctypes.c_size_t, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_depth_gather_f32": (
            [ctypes.POINTER(c_f32_p), ctypes.c_size_t, c_f32_p, c_f32_p,
             ctypes.c_size_t, ctypes.c_float, ctypes.c_uint32], ctypes.c_int32,
        ),
        "rv_regional_gain_f32": (
            [c_f32_p] * 5 + [ctypes.c_size_t] + [ctypes.c_float] * 6 + [ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_mask_blend_f32": (
            [c_f32_p] * 4 + [ctypes.c_size_t] * 5 + [ctypes.c_uint32] * 2, ctypes.c_int32,
        ),
        "rv_nr_split_f32": (
            [c_f32_p] * 4 + [ctypes.c_size_t, ctypes.c_uint32], ctypes.c_int32,
        ),
        "rv_nr_merge_f32": (
            [c_f32_p] * 7 + [ctypes.c_size_t, ctypes.c_float, ctypes.c_uint32], ctypes.c_int32,
        ),
        "rv_linear_dng_u16": (
            [c_f32_p, c_u16_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32], ctypes.c_int32,
        ),
        "rv_rgb_luma_f32": (
            [c_f32_p, c_f32_p, ctypes.c_size_t, ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_dehaze_blend_f32": (
            [
                c_f32_p, c_f32_p, c_f32_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_unsharp_luma_f32": (
            [
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_defringe_f32": (
            [
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_scene_to_perceptual_f32": (
            [c_f32_p, c_f32_p, ctypes.c_size_t, c_f32_p, ctypes.c_size_t, ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_apply_f32_lut": (
            [c_f32_p, c_f32_p, ctypes.c_size_t, c_f32_p, ctypes.c_size_t, ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_wb_exposure_db_f32": (
            [
                c_f32_p, c_f32_p, ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                c_f32_p, ctypes.c_float, ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_hdr_mertens_weight_f32": (
            [
                c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
                ctypes.c_size_t,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_uint32,
            ],
            ctypes.c_int32,
        ),
        "rv_pyr_accum_f32": (
            [c_f32_p, c_f32_p, c_f32_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32],
            ctypes.c_int32,
        ),
        "rv_encode_edr_rgbx64": (
            [c_f32_p, c_u16_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, ctypes.c_uint32],
            ctypes.c_int32,
        ),
    }
    for _name, (_argtypes, _restype) in _opt_sigs.items():
        _fn = getattr(lib, _name, None)
        if _fn is not None:
            _fn.argtypes = _argtypes
            _fn.restype = _restype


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
    if dst is not None:
        if (
            dst.dtype != np.uint16
            or dst.shape != s.shape
            or not dst.flags.c_contiguous
            or not dst.flags.writeable
            or np.shares_memory(s, dst)
        ):
            return None
        out = dst
    else:
        out = np.empty_like(s)
    pat = np.ascontiguousarray(pattern.reshape(4), dtype=np.int32)
    l0 = np.ascontiguousarray(luts[0], dtype=np.uint16)
    l1 = np.ascontiguousarray(luts[1], dtype=np.uint16)
    l2 = np.ascontiguousarray(luts[2], dtype=np.uint16)
    l3 = np.ascontiguousarray(luts[3], dtype=np.uint16)
    if min(l0.size, l1.size, l2.size, l3.size) < 65536:
        return None
    rc = lib.rv_scale_bayer_u16(
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        s.shape[0], s.shape[1],
        pat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        l0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        l3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        _effective_threads(n_threads),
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
    if dst is not None:
        if (
            dst.dtype != np.uint8
            or dst.shape != s.shape
            or not dst.flags.c_contiguous
            or not dst.flags.writeable
            or np.shares_memory(s, dst)
        ):
            return None
        out = dst
    else:
        out = np.empty(s.shape, dtype=np.uint8)
    lt = np.ascontiguousarray(lut, dtype=np.uint8)
    if lt.size < 65536:
        return None
    rc = lib.rv_gamma_u16_to_u8(
        s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s.size,
        lt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _effective_threads(n_threads),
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
            _effective_threads(n_threads),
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
        _effective_threads(n_threads),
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
        _effective_threads(n_threads),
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
        _effective_threads(n_threads),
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
        _effective_threads(n_threads),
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
        _effective_threads(n_threads),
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
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_apply_cube_lut_f32(
    rgb: np.ndarray,
    lut_data: np.ndarray,
    domain_min: np.ndarray,
    domain_max: np.ndarray,
    amount: float = 1.0,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_apply_cube_lut_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    grid = np.ascontiguousarray(lut_data, dtype=np.float32)
    if grid.ndim != 4 or grid.shape[3] != 3 or grid.shape[0] < 2:
        return None
    lut_size = int(grid.shape[0])
    if grid.shape != (lut_size, lut_size, lut_size, 3):
        return None
    if len(domain_min) < 3 or len(domain_max) < 3:
        return None
    dmin = np.ascontiguousarray(domain_min[:3], dtype=np.float32)
    dmax = np.ascontiguousarray(domain_max[:3], dtype=np.float32)
    n_pixels = int(src.shape[0] * src.shape[1])
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_pixels,
        grid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        lut_size,
        dmin.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dmax.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        float(amount),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_apply_rgb_lut_u8(
    rgb: np.ndarray,
    lut_r: np.ndarray,
    lut_g: np.ndarray,
    lut_b: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_apply_rgb_lut_u8", None) if lib is not None else None
    if fn is None or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.uint8)
    lr = np.ascontiguousarray(lut_r, dtype=np.uint8)
    lg = np.ascontiguousarray(lut_g, dtype=np.uint8)
    lb = np.ascontiguousarray(lut_b, dtype=np.uint8)
    if min(lr.size, lg.size, lb.size) < 256:
        return None
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(src.shape[0] * src.shape[1]),
        lr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        lb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_apply_rgb_lut_u16(
    rgb: np.ndarray,
    lut_r: np.ndarray,
    lut_g: np.ndarray,
    lut_b: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_apply_rgb_lut_u16", None) if lib is not None else None
    if fn is None or rgb.dtype != np.uint16 or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.uint16)
    lr = np.ascontiguousarray(lut_r, dtype=np.uint16)
    lg = np.ascontiguousarray(lut_g, dtype=np.uint16)
    lb = np.ascontiguousarray(lut_b, dtype=np.uint16)
    if min(lr.size, lg.size, lb.size) < 65536:
        return None
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        int(src.shape[0] * src.shape[1]),
        lr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        lg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        lb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_encode_bt709_u8(
    linear: np.ndarray,
    gamma_lut_u8: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_encode_bt709_u8", None) if lib is not None else None
    if fn is None or linear.size == 0:
        return None
    src = np.ascontiguousarray(linear, dtype=np.float32)
    lut = np.ascontiguousarray(gamma_lut_u8, dtype=np.uint8)
    out = np.empty(src.shape, dtype=np.uint8)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        src.size,
        lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_vignette_f32(
    rgb: np.ndarray,
    amount: float,
    midpoint: float,
    *,
    y_start: int = 0,
    full_h: Optional[int] = None,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_vignette_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w = src.shape[:2]
    fh = int(full_h) if (full_h is not None and full_h >= h) else h
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        h, w, int(y_start), fh,
        float(amount), float(midpoint),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_color_mixer_f32(
    rgb: np.ndarray,
    bands: np.ndarray,
    grey_sat: float,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_color_mixer_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    b = np.ascontiguousarray(bands, dtype=np.float32)
    if b.ndim != 2 or b.shape[1] != 6 or b.shape[0] == 0:
        return None
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(src.shape[0] * src.shape[1]),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(b.shape[0]),
        float(grey_sat),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def _packed_f32(rgb, images, planes):
    """Reject incompatible views instead of copying entire bands across the ABI."""
    return (
        rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.size > 0
        and all(a.shape == rgb.shape for a in images)
        and all(a.shape == rgb.shape[:2] for a in planes)
        and all(a.dtype == np.float32 and a.flags.c_contiguous and a.flags.aligned
                for a in (rgb, *images, *planes))
    )


def _float_ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def rust_depth_gather(levels, sigma, peak):
    fn = getattr(get_rust_core(), "rv_depth_gather_f32", None)
    if fn is None or not levels or not _packed_f32(levels[0], levels[1:], (sigma,)):
        return None
    pointers = (ctypes.POINTER(ctypes.c_float) * len(levels))(*map(_float_ptr, levels))
    out = np.empty_like(levels[0])
    rc = fn(pointers, len(levels), _float_ptr(sigma), _float_ptr(out),
            sigma.size, peak, _effective_threads(0))
    return out if rc == 0 else None


def rust_regional_gain(rgb, lum, mask, shadows, highlights, shadow_range, highlight_range):
    fn = getattr(get_rust_core(), "rv_regional_gain_f32", None)
    if fn is None or not _packed_f32(rgb, (), (lum, mask)):
        return None
    out, gain = np.empty_like(rgb), np.empty_like(lum)
    rc = fn(*map(_float_ptr, (rgb, lum, mask, out, gain)), lum.size, shadows, highlights,
            shadow_range[0], shadow_range[1] - shadow_range[0],
            highlight_range[0], highlight_range[1] - highlight_range[0], _effective_threads(0))
    return (out, gain) if rc == 0 else None


def rust_mask_blend(base, adjusted, alpha, *, clip):
    fn = getattr(get_rust_core(), "rv_mask_blend_f32", None)
    if fn is None or base.ndim != 3 or base.shape[2] != 3 or not base.size:
        return None
    h, w = base.shape[:2]
    if adjusted.shape != base.shape or alpha.shape != (h, w):
        return None
    # Normal rectangular crops keep the parent row stride. Pass it through
    # rather than packing three extra copies of each mask's bounding box.
    for a, inner in ((base, (12, 4)), (adjusted, (12, 4)), (alpha, (4,))):
        if (a.dtype != np.float32 or not a.flags.aligned or a.strides[1:] != inner
                or a.strides[0] < w * inner[0] or a.strides[0] % 4):
            return None
    out = np.empty(base.shape, np.float32)
    rc = fn(*map(_float_ptr, (base, adjusted, alpha, out)), h, w,
            base.strides[0] // 4, adjusted.strides[0] // 4, alpha.strides[0] // 4,
            int(clip), _effective_threads(0))
    return out if rc == 0 else None


def rust_nr_split(rgb):
    fn = getattr(get_rust_core(), "rv_nr_split_f32", None)
    if fn is None or not _packed_f32(rgb, (), ()):
        return None
    planes = tuple(np.empty(rgb.shape[:2], np.float32) for _ in range(3))
    rc = fn(_float_ptr(rgb), *map(_float_ptr, planes), planes[0].size, _effective_threads(0))
    return planes if rc == 0 else None


def rust_nr_merge(y, cb, cr, *, coarse=None, strength=0.0):
    fn = getattr(get_rust_core(), "rv_nr_merge_f32", None)
    if fn is None or y.ndim != 2 or not y.size:
        return None
    if coarse is not None and len(coarse) != 3:
        return None
    planes = (y, cb, cr) + (() if coarse is None else tuple(coarse))
    if any(a.dtype != np.float32 or a.shape != y.shape or not a.flags.c_contiguous
           or not a.flags.aligned for a in planes):
        return None
    args = tuple(map(_float_ptr, planes)) + ((None,) * 3 if coarse is None else ())
    out = np.empty((*y.shape, 3), np.float32)
    rc = fn(*args, _float_ptr(out), y.size, strength, _effective_threads(0))
    return out if rc == 0 else None


def rust_linear_dng(rgb, max_stops):
    fn = getattr(get_rust_core(), "rv_linear_dng_u16", None)
    if fn is None or not _packed_f32(rgb, (), ()):
        return None
    out = np.empty(rgb.shape, np.uint16)
    stops = fn(_float_ptr(rgb), out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
               rgb.size // 3, max_stops, _effective_threads(0))
    return (out, stops) if stops >= 0 else None


def rust_chroma_blend(chroma, low, luma, edge, region, lift):
    fn = getattr(get_rust_core(), "rv_chroma_blend_f32", None)
    if fn is None or not _packed_f32(chroma, (low,), (luma, edge, region, lift)):
        return None
    out = np.empty_like(chroma)
    rc = fn(*map(_float_ptr, (chroma, low, luma, edge, region, lift, out)), luma.size)
    return out if rc == 0 else None


def rust_tone_ratio(rgb, y0, y1, eps, floor, ceiling, *, keep_ratio):
    fn = getattr(get_rust_core(), "rv_tone_ratio_f32", None)
    if fn is None or not _packed_f32(rgb, (), (y0, y1)):
        return None
    out = np.empty_like(rgb)
    ratio = np.empty_like(y0) if keep_ratio else None
    # Older cores parallelize null-ratio calls at 256k pixels. Partition
    # only capped preview calls, preserving the existing ABI.
    step = 131072 if not keep_ratio and _effective_threads(0) else y0.size
    for start in range(0, y0.size, step):
        end = min(y0.size, start + step)
        planes = (a.reshape(-1, channels)[start:end] for a, channels in
                  ((rgb, 3), (y0, 1), (y1, 1), (out, 3)))
        rc = fn(*map(_float_ptr, planes), _float_ptr(ratio) if keep_ratio else None,
                end - start, eps, floor, ceiling)
        if rc != 0:
            return None
    return out, ratio


def rust_stack_accumulate(acc, wsum, frame, weight):
    fn = getattr(get_rust_core(), "rv_stack_accumulate_f32", None)
    if fn is None or not _packed_f32(acc, (frame,), (wsum, weight)):
        return False
    if not acc.flags.writeable or not wsum.flags.writeable:
        return False
    if (np.shares_memory(acc, wsum) or any(np.shares_memory(a, b)
            for a in (acc, wsum) for b in (frame, weight))):
        return False
    return fn(*map(_float_ptr, (acc, wsum, frame, weight)), weight.size) == 0


def rust_sat_vibrance_f32(
    rgb: np.ndarray,
    sat_val: float,
    vib_val: float,
    enc_lut: np.ndarray,
    dec_lut: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_sat_vibrance_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    el = np.ascontiguousarray(enc_lut, dtype=np.float32)
    dl = np.ascontiguousarray(dec_lut, dtype=np.float32)
    if el.size < 2 or dl.size != el.size:
        return None
    out = np.empty_like(src)
    rc = fn(
        src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(src.shape[0] * src.shape[1]),
        float(sat_val),
        float(vib_val),
        el.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(el.size),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_rgb_luma_f32(
    rgb: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_rgb_luma_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w = src.shape[:2]
    out = np.empty((h, w), dtype=np.float32)
    rc = fn(
        _float_ptr(src),
        _float_ptr(out),
        int(h * w),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_dehaze_blend_f32(
    rgb: np.ndarray,
    transmission: np.ndarray,
    atmos: np.ndarray,
    amount: float,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_dehaze_blend_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    t_arr = np.ascontiguousarray(transmission, dtype=np.float32)
    if t_arr.shape != src.shape[:2]:
        return None
    out = np.empty_like(src)
    rc = fn(
        _float_ptr(src),
        _float_ptr(t_arr),
        _float_ptr(out),
        int(src.shape[0] * src.shape[1]),
        float(atmos[0]),
        float(atmos[1]),
        float(atmos[2]),
        float(amount),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_unsharp_luma_f32(
    rgb: np.ndarray,
    y: np.ndarray,
    blurred: np.ndarray,
    amount: float,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_unsharp_luma_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    y_c = np.ascontiguousarray(y, dtype=np.float32)
    b_c = np.ascontiguousarray(blurred, dtype=np.float32)
    if y_c.shape != src.shape[:2] or b_c.shape != src.shape[:2]:
        return None
    out = np.empty_like(src)
    rc = fn(
        _float_ptr(src),
        _float_ptr(y_c),
        _float_ptr(b_c),
        _float_ptr(out),
        int(src.shape[0] * src.shape[1]),
        float(amount),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_defringe_f32(
    rgb: np.ndarray,
    lum: np.ndarray,
    blurred_lum: np.ndarray,
    strength: float,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_defringe_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    l_c = np.ascontiguousarray(lum, dtype=np.float32)
    b_c = np.ascontiguousarray(blurred_lum, dtype=np.float32)
    if l_c.shape != src.shape[:2] or b_c.shape != src.shape[:2]:
        return None
    out = np.empty_like(src)
    rc = fn(
        _float_ptr(src),
        _float_ptr(l_c),
        _float_ptr(b_c),
        _float_ptr(out),
        int(src.shape[0] * src.shape[1]),
        float(strength),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_scene_to_perceptual_f32(
    lum: np.ndarray,
    base_lut: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_scene_to_perceptual_f32", None) if lib is not None else None
    if fn is None or lum.size == 0:
        return None
    l_c = np.ascontiguousarray(lum, dtype=np.float32)
    lt = np.ascontiguousarray(base_lut, dtype=np.float32)
    if lt.size < 2:
        return None
    out = np.empty_like(l_c)
    rc = fn(
        _float_ptr(l_c),
        _float_ptr(lt),
        int(lt.size),
        _float_ptr(out),
        int(l_c.size),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_apply_f32_lut(
    src: np.ndarray,
    lut: np.ndarray,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_apply_f32_lut", None) if lib is not None else None
    if fn is None or src.size == 0:
        return None
    s_c = np.ascontiguousarray(src, dtype=np.float32)
    lt = np.ascontiguousarray(lut, dtype=np.float32)
    if lt.size < 2:
        return None
    out = np.empty_like(s_c)
    rc = fn(
        _float_ptr(s_c),
        _float_ptr(lt),
        int(lt.size),
        _float_ptr(out),
        int(s_c.size),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_wb_exposure_db_f32(
    rgb: np.ndarray,
    r_mul: float,
    g_mul: float,
    b_mul: float,
    *,
    db_mask: Optional[np.ndarray] = None,
    db_stops: float = 0.0,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_wb_exposure_db_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    m_c = None
    m_ptr = None
    if db_mask is not None:
        m_c = np.ascontiguousarray(db_mask, dtype=np.float32)
        if m_c.shape != src.shape[:2]:
            return None
        m_ptr = _float_ptr(m_c)
    out = np.empty_like(src)
    rc = fn(
        _float_ptr(src),
        _float_ptr(out),
        int(src.shape[0] * src.shape[1]),
        float(r_mul),
        float(g_mul),
        float(b_mul),
        m_ptr,
        float(db_stops),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_hdr_mertens_weight_f32(
    rgb: np.ndarray,
    gray: np.ndarray,
    ref_gray: np.ndarray,
    scene_hl: np.ndarray,
    scene_sh: np.ndarray,
    lap: Optional[np.ndarray],
    *,
    midtone_weight: float,
    hl_exp: float,
    sh_exp: float,
    per_image_hl: bool,
    per_image_sh: bool,
    contrast_weight: float,
    saturation_weight: float,
    user_weight: float,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_hdr_mertens_weight_f32", None) if lib is not None else None
    if fn is None or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        return None
    src = np.ascontiguousarray(rgb, dtype=np.float32)
    hw = src.shape[:2]
    g_c = np.ascontiguousarray(gray, dtype=np.float32)
    rg_c = np.ascontiguousarray(ref_gray, dtype=np.float32)
    hl_c = np.ascontiguousarray(scene_hl, dtype=np.float32)
    sh_c = np.ascontiguousarray(scene_sh, dtype=np.float32)
    if g_c.shape != hw or rg_c.shape != hw or hl_c.shape != hw or sh_c.shape != hw:
        return None
    l_c = None
    l_ptr = None
    if lap is not None:
        l_c = np.ascontiguousarray(lap, dtype=np.float32)
        if l_c.shape != hw:
            return None
        l_ptr = _float_ptr(l_c)
    out = np.empty(hw, dtype=np.float32)
    rc = fn(
        _float_ptr(src),
        _float_ptr(g_c),
        _float_ptr(rg_c),
        _float_ptr(hl_c),
        _float_ptr(sh_c),
        l_ptr,
        _float_ptr(out),
        int(hw[0] * hw[1]),
        float(midtone_weight),
        float(hl_exp),
        float(sh_exp),
        1 if per_image_hl else 0,
        1 if per_image_sh else 0,
        float(contrast_weight),
        float(saturation_weight),
        float(user_weight),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None


def rust_pyr_accum_f32(
    dst: np.ndarray,
    band: np.ndarray,
    weight: np.ndarray,
    *,
    n_threads: int = 0,
) -> bool:
    lib = get_rust_core()
    fn = getattr(lib, "rv_pyr_accum_f32", None) if lib is not None else None
    if fn is None or dst.dtype != np.float32 or not dst.flags.c_contiguous or not dst.flags.writeable:
        return False
    if dst.shape != band.shape or dst.shape[:2] != weight.shape:
        return False
    channels = 3 if (dst.ndim == 3 and dst.shape[2] == 3) else (1 if dst.ndim == 2 else 0)
    if channels == 0 or dst.size == 0:
        return False
    b_c = np.ascontiguousarray(band, dtype=np.float32)
    w_c = np.ascontiguousarray(weight, dtype=np.float32)
    if np.shares_memory(dst, b_c) or np.shares_memory(dst, w_c):
        return False
    rc = fn(
        _float_ptr(dst),
        _float_ptr(b_c),
        _float_ptr(w_c),
        int(weight.size),
        int(channels),
        _effective_threads(n_threads),
    )
    return rc == 0


def rust_encode_edr_rgbx64(
    rgb_edr: np.ndarray,
    peak_display: float,
    scale: float,
    *,
    n_threads: int = 0,
) -> Optional[np.ndarray]:
    lib = get_rust_core()
    fn = getattr(lib, "rv_encode_edr_rgbx64", None) if lib is not None else None
    if fn is None or rgb_edr.ndim != 3 or rgb_edr.shape[2] != 3 or rgb_edr.size == 0:
        return None
    src = np.ascontiguousarray(rgb_edr, dtype=np.float32)
    h, w = src.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint16)
    rc = fn(
        _float_ptr(src),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        int(h * w),
        float(peak_display),
        float(scale),
        _effective_threads(n_threads),
    )
    return out if rc == 0 else None
