"""ctypes wrappers for mask_kernels.rs, effect_kernels.rs and image_kernels.rs (rust/rawviewer_core/src).

Kept apart from rawviewer_core_bridge.py so the kernels can be added without
touching that file. Same contract as the bridge: every function returns
``None`` (and the caller runs its NumPy code) when the library or symbol is
missing, ``RAWVIEWER_RUST_CORE=0`` is set, or a buffer is not a packed
C-order array of the expected dtype. Nothing here copies a frame to make it
fit; an unusual layout simply takes the NumPy path.
"""

from __future__ import annotations

import ctypes
import threading
from typing import Optional

import numpy as np

from rawviewer_core_bridge import _effective_threads, get_rust_core

_F = ctypes.POINTER(ctypes.c_float)
_U8 = ctypes.POINTER(ctypes.c_uint8)
_U64 = ctypes.POINTER(ctypes.c_uint64)
_c_f, _c_i, _c_u, _c_sz, _c_i64 = (
    ctypes.c_float, ctypes.c_int32, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_int64,
)

_SIGS = {
    "rv_linear_gradient_f32": [_F, _c_sz, _c_sz, _c_f, _c_f, _c_f, _c_f, _c_f, _c_u],
    "rv_radial_gradient_f32": [
        _F, _c_sz, _c_sz, _c_f, _c_f, _c_f, _c_f, _c_f, _c_f, _c_i, _c_f, _c_f, _c_i, _c_u,
    ],
    "rv_range_band_f32": [
        ctypes.c_void_p, _c_i, _F, _c_sz, _c_i, _c_f, _c_f, _c_f, _c_f, _c_f, _c_u,
    ],
    "rv_parametric_tone_f32": [_F, _F, _c_sz, _F, _c_u, _c_u],
    "rv_soft_band_mul_f32": [_F, _F, _c_sz, _c_i, _c_f, _c_f, _c_f, _c_f, _c_f, _c_u],
    "rv_guided_prep_f32": [_F, _F, _c_sz, _F, _F, _F, _F, _c_u],
    "rv_guided_coef_f32": [_F, _F, _F, _F, _F, _c_sz, _c_f, _F, _F, _F, _c_u],
    "rv_guided_final_f32": [_F, _F, _F, _F, _F, _c_sz, _F, _c_u],
    "rv_brush_falloff_f32": [
        _F, _c_i64, _c_i64, _c_sz, _c_sz, _c_f, _c_f, _c_f, _c_f, _c_f, _c_i,
    ],
    "rv_rgb_histogram_u8": [_U8, _c_sz, _U64],
    "rv_gray601_u8": [_U8, _c_sz, _c_sz, _F, _c_u],
    "rv_conv2d_reflect_f32": [_F, _c_sz, _c_sz, _F, _c_sz, _c_sz, _F, _c_u],
    "rv_jet_rgba_f32": [_F, _c_sz, _F, _c_f, _U8, _c_u],
    "rv_vectorscope_f32": [ctypes.c_void_p, _c_i, _c_sz, _F, _c_u, _F],
    "rv_luma3_f32": [_F, _c_sz, _c_f, _c_f, _c_f, _F, _c_u],
    "rv_clip_f32": [_F, _F, _c_sz, _c_f, _c_f, _c_u, _c_u],
    "rv_clip_counts_u8": [_U8, _c_sz, ctypes.c_uint8, ctypes.c_uint8, _U64],
    "rv_color_grade_f32": [_F, _F, _c_sz, _F, _F, _c_sz, _c_u],
    "rv_point_colors_f32": [_F, _F, _c_sz, _F, _c_sz, _c_u],
    "rv_grain_f32": [_F, _F, _c_sz, _c_sz, _F, _c_sz, _c_sz, _c_f, _c_u],
    "rv_texture_f32": [_F, _F, _F, _c_sz, _c_f, _c_f, _c_u],
    "rv_shrink_area_f32": [_F, _c_sz, _c_sz, _c_sz, _F, _c_sz, _c_sz, _c_u],
    "rv_floor_zero_f32": [_F, _c_sz, _c_u],
}

_lock = threading.Lock()
_ready: dict = {}  # name -> function with its signature set


def _fn(name: str):
    lib = get_rust_core()
    if lib is None:
        return None
    fn = _ready.get(name)
    if fn is not None:
        return fn
    # Look the function up inside the lock and hand out only this one. ctypes
    # makes a new object for every first lookup, so two threads could each get
    # their own, and the one kept for later calls had no signature.
    with _lock:
        fn = _ready.get(name)
        if fn is None:
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = _SIGS[name]
                fn.restype = ctypes.c_int32
                _ready[name] = fn
    return fn


def _fp(a: np.ndarray):
    return a.ctypes.data_as(_F)


def _packed(a: np.ndarray, dtype, shape=None) -> bool:
    return (
        isinstance(a, np.ndarray)
        and a.dtype == dtype
        and a.flags.c_contiguous
        and a.flags.aligned
        and a.size > 0
        and (shape is None or a.shape == tuple(shape))
    )


def _f32(x) -> float:
    """The value NumPy would use for a Python float against a float32 array."""
    return float(np.float32(x))


# --------------------------------------------------------------- gradients
def linear_gradient(h: int, w: int, px0: float, py0: float, dx: float, dy: float,
                    len_sq: float) -> Optional[np.ndarray]:
    fn = _fn("rv_linear_gradient_f32")
    if fn is None:
        return None
    out = np.empty((h, w), np.float32)
    rc = fn(_fp(out), h, w, _f32(px0), _f32(py0), _f32(dx), _f32(dy), _f32(len_sq),
            _effective_threads(0))
    return out if rc == 0 else None


def radial_gradient(h: int, w: int, *, pcx: float, pcy: float, arx: float, ary: float,
                    ca: float, sa: float, rotate: bool, inner: float, feather: float,
                    invert: bool) -> Optional[np.ndarray]:
    fn = _fn("rv_radial_gradient_f32")
    if fn is None:
        return None
    out = np.empty((h, w), np.float32)
    rc = fn(_fp(out), h, w, _f32(pcx), _f32(pcy), _f32(arx), _f32(ary), _f32(ca), _f32(sa),
            int(bool(rotate)), _f32(inner), _f32(feather), int(bool(invert)),
            _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- range masks
def range_band(rgb: np.ndarray, *, mode: int, s0: float, s1: float = 0.0, s2: float = 0.0,
               half: float, soft: float) -> Optional[np.ndarray]:
    """mode 0 = luminance band around s0; 1 = RGB distance to (s0, s1, s2)."""
    fn = _fn("rv_range_band_f32")
    if fn is None or not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    if rgb.dtype == np.uint8:
        is_u8 = 1
    elif rgb.dtype == np.float32:
        is_u8 = 0
    else:
        return None
    if not _packed(rgb, rgb.dtype):
        return None
    h, w = rgb.shape[:2]
    out = np.empty((h, w), np.float32)
    rc = fn(rgb.ctypes.data, is_u8, _fp(out), h * w, int(mode), _f32(s0), _f32(s1), _f32(s2),
            _f32(half), _f32(soft), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- tone regions
def parametric_tone(y: np.ndarray, amounts, active_mask: int) -> Optional[np.ndarray]:
    fn = _fn("rv_parametric_tone_f32")
    if fn is None or not _packed(y, np.float32):
        return None
    amts = np.asarray([np.float32(a) for a in amounts], dtype=np.float32)
    out = np.empty_like(y)
    rc = fn(_fp(y), _fp(out), y.size, _fp(amts), int(active_mask), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- smart refine
def soft_band_mul(m: np.ndarray, src: np.ndarray, *, mode: int, seed, core: float,
                  ramp: float) -> bool:
    """In place: m *= soft band weight. mode 0 depth, 1 Lab, 2 RGB luma (601)."""
    fn = _fn("rv_soft_band_mul_f32")
    if fn is None or not _packed(m, np.float32) or m.ndim != 2 or not m.flags.writeable:
        return False
    want = m.shape if mode == 0 else (*m.shape, 3)
    if not _packed(src, np.float32, want) or np.shares_memory(m, src):
        return False
    s = list(seed) if mode == 1 else [seed, 0.0, 0.0]
    rc = fn(_fp(m), _fp(src), m.size, int(mode), _f32(s[0]), _f32(s[1]), _f32(s[2]),
            _f32(core), _f32(ramp), _effective_threads(0))
    return rc == 0


# --------------------------------------------------------------- edge snap
def guided_prep(rgb: np.ndarray, p: np.ndarray):
    fn = _fn("rv_guided_prep_f32")
    if fn is None or not _packed(p, np.float32) or p.ndim != 2:
        return None
    if not _packed(rgb, np.float32, (*p.shape, 3)):
        return None
    outs = tuple(np.empty(p.shape, np.float32) for _ in range(4))
    rc = fn(_fp(rgb), _fp(p), p.size, *map(_fp, outs), _effective_threads(0))
    return outs if rc == 0 else None


def guided_coef(mean_i, mean_p, mean_ip, mean_ii, mean_pp, eps: float):
    fn = _fn("rv_guided_coef_f32")
    ins = (mean_i, mean_p, mean_ip, mean_ii, mean_pp)
    if fn is None or not all(_packed(a, np.float32, mean_i.shape) for a in ins):
        return None
    outs = tuple(np.empty(mean_i.shape, np.float32) for _ in range(3))
    rc = fn(*map(_fp, ins), mean_i.size, _f32(eps), *map(_fp, outs), _effective_threads(0))
    return outs if rc == 0 else None


def guided_final(mean_a, mean_b, guide, blend, p):
    fn = _fn("rv_guided_final_f32")
    ins = (mean_a, mean_b, guide, blend, p)
    if fn is None or not all(_packed(a, np.float32, p.shape) for a in ins):
        return None
    out = np.empty(p.shape, np.float32)
    rc = fn(*map(_fp, ins), p.size, _fp(out), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- brush
def brush_falloff(y0: int, y1: int, x0: int, x1: int, cx: float, cy: float, r: float,
                  inner: float, denom: float, hard: bool) -> Optional[np.ndarray]:
    fn = _fn("rv_brush_falloff_f32")
    hh, ww = int(y1) - int(y0), int(x1) - int(x0)
    if fn is None or hh <= 0 or ww <= 0:
        return None
    out = np.empty((hh, ww), np.float32)
    rc = fn(_fp(out), int(y0), int(x0), hh, ww, _f32(cx), _f32(cy), _f32(r), _f32(inner),
            _f32(denom), int(bool(hard)))
    return out if rc == 0 else None


# --------------------------------------------------------------- colour effects
def _rgb(a) -> bool:
    return _packed(a, np.float32) and a.ndim == 3 and a.shape[2] == 3


def color_grade(rgb, gain: np.ndarray, offset: np.ndarray) -> Optional[np.ndarray]:
    fn = _fn("rv_color_grade_f32")
    if fn is None or not _rgb(rgb) or not _packed(gain, np.float32) or gain.ndim != 1:
        return None
    if not _packed(offset, np.float32, (gain.size, 3)):
        return None
    out = np.empty_like(rgb)
    rc = fn(_fp(rgb), _fp(out), rgb.size // 3, _fp(gain), _fp(offset), gain.size,
            _effective_threads(0))
    return out if rc == 0 else None


def point_colors(rgb, slots) -> Optional[np.ndarray]:
    """Rows of hue, sat, val, hue importance, hue/sat/val reach, hue/sat/lum shift."""
    fn = _fn("rv_point_colors_f32")
    if fn is None or not _rgb(rgb):
        return None
    table = np.ascontiguousarray(slots, dtype=np.float32)
    if table.ndim != 2 or table.shape[1] != 10 or not len(table):
        return None
    out = np.empty_like(rgb)
    rc = fn(_fp(rgb), _fp(out), rgb.size // 3, _fp(table), len(table), _effective_threads(0))
    return out if rc == 0 else None


def grain(rgb, tile: np.ndarray, row0: int, strength: float) -> Optional[np.ndarray]:
    fn = _fn("rv_grain_f32")
    if fn is None or not _rgb(rgb) or int(row0) < 0:
        return None
    if not _packed(tile, np.float32) or tile.ndim != 2 or tile.shape[0] != tile.shape[1]:
        return None
    out = np.empty_like(rgb)
    rc = fn(_fp(rgb), _fp(out), rgb.shape[0], rgb.shape[1], _fp(tile), tile.shape[0],
            int(row0), _f32(strength), _effective_threads(0))
    return out if rc == 0 else None


def texture_inplace(rgb, y, base, amount: float, boost: float) -> bool:
    """Scales ``rgb`` where it is; the caller must own the buffer."""
    fn = _fn("rv_texture_f32")
    if fn is None or not _rgb(rgb) or not rgb.flags.writeable:
        return False
    if not all(_packed(a, np.float32, rgb.shape[:2]) for a in (y, base)):
        return False
    return fn(_fp(rgb), _fp(y), _fp(base), y.size, _f32(amount), _f32(boost),
              _effective_threads(0)) == 0


# --------------------------------------------------------------- histogram
def rgb_histograms(rgb: np.ndarray):
    fn = _fn("rv_rgb_histogram_u8")
    if fn is None or not _packed(rgb, np.uint8) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    hist = np.empty(1024, np.uint64)
    rc = fn(rgb.ctypes.data_as(_U8), rgb.shape[0] * rgb.shape[1], hist.ctypes.data_as(_U64))
    if rc != 0:
        return None
    h = hist.astype(np.float64)
    return h[0:256], h[256:512], h[512:768], h[768:1024]


# --------------------------------------------------------------- focus heat map
def gray601_u8(rgb: np.ndarray) -> Optional[np.ndarray]:
    """0.299 R + 0.587 G + 0.114 B (float32) from packed HxWx3/4 uint8."""
    fn = _fn("rv_gray601_u8")
    if (fn is None or not _packed(rgb, np.uint8) or rgb.ndim != 3
            or rgb.shape[2] not in (3, 4)):
        return None
    out = np.empty(rgb.shape[:2], np.float32)
    rc = fn(rgb.ctypes.data_as(_U8), rgb.shape[2], out.size, _fp(out), _effective_threads(0))
    return out if rc == 0 else None


def conv2d_reflect(img: np.ndarray, kernel: np.ndarray) -> Optional[np.ndarray]:
    fn = _fn("rv_conv2d_reflect_f32")
    k = np.ascontiguousarray(kernel, dtype=np.float32)
    if (fn is None or not _packed(img, np.float32) or img.ndim != 2 or k.ndim != 2
            or k.shape[0] % 2 == 0 or k.shape[1] % 2 == 0
            or img.shape[0] <= k.shape[0] // 2 or img.shape[1] <= k.shape[1] // 2):
        return None
    out = np.empty_like(img)
    rc = fn(_fp(img), img.shape[0], img.shape[1], _fp(k), k.shape[0], k.shape[1], _fp(out),
            _effective_threads(0))
    return out if rc == 0 else None


def jet_rgba(heat: np.ndarray, lut: np.ndarray, alpha_max: float) -> Optional[np.ndarray]:
    fn = _fn("rv_jet_rgba_f32")
    if (fn is None or not _packed(heat, np.float32) or heat.ndim != 2
            or not _packed(lut, np.float32, (768, 3))):
        return None
    out = np.empty((*heat.shape, 4), np.uint8)
    rc = fn(_fp(heat), heat.size, _fp(lut), _f32(alpha_max), out.ctypes.data_as(_U8),
            _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- vectorscope
def vectorscope(rgb: np.ndarray, consts, bins: int) -> Optional[np.ndarray]:
    """Cb/Cr count grid; ``consts`` are the seven float32 factors NumPy uses."""
    fn = _fn("rv_vectorscope_f32")
    if fn is None or not isinstance(rgb, np.ndarray) or rgb.dtype not in (np.uint8, np.float32):
        return None
    if not _packed(rgb, rgb.dtype) or rgb.shape[-1] != 3:
        return None
    k = np.asarray(consts, dtype=np.float32)
    out = np.empty((bins, bins), np.float32)
    rc = fn(rgb.ctypes.data, int(rgb.dtype == np.uint8), rgb.size // 3, _fp(k), int(bins), _fp(out))
    return out if rc == 0 else None


# --------------------------------------------------------------- luminance
def luma3(rgb: np.ndarray, w0: float, w1: float, w2: float) -> Optional[np.ndarray]:
    """w0*R + w1*G + w2*B for a packed HxWx3 float32 image."""
    fn = _fn("rv_luma3_f32")
    if fn is None or not _packed(rgb, np.float32) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    out = np.empty(rgb.shape[:2], np.float32)
    rc = fn(_fp(rgb), out.size, _f32(w0), _f32(w1), _f32(w2), _fp(out), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- clip
def clip(a, lo=None, hi=None) -> np.ndarray:
    """``np.clip(a, lo, hi)``: threaded Rust for a packed float32 array.

    Always returns a new array, as ``np.clip`` does; anything else (other
    dtypes, strided views, array bounds) is handed to ``np.clip`` unchanged.
    """
    fn = _fn("rv_clip_f32") if (lo is not None or hi is not None) else None
    if (fn is not None and _packed(a, np.float32) and a.size >= 4096
            and (lo is None or isinstance(lo, (int, float)))
            and (hi is None or isinstance(hi, (int, float)))):
        out = np.empty_like(a)
        flags = (1 if lo is not None else 0) | (2 if hi is not None else 0)
        rc = fn(_fp(a), _fp(out), a.size, _f32(0.0 if lo is None else lo),
                _f32(0.0 if hi is None else hi), flags,
                _effective_threads(0))
        if rc == 0:
            return out
    return np.clip(a, lo, hi)


def floor_zero(a: np.ndarray) -> np.ndarray:
    """``np.maximum(a, 0.0, out=a)``: clears negatives in ``a`` itself."""
    fn = _fn("rv_floor_zero_f32")
    if (fn is not None and _packed(a, np.float32) and a.flags.writeable and a.size >= 4096
            and fn(_fp(a), a.size, _effective_threads(0)) == 0):
        return a
    return np.maximum(a, 0.0, out=a)


# --------------------------------------------------------------- shrinking
def shrink_area(a: np.ndarray, size) -> np.ndarray:
    """``cv2.resize(a, size, interpolation=cv2.INTER_AREA)``, size = (w, h).

    Threaded Rust when shrinking a packed float32 image of 1 or 3 channels.
    """
    dw, dh = int(size[0]), int(size[1])
    channels = a.shape[2] if a.ndim == 3 else 1
    fn = _fn("rv_shrink_area_f32")
    if (fn is not None and _packed(a, np.float32) and a.ndim in (2, 3) and channels in (1, 3)
            and 0 < dw <= a.shape[1] and 0 < dh <= a.shape[0]):
        # cv2 returns (h, w) for a one-channel image, whatever came in.
        out = np.empty((dh, dw) if channels == 1 else (dh, dw, 3), np.float32)
        if fn(_fp(a), a.shape[0], a.shape[1], channels, _fp(out), dh, dw,
              _effective_threads(0)) == 0:
            return out
    import cv2

    return cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------- clipping counts
def clip_counts(rgb: np.ndarray, hi: int, lo: int):
    """(pixels with any channel >= hi, pixels with every channel <= lo)."""
    fn = _fn("rv_clip_counts_u8")
    if (fn is None or not _packed(rgb, np.uint8) or rgb.ndim != 3 or rgb.shape[2] != 3
            or not (0 <= int(hi) <= 255 and 0 <= int(lo) <= 255)):
        return None
    out = np.zeros(2, np.uint64)
    rc = fn(rgb.ctypes.data_as(_U8), rgb.shape[0] * rgb.shape[1], int(hi), int(lo),
            out.ctypes.data_as(_U64))
    return (int(out[0]), int(out[1])) if rc == 0 else None
