"""ctypes wrappers for mask_, effect_, image_, filter_ and highlight_kernels.rs (rust/rawviewer_core/src).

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
_U16 = ctypes.POINTER(ctypes.c_uint16)
_U32 = ctypes.POINTER(ctypes.c_uint32)
_I32 = ctypes.POINTER(ctypes.c_int32)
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
    "rv_guided_self_f32": [_F, _c_sz, _c_sz, _c_sz, _c_f, _F, _c_u],
    "rv_edge_weight_f32": [_F, _c_sz, _c_sz, _c_f, _F, _c_u],
    "rv_chroma_damp_f32": [_F, _F, _F, _F, _F, _c_sz, _c_sz, _F, _c_sz, _c_sz, _F, _c_u],
    "rv_blur_share_f32": [_F, _F, _c_sz, _c_sz, _c_f, _c_f, _c_sz, _F, _c_u],
    "rv_plane_op_f32": [_c_u, _F, _F, _c_f, _F, _c_sz, _c_u],
    "rv_mul_add_f32": [_F, _F, _F, _c_sz, _c_u],
    "rv_tone_points_f32": [_F, _c_f, _c_f, _c_f, _F, _c_sz, _c_u],
    "rv_tone_scale_f32": [_F, _F, _F, _c_sz, _c_f, _c_f, _c_f, _c_u],
    "rv_detail_step_f32": [_F, _F, _F, _F, _c_sz, _c_u, _c_f, _c_f, _c_u],
    "rv_scale_u16_f32": [_U16, _F, _c_sz, _c_f, _c_u],
    "rv_turn_picture": [ctypes.c_void_p, ctypes.c_void_p, _c_sz, _c_sz, _c_sz, *[ctypes.c_int64] * 3, _c_u],
    "rv_ramp_f32": [_F, _c_sz, _c_f, _c_f, _c_u, _F, _c_u],
    "rv_bayer_max_u16": [_U16, _c_sz, _c_sz, _c_sz, _U32, _c_u],
    "rv_xtrans_full_u16": [_U16, _c_sz, _c_sz, _c_sz, _U8, ctypes.c_int32, _F, _F, _U16, _c_u],
    "rv_bayer_auto_white": [_U16, _c_sz, _c_sz, _c_sz, _U32, _I32, _c_u, _U64, _c_u],
    "rv_bayer_half_u16": [_U16, _c_sz, _c_sz, _c_sz, _U32, _I32, _F, _U16, _c_u],
    "rv_bayer_ahd_u16": [_U16, _c_sz, _c_sz, _c_sz, _U32, _I32, _F, _F, _U16, _c_u],
    "rv_rebuild_highlights_u16": [_U16, _c_sz, _c_sz, _U32, _c_u, _c_sz, _c_u, _F, _U16, _c_u],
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


def detail_step(rgb, y, base, amount: float, boost: Optional[float], *, inplace: bool):
    """Unsharp mask (``boost`` None) or Texture on ``rgb``; ``y`` becomes the result's
    luminance, clipped to 0..1. None if the library cannot do it."""
    fn = _fn("rv_detail_step_f32")
    if fn is None or not _rgb(rgb) or not all(_packed(a, np.float32, rgb.shape[:2]) for a in (y, base)):
        return None
    if not y.flags.writeable or (inplace and not rgb.flags.writeable):
        return None
    out = rgb if inplace else np.empty_like(rgb)
    rc = fn(_fp(rgb), _fp(out), _fp(y), _fp(base), y.size, int(boost is not None), _f32(amount),
            _f32(boost or 0.0), _effective_threads(0))
    return out if rc == 0 else None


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


def ramp(a: np.ndarray, start: float, span: float, *, smooth: bool = False, invert: bool = False) -> np.ndarray:
    """0 at ``start`` rising to 1 at ``start + span``; optionally smoothstep, and one minus that."""
    shape = 0 if not smooth else 2 if invert else 1
    fn = _fn("rv_ramp_f32")
    if fn is not None and _packed(a, np.float32) and a.size >= 4096:
        out = np.empty_like(a)
        if fn(_fp(a), a.size, _f32(start), _f32(span), shape, _fp(out), _effective_threads(0)) == 0:
            return out
    t = np.clip((a - start) / span, 0.0, 1.0)
    if smooth:
        t = t * t * (3.0 - 2.0 * t)
        t = 1.0 - t if invert else t
    return t


def _plane_op(op: int, a: np.ndarray, b, s: float) -> Optional[np.ndarray]:
    fn = _fn("rv_plane_op_f32")
    if fn is None or not _packed(a, np.float32) or (b is not None and not _packed(b, np.float32, a.shape)):
        return None
    out = np.empty_like(a)
    rc = fn(op, _fp(a), None if b is None else _fp(b), _f32(s), _fp(out), a.size, _effective_threads(0))
    return out if rc == 0 else None


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a * b`` for two planes."""
    out = _plane_op(0, a, b, 0.0)
    return a * b if out is None else out


def divide_where(a: np.ndarray, b: np.ndarray, above: float) -> np.ndarray:
    """``np.where(b > above, a / b, a)``."""
    out = _plane_op(1, a, b, above)
    return np.where(b > above, a / b, a) if out is None else out


def floor_add(a: np.ndarray, s: float) -> np.ndarray:
    """``np.clip(a, 0, None) + s``."""
    out = _plane_op(2, a, None, s)
    return clip(a, 0.0, None) + np.float32(s) if out is None else out


def multiply_add(a: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a * x + b``. ``x`` must be the caller's own: it may hold the result."""
    fn = _fn("rv_mul_add_f32")
    if (fn is not None and all(_packed(p, np.float32, x.shape) for p in (a, x, b)) and x.flags.writeable
            and fn(_fp(a), _fp(b), _fp(x), x.size, _effective_threads(0)) == 0):
        return x
    return a * x + b


def tone_points(y: np.ndarray, factor: float, black: float, span: float) -> Optional[np.ndarray]:
    """Contrast around 0.5, black and white point, clip to 0..1; factor 1 and span 0 skip a step."""
    fn = _fn("rv_tone_points_f32")
    if fn is None or not _packed(y, np.float32):
        return None
    out = np.empty_like(y)
    rc = fn(_fp(y), _f32(factor), _f32(black), _f32(span), _fp(out), y.size, _effective_threads(0))
    return out if rc == 0 else None


def tone_scale_inplace(rgb, y0, y1, eps: float, floor: float, ceiling: float) -> bool:
    """PV2012 tone gain and ``maximum(rgb, 0)`` on ``rgb`` itself; the caller must own it."""
    fn = _fn("rv_tone_scale_f32")
    if fn is None or not _rgb(rgb) or not rgb.flags.writeable:
        return False
    if not all(_packed(a, np.float32, rgb.shape[:2]) for a in (y0, y1)):
        return False
    return fn(_fp(rgb), _fp(y0), _fp(y1), y0.size, _f32(eps), _f32(floor), _f32(ceiling),
              _effective_threads(0)) == 0


def any_above(a: np.ndarray, limit: float) -> bool:
    """``np.any(a > limit)``, stopping at the first rows that have one."""
    return any(bool((a[i : i + 64] > limit).any()) for i in range(0, len(a), 64))


def scale_u16(a: np.ndarray, gain: float) -> np.ndarray:
    """``a * gain`` as float32."""
    fn = _fn("rv_scale_u16_f32")
    if fn is not None and _packed(a, np.uint16) and a.size:
        out = np.empty(a.shape, np.float32)
        if fn(a.ctypes.data_as(_U16), _fp(out), a.size, _f32(gain), _effective_threads(0)) == 0:
            return out
    return np.multiply(a, np.float32(gain), dtype=np.float32)


def turn_picture(image: np.ndarray, mirror: bool, turns: int) -> Optional[np.ndarray]:
    """``np.rot90(np.fliplr(image) if mirror else image, turns)``, packed; RGB only."""
    fn = _fn("rv_turn_picture")
    if (fn is None or image.ndim != 3 or image.shape[2] != 3 or not image.size
            or image.dtype not in (np.uint8, np.uint16, np.float32) or not _packed(image, image.dtype)):
        return None
    h, w = image.shape[:2]
    # Where output pixel (x, y) comes from: origin + x * across + y * down.
    origin, across, down = {
        0: (0, 1, w), 1: (w - 1, w, -1), 2: (h * w - 1, -1, -w), 3: ((h - 1) * w, -w, 1),
    }[turns % 4]
    if mirror:  # column c is really w - 1 - c
        origin, across, down = {
            0: (w - 1, -1, w), 1: (0, w, 1), 2: ((h - 1) * w, 1, -w), 3: (h * w - 1, -w, -1),
        }[turns % 4]
    size = (w, h, 3) if turns % 2 else (h, w, 3)
    out = np.empty(size, image.dtype)
    rc = fn(image.ctypes.data, out.ctypes.data, size[1], size[0], 3 * image.itemsize, origin, across, down,
            _effective_threads(0))
    return out if rc == 0 else None


def blur_share(rgb: np.ndarray, sigma_map: np.ndarray, sigma: float, tiny: float, scale: int) -> np.ndarray:
    """RGB weighted by ``min(1, sigma_map / sigma)^2 + tiny``, and that weight, averaged over blocks."""
    h, w = sigma_map.shape
    size = (-(-h // scale), -(-w // scale))
    fn = _fn("rv_blur_share_f32")
    if fn is not None and _packed(rgb, np.float32) and _packed(sigma_map, np.float32) and rgb.shape == (h, w, 3):
        out = np.empty((*size, 4), np.float32)
        if fn(_fp(rgb), _fp(sigma_map), w, h, _f32(sigma), _f32(tiny), scale, _fp(out), _effective_threads(0)) == 0:
            return out
    share = np.square(np.minimum(sigma_map / np.float32(sigma), 1.0)) + np.float32(tiny)
    out = np.dstack([rgb * share[..., None], share]).astype(np.float32, copy=False)
    if scale == 1:
        return out
    rows, cols = np.arange(0, h, scale), np.arange(0, w, scale)
    out = np.add.reduceat(np.add.reduceat(out, rows, axis=0), cols, axis=1)
    return out / (np.minimum(scale, h - rows)[:, None, None] * np.minimum(scale, w - cols)[None, :, None]).astype(np.float32)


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


# --------------------------------------------------------------- edge-preserving blur
def guided_self(a: np.ndarray, r: int, eps: float) -> Optional[np.ndarray]:
    """Guided filter of an HxW float32 image by itself, window 2r+1."""
    fn = _fn("rv_guided_self_f32")
    if fn is None or not _packed(a, np.float32) or a.ndim != 2:
        return None
    out = np.empty_like(a)
    rc = fn(_fp(a), a.shape[0], a.shape[1], int(r), _f32(eps), _fp(out), _effective_threads(0))
    return out if rc == 0 else None


def edge_weight(a: np.ndarray, soft: float) -> Optional[np.ndarray]:
    """g / (g + soft) for the Sobel gradient g of an HxW float32 image."""
    fn = _fn("rv_edge_weight_f32")
    if fn is None or not _packed(a, np.float32) or a.ndim != 2:
        return None
    out = np.empty_like(a)
    rc = fn(_fp(a), a.shape[0], a.shape[1], _f32(soft), _fp(out), _effective_threads(0))
    return out if rc == 0 else None


def chroma_damp(rgb: np.ndarray, luma: np.ndarray, edge: np.ndarray, region: np.ndarray,
                lift: np.ndarray, low: np.ndarray) -> Optional[np.ndarray]:
    """``rgb`` with its fine colour detail damped towards ``low``, a small HxWx3 chroma image."""
    fn = _fn("rv_chroma_damp_f32")
    if (fn is None or not _packed(rgb, np.float32) or rgb.ndim != 3 or rgb.shape[2] != 3
            or not _packed(low, np.float32) or low.ndim != 3 or low.shape[2] != 3):
        return None
    planes = (luma, edge, region, lift)
    if not all(_packed(p, np.float32, rgb.shape[:2]) for p in planes):
        return None
    out = np.empty_like(rgb)
    rc = fn(_fp(rgb), *map(_fp, planes), rgb.shape[0], rgb.shape[1],
            _fp(low), low.shape[0], low.shape[1], _fp(out), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- blown highlights
def rebuild_highlights_ready() -> bool:
    return _fn("rv_rebuild_highlights_u16") is not None


def rebuild_highlights(camera: np.ndarray, clip: np.ndarray, key: int, cell: int,
                       matrix: np.ndarray, mode: int) -> Optional[np.ndarray]:
    """Rebuild clipped channels of a uint16 camera-colour picture, then apply ``matrix``."""
    fn = _fn("rv_rebuild_highlights_u16")
    if fn is None or not _packed(camera, np.uint16) or camera.ndim != 3 or camera.shape[2] != 3:
        return None
    clip = np.ascontiguousarray(clip, dtype=np.uint32)
    matrix = np.ascontiguousarray(matrix, dtype=np.float32)
    if clip.shape != (3,) or matrix.shape != (3, 3):
        return None
    out = np.empty_like(camera)
    rc = fn(camera.ctypes.data_as(_U16), camera.shape[0], camera.shape[1], clip.ctypes.data_as(_U32),
            int(key), int(cell), int(mode), _fp(matrix), out.ctypes.data_as(_U16), _effective_threads(0))
    return out if rc == 0 else None


# --------------------------------------------------------------- Bayer mosaic to camera colours
def _mosaic(mosaic: np.ndarray) -> Optional[tuple]:
    """(pointer, row stride, width, height); rows may be a crop of a wider array."""
    if mosaic.ndim != 2 or mosaic.dtype != np.uint16 or not mosaic.dtype.isnative:
        return None
    h, w = mosaic.shape
    down, across = mosaic.strides
    if min(h, w) < 16 or across != 2 or down < 2 * w or down % 2:
        return None
    return mosaic.ctypes.data_as(_U16), down // 2, w, h


def bayer_max(mosaic: np.ndarray) -> Optional[np.ndarray]:
    """Largest sample of each 2x2 position, as a 2x2 array."""
    fn, src = _fn("rv_bayer_max_u16"), _mosaic(mosaic)
    if fn is None or src is None:
        return None
    out = np.zeros((2, 2), np.uint32)
    return out if fn(*src, out.ctypes.data_as(_U32), _effective_threads(0)) == 0 else None


def xtrans_to_camera(mosaic: np.ndarray, colours: np.ndarray, black: int, scale: np.ndarray,
                     to_lab: np.ndarray) -> Optional[np.ndarray]:
    """Full-size uint16 camera colours of an X-Trans mosaic; ``colours`` is its first 6x6 filters."""
    fn, src = _fn("rv_xtrans_full_u16"), _mosaic(mosaic)
    colours = np.array(colours, dtype=np.uint8)
    scale, to_lab = np.array(scale, dtype=np.float32), np.array(to_lab, dtype=np.float32)
    if (fn is None or src is None or colours.shape != (6, 6) or scale.shape != (3,)
            or to_lab.shape != (3, 3) or not np.isfinite(to_lab).all()):
        return None
    out = np.empty((*mosaic.shape, 3), np.uint16)
    rc = fn(*src, colours.ctypes.data_as(_U8), int(black), _fp(scale), _fp(to_lab),
            out.ctypes.data_as(_U16), _effective_threads(0))
    return out if rc == 0 else None


def bayer_auto_white(mosaic: np.ndarray, pattern: np.ndarray, black: np.ndarray, white: int) -> Optional[np.ndarray]:
    """Four multipliers that make the picture grey on average, as LibRaw's automatic white balance."""
    fn, src = _fn("rv_bayer_auto_white"), _mosaic(mosaic)
    if fn is None or src is None or white <= 25:
        return None
    pattern = np.array(pattern, dtype=np.uint32).ravel()
    black = np.array(black, dtype=np.int32).ravel()
    if not pattern.size == black.size == 4:
        return None
    sums = np.zeros(8, np.uint64)
    rc = fn(*src, pattern.ctypes.data_as(_U32), black.ctypes.data_as(_I32), int(white) - 25,
            sums.ctypes.data_as(_U64), _effective_threads(0))
    if rc != 0 or not sums.all():
        return None
    return (sums[4:].astype(np.float64) / sums[:4]).astype(np.float32)


def bayer_to_camera(mosaic: np.ndarray, pattern: np.ndarray, black: np.ndarray, scale: np.ndarray,
                    to_lab: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """uint16 camera colours: half-size, or full size (AHD) when ``to_lab`` is given."""
    src = _mosaic(mosaic)
    fn = _fn("rv_bayer_half_u16" if to_lab is None else "rv_bayer_ahd_u16")
    if fn is None or src is None:
        return None
    pattern = np.array(pattern, dtype=np.uint32).ravel()
    black = np.array(black, dtype=np.int32).ravel()
    scale = np.array(scale, dtype=np.float32).ravel()
    if not pattern.size == black.size == scale.size == 4:
        return None
    args = [*src, pattern.ctypes.data_as(_U32), black.ctypes.data_as(_I32), _fp(scale)]
    h, w = mosaic.shape
    if to_lab is None:
        out = np.empty(((h + 1) // 2, (w + 1) // 2, 3), np.uint16)
    else:
        to_lab = np.array(to_lab, dtype=np.float32)
        if to_lab.shape != (3, 3) or not np.isfinite(to_lab).all():
            return None
        args.append(_fp(to_lab))
        out = np.empty((h, w, 3), np.uint16)
    return out if fn(*args, out.ctypes.data_as(_U16), _effective_threads(0)) == 0 else None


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
