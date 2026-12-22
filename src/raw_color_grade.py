"""Color Grading and Point Color (display-linear RGB float [0, 1]).

Color Grading tints shadows, midtones, highlights and the whole picture. It is
stored under Lightroom's own names, where shadows and highlights still carry
the Split Toning ones. The effect is modelled on Lightroom's, not identical.

Point Color moves one sampled colour and what is close to it. Adobe's
crs:PointColors layout is undocumented, so this is RAWviewer's own data and an
existing Lightroom entry is left alone.
"""

from __future__ import annotations

import colorsys

import numpy as np

# region id, label, hue key, saturation key, luminance key
GRADE_REGIONS = (
    ("shadow", "Shadows",
     "SplitToningShadowHue", "SplitToningShadowSaturation", "ColorGradeShadowLum"),
    ("midtone", "Midtones",
     "ColorGradeMidtoneHue", "ColorGradeMidtoneSat", "ColorGradeMidtoneLum"),
    ("highlight", "Highlights",
     "SplitToningHighlightHue", "SplitToningHighlightSaturation", "ColorGradeHighlightLum"),
    ("global", "Global",
     "ColorGradeGlobalHue", "ColorGradeGlobalSat", "ColorGradeGlobalLum"),
)
GRADE_BALANCE_KEY = "SplitToningBalance"
GRADE_BLENDING_KEY = "ColorGradeBlending"
GRADE_BLENDING_DEFAULT = 50.0
GRADE_KEYS = tuple(k for r in GRADE_REGIONS for k in r[2:]) + (
    GRADE_BALANCE_KEY,
    GRADE_BLENDING_KEY,
)
GRADE_DEFAULTS = {k: 0.0 for k in GRADE_KEYS} | {GRADE_BLENDING_KEY: GRADE_BLENDING_DEFAULT}

POINT_COLOR_SLOTS = 4
# Hue 0-360, Sat/Val 0-100 describe the sampled colour; Range 0 = empty slot.
POINT_FIELDS = ("Hue", "Sat", "Val", "HueShift", "SatShift", "LumShift", "Range")
POINT_RANGE_DEFAULT = 50.0


def point_key(slot: int, field: str) -> str:
    return f"PointColor{int(slot) + 1}{field}"


POINT_KEYS = tuple(
    point_key(i, f) for i in range(POINT_COLOR_SLOTS) for f in POINT_FIELDS
)
POINT_DEFAULTS = {k: 0.0 for k in POINT_KEYS}

_LUT_N = 4096


def _f(adj: dict, key: str, default: float = 0.0) -> float:
    v = adj.get(key, default)
    return float(default if v is None else v)


def grade_is_active(adj: dict) -> bool:
    return any(
        abs(_f(adj, sat)) > 1e-3 or abs(_f(adj, lum)) > 1e-3
        for _id, _label, _hue, sat, lum in GRADE_REGIONS
    )


def _smooth(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _grade_tables(adj: dict) -> tuple[np.ndarray, np.ndarray]:
    """(gain, rgb offset) per brightness. Index is sqrt(linear luminance)."""
    lin = np.linspace(0.0, 1.0, _LUT_N, dtype=np.float64) ** 2
    enc = lin ** (1.0 / 2.2)  # regions are judged on the scale the eye sees
    pivot = float(np.clip(0.5 - _f(adj, GRADE_BALANCE_KEY) / 100.0 * 0.3, 0.15, 0.85))
    # Blending: how far shadows and highlights reach into each other's half.
    half = 0.06 + 0.44 * np.clip(
        _f(adj, GRADE_BLENDING_KEY, GRADE_BLENDING_DEFAULT) / 100.0, 0.0, 1.0
    )
    shadow = 1.0 - _smooth(enc, pivot - half - 0.12, pivot + half - 0.12)
    highlight = _smooth(enc, pivot - half + 0.12, pivot + half + 0.12)
    weights = {
        "shadow": shadow,
        "highlight": highlight,
        "midtone": np.clip(1.0 - shadow - highlight, 0.0, 1.0)
        + 0.35 * np.exp(-(((enc - pivot) / 0.22) ** 2)),
        "global": np.ones_like(enc),
    }
    stops = np.zeros_like(enc)
    offset = np.zeros((_LUT_N, 3))
    for rid, _label, hue_k, sat_k, lum_k in GRADE_REGIONS:
        w = weights[rid]
        stops += w * _f(adj, lum_k) / 100.0 * 1.5
        sat = _f(adj, sat_k) / 100.0
        if abs(sat) > 1e-5:
            rgb = np.array(colorsys.hsv_to_rgb((_f(adj, hue_k) % 360.0) / 360.0, 1.0, 1.0))
            rgb -= rgb @ (0.2126, 0.7152, 0.0722)  # tint without changing brightness
            offset += (w * sat * 0.30)[:, None] * rgb
    # The offset is meant in display steps; its size in linear light follows
    # the slope of the curve there, which also keeps pure black black.
    offset *= (2.2 * enc**1.2)[:, None]
    return (2.0**stops).astype(np.float32), offset.astype(np.float32)


def apply_color_grade(img: np.ndarray, adj: dict) -> np.ndarray:
    if img is None or not adj or not grade_is_active(adj):
        return img
    gain, offset = _grade_tables(adj)
    try:
        from rust_mask_kernels import color_grade

        done = color_grade(img, gain, offset)
        if done is not None:
            return done
    except Exception:
        pass
    src = np.clip(img, 0.0, None).astype(np.float32, copy=False)
    lum = 0.2126 * src[..., 0] + 0.7152 * src[..., 1] + 0.0722 * src[..., 2]
    np.clip(lum, 0.0, 1.0, out=lum)
    np.sqrt(lum, out=lum)
    lum *= _LUT_N - 1
    lum += 0.5
    idx = lum.astype(np.int32)
    g = gain[idx]
    out = np.empty(src.shape, np.float32)
    for c in range(3):
        np.multiply(src[..., c], g, out=out[..., c])
        out[..., c] += offset[:, c][idx]
    return np.clip(out, 0.0, None, out=out)


def active_points(adj: dict) -> list[int]:
    """Slots that hold a colour and change it."""
    return [
        i
        for i in range(POINT_COLOR_SLOTS)
        if _f(adj, point_key(i, "Range")) > 0.0
        and any(
            abs(_f(adj, point_key(i, k))) > 1e-3
            for k in ("HueShift", "SatShift", "LumShift")
        )
    ]


def _point_shape(adj: dict, slot: int) -> tuple[float, ...]:
    """Hue, sat, val, hue importance, then how far hue, sat and val reach."""
    reach = min(1.0, max(0.0, _f(adj, point_key(slot, "Range")) / 100.0))
    cs = _f(adj, point_key(slot, "Sat")) / 100.0
    cv = _f(adj, point_key(slot, "Val")) / 100.0
    # A nearly grey pixel has no meaningful hue: fade it out, unless the
    # sampled colour is itself nearly grey, where hue must not decide.
    return (
        _f(adj, point_key(slot, "Hue")), cs, cv, min(1.0, cs / 0.15),
        8.0 + 52.0 * reach, 0.10 + 0.65 * reach, 0.12 + 0.75 * reach,
    )


def _point_shifts(adj: dict, slot: int) -> tuple[float, float, float]:
    """Hue in degrees, saturation and luminance as fractions."""
    return (
        _f(adj, point_key(slot, "HueShift")) / 100.0 * 45.0,
        _f(adj, point_key(slot, "SatShift")) / 100.0,
        _f(adj, point_key(slot, "LumShift")) / 100.0,
    )


def point_weight(h, s, v, adj: dict, slot: int) -> np.ndarray:
    """How strongly each HSV pixel belongs to the slot's colour, 0..1."""
    from raw_hsl import _hue_distance

    hue, cs, cv, colourful, r_hue, r_sat, r_val = _point_shape(adj, slot)
    d2 = (_hue_distance(h, hue) / r_hue * colourful) ** 2
    d2 = d2 + ((s - cs) / r_sat) ** 2
    d2 = d2 + ((v - cv) / r_val) ** 2
    t = np.clip(1.0 - np.sqrt(d2), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def apply_point_colors(img: np.ndarray, adj: dict) -> np.ndarray:
    slots = active_points(adj) if adj else []
    if img is None or not slots:
        return img
    try:
        from rust_mask_kernels import point_colors

        done = point_colors(img, [_point_shape(adj, i) + _point_shifts(adj, i) for i in slots])
        if done is not None:
            return done
    except Exception:
        pass
    from raw_hsl import _hsv_to_rgb, _rgb_to_hsv

    h, s, v = _rgb_to_hsv(img)
    dh = np.zeros_like(h)
    ds = np.zeros_like(h)
    dv = np.zeros_like(h)
    touched = np.zeros(h.shape, bool)
    for i in slots:
        w = point_weight(h, s, v, adj, i)
        touched |= w > 0.0
        shift = _point_shifts(adj, i)
        dh += w * shift[0]
        ds += w * shift[1]
        dv += w * shift[2]
    rgb = _hsv_to_rgb((h + dh) % 360.0, s * (1.0 + ds), v)
    # Brightness as a gain (up to a stop and a half), like the other sliders.
    rgb = rgb * (2.0 ** (dv * 1.5))[..., None]
    # Pixels outside every range come through bit-exact, headroom included.
    return np.where(touched[..., None], rgb, img).astype(np.float32, copy=False)


def sample_to_slot(rgb_linear) -> dict:
    """Hue/Sat/Val fields for a display-linear RGB sample."""
    from raw_hsl import _rgb_to_hsv

    px = np.asarray(rgb_linear, np.float32).reshape(1, 1, 3)
    h, s, v = _rgb_to_hsv(px)
    return {
        "Hue": round(float(h[0, 0]) % 360.0, 1),
        "Sat": round(float(s[0, 0]) * 100.0, 1),
        "Val": round(float(v[0, 0]) * 100.0, 1),
    }


def slot_swatch_rgb(adj: dict, slot: int) -> tuple[int, int, int]:
    """8-bit display colour of a slot, for its button."""
    lin = colorsys.hsv_to_rgb(
        (_f(adj, point_key(slot, "Hue")) % 360.0) / 360.0,
        min(1.0, _f(adj, point_key(slot, "Sat")) / 100.0),
        min(1.0, _f(adj, point_key(slot, "Val")) / 100.0),
    )
    return tuple(int(round(255 * max(0.0, c) ** (1 / 2.2))) for c in lin)
