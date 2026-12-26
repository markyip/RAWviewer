"""
Adobe Lightroom / Camera Raw Process Version 2012 tone engine.

PV2012 (XMP ProcessVersion 11.0) applies a built-in medium-contrast base curve,
then Contrast / Whites / Blacks (and the point/parametric curves) in perceptual
space. Shadows2012 / Highlights2012 on the live RGB path are scene-linear
regional gain (apply_regional_linear_exposure); perceptual HS is zeroed there
to avoid double-application. Exposure2012 is a scene-linear multiply upstream
of this module. Tone work is luminance-only to preserve hue.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from raw_tone_curve import apply_tone_curve_perceptual
from rawviewer_core_bridge import rust_chroma_blend, rust_regional_gain, rust_tone_ratio

# Threaded Rust for packed float32; each falls back to NumPy / OpenCV itself.
from rust_mask_kernels import (
    any_above, chroma_damp, clip as _fast_clip, divide_where, floor_add, floor_zero as _floor_zero,
    multiply, multiply_add, ramp, shrink_area, tone_points, tone_scale_inplace,
)

PROCESS_VERSION = "11.0"
TONE_CURVE_NAME_2012 = "Linear"

# Medium-contrast base baked into PV2012 “Linear” (0–255 coordinates).
_BASE_CURVE_XY = np.array(
    [
        [0.0, 0.0],
        [32.0 / 255.0, 22.0 / 255.0],
        [64.0 / 255.0, 56.0 / 255.0],
        [128.0 / 255.0, 128.0 / 255.0],
        [192.0 / 255.0, 196.0 / 255.0],
        [1.0, 1.0],
    ],
    dtype=np.float32,
)

# Default parametric region splits (Shadows | Darks | Lights | Highlights).
_SPLIT_SHADOWS = 0.25
_SPLIT_DARKS = 0.50
_SPLIT_LIGHTS = 0.75

_LUT_SIZE = 65536
_BASE_LUT = np.interp(
    np.linspace(0.0, 1.0, _LUT_SIZE, dtype=np.float32),
    _BASE_CURVE_XY[:, 0],
    _BASE_CURVE_XY[:, 1],
).astype(np.float32)

# Ratio-stability epsilon: added to BOTH numerator and denominator so the
# no-op case (y1 == y0) is exactly ratio 1.0 at every luminance, while a
# genuine near-zero denominator can't blow up unbounded. Replaces the old
# hard floor of 0.03, which zeroed slider response for every pixel whose
# adjusted luminance stayed under the floor -- exactly the deep-shadow range
# Shadows/Blacks exist to recover.
_RATIO_EPS = 0.005
# 8x = 3 stops of shadow lift, 0.25x = 2 stops of crush. Modern sensors
# hold recoverable detail well past 3 stops under (Exposure, applied
# scene-linear upstream, is uncapped and proves it); the old 3.0 cap
# (~1.6 stops) made Shadows/Blacks top out far below what the file
# contains.
#
# A first pass raised this to 16x (4 stops) and relied on the chroma damp
# below to control noise. In practice, real per-pixel sensor chroma noise
# (the blue channel especially -- lowest QE/highest relative read noise
# on most Bayer sensors) gets amplified by the SAME ratio as genuine
# shadow detail: a real photo test measured a synthetic 0.0004 scene-
# linear blue-channel noise std turning into a display-space blue-vs-green
# channel deviation of std ~3.0 (about 4x the luminance grain) at 16x,
# visible as colored speckle in dark clothing/hair -- reported as "blue
# color artifact" with less perceived detail (the speckle masks it). 8x
# roughly halves the worst-case amplification while still recovering far
# more than the original 3.0 cap; the strengthened chroma damp below
# (raised from 0.35 to 0.85 max) does most of the remaining noise control.
#
# NOTE (post return_linear fix): fixing decode_half_from_unpacked's
# ignored return_linear flag (fast_raw_decode.py) means y0 here is now
# genuinely scene-linear instead of gamma-encoded data mislabeled as
# linear -- true deep-shadow y0 on a real CR3 runs as low as ~0.0006 in
# the darkest 5%, which saturates this 8x cap across nearly the entire
# Shadows 50-100 slider range (measured: Shadows=50 and Shadows=100
# produce identical output there) and likely contributes to a recurring
# "grey casting" report. Tried raising back to 16x post-fix: t_tone_engine
# regressed (chroma speckle test failed, b-g std 0.87 > luma std 0.43),
# so the cap is not the right knob to turn -- a naive increase reproduces
# the exact speckle regression 8x was chosen to fix, just via the
# now-corrected data scale instead of the old buggy one. Left at 8x;
# the anchor band and lift_frac saturation point (both below) were also
# tuned against the same buggy data and need their own recalibration
# pass against real files before this is revisited.
_MAX_TONE_RATIO = 8.0
_MIN_TONE_RATIO = 0.25

# Scene-linear regional Exposure-like gain for Shadows/Highlights (applied
# before the perceptual PV2012 path). This is what makes Shadows feel closer
# to Lightroom / to bumping Exposure: stop-based multiply in linear space,
# masked so midtones stay put. Perceptual Shadows/Highlights are then zeroed
# in _apply_pv2012_perceptual to avoid double-application (Contrast / Whites /
# Blacks still run). Tuned for monotonicity on a scene-linear ramp
# (t_tone_engine) — steep masks + high stops invert; keep the band wide.
_SHADOW_LINEAR_MAX_STOPS = 1.75
_HIGHLIGHT_LINEAR_MAX_STOPS = 1.55
_SHADOW_MASK_LO = 0.012  # full shadow weight at/below
_SHADOW_MASK_HI = 0.22  # zero weight at/above
_HIGHLIGHT_MASK_LO = 0.38  # zero highlight weight at/below
_HIGHLIGHT_MASK_HI = 0.98  # full weight at/above


def _shadow_mask_scene_linear(lum: np.ndarray) -> np.ndarray:
    """1 in deep shadows → 0 through upper-shadow / midtone."""
    span = max(_SHADOW_MASK_HI - _SHADOW_MASK_LO, 1e-6)
    return ramp(lum, _SHADOW_MASK_LO, span, smooth=True, invert=True)


def _highlight_mask_scene_linear(driver: np.ndarray) -> np.ndarray:
    """0 through midtone → 1 near clip / near-white.

    ``driver`` is max(lum, max(R,G,B)), not Rec.709 lum alone: a single
    clipped channel (R=1, G=B=0.1 → lum≈0.29) sits below
    ``_HIGHLIGHT_MASK_LO`` and would otherwise be a no-op. Same 0.38–0.98
    band, so a healthy saturated midtone (0.5, 0.1, 0.1) gets little weight.
    """
    span = max(_HIGHLIGHT_MASK_HI - _HIGHLIGHT_MASK_LO, 1e-6)
    return ramp(driver, _HIGHLIGHT_MASK_LO, span, smooth=True)


# Local (edge-aware) Shadows mask. A per-pixel luminance mask makes Shadows
# a global tone curve: every pixel's gain depends on its own brightness, so
# within a dark region the darker texture is lifted MORE than the lighter
# texture next to it -- local contrast collapses (measured -25% midtone
# high-pass energy at Shadows +100 on two real files: the "grey veil").
# Driving the mask from an edge-aware base layer of log luminance (guided
# filter) gives every pixel of a dark region about the same gain, so its
# texture survives, while strong edges (window vs room) still separate
# regions. RAWVIEWER_LOCAL_SHADOWS=0 restores the per-pixel mask.
#
# The radius is a fixed fraction of the WHOLE image's long edge, so preview,
# export and thumbnails get the same relative filter. The banded export does
# not filter per band (the radius is far beyond the band overlap): it builds
# the mask once on the whole pre-tone image (local_shadow_mask_lum) and gives
# each band its slice.
_LOCAL_BASE_EDGE = 512
_LOCAL_BASE_RADIUS = 8  # at _LOCAL_BASE_EDGE px long edge (~1.5% of it)
_LOCAL_BASE_EPS = 0.35  # stops^2: edges stronger than ~0.6 stop are kept
_LOCAL_BASE_EPS_LN = _LOCAL_BASE_EPS * float(np.log(2.0)) ** 2  # same, in ln units


def _local_shadows_enabled() -> bool:
    import os

    return os.environ.get("RAWVIEWER_LOCAL_SHADOWS", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _local_base_radius_px(ref_long_edge: int) -> int:
    return max(1, int(round(_LOCAL_BASE_RADIUS * float(ref_long_edge) / _LOCAL_BASE_EDGE)))


def _local_log_lum_base(
    lum: np.ndarray, ref_long_edge: Optional[int] = None, *, fast: bool = False
) -> np.ndarray:
    """Edge-aware base layer of NATURAL-log luminance (guided filter).

    Coefficients are computed at a resolution step tied to the radius (the
    standard fast guided filter) and applied to the full-res guide; ``fast``
    (live drag) uses a coarser step.
    """
    import cv2

    L = cv2.log(floor_add(np.ascontiguousarray(lum, dtype=np.float32), 1e-4))
    r = _local_base_radius_px(ref_long_edge or max(L.shape[:2]))
    # Coefficients at reduced resolution (fast guided filter). Safe because
    # this always runs on a WHOLE image (the banded export precomputes it via
    # local_shadow_mask_lum), and a, b are smooth at the radius scale: a
    # step of r/12 is visually exact; live drag uses r/6.
    s = max(1, min(8, r // (6 if fast else 12)))
    if min(L.shape[:2]) < 16 * s:
        s = 1
    Ls = (
        shrink_area(L, (L.shape[1] // s, L.shape[0] // s))
        if s > 1
        else L
    )
    rs = max(1, r // s)
    k = (2 * rs + 1, 2 * rs + 1)
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    m = box(cv2.merge([Ls, Ls * Ls]))
    mean_i = m[..., 0]
    var_i = np.maximum(m[..., 1] - mean_i * mean_i, 0.0)
    a = var_i / (var_i + _LOCAL_BASE_EPS_LN)
    ab = box(cv2.merge([a, mean_i - a * mean_i]))
    a, b = ab[..., 0], ab[..., 1]
    if s > 1:
        size = (L.shape[1], L.shape[0])
        a = cv2.resize(np.ascontiguousarray(a), size, interpolation=cv2.INTER_LINEAR)
        b = cv2.resize(np.ascontiguousarray(b), size, interpolation=cv2.INTER_LINEAR)
    return multiply_add(np.ascontiguousarray(a), L, np.ascontiguousarray(b))


def _local_mask_lum_from_lum(
    lum: np.ndarray, ref_long_edge: Optional[int] = None, *, fast: bool = False
) -> np.ndarray:
    import cv2

    return cv2.exp(np.ascontiguousarray(_local_log_lum_base(lum, ref_long_edge, fast=fast)))


def local_shadow_mask_lum(img: np.ndarray, adj: dict) -> Optional[np.ndarray]:
    """Whole-image local Shadows mask luminance, or None when not needed.

    The banded export computes this once on the full pre-tone image and hands
    each band its slice, so bands need no extra overlap for the mask's large
    radius (a ~100 px overlap made the whole export tail ~30% slower).
    """
    if abs(float(adj.get("Shadows2012", 0.0) or 0.0)) < 1e-6 or not _local_shadows_enabled():
        return None
    import cv2

    rgb = np.ascontiguousarray(img, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 16:
        return None
    w = np.asarray(_LUM_WEIGHTS, dtype=np.float32).reshape(1, 3)
    lum = cv2.transform(rgb, w)
    lum = lum[..., 0] if lum.ndim == 3 else lum
    return _local_mask_lum_from_lum(lum, max(lum.shape))


def apply_regional_linear_exposure(
    img: np.ndarray,
    shadows: float,
    highlights: float,
    *,
    ref_long_edge: Optional[int] = None,
    fast: bool = False,
    shadow_mask_lum: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Exposure-like regional gain in scene-linear RGB.

    Returns ``(rgb, gain_map)``. ``gain_map`` is None when the op is a no-op
    (used by chroma-damp to know whether a lift happened). Absolute black
    stays 0 under multiply. Midtones stay near gain 1 by construction of the
    masks. Gain is RGB×same scalar (hue preserved); this is not Reconstruct.
    """
    sh = float(shadows) / 100.0
    hi = float(highlights) / 100.0
    if abs(sh) < 1e-6 and abs(hi) < 1e-6:
        return img, None

    rgb = img.astype(np.float32, copy=False)
    lum = _luminance(rgb).astype(np.float32, copy=False)
    mask_lum = lum
    if abs(sh) > 1e-6:
        # Deep underexposure is a luminance problem — keep Rec.709 lum, but
        # measured on the local base layer (see _local_log_lum_base).
        if shadow_mask_lum is not None and shadow_mask_lum.shape == lum.shape:
            mask_lum = shadow_mask_lum  # precomputed on the whole image (banded export)
        elif _local_shadows_enabled() and lum.ndim == 2 and min(lum.shape) >= 16:
            mask_lum = _local_mask_lum_from_lum(lum, ref_long_edge, fast=fast)
    native = rust_regional_gain(
        rgb, lum, mask_lum,
        sh * _SHADOW_LINEAR_MAX_STOPS if abs(sh) > 1e-6 else 0.0,
        hi * _HIGHLIGHT_LINEAR_MAX_STOPS if abs(hi) > 1e-6 else 0.0,
        (_SHADOW_MASK_LO, _SHADOW_MASK_HI), (_HIGHLIGHT_MASK_LO, _HIGHLIGHT_MASK_HI),
    )
    if native is not None:
        return native
    log2_gain = np.zeros_like(lum, dtype=np.float32)
    if abs(sh) > 1e-6:
        log2_gain = log2_gain + (sh * _SHADOW_LINEAR_MAX_STOPS) * _shadow_mask_scene_linear(
            mask_lum
        )
    if abs(hi) > 1e-6:
        # hi > 0 brightens highlights; hi < 0 compresses (recovery), same
        # stop language as Exposure. Drive the mask from the hotter of lum
        # and the max channel so chromatic clips are visible.
        max_rgb = np.maximum(
            np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2]
        )
        hi_driver = np.maximum(lum, max_rgb)
        log2_gain = log2_gain + (
            hi * _HIGHLIGHT_LINEAR_MAX_STOPS
        ) * _highlight_mask_scene_linear(hi_driver)

    gain = np.power(2.0, log2_gain).astype(np.float32)
    out = rgb * gain[..., np.newaxis]
    return out, gain


def _damp_chroma_after_lift(
    out: np.ndarray,
    *,
    luma_2d: np.ndarray,
    region_weight: np.ndarray,
    lift_frac: np.ndarray,
) -> np.ndarray:
    """Edge-aware HF chroma damp after a luminance lift (shared by ratio + linear paths)."""
    from raw_chroma_denoise import _luma_edge_weight, apply_guided_filter
    import cv2

    smooth_luma = apply_guided_filter(luma_2d, luma_2d, 10, 0.003)
    edge_w = _luma_edge_weight(smooth_luma.astype(np.float32, copy=False), soft=0.008)
    h, w = out.shape[:2]
    small = (max(1, w // 4), max(1, h // 4))
    # The shrunk colour difference, without making it at full size first.
    ds = np.ascontiguousarray(shrink_area(out, small) - shrink_area(luma_2d, small)[..., np.newaxis])
    for c in range(3):
        ch = np.ascontiguousarray(ds[..., c])
        ds[..., c] = apply_guided_filter(ch, ch, 2, 0.0005)
    fused = chroma_damp(out, luma_2d, edge_w, region_weight, lift_frac, ds)
    if fused is not None:
        return fused
    luma = luma_2d[..., np.newaxis]
    chroma = out - luma
    chroma_lf = cv2.resize(ds, (w, h), interpolation=cv2.INTER_LINEAR)
    blended = rust_chroma_blend(chroma, chroma_lf, luma_2d, edge_w, region_weight, lift_frac)
    if blended is not None:
        return blended
    damp_strength = 0.6 * (1.0 - edge_w)
    damp = 1.0 - (region_weight * damp_strength * lift_frac)[..., np.newaxis]
    return luma + chroma_lf + (chroma - chroma_lf) * damp


# Where scene-linear white (camera clip, lum=1.0) lands in the perceptual
# working space: t = 1/(1+0.25) = 0.8, then the base curve -> ~0.813. The
# parametric splits above assume display-referred space where white is 1.0,
# but _scene_to_perceptual never reaches 1.0 for finite luminance -- clipped
# whites sit at ~0.813, only a quarter of the way into the [0.75, 1.0]
# highlight band. Any highlight math that measures its region weight or knee
# against 1.0 is therefore triple-attenuated into a no-op on the very pixels
# Highlights exists for (measured: Highlights=-100 changed a clipped white by
# 0.7%). Highlight-region math must normalize by this constant.
_PERCEPTUAL_WHITE = float(
    np.interp(1.0 / 1.25, _BASE_CURVE_XY[:, 0], _BASE_CURVE_XY[:, 1])
)  # ~0.813


_LUM_WEIGHTS = (0.2126, 0.7152, 0.0722)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    try:
        from rust_mask_kernels import luma3

        fast = luma3(rgb, 0.2126, 0.7152, 0.0722)
        if fast is not None:
            return fast
    except Exception:
        pass
    return (
        0.2126 * rgb[:, :, 0]
        + 0.7152 * rgb[:, :, 1]
        + 0.0722 * rgb[:, :, 2]
    )


def _region_weight_highlights(y: np.ndarray) -> np.ndarray:
    span = max(1.0 - _SPLIT_LIGHTS, 1e-6)
    t = np.clip((y - _SPLIT_LIGHTS) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _region_weight_shadows(y: np.ndarray) -> np.ndarray:
    # 1 at zero, falling to 0 at the split: a ramp that runs downwards.
    return ramp(y, _SPLIT_SHADOWS, -max(_SPLIT_SHADOWS, 1e-6), smooth=True)


def _apply_base_curve(y: np.ndarray) -> np.ndarray:
    yi = np.clip(y, 0.0, 1.0) * np.float32(_LUT_SIZE - 1)
    lo = np.floor(yi).astype(np.int32)
    hi = np.minimum(lo + 1, _LUT_SIZE - 1)
    frac = yi - lo.astype(np.float32)
    return _BASE_LUT[lo] * (np.float32(1.0) - frac) + _BASE_LUT[hi] * frac


def _scene_to_perceptual(lum: np.ndarray) -> np.ndarray:
    """Scene-linear luminance → PV2012 perceptual working space."""
    try:
        from rawviewer_core_bridge import rust_scene_to_perceptual_f32

        rust_out = rust_scene_to_perceptual_f32(lum, _BASE_LUT)
        if rust_out is not None:
            return rust_out
    except Exception:
        pass
    t = _fast_clip(lum.astype(np.float32), 0.0, None)
    t = t / (t + 0.25)
    return _apply_base_curve(t)


def _contrast_factor(contrast_val: float) -> float:
    c = contrast_val / 100.0
    return (259.0 * (c * 100.0 + 255.0)) / (255.0 * (259.0 - c * 100.0))


def _apply_pv2012_contrast(y: np.ndarray, contrast_val: float) -> np.ndarray:
    return (y - 0.5) * _contrast_factor(contrast_val) + 0.5


def _black_point_and_span(whites: float, blacks: float) -> tuple[float, float]:
    """
    Whites raises the input needed to hit output 1.0 (more headroom = less
    clipping = darker at the top when whites > 0 is wrong -- whites > 0 must
    brighten/clip highlights, matching Lightroom and this module's own legacy
    gamma-space path). Signs are therefore inverted from the naive "raise the
    point" reading: whites > 0 lowers white_pt (less input needed to clip),
    blacks > 0 lowers black_pt (extends below 0, lifting shadows off the floor).
    """
    w = whites / 100.0
    b = blacks / 100.0
    # 0.25, not the original 0.12: at +-12% max shift, Whites/Blacks barely
    # moved the black/white point at all -- nowhere near strong enough to
    # visibly clip highlights/crush shadows the way real Whites/Blacks
    # sliders do at their extremes. 0.25 gives genuine clipping at +-100
    # (worst-case combined span, both maxed toward each other, is 0.5 --
    # still comfortably away from a degenerate/near-zero span).
    white_pt = 1.0 - w * 0.25
    black_pt = -b * 0.25
    return black_pt, max(white_pt - black_pt, 1e-6)


def _apply_whites_blacks(y: np.ndarray, whites: float, blacks: float) -> np.ndarray:
    black_pt, span = _black_point_and_span(whites, blacks)
    return _fast_clip((y - black_pt) / span, 0.0, 1.0)


def _apply_highlights_shadows(y: np.ndarray, highlights: float, shadows: float) -> np.ndarray:
    hi = highlights / 100.0
    sh = shadows / 100.0
    if abs(hi) < 1e-6 and abs(sh) < 1e-6:
        return y
    out = y.copy()
    if abs(sh) > 1e-6:
        sw = _region_weight_shadows(out)
        if sh > 0:
            # Coefficient capped at 0.15 (not the more intuitive-looking 0.42): the
            # shadow-lift weight's slope reaches ~5.85 at its steepest (y~0.11), so
            # any coefficient above ~0.17 makes d(out)/dy go negative there --
            # a real, verified tone-curve inversion (banding) that showed up at
            # Shadows>=~45 with the old 0.42. 0.15 keeps a full-range monotonic
            # curve at Shadows=100 with margin to spare.
            out = out + sw * sh * (1.0 - out) * 0.15
        else:
            out = out + sw * sh * out * 0.38
    if abs(hi) > 1e-6:
        if hi < 0:
            # Highlight recovery as a blend between identity and a fixed
            # rational shoulder, in WHITE-NORMALIZED space (see
            # _PERCEPTUAL_WHITE: clipped whites live at ~0.813, so the old
            # weight*knee*0.55 form -- all measured against 1.0 -- moved a
            # clipped white by 0.7% at Highlights=-100, reported as
            # "highlights recovery does not reduce the highlight intensity").
            #
            # C(yn) = 0.5 + 0.5*x/(1+8.4*x), x=(yn-0.5)/0.5: identity-joined
            # (C'(0.5)=1) at normalized mid, compressing to C(1)=0.553 -- a
            # clipped white at -100 ends ~0.85 stop down in linear, near-
            # clipped gradations (yn~0.9) pull ~0.7 stop, and scene mid-grey
            # (yn~0.50) is untouched. Monotone by construction: a fixed-weight
            # blend of two monotone curves needs no coefficient/slope safety
            # analysis, unlike the subtractive form it replaces.
            yn = out / _PERCEPTUAL_WHITE
            x = np.maximum((yn - 0.5) / 0.5, 0.0)
            target = (0.5 + 0.5 * x / (1.0 + 8.4 * x)) * _PERCEPTUAL_WHITE
            target = np.minimum(target, out)  # never brightens
            out = out + (-hi) * (target - out)
        else:
            # Brighten-highlights keeps the legacy form, but with the region
            # weight measured in white-normalized space so it actually engages
            # on real highlight data (same 0.813 issue as above), and the
            # headroom term measured to normalized white rather than 1.0.
            hw = _region_weight_highlights(np.minimum(out / _PERCEPTUAL_WHITE, 1.0))
            out = out + hw * hi * np.maximum(_PERCEPTUAL_WHITE - out, 0.0) * 0.35
    return _fast_clip(out, 0.0, 1.0)


def _apply_pv2012_perceptual(
    y: np.ndarray,
    *,
    contrast: float = 0.0,
    highlights: float = 0.0,
    shadows: float = 0.0,
    whites: float = 0.0,
    blacks: float = 0.0,
) -> np.ndarray:
    move_points = abs(whites) > 1e-4 or abs(blacks) > 1e-4
    if abs(highlights) <= 1e-4 and abs(shadows) <= 1e-4:
        black_pt, span = _black_point_and_span(whites, blacks) if move_points else (0.0, 0.0)
        factor = _contrast_factor(contrast) if abs(contrast) > 1e-4 else 1.0
        fused = tone_points(y, factor, black_pt, span)
        if fused is not None:
            return fused
    out = y.copy()
    if abs(contrast) > 1e-4:
        out = _apply_pv2012_contrast(out, contrast)
    if abs(highlights) > 1e-4 or abs(shadows) > 1e-4:
        out = _apply_highlights_shadows(out, highlights, shadows)
    if move_points:
        out = _apply_whites_blacks(out, whites, blacks)
    return _fast_clip(out, 0.0, 1.0)


def apply_pv2012_tone_rgb(
    img: np.ndarray,
    adj: dict[str, float],
    *,
    preview_lite: bool = False,
    settle_fast: bool = False,
    ref_long_edge: Optional[int] = None,
    shadow_mask_lum: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Hue-preserving PV2012 tone; ratio capped in perceptual space.

    ``ref_long_edge``: long edge of the whole image when ``img`` is a row band
    of it (banded export), so spatial filters keep the whole-image scale.

    Shadows/Highlights first get an Exposure-like scene-linear regional gain
    (masked stops), then Contrast/Whites/Blacks + curves run through the
    perceptual ratio path. Perceptual Shadows/Highlights are zeroed so the
    linear gain is not double-applied.

    ``preview_lite=True`` (Adjust live-drag only): skip the y0 guided filter
    and shadow chroma-damp guided filters. Those dominate tick cost on the
    fast base; settle / export always use the full path. Live-drag uses a
    separate PreviewStageCache, so lite outputs never poison full-quality
    stages.

    ``settle_fast=True`` (Adjust panel settle only, not export): keep the y0
    guided filter, skip the heavier shadow chroma-damp guided passes.
    """
    shadows = float(adj.get("Shadows2012", 0.0))
    highlights = float(adj.get("Highlights2012", 0.0))
    img, linear_gain = apply_regional_linear_exposure(
        img,
        shadows,
        highlights,
        ref_long_edge=ref_long_edge,
        fast=bool(preview_lite),
        shadow_mask_lum=shadow_mask_lum,
    )

    skip_chroma_damp = bool(preview_lite or settle_fast)

    # Chroma damp for the linear shadow lift (ratio-path damp below won't see
    # it once perceptual Shadows are zeroed). Skip in preview_lite / settle_fast.
    if (
        linear_gain is not None
        and not skip_chroma_damp
        and any_above(linear_gain, 1.0 + 1e-3)
    ):
        lum_lifted = _luminance(img)
        # Normalize lift amount against the max shadow stops so damp ramps
        # similarly to the old ratio-based path.
        max_gain = float(2.0 ** _SHADOW_LINEAR_MAX_STOPS)
        lift_frac = ramp(linear_gain, 1.0, max(max_gain - 1.0, 1e-6))
        # Region weight from pre-gain would need the original lum; approximate
        # with the inverse of how much we still consider "shadow" after lift
        # by reusing the scene-linear shadow mask on the *unlifted* estimate
        # lum/gain (gain>=1 in lifted areas).
        lum_pre = divide_where(lum_lifted, linear_gain, 1e-6)
        sw = _shadow_mask_scene_linear(lum_pre)
        img = _damp_chroma_after_lift(
            img, luma_2d=lum_lifted, region_weight=sw, lift_frac=lift_frac
        )

    lum = _luminance(img)
    y0_raw = _scene_to_perceptual(lum)
    # Smooth y0 before it drives anything downstream (tone curve, PV2012
    # curve, ratio) -- darktable's tone-equalizer approach (see research
    # notes) to a problem our per-pixel ratio has always had: ratio = y1/y0
    # computed independently per pixel inherits whatever noise is in that
    # pixel's own y0, so neighbouring pixels with the same *true* local
    # brightness get visibly different ratios purely from sensor noise
    # jitter -- amplifying that jitter into color speckle on top of
    # whatever the sensor noise already was. A self-guided filter on y0
    # (small radius: this is noise-scale smoothing, not the coarse
    # region-scale masking the chroma damp below does) averages out that
    # per-pixel jitter while a real edge (self-guided, so it's guided by
    # its own structure) still survives. Verified on two real files
    # (Canon_Sample/6J8A0376.CR3, a Sony ARW): at r=2, both moved *closer*
    # to Exposure's color richness at matched brightness (Canon 58% -> 71%
    # of Exposure's chroma, Sony 90% -> 97%), not just the noisier one --
    # larger radii (8+) helped the noisy file further but started
    # over-smoothing the cleaner file's real structure, so this is a light
    # touch specifically for noise-scale jitter, not a substitute for the
    # region-scale chroma damp below.
    if preview_lite:
        y0 = y0_raw.astype(np.float32, copy=False)  # never below 0: it is a table value
    else:
        from raw_chroma_denoise import apply_guided_filter

        y0_f32 = y0_raw.astype(np.float32, copy=False)
        y0 = _floor_zero(apply_guided_filter(y0_f32, y0_f32, 2, 0.0005))
    # y0 must stay the true pre-curve, pre-PV2012 baseline: it's the ratio's
    # denominator below. Reassigning it to the curve-adjusted value here (as
    # this used to do) makes the point tone curve's effect appear in *both*
    # the numerator (y1, computed from the curved value) and the denominator,
    # so it exactly cancels out of the ratio -- the point curve UI was fully
    # wired end-to-end (widget -> XMP -> pipeline) but had zero visible
    # effect on the image, reported as "the tone curve is unresponsive".
    y_curve = apply_tone_curve_perceptual(y0, adj)
    # Shadows/Highlights already applied as scene-linear regional gain above;
    # pass zeros here so the weak perceptual S/H path does not double-dip.
    y1 = _apply_pv2012_perceptual(
        y_curve,
        contrast=float(adj.get("Contrast2012", 0.0)),
        highlights=0.0,
        shadows=0.0,
        whites=float(adj.get("Whites2012", 0.0)),
        blacks=float(adj.get("Blacks2012", 0.0)),
    )

    # After the regional gain ``img`` is this function's own array.
    if skip_chroma_damp and linear_gain is not None and tone_scale_inplace(
        img, y0, y1, _RATIO_EPS, _MIN_TONE_RATIO, _MAX_TONE_RATIO
    ):
        return img
    out, ratio = _tone_ratio(img, y0, y1, not skip_chroma_damp)
    if skip_chroma_damp:
        return _floor_zero(out)
    return _finish_tone(out, ratio, lum, y_curve)


def _tone_ratio(img, y0, y1, keep_ratio):
    result = rust_tone_ratio(img, y0, y1, _RATIO_EPS, _MIN_TONE_RATIO, _MAX_TONE_RATIO,
                             keep_ratio=keep_ratio)
    if result is not None:
        return result
    # Shared epsilon (not a shared hard floor): identity (y1 == y0) maps to
    # exactly ratio 1.0 at every luminance -- the old max(y, 0.03) floor on
    # both sides met that requirement too, but at the cost of clamping the
    # *numerator*: any pixel whose adjusted luminance stayed under the floor
    # got ratio 1.0 = zero slider response, silencing Shadows/Blacks in
    # precisely the deep-shadow range they're for. The epsilon keeps the
    # blowup protection (bounded by _MAX_TONE_RATIO) without dead zones.
    ratio = (y1 + _RATIO_EPS) / (y0 + _RATIO_EPS)
    ratio = _fast_clip(ratio, _MIN_TONE_RATIO, None)
    # Soft knee instead of a hard clip at _MAX_TONE_RATIO. The hard clip
    # saturated for deep-shadow pixels well before the slider maxed out
    # (raw ratio at scene-linear ~0.002 is ~8 at Shadows=50 and ~15 at
    # Shadows=100 -- both clipped to 8), so Shadows=50 and Shadows=100
    # produced IDENTICAL output across most of the deep-shadow range: the
    # "shadow recovery is limited" report, and part of the grey-veil one
    # (every deep tone collapsing onto the same cap flattens local
    # contrast). tanh keeps the same asymptotic ceiling and identity below
    # the knee, but stays strictly increasing in the raw ratio, so slider
    # positions above ~50 remain distinguishable (measured 7.06 vs 7.97 at
    # the levels above).
    _knee = np.float32(4.0)
    over = ratio > _knee
    if np.any(over):
        span = np.float32(_MAX_TONE_RATIO - 4.0)
        ratio = ratio.copy()
        ratio[over] = _knee + span * np.tanh((ratio[over] - _knee) / span)

    t = np.clip((y0 - np.float32(0.001)) * np.float32(1.0 / (0.012 - 0.001)), 0.0, 1.0)
    anchor = t * t * (np.float32(3.0) - np.float32(2.0) * t)
    lifted = ratio > np.float32(1.0)
    if np.any(lifted):
        ratio = np.where(lifted, np.float32(1.0) + (ratio - np.float32(1.0)) * anchor, ratio)
    out = np.empty_like(img)
    for c in range(img.shape[-1]):
        np.multiply(img[:, :, c], ratio, out=out[:, :, c])

    return out, ratio


def _finish_tone(out, ratio, lum, y_curve):
    # Shadow lift amplifies demosaic/sensor chroma noise — pull chroma
    # toward luma in proportion to how much a pixel was actually lifted.
    #
    # Gated on the RATIO itself (any(ratio > 1)), not on the Shadows slider
    # value: Blacks alone also raises `ratio` in the shadow region (see
    # _apply_whites_blacks), and gating on `sh` left a Blacks-only push
    # completely undamped -- the exact same colored-speckle failure mode,
    # just reachable without touching Shadows at all.
    if any_above(ratio, 1.0 + 1e-6):
        sw = _region_weight_shadows(y_curve)
        # Anchor on the POST-lift luminance: with the pre-lift ``lum`` here,
        # a lifted neutral pixel's uniform (out - lum) offset -- which is the
        # lift itself, not chroma -- was damped too, cancelling most of the
        # recovery and making Shadows+Blacks lift *less* than Blacks alone
        # (measured 38 vs 48 at scene-linear 0.01). Post-lift luminance
        # makes the damp act only on true color deviation.
        #
        # lift_frac saturates by ratio=4 (2 stops), not just at the ratio
        # cap: noise amplification is already a problem well before max
        # lift, so damp strength should ramp up early, not only at the tail.
        lift_frac = ramp(ratio, 1.0, 3.0)
        luma_2d = multiply(lum, ratio)
        out = _damp_chroma_after_lift(
            out, luma_2d=luma_2d, region_weight=sw, lift_frac=lift_frac
        )

    return _floor_zero(out)
