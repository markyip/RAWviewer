"""Chroma and luminance noise reduction for scene-linear RGB edit buffers.

Both filters operate on a YCbCr split (chroma denoise touches Cb/Cr only;
luma denoise touches Y only) and use an edge-aware bilateral filter directly
on float32 -- no uint8 round-trip, no per-channel patch search. This replaced
an NLM (non-local means) chroma filter that was both slower (see
docs/EDIT_PIPELINE.md Performance review) and required an intermediate
uint8 quantization step that had its own rounding bug (green-cast regression,
same doc). Benchmarked ~19-22x faster than the old NLM path at preview/export
sizes, with comparable noise reduction and negligible edge bleed (bilateral
filter transition width across a hard edge stays ~0px even at max strength).
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from rawviewer_core_bridge import rust_nr_merge, rust_nr_split
from rust_mask_kernels import edge_weight, guided_self


_RGB_TO_YCBCR_MAT = np.array(
    [
        [0.2126, 0.7152, 0.0722],
        [-0.1146, -0.3854, 0.5000],
        [0.5000, -0.4542, -0.0458],
    ],
    dtype=np.float32,
)
_YCBCR_TO_RGB_MAT = np.array(
    [
        [1.0, 0.0, 1.5748],
        [1.0, -0.1873, -0.4681],
        [1.0, 1.8556, 0.0],
    ],
    dtype=np.float32,
)


def _rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    ycc = cv2.transform(np.ascontiguousarray(rgb, dtype=np.float32), _RGB_TO_YCBCR_MAT)
    y, cb, cr = cv2.split(ycc)
    cb += np.float32(0.5)
    cr += np.float32(0.5)
    return y, cb, cr


def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    import cv2

    cb0 = np.ascontiguousarray(cb, dtype=np.float32) - np.float32(0.5)
    cr0 = np.ascontiguousarray(cr, dtype=np.float32) - np.float32(0.5)
    y0 = np.ascontiguousarray(y, dtype=np.float32)
    return cv2.transform(cv2.merge([y0, cb0, cr0]), _YCBCR_TO_RGB_MAT)


def _bilateral_channel(channel: np.ndarray, sigma_color: float, *, preview: bool) -> np.ndarray:
    d = 5 if preview else 7
    return cv2.bilateralFilter(
        np.ascontiguousarray(channel, dtype=np.float32),
        d,
        float(sigma_color),
        float(d),
    )


def apply_guided_filter(guide: np.ndarray, src: np.ndarray, r: int, eps: float) -> np.ndarray:
    """
    Fast O(N) Guided Filter using float32 cv2.boxFilter.
    """
    r = int(round(r))
    if r < 1:
        return src
        
    # Inputs are only read below, so skip the copy when they're already
    # contiguous float32 (the common case).
    g_f32 = np.ascontiguousarray(guide, dtype=np.float32)
    ksize = (2 * r + 1, 2 * r + 1)

    if src is guide:
        native = guided_self(g_f32, r, eps)
        if native is not None:
            return native
        # Self-guided (every PV2012 / chroma-NR call site): mean_p == mean_I
        # and mean_Ip == mean_II, so 2 of the 6 box filters and one full-frame
        # product were recomputing identical values. Same ops on the same
        # data -> bit-identical output.
        mean_I = cv2.boxFilter(g_f32, -1, ksize)
        mean_p = mean_I
        mean_II = cv2.boxFilter(g_f32 * g_f32, -1, ksize)
        var_I = mean_II - mean_I * mean_I
        cov_Ip = var_I
    else:
        s_f32 = np.ascontiguousarray(src, dtype=np.float32)
        mean_I = cv2.boxFilter(g_f32, -1, ksize)
        mean_p = cv2.boxFilter(s_f32, -1, ksize)
        mean_Ip = cv2.boxFilter(g_f32 * s_f32, -1, ksize)
        cov_Ip = mean_Ip - mean_I * mean_p

        mean_II = cv2.boxFilter(g_f32 * g_f32, -1, ksize)
        var_I = mean_II - mean_I * mean_I
    
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    
    return mean_a * g_f32 + mean_b


def _denoise_channel(channel: np.ndarray, sigma_color: float, *, method: int = 0, preview: bool) -> np.ndarray:
    """Filter a single channel using bilateral (0) or guided filter (1)."""
    if method == 1:
        r = 2 + int(round(sigma_color * 50.0))
        if preview:
            r = max(1, r // 2)
        eps = float(sigma_color ** 2)
        return apply_guided_filter(channel, channel, r, eps)
    else:
        return _bilateral_channel(channel, sigma_color, preview=preview)


def _downsample_blur_upsample(channel: np.ndarray, factor: int, blur_sigma: float) -> np.ndarray:
    """
    Chroma-subsampling-style noise reduction: shrink, blur, grow back.

    A bilateral filter's kernel (5-7px diameter here) only ever sees noise
    narrower than itself. Real high-ISO sensor color noise is often blotchy
    -- spatially correlated over several pixels from Bayer demosaic
    interpolation -- which a kernel that size barely touches (measured ~7%
    std reduction on noise with a several-pixel correlation length, vs ~77%
    on pixel-independent noise; see docs/EDIT_PIPELINE.md). Shrinking
    first makes a much larger effective blur radius nearly free, and is
    perceptually safe for chroma specifically because human vision resolves
    color at far lower spatial resolution than luminance (the same premise
    JPEG/video 4:2:0 chroma subsampling relies on).
    """
    h, w = channel.shape
    sh, sw = max(1, h // factor), max(1, w // factor)
    from rust_mask_kernels import shrink_area

    small = shrink_area(np.ascontiguousarray(channel, dtype=np.float32), (sw, sh))
    if blur_sigma > 1e-3:
        small = cv2.GaussianBlur(small, (0, 0), blur_sigma)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _luma_edge_weight(y: np.ndarray, *, soft: float = 0.04) -> np.ndarray:
    """0 in flat regions, -> 1 near a real luminance edge (Sobel gradient, soft-knee)."""
    yf = y.astype(np.float32, copy=False)
    native = edge_weight(yf, soft)
    if native is not None:
        return native
    gx = cv2.Sobel(yf, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(yf, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    return grad / (grad + soft)


def _shadow_weight(y: np.ndarray, *, mid: float = 0.12) -> np.ndarray:
    """~1 in deep shadows, falls toward 0 in midtones/highlights.

    Scene-linear relative luminance: lifting Shadows2012 amplifies chroma
    blotches that live in these dark regions, so the coarse chroma pass
    should lean harder there than on well-exposed flats.
    """
    yf = y.astype(np.float32, copy=False)
    return mid / (mid + yf)


def _split_for_denoise(rgb):
    planes = rust_nr_split(rgb)
    if planes is not None:
        return planes
    return _rgb_to_ycbcr(np.maximum(rgb.astype(np.float32, copy=False), 0.0))


def apply_chroma_denoise(
    rgb_linear: np.ndarray,
    *,
    strength: float = 1.0,
    method: int = 0,
    preview: bool = False,
) -> np.ndarray:
    """
    Denoise chroma (Cb/Cr); luminance is unchanged.

    Two passes, both edge-aware: a small-kernel bilateral/guided filter (fine,
    pixel-scale noise) followed by a downsample/blur/upsample pass (coarse,
    blotchy noise a small kernel can't reach). The coarse pass is blended
    stronger in flat regions (luma-edge mask) and stronger still in deep
    shadows (shadow weight), where lifting Shadows2012 reveals Bayer chroma
    blotches that midtone settings under-treat.

    ``strength`` is expected in ~[0, 1.5] (matches the existing Chroma NR
    toggle's scaling).
    """
    if rgb_linear is None or strength <= 0.0:
        return rgb_linear
    y, cb, cr = _split_for_denoise(rgb_linear)
    if preview:
        strength *= 0.55
    s = min(strength, 1.5)

    sigma_color = 0.03 + s * 0.08
    cb_fine = _denoise_channel(cb, sigma_color, method=method, preview=preview)
    cr_fine = _denoise_channel(cr, sigma_color, method=method, preview=preview)

    # factor/blur_sigma/coarse_mix: slightly stronger blotch reach than the
    # original (factor 3 / mix≤0.6), with shadow-weighted extra mix. Edge
    # bleed stays bounded by the luma-edge mask (phase_develop tests).
    factor = 2 if preview else 3
    blur_sigma = 0.35 + s * 0.40
    cb_coarse = _downsample_blur_upsample(cb_fine, factor, blur_sigma)
    cr_coarse = _downsample_blur_upsample(cr_fine, factor, blur_sigma)

    edge_w = _luma_edge_weight(y, soft=0.03)
    native = rust_nr_merge(y, cb_fine, cr_fine, coarse=(cb_coarse, cr_coarse, edge_w), strength=s)
    if native is not None:
        return native
    shadow_w = _shadow_weight(y)
    # Midtone base ≈ original mix curve; shadows lean harder into coarse.
    coarse_mix = np.clip(0.16 + s * 0.32 + shadow_w * (0.20 + s * 0.28), 0.0, 0.85)
    blend = coarse_mix * (1.0 - edge_w)
    cb_out = cb_fine * (1.0 - blend) + cb_coarse * blend
    cr_out = cr_fine * (1.0 - blend) + cr_coarse * blend

    return np.clip(_ycbcr_to_rgb(y, cb_out, cr_out), 0.0, None)


def apply_luma_denoise(
    rgb_linear: np.ndarray,
    *,
    strength: float = 1.0,
    method: int = 0,
    preview: bool = False,
) -> np.ndarray:
    """
    Denoise luminance (Y) with a bilateral filter; chroma is unchanged.

    ``strength`` is expected in [0, 1] (a direct 0-100 slider / 100). Capped to
    a gentler sigmaColor range (0.015-0.065, vs chroma's 0.03-0.15) than chroma
    denoise: luminance carries real image detail (unlike chroma, which human
    vision resolves at much lower spatial resolution), so the default here
    favors preserving fine low-contrast texture over maximum noise reduction.
    Bilateral filter still keeps hard edges sharp at any strength.
    """
    if rgb_linear is None or strength <= 0.0:
        return rgb_linear
    y, cb, cr = _split_for_denoise(rgb_linear)
    if preview:
        strength *= 0.55
    sigma_color = 0.015 + min(strength, 1.0) * 0.05
    y_d = _denoise_channel(y, sigma_color, method=method, preview=preview)
    native = rust_nr_merge(y_d, cb, cr)
    if native is not None:
        return native
    return np.clip(_ycbcr_to_rgb(y_d, cb, cr), 0.0, None)


def chroma_denoise_enabled() -> bool:
    return os.environ.get("RAWVIEWER_EDIT_CHROMA_DENOISE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
