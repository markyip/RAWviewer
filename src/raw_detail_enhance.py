"""Display-space sharpness, clarity, and chromatic defringe for the edit pipeline."""

from __future__ import annotations

import numpy as np


def _luma(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        try:
            from rawviewer_core_bridge import rust_rgb_luma_f32

            y = rust_rgb_luma_f32(img)
            if y is not None:
                return y
        except Exception:
            pass
    from raw_tone_recovery import _luminance

    return _luminance(img)


def _luma_unclipped(img: np.ndarray) -> np.ndarray:
    """Like ``_luma``, whose Rust version stops at 1.0, for values above white."""
    from raw_tone_recovery import _luminance

    try:
        from rust_mask_kernels import luma3

        y = luma3(img, 0.2126, 0.7152, 0.0722)
        if y is not None:
            return y
    except Exception:
        pass
    return _luminance(img)


def _gaussian_blur_luma(y: np.ndarray, sigma: float) -> np.ndarray:
    y = np.ascontiguousarray(y, dtype=np.float32)
    try:
        import cv2

        sigma = float(sigma)
        # A wide blur (e.g. Clarity's sigma=10) is inherently low-frequency,
        # so it can't represent detail finer than its own radius -- doing it
        # at full resolution is wasted work. Downsample 4x, blur at a
        # correspondingly smaller sigma, upsample back: ~15x faster (measured
        # 358ms -> 24ms at 32MP) with negligible error (mean abs diff
        # ~0.0007, max ~0.014 on a 0-1 scale). Left alone for small sigmas
        # (sharpness ~0.9, defringe ~1.5) where full-res detail matters and
        # the blur is already cheap.
        if sigma >= 4.0:
            h, w = y.shape[:2]
            from rust_mask_kernels import shrink_area

            small = shrink_area(y, (max(1, w // 4), max(1, h // 4)))
            blurred_small = cv2.GaussianBlur(small, (0, 0), sigma / 4.0)
            return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(y, (0, 0), sigma)
    except Exception:
        return y


def _unsharp_luma(img: np.ndarray, sigma: float, amount: float) -> np.ndarray:
    if abs(amount) < 1e-5:
        return img
    # Skip the redundant copy astype() does when img is already float32
    # (measured ~17ms/call at 32MP); clip() below allocates once regardless.
    img32 = img if img.dtype == np.float32 else img.astype(np.float32)
    if img32.ndim == 3 and img32.shape[2] == 3:
        try:
            from rawviewer_core_bridge import rust_rgb_luma_f32, rust_unsharp_luma_f32

            y = rust_rgb_luma_f32(img32)
            if y is not None:
                blurred = _gaussian_blur_luma(y, sigma)
                rust_out = rust_unsharp_luma_f32(img32, y, blurred, float(amount))
                if rust_out is not None:
                    return rust_out
        except Exception:
            pass
    work = np.clip(img32, 0.0, 1.0)
    if not work.flags["C_CONTIGUOUS"]:
        work = np.ascontiguousarray(work)
    y = _luma(work)
    blurred = _gaussian_blur_luma(y, sigma)
    y2 = np.clip(y + (y - blurred) * float(amount), 0.0, 1.0)
    scale = y2 / np.maximum(y, 1e-4)
    return np.clip(_multiply_by_2d_factor(work, scale), 0.0, 1.0)


def _multiply_by_2d_factor(rgb: np.ndarray, factor2d: np.ndarray) -> np.ndarray:
    """rgb(H,W,3) * factor2d(H,W), broadcasting the 2D factor across channels.

    A plain ``rgb * factor2d[..., np.newaxis]`` broadcast, or pre-tiling the
    factor to (H,W,3) via np.repeat, are both slower than a per-channel loop
    with a sliced ``out=`` (measured at 32MP: broadcast 142ms, repeat-tile
    119ms, per-channel-out 91ms) -- numpy's broadcasting iterator doesn't
    take the fast contiguous SIMD path for a trailing size-1 axis, and
    np.repeat pays its own full-size allocation+copy. Bit-identical to the
    broadcast result.
    """
    out = np.empty_like(rgb)
    for c in range(rgb.shape[-1]):
        np.multiply(rgb[:, :, c], factor2d, out=out[:, :, c])
    return out


_SHARP_SIGMA = 0.9
_CLARITY_SIGMA = 10.0


def _sharp_strength(val: float) -> float:
    return (val / 150.0) * 1.35


def _clarity_strength(val: float) -> float:
    return (val / 100.0) * 0.75


def _texture_sigma(long_edge: int) -> float:
    return float(np.clip(long_edge / 1500.0, 0.8, 8.0))


def _texture_boost(val: float) -> float:
    return 1.8 if val > 0 else 1.0


def apply_sharpness(display_linear: np.ndarray, amount: float) -> np.ndarray:
    """Lightroom-style sharpening on display-linear RGB (0–150)."""
    val = float(amount)
    if val <= 0.0:
        return display_linear
    return _unsharp_luma(display_linear, sigma=_SHARP_SIGMA, amount=_sharp_strength(val))


def apply_clarity2012(display_linear: np.ndarray, amount: float) -> np.ndarray:
    """Local midtone contrast (Clarity2012, −100…+100)."""
    val = float(amount)
    if abs(val) < 1e-4:
        return display_linear
    return _unsharp_luma(display_linear, sigma=_CLARITY_SIGMA, amount=_clarity_strength(val))


def apply_texture(
    display_linear: np.ndarray, amount: float, *, long_edge: int | None = None
) -> np.ndarray:
    """Medium-size detail (Texture, −100…+100): between Sharpness and Clarity.

    The size follows the picture, not the pixel, so a fitted preview shows
    what the export will. Strong edges are held back to avoid halos.
    """
    val = float(amount)
    if abs(val) < 1e-4:
        return display_linear
    from rust_mask_kernels import clip

    img = clip(display_linear.astype(np.float32, copy=False), 0.0, None)
    y = _luma_unclipped(img)
    base = _gaussian_blur_luma(y, _texture_sigma(int(long_edge or max(img.shape[:2]))))
    boost = _texture_boost(val)
    try:
        from rust_mask_kernels import texture_inplace

        # ``img`` is this function's own clipped copy.
        if texture_inplace(img, y, base, val / 100.0, boost):
            return img
    except Exception:
        pass
    ratio = y / np.maximum(base, 1e-4)
    d = np.clip(ratio - 1.0, -0.9, 4.0)
    d = d / (1.0 + np.abs(d) * 5.0)
    # Deep shadows hold mostly noise.
    d *= y / (y + 0.004)
    factor = np.clip(1.0 + d * (val / 100.0) * boost, 0.2, 3.0)
    return _multiply_by_2d_factor(img, factor.astype(np.float32, copy=False))


def apply_defringe(display_linear: np.ndarray, amount: float) -> np.ndarray:
    """
    Suppress purple/green fringing at high-contrast edges (display-linear RGB).

    Two fixes over the previous version:
    - ``green`` used a 1x gain (``g - 0.5*(r+b)``) vs. ``purple``'s 2x gain
      (``r+b - 2*g``) for the same absolute color imbalance, so green fringing
      was flagged as half as severe as equally-strong purple fringing. Both are
      now ``2*g`` vs. ``r+b`` scale, i.e. exact negations of each other
      (``fringe == |r + b - 2*g|``).
    - There was no edge/locality gate at all: any pixel whose hue leaned
      purple/green relative to its own chroma got desaturated, including
      uniform, unfringed regions (e.g. a purple flower lost ~90% saturation at
      Defringe=100 with no edge anywhere nearby) -- because ``fringe / span``
      is scale-invariant along the purple/green hue axis, not proportional to
      how strong the cast is. ``edge_weight`` gates the effect to pixels near
      an actual luminance transition (same Gaussian-blur local-contrast trick
      as clarity/sharpness, at a tight sigma matching typical fringe width),
      so flat colored regions are left alone.
    """
    val = float(amount)
    if val <= 0.0:
        return display_linear
    s = val / 100.0
    if display_linear.ndim == 3 and display_linear.shape[2] == 3:
        try:
            from rawviewer_core_bridge import rust_defringe_f32, rust_rgb_luma_f32

            img32 = (
                display_linear
                if display_linear.dtype == np.float32
                else display_linear.astype(np.float32)
            )
            lum2d = rust_rgb_luma_f32(img32)
            if lum2d is not None:
                blurred_lum = _gaussian_blur_luma(lum2d, 1.5)
                rust_out = rust_defringe_f32(img32, lum2d, blurred_lum, s)
                if rust_out is not None:
                    return rust_out
        except Exception:
            pass
    img = np.clip(display_linear.astype(np.float32), 0.0, 1.0)
    lum2d = _luma(img)

    r, g, b = img[:, :, 0:1], img[:, :, 1:2], img[:, :, 2:3]
    fringe = np.abs(r + b - np.float32(2.0) * g)
    # np.max/min(img, axis=-1) is ~8x slower than a direct 3-way elementwise
    # chain for a size-3 last axis (measured 356ms vs 45ms at 32MP) -- numpy's
    # generic axis-reduce machinery doesn't specialize for this shape.
    span = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    color_mask = np.clip(fringe / (span + 1e-4), 0.0, 1.0)

    edge = np.abs(lum2d - _gaussian_blur_luma(lum2d, 1.5))
    edge_weight = edge / (edge + 0.04)  # soft knee: ~0 in flat regions, -> 1 at real edges

    mask2d = color_mask[..., 0] * edge_weight * s
    factor2d = 1.0 - mask2d * 0.9
    out = np.empty_like(img)
    for c in range(img.shape[-1]):
        # lum + (img - lum) * factor, done per-channel with 2D operands
        # instead of chained (H,W,3) broadcasts -- same "broadcast tax" as
        # the multiply case in _multiply_by_2d_factor.
        np.subtract(img[:, :, c], lum2d, out=out[:, :, c])
        np.multiply(out[:, :, c], factor2d, out=out[:, :, c])
        np.add(out[:, :, c], lum2d, out=out[:, :, c])
    np.clip(out, 0.0, None, out=out)
    return out


def _sharp_texture_clarity(img, sharp: float, texture: float, clarity: float, long_edge) -> np.ndarray | None:
    """The three in a row with fewer passes over the picture: each step leaves the
    luminance the next one blurs, and all after the first work in place."""
    try:
        from rust_mask_kernels import clip, detail_step

        steps = []
        if sharp > 0.0:
            steps.append((_SHARP_SIGMA, _sharp_strength(sharp), None))
        if abs(texture) > 1e-4:
            sigma = _texture_sigma(int(long_edge or max(img.shape[:2])))
            steps.append((sigma, texture / 100.0, _texture_boost(texture)))
        if abs(clarity) > 1e-4:
            steps.append((_CLARITY_SIGMA, _clarity_strength(clarity), None))
        if len(steps) < 2:
            return None
        texture_first = steps[0][2] is not None
        out = clip(img, 0.0, None) if texture_first else img
        y = _luma_unclipped(out) if texture_first else _luma(out)
        for i, (sigma, amount, boost) in enumerate(steps):
            out = detail_step(out, y, _gaussian_blur_luma(y, sigma), amount, boost, inplace=i > 0 or texture_first)
            if out is None:
                return None
        return out
    except Exception:
        return None


def apply_detail_enhancements(
    display_linear: np.ndarray, merged: dict[str, float], *, long_edge: int | None = None
) -> np.ndarray:
    """Sharpness → texture → clarity → defringe on display-linear float RGB.

    ``long_edge``: of the whole picture, when this is only a band of it."""
    if display_linear is None:
        return display_linear
    out = display_linear
    sharp = float(merged.get("Sharpness", 0.0))
    clarity = float(merged.get("Clarity2012", 0.0))
    defringe = float(merged.get("Defringe", 0.0))
    texture = float(merged.get("Texture", 0.0) or 0.0)
    fused = _sharp_texture_clarity(out, sharp, texture, clarity, long_edge)
    if fused is not None:
        out = fused
    else:
        if sharp > 0.0:
            out = apply_sharpness(out, sharp)
        if abs(texture) > 1e-4:
            out = apply_texture(out, texture, long_edge=long_edge)
        if abs(clarity) > 1e-4:
            out = apply_clarity2012(out, clarity)
    if defringe > 0.0:
        out = apply_defringe(out, defringe)
    return out
