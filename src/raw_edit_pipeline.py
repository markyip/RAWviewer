"""Shared edit decode → denoise → PV2012 adjust → display / 16-bit export.

Live Adjust ticks stay on CPU (cv2/numpy). GPU demosaic is decode-only —
see ``edit_gpu_policy``. Do not pull torch/kornia into this module.
"""

from __future__ import annotations

import logging
import os
import threading
import weakref
from film_negative import NEGATIVE_KEYS, apply_film_negative
from typing import Optional

import numpy as np

try:  # threaded Rust np.clip for packed float32; np.clip otherwise
    from rust_mask_kernels import clip as _fast_clip
except Exception:  # pragma: no cover - import guard
    _fast_clip = np.clip

logger = logging.getLogger(__name__)
_scunet_availability_logged = False
_restormer_availability_logged = False

from buffer_pool import pooled, release_idle
from raw_adjustments import (
    DEFAULT_ADJUSTMENTS,
    RECOVERY_BASELINE_KEY,
    is_default_adjustments,
    uses_recovery_tone_map,
)
from raw_chroma_denoise import apply_chroma_denoise, apply_luma_denoise, chroma_denoise_enabled
from raw_dodge_burn import DEFAULT_STRENGTH as _DB_DEFAULT_STRENGTH
from raw_dodge_burn import MASK_KEY as _DB_MASK_KEY
from raw_dodge_burn import MASK_OBJ_KEY as _DB_MASK_OBJ_KEY
from raw_dodge_burn import STRENGTH_KEY as _DB_STRENGTH_KEY
from raw_dodge_burn import resolve_mask_from_adj as _resolve_db_mask
from raw_spot_heal import MASK_KEY as _HEAL_MASK_KEY
from raw_spot_heal import MASK_OBJ_KEY as _HEAL_MASK_OBJ_KEY
from raw_spot_heal import resolve_mask_from_adj as _resolve_heal_mask
from raw_mask_layers import MASK_ACTIVE_INDEX_KEY as _MASK_ACTIVE_INDEX_KEY
from raw_mask_layers import MASK_LAYERS_KEY as _MASK_LAYERS_KEY
from raw_mask_layers import MASK_LAYERS_OBJ_KEY as _MASK_LAYERS_OBJ_KEY
from raw_mask_layers import apply_mask_layers as _apply_mask_layers
from raw_mask_layers import resolve_stack_from_adj as _resolve_mask_layers
from raw_pv2012 import apply_pv2012_tone_rgb
from raw_tone_curve import TONE_CURVE_SERIAL_KEY


_BT709_U8_TO_LINEAR: Optional[np.ndarray] = None


def _bt709_u8_to_linear_lut() -> np.ndarray:
    """256-entry exact inverse of dcraw's BT.709 8-bit encode (gamma=(2.222, 4.5)).

    Maps display-referred uint8 edit bases (e.g. Nikon HE/HE* NEF and
    undecodable-RAW embedded JPEGs) into the same scene-linear [0, 1] space
    as 16-bit LibRaw decodes so re-encoding with ``_gamma_lut8`` /
    ``gamma_curve16`` round-trips identically instead of double-gamma washing
    out midtones (+52 codes at 128).
    """
    global _BT709_U8_TO_LINEAR
    if _BT709_U8_TO_LINEAR is not None:
        return _BT709_U8_TO_LINEAR
    from fast_raw_decode import _gamma_lut8

    glut = _gamma_lut8()
    lut = np.empty(256, dtype=np.float32)
    for code in range(256):
        # Midpoint of all 16-bit linear indices that encode to ``code`` ->
        # exact round-trip identity through _quantize_linear16 + _gamma_lut8.
        lo = int(np.searchsorted(glut, code, side="left"))
        hi = int(np.searchsorted(glut, code, side="right")) - 1
        if lo <= hi:
            idx = (lo + hi) * 0.5
        else:
            idx = min(65535, lo)
        lut[code] = np.float32(idx / 65535.0)
    lut[0] = np.float32(0.0)
    lut[255] = np.float32(1.0)
    _BT709_U8_TO_LINEAR = lut
    return lut


def _mask_active_index(merged: dict | None) -> int | None:
    """Read ephemeral drag-time active-layer hint (never from XMP)."""
    if not merged:
        return None
    raw = merged.get(_MASK_ACTIVE_INDEX_KEY)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _linear_float_from_buffer(rgb_image: np.ndarray) -> np.ndarray:
    if rgb_image.dtype == np.uint16:
        return rgb_image.astype(np.float32) * np.float32(1.0 / 65535.0)
    if rgb_image.dtype == np.float32:
        # Reconstruct edit bases are already >= 0. A full-frame clip here
        # allocates another float32 copy on every cold stage.
        if rgb_image.flags.c_contiguous and rgb_image.size:
            try:
                if float(rgb_image.min()) >= 0.0:
                    return rgb_image
            except Exception as exc:
                logger.warning("Could not read the edit-base minimum; clipping instead: %s", exc)
        return _fast_clip(rgb_image, 0.0, None)
    if rgb_image.dtype == np.uint8:
        return _bt709_u8_to_linear_lut()[rgb_image]
    return rgb_image.astype(np.float32) * np.float32(1.0 / 255.0)


def _kelvin_to_rgb(k: float) -> tuple[float, float, float]:
    from raw_adjustments import _kelvin_to_rgb as kelvin

    return kelvin(k)


def _apply_wb_tint(img: np.ndarray, merged: dict[str, float]) -> np.ndarray:
    from raw_adjustments import wb_reference_temperature

    ref_temp = wb_reference_temperature(merged)
    temp_val = float(merged.get("Temperature", ref_temp))
    tint_val = float(merged.get("Tint", 0.0))
    r_mul = 1.0
    g_mul = 1.0
    b_mul = 1.0
    if temp_val > 1000.0 and abs(temp_val - ref_temp) > 1.0:
        from raw_adjustments import wb_temperature_rb_gains

        r_mul, b_mul = wb_temperature_rb_gains(temp_val, ref_temp)
    elif abs(temp_val) > 1e-4 and temp_val <= 1000.0:
        scale = temp_val / 100.0
        r_mul = 1.0 + scale * 0.1
        b_mul = 1.0 - scale * 0.1
    if abs(tint_val) > 1e-4:
        g_mul = 1.0 - (tint_val / 150.0) * 0.1
    if abs(r_mul - 1.0) < 1e-7 and abs(g_mul - 1.0) < 1e-7 and abs(b_mul - 1.0) < 1e-7:
        return img
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.float32:
        try:
            from rawviewer_core_bridge import rust_wb_exposure_db_f32

            rust_out = rust_wb_exposure_db_f32(img, r_mul, g_mul, b_mul)
            if rust_out is not None:
                return rust_out
        except Exception as exc:
            logger.warning("Rust white balance failed; using the NumPy path: %s", exc)
    # A new array, like the Rust kernel: img can be the shared edit base.
    return img * np.array([r_mul, g_mul, b_mul], dtype=np.float32)


def _scaled(img: np.ndarray, gain: float) -> np.ndarray:
    """``img * gain`` in a new array: ``img`` can be the shared edit base."""
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.float32:
        from rawviewer_core_bridge import rust_wb_exposure_db_f32

        out = rust_wb_exposure_db_f32(img, gain, gain, gain)
        if out is not None:
            return out
    return img * np.float32(gain)


def _apply_saturation_vibrance(img: np.ndarray, merged: dict[str, float]) -> np.ndarray:
    """
    Saturation / vibrance via HSV S-channel scale in gamma-encoded (perceptual) space.

    Scaling chroma (img - luma) directly on scene-linear RGB made the result wildly
    hue-dependent: hues with large linear-light channel spread (green, yellow) blew
    past the gamut boundary and clipped to a flat, fully-saturated block, while hues
    with small linear spread (skin tones, blue sky) barely moved — the "colors look
    off / no pop" symptom. Round-tripping through the sRGB OETF (nearest-index LUT,
    not np.power — see docs/EDIT_PIPELINE.md) and scaling HSV S there matches
    how a "Saturation" slider is perceived, and S is bounded to [0, 1] by construction
    so it can't overshoot the gamut the way additive chroma scaling did.
    """
    import cv2

    from raw_tone_recovery import _decode_srgb_float01, _encode_srgb_float01

    sat_val = float(merged.get("Saturation", 0.0))
    vib_val = float(merged.get("Vibrance", 0.0))
    if abs(sat_val) < 1e-4 and abs(vib_val) < 1e-4:
        return img

    if img.ndim == 3 and img.shape[2] == 3:
        try:
            from raw_tone_recovery import _SRGB_DECODE_FLOAT_LUT, _SRGB_ENCODE_FLOAT_LUT
            from rawviewer_core_bridge import rust_sat_vibrance_f32

            rust_out = rust_sat_vibrance_f32(
                img, sat_val, vib_val, _SRGB_ENCODE_FLOAT_LUT, _SRGB_DECODE_FLOAT_LUT
            )
            if rust_out is not None:
                return rust_out
        except Exception as exc:
            logger.warning("Rust saturation failed; using the OpenCV path: %s", exc)

    rgb_lin = np.clip(img.astype(np.float32), 0.0, 1.0)
    rgb_enc = _encode_srgb_float01(rgb_lin)
    bgr = np.ascontiguousarray(rgb_enc[..., ::-1])
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))

    scale = np.ones_like(s)
    if abs(sat_val) > 1e-4:
        scale = scale + sat_val / 100.0
    if abs(vib_val) > 1e-4:
        scale = scale + (vib_val / 100.0) * (1.0 - s)
    s = np.clip(s * scale, 0.0, 1.0)

    bgr_out = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    rgb_enc_out = np.clip(bgr_out[..., ::-1], 0.0, 1.0)
    return _decode_srgb_float01(rgb_enc_out)


def _tone_map_reinhard_display(img: np.ndarray) -> np.ndarray:
    """Scene-linear float → display-linear float in [0, 1] (Reinhard shoulder).

    RETIRED as the default editor transform (kept only for the legacy
    recovery-look path): Reinhard maps linear 1.0 to display 0.5, so an
    edited image at DEFAULT settings rendered whites at ~151/255 vs the
    browse render's 225 -- measured as the reported "grey overcast" -- and
    compressed chroma spread by 24%. The default path is now
    _tone_map_clip_display + the dcraw BT.709 encode, matching browse
    exactly in tone reproduction.
    """
    from raw_tone_recovery import _luminance

    lum = _luminance(img)
    mapped = lum / (1.0 + np.maximum(lum, 0.0))
    scale = mapped / np.maximum(lum, 1e-6)
    return np.clip(img * scale[..., np.newaxis], 0.0, None)


def _tone_map_clip_display(img: np.ndarray) -> np.ndarray:
    """Scene-linear float → display-linear [0, 1] by hard clip (browse parity).

    The browse pipeline saturates highlights at the camera clip point and
    applies the dcraw BT.709 curve; clipping here reproduces that identically
    for the editor's default rendering.
    """
    return _fast_clip(img.astype(np.float32, copy=False), 0.0, 1.0)


def _tone_map_recovery_display(img: np.ndarray) -> np.ndarray:
    """Recovery preview tone path (matches P-key recovery, including edge cap)."""
    from raw_tone_recovery import (
        RECOVERY_MAX_EDGE,
        _cap_max_edge_linear,
        apply_local_shadow_highlight_recovery_display,
        linear_tone_map_to_display,
    )

    h, w = img.shape[:2]
    rgb_f = img.astype(np.float32)
    if max(h, w) <= RECOVERY_MAX_EDGE:
        display = linear_tone_map_to_display(rgb_f)
        return apply_local_shadow_highlight_recovery_display(display)

    small = _cap_max_edge_linear(rgb_f, RECOVERY_MAX_EDGE)
    polished = apply_local_shadow_highlight_recovery_display(
        linear_tone_map_to_display(small)
    )
    import cv2

    up = cv2.resize(polished, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(up, 0.0, 1.0).astype(np.float32)


def _tone_map_for_display(img: np.ndarray, merged: dict[str, float]) -> np.ndarray:
    if uses_recovery_tone_map(merged):
        # Legacy sessions only: the recovery-look button was removed from
        # the Adjust panel (2026-07); nothing sets the baseline flag anymore.
        return _tone_map_recovery_display(img)
    return _tone_map_clip_display(img)


def _apply_display_stage(
    img: np.ndarray,
    merged: dict[str, float],
    *,
    y_range: tuple[int, int] | None = None,
    total_h: int | None = None,
    dehaze_guide: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Tone map → sat/vib → colour → detail → grain (display-linear float [0, 1])."""
    from raw_detail_enhance import apply_detail_enhancements

    display = _tone_map_for_display(img, merged)
    if merged:
        display = _apply_display_color_adjustments(
            display,
            merged,
            preview=False,
            y_range=y_range,
            total_h=total_h,
            dehaze_guide=dehaze_guide,
        )
        display = _apply_color_stage(display, merged)
    long_edge = max(int(total_h or display.shape[0]), int(display.shape[1]))
    display = apply_detail_enhancements(display, merged, long_edge=long_edge)
    return _apply_grain_stage(display, merged, y_range=y_range, total_h=total_h)


def _apply_color_stage(img: np.ndarray, merged: dict[str, float]) -> np.ndarray:
    """Color Mixer → Point Color → Color Grading. All per pixel."""
    from raw_color_grade import apply_color_grade, apply_point_colors
    from raw_hsl import apply_hsl_adjustments

    img = apply_hsl_adjustments(img, merged)
    img = apply_point_colors(img, merged)
    return apply_color_grade(img, merged)


def _apply_grain_stage(img, merged, *, y_range=None, total_h=None) -> np.ndarray:
    amount = float(merged.get("GrainAmount", 0.0) or 0.0) if merged else 0.0
    if amount <= 1e-3:
        return img
    from raw_effects import GRAIN_DEFAULTS, apply_grain

    size, rough = (
        GRAIN_DEFAULTS[k] if merged.get(k) is None else float(merged[k])
        for k in ("GrainSize", "GrainFrequency")
    )
    return apply_grain(img, amount, size, rough, y_range=y_range, total_h=total_h)


def _linear_pipeline_worker_count(height: int) -> int:
    # Shared tuning point with raw_adjustments' banded sRGB pipeline.
    from raw_adjustments import banded_worker_count

    return banded_worker_count(height)


@pooled
def process_linear_edit_buffer(
    rgb_image: np.ndarray,
    adj: dict[str, float],
    *,
    preview: bool = False,
    chroma_denoise: Optional[bool] = None,
    use_ai_denoise: bool = False,
    cancel_check=None,
    progress_cb=None,
) -> np.ndarray:
    """
    Scene-linear uint16/float → adjusted scene-linear float32.

    Order: WB → exposure → chroma/luma denoise (bilateral) → PV2012 tone → saturation.
    """
    if rgb_image is None:
        return rgb_image
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})
    img = _linear_float_from_buffer(rgb_image)

    preview_ai = preview and float(merged.get("_preview_ai_denoise", 0.0) or 0.0) > 0.5
    want_ai = bool(use_ai_denoise) or preview_ai
    # AI Denoise is independent of slider defaults: do not skip the pipeline
    # when the user explicitly chose it from the menu or preview toggle.
    if (
        is_default_adjustments(merged)
        and not uses_recovery_tone_map(merged)
        and not want_ai
    ):
        return img

    img = apply_film_negative(img, merged)

    # Geometry first: every later stage (dodge/burn coordinates included)
    # works in the transformed frame. No-op unless transform keys are set.
    from raw_transform import apply_geometry

    img = apply_geometry(img, merged)

    n_workers = _linear_pipeline_worker_count(img.shape[0])
    if n_workers > 1:
        return _process_linear_edit_buffer_banded(
            img, merged, n_workers, preview=preview, chroma_denoise=chroma_denoise,
            use_ai_denoise=use_ai_denoise,
            cancel_check=cancel_check, progress_cb=progress_cb,
        )

    return _process_linear_edit_tail(
        img,
        merged,
        preview=preview,
        chroma_denoise=chroma_denoise,
        use_ai_denoise=use_ai_denoise,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )


def _apply_ai_denoise_blend(
    img: np.ndarray,
    merged: dict[str, float],
    *,
    preview: bool,
    cancel_check=None,
    progress_cb=None,
) -> tuple[np.ndarray, bool]:
    """Run SCUNet/NAFNet and blend by ``AIDenoiseAmount``.

    Returns ``(image, applied)``. ``applied`` is False when the model is
    missing or the amount is 0, so the caller can fall back to chroma NR.
    """
    amount = max(0.0, min(1.0, float(merged.get("AIDenoiseAmount", 100.0) or 0.0) / 100.0))
    if amount <= 1e-4:
        return img, False
    from onnx_scunet import SCUNetONNX, is_valid_onnx_model_file, scunet_model_path

    model_path = scunet_model_path()
    scunet_enabled_env = (
        os.environ.get("RAWVIEWER_EXPORT_SCUNET_ONNX", os.environ.get("RAWVIEWER_EXPORT_RESTORMER_ONNX", "1")) == "1"
    )
    scunet_model_present = is_valid_onnx_model_file(model_path) if model_path else False
    global _scunet_availability_logged
    if not _scunet_availability_logged:
        _scunet_availability_logged = True
        if not scunet_enabled_env:
            logger.info("[DENOISE] AI denoise (SCUNet ONNX) disabled via RAWVIEWER_EXPORT_SCUNET_ONNX=0")
        elif not scunet_model_present:
            logger.warning(
                "[DENOISE] AI denoise model not found at %s -- falling back to legacy chroma/luma "
                "noise reduction. It downloads the first time "
                "AI denoise is used for an export.",
                model_path,
            )
        else:
            logger.info("[DENOISE] AI denoise model found at %s", model_path)
    if not (scunet_enabled_env and scunet_model_present):
        return img, False

    downscale = 1 if os.environ.get("RAWVIEWER_AI_DENOISE_FULLRES", "0") == "1" else 2
    if preview:
        downscale = max(downscale, 2)
    detail_gain = float(merged.get("DenoiseDetail", 50.0)) / 100.0
    logger.info(
        "[DENOISE] Using AI denoise (model=%s, %s, detail=%.0f%%, amount=%.0f%%) for this %s",
        os.path.basename(model_path),
        "full-res" if downscale == 1 else "half-res+detail-restore",
        detail_gain * 100.0,
        amount * 100.0,
        "preview" if preview else "export",
    )
    scunet = SCUNetONNX(model_path)

    def _denoise_progress(frac: float) -> None:
        if progress_cb is not None:
            progress_cb(frac)

    original = img
    denoised = scunet.process(
        img,
        cancel_check=cancel_check,
        progress_callback=_denoise_progress,
        downscale=downscale,
        detail_gain=detail_gain,
    )
    if amount < 1.0 - 1e-4:
        return original * (1.0 - amount) + denoised * amount, True
    return denoised, True


def _process_linear_edit_tail(
    img: np.ndarray,
    merged: dict[str, float],
    *,
    preview: bool,
    use_ai_denoise: bool = False,
    chroma_denoise: Optional[bool],
    cancel_check=None,
    progress_cb=None,
    row_offset: int = 0,
    full_height: int | None = None,
    skip_tone: bool = False,
) -> np.ndarray:
    """WB -> exposure -> dodge/burn -> denoise -> PV2012 tone on a (possibly banded) buffer.

    ``skip_tone``: stop before the PV2012 tone stage (two-phase banding).
    """
    img = _apply_wb_tint(img, merged)

    exp_val = float(merged.get("Exposure2012", 0.0))
    if abs(exp_val) > 1e-4:
        img = _scaled(img, 2.0 ** exp_val)

    # Dodge & burn: local per-pixel exposure, applied right after the
    # global exposure gain and before denoise/tone -- local brightness
    # changes should see the same noise/tone response as global ones
    # (matches how a real exposure difference at capture time would look).
    mask = _resolve_db_mask(merged)
    if mask is not None:
        from raw_dodge_burn import apply_dodge_burn

        stops = float(merged.get(_DB_STRENGTH_KEY, _DB_DEFAULT_STRENGTH))
        img = apply_dodge_burn(
            img, mask, stops, row_offset=row_offset, full_height=full_height
        )

    # Spot heal (cv2.inpaint): after local exposure so the fill samples the
    # already-exposed neighborhood; before denoise/tone.
    heal_mask = _resolve_heal_mask(merged)
    if heal_mask is not None:
        from raw_spot_heal import apply_spot_heal

        img = apply_spot_heal(
            img, heal_mask, row_offset=row_offset, full_height=full_height
        )

    # Mask Editing / Local Adjustments (Phase 0 perf rewrite): layered masked
    # adjustments composite after dodge/burn+heal, before denoise/tone, so
    # a masked exposure/contrast/WB change sees the same downstream
    # denoise/tone response as the equivalent global change would.
    mask_stack = _resolve_mask_layers(merged)
    if mask_stack is not None:
        img = _apply_mask_layers(
            img,
            mask_stack,
            active_index=_mask_active_index(merged),
            row_offset=row_offset,
            full_height=full_height,
            # Export gets the full-quality blur (raw_depth_blur allows a wider
            # sigma and more bands there). This was hardcoded True, so the
            # export path was unreachable dead code.
            preview=preview,
        )

    do_denoise = chroma_denoise if chroma_denoise is not None else chroma_denoise_enabled()
    nr_amount = float(merged.get("ColorNoiseReduction", 0.0))
    method = int(float(merged.get("DenoiseMethod", 0.0)))

    preview_ai = preview and float(merged.get("_preview_ai_denoise", 0.0) or 0.0) > 0.5
    want_ai = bool(use_ai_denoise) or preview_ai
    use_scunet = False
    if want_ai:
        img, use_scunet = _apply_ai_denoise_blend(
            img, merged, preview=preview, cancel_check=cancel_check, progress_cb=progress_cb
        )
        if use_scunet:
            # Legacy luma NR still applies on top if the user set it explicitly.
            luma_nr_amount = float(merged.get("LuminanceNoiseReduction", 0.0))
            if luma_nr_amount > 1e-4:
                img = apply_luma_denoise(img, strength=luma_nr_amount / 100.0, method=method, preview=preview)

    if not use_scunet:
        if nr_amount > 1e-4:
            img = apply_chroma_denoise(
                img, strength=min(1.5, nr_amount / 100.0 * 1.25), method=method, preview=preview
            )
        elif do_denoise and not preview:
            img = apply_chroma_denoise(img, method=method, preview=False)

        luma_nr_amount = float(merged.get("LuminanceNoiseReduction", 0.0))
        if luma_nr_amount > 1e-4:
            img = apply_luma_denoise(img, strength=luma_nr_amount / 100.0, method=method, preview=preview)

    if not skip_tone and not uses_recovery_tone_map(merged):
        ref_long = (
            max(int(full_height), int(img.shape[1])) if full_height else None
        )
        # A new array without negatives: nothing left to clip.
        return apply_pv2012_tone_rgb(img, merged, ref_long_edge=ref_long)
    return _fast_clip(img, 0.0, None)


def _process_linear_edit_buffer_banded(
    img: np.ndarray,
    merged: dict[str, float],
    n_workers: int,
    *,
    preview: bool = False,
    chroma_denoise: Optional[bool] = None,
    use_ai_denoise: bool = False,
    cancel_check=None,
    progress_cb=None,
) -> np.ndarray:
    """Row-band parallel version of process_linear_edit_buffer's WB/exposure/denoise/tone tail."""
    preview_ai = preview and float(merged.get("_preview_ai_denoise", 0.0) or 0.0) > 0.5
    if (use_ai_denoise and not preview) or preview_ai:
        # AI (SCUNet) denoise is not row-independent and one ONNX session per
        # band would multiply memory by n_workers -- run the tail single-pass.
        # (Previously the flag was silently DROPPED here, so AI-denoise
        # exports through the banded full-res path never denoised at all.)
        return _process_linear_edit_tail(
            img, merged, preview=preview, chroma_denoise=chroma_denoise,
            use_ai_denoise=use_ai_denoise or preview_ai,
            cancel_check=cancel_check, progress_cb=progress_cb,
        )
    from raw_adjustments import band_ranges, run_bands

    # 16px overlap handles bilateral/guided (r<=12) and spot heal; bump to 24px
    # whenever shadow/tone lifts can activate PV2012's 4x-downsampled guided
    # chroma damp (~20px effective radius) to prevent band seams.
    full_h = int(img.shape[0])
    shadow_damp_active = (
        float(merged.get("Shadows2012", 0.0) or 0.0) > 1e-4
        or float(merged.get("Blacks2012", 0.0) or 0.0) > 1e-4
        or float(merged.get("Contrast2012", 0.0) or 0.0) < -1e-4
        or float(merged.get("ParametricShadows", 0.0) or 0.0) > 1e-4
        or float(merged.get("ParametricDarks", 0.0) or 0.0) > 1e-4
        or bool(merged.get(TONE_CURVE_SERIAL_KEY))
    )
    pad_px = 24 if shadow_damp_active else 16
    mask_stack = _resolve_mask_layers(merged)
    if mask_stack is not None and not mask_stack.is_empty():
        from raw_mask_layers import _spatial_pad_px

        for _layer in mask_stack.layers:
            if not getattr(_layer, "enabled", True):
                continue
            _ladj = getattr(_layer, "adjustments", None) or {}
            if any(abs(float(_ladj.get(k, 0.0) or 0.0)) > 1e-3 for k in ("Dehaze", "SkinEven")):
                # Both measure the picture (atmospheric light, the mask's own
                # average colour); run unbanded so every row gets one answer.
                return _process_linear_edit_tail(
                    img,
                    merged,
                    preview=preview,
                    chroma_denoise=chroma_denoise,
                    use_ai_denoise=use_ai_denoise,
                    cancel_check=cancel_check,
                    progress_cb=progress_cb,
                )
            pad_px = max(pad_px, int(_spatial_pad_px(_ladj, preview=preview)))
    bands = band_ranges(full_h, n_workers, pad_px=pad_px)

    from raw_pv2012 import _local_shadows_enabled, local_shadow_mask_lum

    two_phase = (
        abs(float(merged.get("Shadows2012", 0.0) or 0.0)) > 1e-6
        and _local_shadows_enabled()
        and not uses_recovery_tone_map(merged)
    )
    out_full = np.empty_like(img, dtype=np.float32)

    @pooled
    def _process_band(band):
        y0, y1, pad_top, pad_bot = band
        src = img[y0 - pad_top : y1 + pad_bot].copy()
        out = _process_linear_edit_tail(
            src, merged, preview=preview, chroma_denoise=chroma_denoise,
            row_offset=y0 - pad_top, full_height=full_h, skip_tone=two_phase,
        )
        out_full[y0:y1] = out[pad_top : pad_top + (y1 - y0)]

    run_bands(_process_band, bands)
    if not two_phase:
        return out_full
    mask_full = local_shadow_mask_lum(out_full, merged)
    toned_full = np.empty_like(out_full)

    @pooled
    def _tone_band(band):
        y0, y1, pad_top, pad_bot = band
        a0, a1 = y0 - pad_top, y1 + pad_bot
        toned = apply_pv2012_tone_rgb(
            out_full[a0:a1], merged, ref_long_edge=max(full_h, int(img.shape[1])),
            shadow_mask_lum=None if mask_full is None else mask_full[a0:a1],
        )
        toned_full[y0:y1] = toned[pad_top : pad_top + (y1 - y0)]

    run_bands(_tone_band, bands)
    return toned_full


class PreviewStageCache:
    """
    Per-open-file memoization for live Adjust-panel preview recompute.

    Every slider tick used to rerun the entire WB -> exposure -> denoise ->
    PV2012 tone -> tonemap -> sat/vibrance -> HSL -> detail chain from
    scratch, even when only one late-stage control (e.g. Sharpness) changed
    since the previous tick -- see docs/EDIT_PIPELINE.md Performance
    review #2, the root cause of "sluggish/laggy while dragging". This cache
    chains a cheap key comparison per stage: if a stage's own inputs (plus
    whatever stage feeds it) haven't changed since the last call, its cached
    output is reused and every stage after it in the chain is skipped too.

    Only the interactive preview path (_AdjustPreviewWorker) uses this. Export
    always calls process_linear_edit_buffer / _apply_display_stage directly
    with no cache, so a bug here cannot corrupt a baked export.
    """

    def __init__(self, budget_mb: int = 192) -> None:
        self.lock = threading.RLock()
        self.budget_bytes = max(0, budget_mb) * 1024**2
        self._reset_pending = False
        self.reset(release=False)

    def reset(self, *, release: bool = True) -> None:
        """``release``: also give back the memory that waits for reuse."""
        # The UI can switch photos while a worker still owns the arrays.
        self._reset_pending = True
        if self.lock.acquire(blocking=False):
            try:
                self._reset_pending = False
                self.base_ref = None
                self.base_linear = False  # base_ref can be used as it is
                self.stage_keys: dict[str, tuple] = {}
                self.stage_out: dict[str, np.ndarray] = {}
                self.guide = None
                self.guide_key = None
                self.encode_key = None
                self.encode_src = None
                self.encode_out = None
                self.display_generation = 0
                self.preferred = "tone"
            finally:
                self.lock.release()
            if release:
                release_idle(wait=False)

    def trim(self, pressure=None) -> None:
        """Budget retained intermediates only. Never block the GUI on a render."""
        if not self.lock.acquire(blocking=False):
            return
        try:
            if pressure is None:
                from memory_pressure import pressure_level
                pressure = pressure_level()
            remaining = self.budget_bytes // {"warn": 2, "critical": 4}.get(pressure, 1)
            if self.guide is not None:
                size = sum(a.nbytes for a in self.guide)
                if pressure == "critical" or size > remaining:
                    self.guide = self.guide_key = None
                else:
                    remaining -= size
            # Keep expensive intermediates first. A cached uint8 preview is
            # cheap to rebuild; dropping tone/detail to retain it made every
            # later slider tick recompute those stages.
            kept = {id(self.base_ref)}
            priority = (self.preferred, "tone", "pre_tone", "geom_warp", "pre_geom",
                        "color", "dehaze", "sat_vib", "detail", "grain", "vignette", "tonemap", "geom")
            for name in dict.fromkeys(priority):
                buf = self.stage_out.get(name)
                if buf is None or id(buf) in kept:
                    continue
                if buf.nbytes > remaining:
                    del self.stage_out[name]
                else:
                    kept.add(id(buf))
                    remaining -= buf.nbytes
            if self.encode_out is not None:
                if pressure == "critical" or self.encode_out.nbytes > remaining:
                    self.encode_key = None
                    self.encode_out = None
                else:
                    remaining -= self.encode_out.nbytes
        finally:
            self.lock.release()


# Imported, not re-listed. This used to be a hand-maintained copy of
# raw_transform.TRANSFORM_KEYS and it drifted: AnamorphicRatio was added to the
# geometry stage but never here, so changing the desqueeze ratio did not
# invalidate the cached pre-tone stage. The live preview kept showing the
# previous ratio -- the control looked dead while working correctly on export.
# Importing means any future transform key is covered the moment
# raw_transform declares it.
from raw_transform import TRANSFORM_KEYS as _TRANSFORM_KEYS  # noqa: E402

_PRE_TONE_KEYS = (
    *NEGATIVE_KEYS,
    "Temperature",
    "Tint",
    "Exposure2012",
    "ColorNoiseReduction",
    "LuminanceNoiseReduction",
    "DenoiseMethod",
    "AIDenoiseAmount",
    "DenoiseDetail",
    "_preview_ai_denoise",
    _DB_MASK_KEY,
    _MASK_ACTIVE_INDEX_KEY,
    _DB_MASK_OBJ_KEY,
    _DB_STRENGTH_KEY,
    _HEAL_MASK_KEY,
    _HEAL_MASK_OBJ_KEY,
    _MASK_LAYERS_KEY,
    _MASK_LAYERS_OBJ_KEY,
    # Geometry runs at the head of the pipeline (before WB), so any transform
    # change invalidates pre_tone and everything chained to it.
    *_TRANSFORM_KEYS,
)

# Live-drag (preview_lite) caches WB/exposure before warp so Transform-slider
# ticks only re-run apply_geometry + post-geo local masks — see
# process_linear_edit_buffer_staged. Local masks stay in _PRE_TONE_KEYS_NO_GEO
# so painting still invalidates the pre_geom fingerprint via geo_key.
_PRE_GEOM_WB_KEYS = (*NEGATIVE_KEYS, "Temperature", "Tint", "Exposure2012")
_LOCAL_MASK_KEYS = (
    _DB_MASK_KEY,
    _MASK_ACTIVE_INDEX_KEY,
    _DB_MASK_OBJ_KEY,
    _DB_STRENGTH_KEY,
    _HEAL_MASK_KEY,
    _HEAL_MASK_OBJ_KEY,
    _MASK_LAYERS_KEY,
    _MASK_LAYERS_OBJ_KEY,
)
_PRE_TONE_KEYS_NO_GEO = tuple(k for k in _PRE_TONE_KEYS if k not in _TRANSFORM_KEYS)

# Every key uses_recovery_tone_map() and apply_pv2012_tone_rgb() read, so the
# "tone" stage key alone is enough to detect any change that would flip the
# recovery-vs-PV2012 branch or alter the PV2012 tone result.
_TONE_KEYS = (
    "Contrast2012",
    "Highlights2012",
    "Shadows2012",
    "Whites2012",
    "Blacks2012",
    "ParametricShadows",
    "ParametricDarks",
    "ParametricLights",
    "ParametricHighlights",
    RECOVERY_BASELINE_KEY,
    TONE_CURVE_SERIAL_KEY,
)

def _hsl_color_keys() -> tuple[str, ...]:
    from raw_hsl import HSL_COLOR_NAMES

    return tuple(
        f"{prefix}Adjustment{color}"
        for color in HSL_COLOR_NAMES
        for prefix in ("Hue", "Saturation", "Luminance")
    )


_SAT_VIB_KEYS = ("Saturation", "Vibrance")
_DEHAZE_KEYS = ("Dehaze",)
_VIGNETTE_KEYS = ("PostCropVignetteAmount", "PostCropVignetteMidpoint")
_HSL_KEYS = _hsl_color_keys()
from raw_color_grade import GRADE_KEYS as _GRADE_KEYS, POINT_KEYS as _POINT_KEYS  # noqa: E402
from raw_effects import GRAIN_KEYS as _GRAIN_KEYS  # noqa: E402

_COLOR_STAGE_KEYS = _HSL_KEYS + _POINT_KEYS + _GRADE_KEYS
_COLOR_KEYS = _SAT_VIB_KEYS + _VIGNETTE_KEYS + _DEHAZE_KEYS + _COLOR_STAGE_KEYS

_DETAIL_KEYS = ("Sharpness", "Texture", "Clarity2012", "Defringe")


def _stage_key(merged: dict, keys: tuple) -> tuple:
    parts = []
    for k in keys:
        v = merged.get(k, 0.0)
        if v is None:
            # Missing/blank XMP leftovers: string-ish keys stay "", numeric stay 0.
            parts.append(
                ""
                if k in ("CreativeLUTName", "CreativeLUTWorkingSpace")
                or str(k).endswith("Mask")
                or "Mask" in str(k)
                or "Curve" in str(k)
                else 0.0
            )
            continue
        if hasattr(v, "version") and hasattr(v, "data"):
            # Live DodgeBurnMask or HealMask object: O(1) version fingerprint!
            h, w = v.data.shape[:2]
            parts.append(f"mem:{int(h)}x{int(w)}:v{int(v.version)}")
            continue
        if hasattr(v, "layers") and hasattr(v, "fingerprint"):
            # Live MaskLayerStack: per-layer version/adjustment fingerprint.
            # Without this branch the object fell through to float() -> 0.0,
            # a CONSTANT -- painting a layer or editing its sliders never
            # changed the pre_tone key, so the cached stage was served stale.
            parts.append(v.fingerprint())
            continue
        if isinstance(v, str):
            if v.startswith("mem:"):
                parts.append(v)
            elif len(v) > 256 or str(k).endswith("Mask") or "Mask" in str(k) or k.endswith("Curve") or "Curve" in str(k):
                import hashlib

                parts.append(hashlib.sha1(v.encode("utf-8", errors="replace")).hexdigest())
            else:
                parts.append(v)
            continue
        # Harden against blank leftovers — a TypeError here used to be swallowed
        # by _AdjustPreviewWorker and leave the live preview stuck on the last frame.
        try:
            parts.append(round(float(v), 6))
        except (TypeError, ValueError):
            parts.append(0.0)
    return tuple(parts)


def process_linear_edit_buffer_staged(
    rgb_image: np.ndarray,
    adj: dict[str, float],
    cache: "PreviewStageCache",
    *,
    preview: bool = True,
    chroma_denoise: Optional[bool] = None,
    preview_lite: bool = False,
    settle_fast: bool = False,
) -> np.ndarray:
    """Cached equivalent of process_linear_edit_buffer for the preview path.

    ``preview_lite`` selects the cheaper PV2012 path (live-drag only). Live
    and settle use separate PreviewStageCache instances in main.py, so lite
    tone outputs cannot be reused after a full-quality settle.
    ``settle_fast`` keeps y0 guided filter but skips chroma-damp on settle.
    """
    if rgb_image is None:
        return rgb_image
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})

    with cache.lock:
        if cache._reset_pending or cache.base_ref is not rgb_image:
            cache.reset(release=False)
            cache.base_ref = rgb_image

        preview_ai = (
            not preview_lite
            and float(merged.get("_preview_ai_denoise", 0.0) or 0.0) > 0.5
        )
        if (
            is_default_adjustments(merged)
            and not uses_recovery_tone_map(merged)
            and not preview_ai
        ):
            # Fast path bypasses pre_tone/tone entirely, so it must still
            # stamp a distinct "tone" key -- otherwise a later call landing
            # back on this fast path (or the transition into it) would leave
            # the stale key from the last *real* computation in place, and
            # _apply_display_stage_staged's tonemap stage (keyed only off
            # this metadata, not off buffer identity) would wrongly reuse a
            # tonemap output computed from different pixel data.
            processed = _linear_float_from_buffer(rgb_image)
            cache.stage_keys["tone"] = ("__default_fastpath__",)
            cache.stage_out["tone"] = processed
            return processed

        pre_key = (bool(preview_lite), _stage_key(merged, _PRE_TONE_KEYS))
        tone_key = (pre_key, _stage_key(merged, _TONE_KEYS), bool(preview_lite), bool(settle_fast))
        if cache.stage_keys.get("tone") == tone_key and "tone" in cache.stage_out:
            return cache.stage_out["tone"]
        if cache.stage_keys.get("pre_tone") != pre_key or "pre_tone" not in cache.stage_out:
            # The base does not change, so look for negatives in it only once.
            img = rgb_image if cache.base_linear else _linear_float_from_buffer(rgb_image)
            cache.base_linear = img is rgb_image
            from raw_transform import apply_geometry

            # preview_lite: apply WB/exposure on the uncropped frame once, then
            # warp. Transform-slider ticks then only invalidate the cheap
            # geometry stage. Local masks (D&B / heal / mask layers) always
            # composite AFTER geometry — their buffers are authored in the
            # transformed frame (anamorphic desqueeze included). Pre-warp
            # compositing shifted painted regions during live rotate /
            # perspective / anamorphic drags.
            # Settle / export keep the same geometry-first order.
            if preview_lite:
                pre_geo_key = _stage_key(merged, _PRE_GEOM_WB_KEYS)
                if (
                    cache.stage_keys.get("pre_geom") != pre_geo_key
                    or "pre_geom" not in cache.stage_out
                ):
                    pre = apply_film_negative(img, merged)
                    pre = _apply_wb_tint(pre, merged)
                    exp_val = float(merged.get("Exposure2012", 0.0))
                    if abs(exp_val) > 1e-4:
                        pre = _scaled(pre, 2.0 ** exp_val)
                    # Skip denoise on lite transform path — largest cost after
                    # warp; settle_fast / full path still applies NR.
                    cache.stage_out["pre_geom"] = pre
                    cache.stage_keys["pre_geom"] = pre_geo_key
                warp_key = (pre_geo_key, _stage_key(merged, _TRANSFORM_KEYS))
                if (
                    cache.stage_keys.get("geom_warp") != warp_key
                    or "geom_warp" not in cache.stage_out
                ):
                    cache.stage_out["geom_warp"] = apply_geometry(
                        cache.stage_out["pre_geom"], merged, preview=True
                    )
                    cache.stage_keys["geom_warp"] = warp_key
                mask_key = (warp_key, _stage_key(merged, _LOCAL_MASK_KEYS))
                if (
                    cache.stage_keys.get("geom") != mask_key
                    or "geom" not in cache.stage_out
                ):
                    geom_out = cache.stage_out["geom_warp"]
                    mask = _resolve_db_mask(merged)
                    if mask is not None:
                        from raw_dodge_burn import apply_dodge_burn

                        stops = float(merged.get(_DB_STRENGTH_KEY, _DB_DEFAULT_STRENGTH))
                        geom_out = apply_dodge_burn(geom_out, mask, stops)
                    heal_mask = _resolve_heal_mask(merged)
                    if heal_mask is not None:
                        from raw_spot_heal import apply_spot_heal

                        geom_out = apply_spot_heal(geom_out, heal_mask)
                    mask_stack = _resolve_mask_layers(merged)
                    if mask_stack is not None:
                        geom_out = _apply_mask_layers(
                            geom_out,
                            mask_stack,
                            active_index=_mask_active_index(merged),
                        )
                    cache.stage_out["geom"] = geom_out
                    cache.stage_keys["geom"] = mask_key
                img = cache.stage_out["geom"]
            else:
                img = apply_film_negative(img, merged)
                img = apply_geometry(img, merged, preview=False)
                img = _apply_wb_tint(img, merged)

                exp_val = float(merged.get("Exposure2012", 0.0))
                if abs(exp_val) > 1e-4:
                    # Not in place: with nothing before it to copy, img still IS
                    # the shared edit base, and every Exposure change would
                    # stack on the last one.
                    img = _scaled(img, 2.0 ** exp_val)

                mask = _resolve_db_mask(merged)
                if mask is not None:
                    from raw_dodge_burn import apply_dodge_burn

                    stops = float(merged.get(_DB_STRENGTH_KEY, _DB_DEFAULT_STRENGTH))
                    img = apply_dodge_burn(img, mask, stops)

                heal_mask = _resolve_heal_mask(merged)
                if heal_mask is not None:
                    from raw_spot_heal import apply_spot_heal

                    img = apply_spot_heal(img, heal_mask)

                mask_stack = _resolve_mask_layers(merged)
                if mask_stack is not None:
                    img = _apply_mask_layers(
                        img,
                        mask_stack,
                        active_index=_mask_active_index(merged),
                    )

                do_denoise = chroma_denoise if chroma_denoise is not None else chroma_denoise_enabled()
                nr_amount = float(merged.get("ColorNoiseReduction", 0.0))
                method = int(float(merged.get("DenoiseMethod", 0.0)))
                if nr_amount > 1e-4:
                    img = apply_chroma_denoise(
                        img, strength=min(1.5, nr_amount / 100.0 * 1.25), method=method, preview=preview
                    )
                elif do_denoise and not preview:
                    img = apply_chroma_denoise(img, method=method, preview=False)

                luma_nr_amount = float(merged.get("LuminanceNoiseReduction", 0.0))
                if luma_nr_amount > 1e-4:
                    img = apply_luma_denoise(img, strength=luma_nr_amount / 100.0, method=method, preview=preview)

                preview_ai = (
                    not preview_lite
                    and float(merged.get("_preview_ai_denoise", 0.0) or 0.0) > 0.5
                )
                if preview_ai:
                    img, _applied = _apply_ai_denoise_blend(img, merged, preview=True)

            cache.stage_out["pre_tone"] = img
            cache.stage_keys["pre_tone"] = pre_key
        pre_tone_out = cache.stage_out["pre_tone"]

        # Chained to pre_key: the tone stage's *input* is pre_tone_out, so a
        # change to a pre-tone-only key (e.g. Exposure2012) must invalidate
        # the tone stage too, even though no _TONE_KEYS value moved.
        # preview_lite is part of the key so flipping lite↔full never reuses
        # the other path's tone buffer (belt-and-suspenders vs dual caches).
        if cache.stage_keys.get("tone") != tone_key or "tone" not in cache.stage_out:
            if uses_recovery_tone_map(merged):
                toned = _fast_clip(pre_tone_out, 0.0, None)
            else:
                # A new array without negatives.
                toned = apply_pv2012_tone_rgb(
                    pre_tone_out,
                    merged,
                    preview_lite=bool(preview_lite),
                    settle_fast=bool(settle_fast),
                )
            cache.stage_out["tone"] = toned
            cache.stage_keys["tone"] = tone_key
        return cache.stage_out["tone"]


def _preview_dehaze_guide(img: np.ndarray):
    """``compute_dehaze_guide(img, preview=True)``. ``img`` is display-linear
    without negatives, so it is shrunk directly, without the clipped copy."""
    import cv2
    from raw_effects import compute_dehaze_guide
    from rust_mask_kernels import shrink_area

    h, w = img.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    if scale >= 0.999:
        return compute_dehaze_guide(img, preview=True)
    small = shrink_area(img, (max(8, int(w * scale)), max(8, int(h * scale))))
    if max(small.shape[:2]) > 480:
        return compute_dehaze_guide(img, preview=True)
    guide = compute_dehaze_guide(small, preview=True)
    if guide is None:
        return None
    return cv2.resize(guide[0], (w, h), interpolation=cv2.INTER_LINEAR), guide[1]


def _apply_display_stage_staged(
    img: np.ndarray, merged: dict[str, float], cache: "PreviewStageCache"
) -> np.ndarray:
    """Cached equivalent of _apply_display_stage for the preview path."""
    from raw_detail_enhance import apply_detail_enhancements

    with cache.lock:
        tone_key = cache.stage_keys.get("tone")

        from raw_effects import (VIGNETTE_MIDPOINT_DEFAULT, VIGNETTE_MIDPOINT_KEY,
                                 apply_dehaze, apply_vignette)

        keys = {"tonemap": (tone_key,)}
        previous = "tonemap"
        for name, fields in (("sat_vib", _SAT_VIB_KEYS), ("dehaze", _DEHAZE_KEYS),
                             ("vignette", _VIGNETTE_KEYS), ("color", _COLOR_STAGE_KEYS),
                             ("detail", _DETAIL_KEYS), ("grain", _GRAIN_KEYS)):
            keys[name] = (keys[previous], _stage_key(merged, fields))
            previous = name

        if cache.guide_key != keys["sat_vib"] or not merged.get("Dehaze"):
            cache.guide = cache.guide_key = None

        # Resume at the last valid checkpoint, even if earlier buffers were
        # evicted. Keep the input to the first changed slider for its next tick.
        stages = list(keys)
        start = 0
        for i, name in enumerate(stages):
            if cache.stage_keys.get(name) != keys[name]:
                cache.preferred = stages[i - 1] if i else "pre_tone"
                break
            if name in cache.stage_out:
                start = i + 1
                img = cache.stage_out[name]
        for name in stages[start:]:
            if name == "tonemap":
                img = _tone_map_for_display(img, merged)
            elif name == "sat_vib":
                img = _apply_saturation_vibrance(img, merged)
            elif name == "dehaze":
                value = float(merged.get("Dehaze") or 0)
                if abs(value) > 1e-3:
                    if cache.guide is None:
                        cache.guide = _preview_dehaze_guide(img)
                        cache.guide_key = keys["sat_vib"]
                    img = apply_dehaze(img, value, preview=True, guide=cache.guide)
            elif name == "vignette":
                value = float(merged.get("PostCropVignetteAmount") or 0)
                if abs(value) > 1e-3:
                    mp = merged.get(VIGNETTE_MIDPOINT_KEY)
                    img = apply_vignette(img, value, midpoint=float(
                        VIGNETTE_MIDPOINT_DEFAULT if mp is None else mp))
            elif name == "color":
                img = _apply_color_stage(img, merged)
            elif name == "detail":
                img = apply_detail_enhancements(img, merged)
            else:
                img = _apply_grain_stage(img, merged)
            cache.stage_out[name] = img
            cache.stage_keys[name] = keys[name]
        if start < len(stages):
            # A new display picture, even when it reused the previous buffer.
            cache.display_generation = int(getattr(cache, "display_generation", 0)) + 1
        cache.trim()
        return img


def render_adjust_preview_uint16(
    rgb_image: np.ndarray,
    adj: dict[str, float],
    cache: "PreviewStageCache",
    *,
    preview_lite: bool = False,
    settle_fast: bool = False,
) -> np.ndarray:
    """Same staged Adjust preview as ``render_adjust_preview_uint8``, 16-bit encode."""
    return render_adjust_preview_uint8(
        rgb_image,
        adj,
        cache,
        preview_lite=preview_lite,
        settle_fast=settle_fast,
        output_bps=16,
    )


@pooled
def render_adjust_preview_uint8(
    rgb_image: np.ndarray,
    adj: dict[str, float],
    cache: "PreviewStageCache",
    *,
    preview_lite: bool = False,
    settle_fast: bool = False,
    output_bps: int = 8,
) -> np.ndarray:
    """
    Staged/cached equivalent of process_linear_edit_buffer(preview=True) +
    linear_to_display_uint8, reusing intermediate buffers across calls on the
    same base image when only later-stage adjustment keys changed since the
    previous call. Used exclusively by the interactive Adjust-panel preview
    path (_AdjustPreviewWorker in main.py).

    ``preview_lite=True`` for the downsampled live-drag base only.
    ``settle_fast=True`` for Adjust settle (keeps y0 guide, skips chroma damp);
    export keeps the full PV2012 path.

    Encode must match ``linear_to_display_uint8`` (dcraw BT.709 / ``_gamma_lut8``),
    not IEC sRGB OETF — otherwise staged preview diverges from the uncached
    path and smoke tests (and on-screen parity with settle/export) break.
    """
    from fast_raw_decode import _gamma_lut8
    from raw_lut import apply_pipeline_lut_encoded, apply_pipeline_lut_linear
    from raw_tone_curve import apply_channel_curves_encoded

    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})
    with cache.lock:
        try:
            processed = process_linear_edit_buffer_staged(
                rgb_image, merged, cache, preview=True, preview_lite=preview_lite,
                settle_fast=settle_fast,
            )
            display = _apply_display_stage_staged(processed, merged, cache)
        finally:
            if cache._reset_pending:
                cache.reset()
    display = apply_pipeline_lut_linear(display, merged)
    from raw_lut import LUT_KEYS
    from raw_tone_curve import CHANNEL_CURVE_KEYS
    from camera_match import CAMERA_MATCH_KEY

    encode_key = (
        display.shape,
        str(display.dtype),
        int(getattr(cache, "display_generation", 0)),
        tuple((k, merged.get(k)) for k in LUT_KEYS),
        tuple((k, merged.get(k)) for k in CHANNEL_CURVE_KEYS),
        merged.get(CAMERA_MATCH_KEY),
        bool(preview_lite),
        bool(settle_fast),
        int(output_bps),
    )
    # The buffer itself, not its id(): once trim() drops the final stage, the
    # next render can land at the same address. The generation changes whenever
    # the display stage writes a new picture, including an in-place rewrite.
    with cache.lock:
        if (
            cache.encode_key == encode_key
            and cache.encode_src is not None
            and cache.encode_src() is display
            and cache.encode_out is not None
            and not cache._reset_pending
        ):
            return cache.encode_out
    # Copy before encode: display may be a live cache buffer; returning a view
    # into stage_out would let the next worker tick mutate pixels already
    # queued for the UI thread's QPixmap conversion.
    encoded = None
    peak = 65535.0 if int(output_bps) >= 16 else 255.0
    if int(output_bps) >= 16:
        encoded = _encode_uint16_srgb_banded(display)
    else:
        try:
            from rawviewer_core_bridge import rust_encode_bt709_u8

            encoded = rust_encode_bt709_u8(display, _gamma_lut8())
        except Exception as exc:
            logger.warning("Rust preview encode failed; using the NumPy path: %s", exc)
            encoded = None
        if encoded is None:
            idx = _quantize_linear16(display)
            encoded = np.ascontiguousarray(_gamma_lut8()[idx])
    encoded = apply_pipeline_lut_encoded(encoded, merged, peak)
    encoded = apply_channel_curves_encoded(encoded, merged, peak)
    with cache.lock:
        if not cache._reset_pending:
            cache.encode_key = encode_key
            cache.encode_src = weakref.ref(display)
            cache.encode_out = encoded
    return encoded


def _apply_display_color_adjustments(
    display_linear: np.ndarray,
    merged: dict[str, float],
    *,
    preview: bool = False,
    y_range: tuple[int, int] | None = None,
    total_h: int | None = None,
    dehaze_guide: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Saturation / vibrance / vignette / dehaze in display-linear space.

    Creative LUT is applied later via ``apply_pipeline_lut_*`` (Rec.709 after
    gamma encode by default; Linear keeps the pre-encode path).
    """
    from raw_effects import (
        VIGNETTE_MIDPOINT_DEFAULT,
        VIGNETTE_MIDPOINT_KEY,
        apply_dehaze,
        apply_vignette,
    )

    out = _apply_saturation_vibrance(display_linear, merged)
    dehaze = float(merged.get("Dehaze", 0.0) or 0.0)
    if abs(dehaze) > 1e-3:
        out = apply_dehaze(out, dehaze, preview=preview, guide=dehaze_guide)
    vignette = float(merged.get("PostCropVignetteAmount", 0.0) or 0.0)
    if abs(vignette) > 1e-3:
        raw_mp = merged.get(VIGNETTE_MIDPOINT_KEY, VIGNETTE_MIDPOINT_DEFAULT)
        midpoint = float(VIGNETTE_MIDPOINT_DEFAULT if raw_mp is None else raw_mp)
        out = apply_vignette(out, vignette, midpoint=midpoint, y_range=y_range, total_h=total_h)
    return out


_dither_tile_cache: Optional[np.ndarray] = None


def _dither_tile() -> np.ndarray:
    """512x512 triangular-PDF dither tile in [-1, 1), built once, deterministic."""
    global _dither_tile_cache
    if _dither_tile_cache is None:
        rng = np.random.default_rng(0xD17E)
        _dither_tile_cache = (
            rng.random((512, 512), dtype=np.float32)
            - rng.random((512, 512), dtype=np.float32)
        )
    return _dither_tile_cache


_dither_tile_256_cache: Optional[tuple[np.ndarray, np.ndarray]] = None


def _dither_tile_256() -> np.ndarray:
    """``_dither_tile() * 256`` (exact: power-of-two scale).

    Keyed on the identity of ``_dither_tile()``'s result rather than cached
    outright, so anything that swaps the base tile (t_tone_engine disables
    dither by patching ``_dither_tile``) is honoured.
    """
    global _dither_tile_256_cache
    base = _dither_tile()
    cached = _dither_tile_256_cache
    if cached is None or cached[0] is not base:
        cached = (base, base * np.float32(256.0))
        _dither_tile_256_cache = cached
    return cached[1]


def _quantize_linear16(display: np.ndarray) -> np.ndarray:
    """``clip(display * 65535 + 0.5, 0, 65535) -> uint16`` with one temporary.

    Bit-identical to the expression form, which allocated a fresh full-frame
    float buffer for each of the multiply, add and clip.
    """
    if display.dtype != np.float32:
        return np.clip(display * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    t = display * np.float32(65535.0)
    t += np.float32(0.5)
    np.clip(t, 0.0, 65535.0, out=t)
    return t.astype(np.uint16)


def _encode_dithered_uint8_rows(display: np.ndarray, row0: int) -> np.ndarray:
    """Dithered 8-bit encode of rows [row0, row0 + h) of the full frame.

    The dither pattern is indexed by absolute row/column, so any row split
    produces the same bytes as a single full-frame pass.
    """
    from fast_raw_decode import gamma_curve16

    idx = _quantize_linear16(display)
    h, w = idx.shape[0], idx.shape[1]
    tile = _dither_tile_256()
    th, tw = tile.shape
    rows = np.arange(row0, row0 + h) % th
    plane = np.tile(tile, (1, -(-w // tw)))[rows, :w]
    enc16 = gamma_curve16()[idx].astype(np.float32)
    enc16 += plane[..., None]
    np.clip(enc16, 0.0, 65535.0, out=enc16)
    # >> 8 (truncation) matches dcraw's write_ppm and _gamma_lut8 exactly,
    # so a zero-dither pixel encodes bit-identically to the undithered path.
    return (enc16.astype(np.uint16) >> 8).astype(np.uint8)


def _encode_dithered_uint8(display: np.ndarray) -> np.ndarray:
    """Encode + TPDF dither (hybrid Rust core when built, else Python pixel pool)."""
    try:
        from fast_raw_decode import gamma_curve16
        from rawviewer_core_bridge import rust_encode_dithered_u8

        out = rust_encode_dithered_u8(display, gamma_curve16(), _dither_tile_256())
        if out is not None:
            return out
    except Exception as exc:
        logger.warning("Rust dithered encode failed; using the Python path: %s", exc)
    n_workers = _linear_pipeline_worker_count(display.shape[0])
    if n_workers <= 1:
        return _encode_dithered_uint8_rows(display, 0)
    from raw_adjustments import band_ranges, banded_executor

    bands = band_ranges(display.shape[0], n_workers)
    parts = list(
        banded_executor().map(
            lambda b: _encode_dithered_uint8_rows(display[b[0] : b[1]], b[0]), bands
        )
    )
    return np.concatenate(parts, axis=0)


@pooled
def linear_to_display_uint8(img: np.ndarray, adj: dict[str, float] | None = None) -> np.ndarray:
    # dcraw BT.709 encode, NOT the IEC sRGB OETF: browse renders encode with
    # this exact curve, and the two differ most in the toe (12.92x vs 4.5x
    # linear slope) -- the sRGB encode lifted the deepest shadows ~3x over
    # the browse render, surfacing sensor noise ("grainy" report). One curve
    # everywhere = editor default is pixel-comparable with browse.
    from raw_lut import apply_pipeline_lut_encoded, apply_pipeline_lut_linear
    from raw_tone_curve import apply_channel_curves_encoded

    merged = dict(adj or {})
    n_workers = _linear_pipeline_worker_count(img.shape[0])
    if not uses_recovery_tone_map(merged) and n_workers > 1:
        display = _apply_display_stage_banded(img, merged, n_workers)
    else:
        display = _apply_display_stage(img, merged)
    display = apply_pipeline_lut_linear(display, merged)

    # TPDF dither (±1 LSB of the 8-bit output) applied in ENCODED space,
    # immediately before the 8-bit quantization it exists to smooth.
    # Denoised smooth gradients otherwise posterize into visible banding on
    # 8-bit export -- the sensor noise that used to dither them for free is
    # gone. Deterministic tiled pattern (no per-call RNG state, no
    # full-frame random buffer) so exports stay byte-reproducible.
    #
    # This used to add +/-1/255 to the LINEAR buffer instead. The BT.709
    # toe has a 4.5x slope, so near black that perturbation came out as
    # +/-4-5 output codes rather than +/-1: deep shadows were visibly
    # noisy, a black frame quantized to 1 instead of 0, and a ramp lost
    # monotonicity. Dithering after the encode makes "1 LSB" mean one LSB
    # at every brightness, which is the whole point of dithering.
    # 256 units of the 16-bit encoded curve == 1 LSB of the 8-bit output.
    encoded = _encode_dithered_uint8(display)

    encoded = apply_pipeline_lut_encoded(encoded, merged, 255.0)
    return apply_channel_curves_encoded(encoded, merged, 255.0)


def _apply_display_stage_banded(
    img: np.ndarray, merged: dict[str, float], n_workers: int
) -> np.ndarray:
    """Row-band parallel version of _apply_display_stage (tone map, sat/vib,
    HSL, detail-enhance). Only called for the clip tone-map path (the
    recovery path downsamples the whole image via cv2.resize and isn't
    row-independent). Reuses raw_adjustments._BAND_PAD_PX -- same blur radii,
    same padding math as _apply_adjustments_to_srgb_banded.
    """
    from raw_adjustments import _BAND_PAD_PX, band_ranges, run_bands
    from raw_effects import DEHAZE_KEY, compute_dehaze_guide

    dehaze_full_guide = None
    if abs(float(merged.get(DEHAZE_KEY, 0.0) or 0.0)) > 1e-3:
        # Compute the downsampled dark-channel guide once on the full frame so
        # every band slices t[y0:y1] without disabling display banding.
        guide_src = _tone_map_for_display(img, merged)
        if abs(float(merged.get("Saturation", 0.0) or 0.0)) > 1e-4 or abs(
            float(merged.get("Vibrance", 0.0) or 0.0)
        ) > 1e-4:
            # Downsample first before sat/vib so the guide stays < 5 ms.
            import cv2 as _cv2

            _h, _w = guide_src.shape[:2]
            _sc = min(1.0, 720.0 / float(max(_h, _w)))
            if _sc < 0.999:
                _sm = _cv2.resize(
                    guide_src,
                    (max(8, int(_w * _sc)), max(8, int(_h * _sc))),
                    interpolation=_cv2.INTER_AREA,
                )
                _sm = _apply_saturation_vibrance(_sm, merged)
                _g = compute_dehaze_guide(_sm, preview=False)
                if _g is not None:
                    _t_up = _cv2.resize(_g[0], (_w, _h), interpolation=_cv2.INTER_LINEAR)
                    dehaze_full_guide = (np.ascontiguousarray(_t_up, dtype=np.float32), _g[1])
            else:
                dehaze_full_guide = compute_dehaze_guide(
                    _apply_saturation_vibrance(guide_src, merged), preview=False
                )
        else:
            dehaze_full_guide = compute_dehaze_guide(guide_src, preview=False)

    total_h = img.shape[0]
    bands = band_ranges(total_h, n_workers, pad_px=_BAND_PAD_PX)
    out_full = np.empty_like(img, dtype=np.float32)

    @pooled
    def _process_band(band):
        y0, y1, pad_top, pad_bot = band
        a0, a1 = y0 - pad_top, y1 + pad_bot
        src = img[a0:a1].copy()
        band_guide = (
            None
            if dehaze_full_guide is None
            else (dehaze_full_guide[0][a0:a1], dehaze_full_guide[1])
        )
        out = _apply_display_stage(
            src, merged, y_range=(a0, a1), total_h=total_h, dehaze_guide=band_guide,
        )
        out_full[y0:y1] = out[pad_top : pad_top + (y1 - y0)]

    run_bands(_process_band, bands)
    return out_full


def _encode_uint16_srgb_banded(display: np.ndarray) -> np.ndarray:
    """Quantize display-linear float32 -> 16-bit BT.709 (Rust core or Python pool)."""
    from fast_raw_decode import gamma_curve16

    curve = gamma_curve16()
    try:
        from rawviewer_core_bridge import rust_encode_bt709_u16

        out = rust_encode_bt709_u16(display, curve)
        if out is not None:
            return out
    except Exception as exc:
        logger.warning("Rust 16-bit encode failed; using the Python path: %s", exc)
    n_workers = _linear_pipeline_worker_count(display.shape[0])
    if n_workers <= 1:
        return curve[_quantize_linear16(display)]
    from raw_adjustments import band_ranges, banded_executor

    bands = band_ranges(display.shape[0], n_workers)
    parts = list(
        banded_executor().map(
            lambda b: curve[_quantize_linear16(display[b[0] : b[1]])], bands
        )
    )
    return np.concatenate(parts, axis=0)


@pooled
def linear_to_export_uint16_srgb(img: np.ndarray, adj: dict[str, float] | None = None) -> np.ndarray:
    """Display-referred 16-bit export, same dcraw BT.709 curve as display.

    (Name kept for call-site stability; the output is the app's standard
    BT.709-encoded rendering, tagged/treated as sRGB exactly like every
    LibRaw/dcraw-derived pipeline does.)
    """
    from raw_lut import apply_pipeline_lut_encoded, apply_pipeline_lut_linear
    from raw_tone_curve import apply_channel_curves_encoded

    merged = dict(adj or {})
    n_workers = _linear_pipeline_worker_count(img.shape[0])
    if not uses_recovery_tone_map(merged) and n_workers > 1:
        display = _apply_display_stage_banded(img, merged, n_workers)
    else:
        display = _apply_display_stage(img, merged)
    display = apply_pipeline_lut_linear(display, merged)
    encoded = _encode_uint16_srgb_banded(display)
    encoded = apply_pipeline_lut_encoded(encoded, merged, 65535.0)
    return apply_channel_curves_encoded(encoded, merged, 65535.0)


def _ensure_parent_dir(output_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _chroma_denoise_for_export(adj: dict[str, float]) -> bool:
    return float((adj or {}).get("ColorNoiseReduction", 0.0)) > 0 or chroma_denoise_enabled()


def _process_for_export(
    rgb_linear: np.ndarray,
    adj: dict[str, float],
    *,
    use_ai_denoise: bool = False,
    use_ai_upscale: bool = False,
    ai_upscale_strength: Optional[float] = None,
    cancel_check=None,
    progress_cb=None,
) -> np.ndarray:
    processed = process_linear_edit_buffer(
        rgb_linear,
        adj,
        preview=False,
        chroma_denoise=_chroma_denoise_for_export(adj),
        use_ai_denoise=use_ai_denoise,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
    )
    if use_ai_upscale:
        processed = _apply_ai_upscale(
            processed,
            cancel_check=cancel_check,
            progress_cb=progress_cb,
            strength=ai_upscale_strength,
        )
    return processed


def _apply_ai_upscale(
    img: np.ndarray,
    *,
    cancel_check=None,
    progress_cb=None,
    strength: Optional[float] = None,
) -> np.ndarray:
    """Real-ESRGAN x2, applied last so every earlier stage runs at native res.

    Returns the input unchanged if the model is missing or the run fails: an
    export that silently comes out at 1x is a far better outcome than an
    export that dies at the final stage after minutes of work. The log line
    is the record that it happened.
    """
    from onnx_realesrgan import RealESRGANONNX, realesrgan_model_available, realesrgan_model_path

    if os.environ.get("RAWVIEWER_EXPORT_REALESRGAN_ONNX", "1") != "1":
        logger.info("[UPSCALE] AI upscale disabled via RAWVIEWER_EXPORT_REALESRGAN_ONNX=0")
        return img
    if not realesrgan_model_available():
        logger.warning(
            "[UPSCALE] Upscale model not found at %s -- exporting at native resolution",
            realesrgan_model_path(),
        )
        return img

    h, w = img.shape[:2]
    logger.info("[UPSCALE] Real-ESRGAN x2: %dx%d -> %dx%d", w, h, w * 2, h * 2)

    def _upscale_progress(frac: float) -> None:
        if progress_cb is None:
            return
        # Same two-arity dance the tonemap/encode stages use -- some callers
        # supply a plain single-argument callback.
        try:
            progress_cb(frac, "upscale")
        except TypeError:
            progress_cb(frac)

    if strength is None:
        try:
            eff_strength = float(os.environ.get("RAWVIEWER_AI_UPSCALE_STRENGTH", "1.0"))
        except ValueError:
            eff_strength = 1.0
    else:
        eff_strength = max(0.0, min(1.0, float(strength)))

    try:
        return RealESRGANONNX().process(
            img,
            progress_callback=_upscale_progress,
            cancel_check=cancel_check,
            strength=eff_strength,
        )
    except ExportCancelled:
        raise
    except Exception:
        logger.warning("[UPSCALE] AI upscale failed -- exporting at native resolution", exc_info=True)
        return img


def _xmp_extratags(embed_xmp_path: Optional[str], *, strip_gps: bool = False) -> list:
    if not embed_xmp_path or not os.path.isfile(embed_xmp_path):
        return []
    with open(embed_xmp_path, "rb") as f:
        xmp_bytes = f.read()
    if strip_gps:
        try:
            from export_options import strip_gps_from_xmp_text

            xmp_bytes = strip_gps_from_xmp_text(xmp_bytes.decode("utf-8", errors="replace")).encode("utf-8")
        except Exception:
            logger.warning("Could not strip GPS from export XMP", exc_info=True)
            raise
    return [(700, "B", len(xmp_bytes), xmp_bytes, False)]


def _set_ppi(exif, ppi: int) -> None:
    exif[0x011A] = exif[0x011B] = float(ppi)  # XResolution, YResolution
    exif[0x0128] = 2  # per inch


def _export_exif_bytes(
    source_path: str, *, strip_gps: bool, copy_metadata: bool, ppi: int = 0
) -> bytes | None:
    if not copy_metadata:
        return None
    try:
        from export_options import _read_source_exif, strip_gps_from_pil_exif

        exif = _read_source_exif(source_path)
        if exif is None:
            return None
        exif.pop(0x0112, None)  # Orientation: the exported photo is upright already
        # The source's own size: wrong after turning, cropping or upscaling.
        for tag in (0x0100, 0x0101):  # ImageWidth, ImageLength
            exif.pop(tag, None)
        for tag in (0xA002, 0xA003):  # PixelXDimension, PixelYDimension
            exif.get_ifd(0x8769).pop(tag, None)
        # Exports are sRGB, whatever the source was: ColorSpace says so, and
        # the "Adobe RGB" mark (Interoperability) goes.
        photo = exif.get_ifd(0x8769)
        if 0xA001 in photo:
            photo[0xA001] = 1
        photo.pop(0xA005, None)
        if strip_gps:
            strip_gps_from_pil_exif(exif)
        if ppi:
            _set_ppi(exif, ppi)
        data = exif.tobytes() if hasattr(exif, "tobytes") else None
        return data or None
    except Exception:
        logger.warning("Could not read export EXIF from %s", source_path, exc_info=True)
        return None


def _watermark_uint8(
    rgb_u8,
    watermark_text: str = "",
    watermark_signature: str = "",
    watermark_font: str = "",
    watermark_corner: str = "",
):
    from export_options import apply_export_watermark_rgb

    return apply_export_watermark_rgb(
        rgb_u8,
        remark=watermark_text or "",
        signature=watermark_signature or "",
        font_id=watermark_font or "",
        corner=watermark_corner or "",
    )


# Tags about the source file's own pixels, not the baked photo's.
_SOURCE_ONLY_EXIF = frozenset({
    "Exif.Image.Orientation",
    "Exif.Image.ImageWidth",
    "Exif.Image.ImageLength",
    "Exif.Image.BitsPerSample",
    "Exif.Image.Compression",
    "Exif.Image.PhotometricInterpretation",
    "Exif.Image.SamplesPerPixel",
    "Exif.Image.StripOffsets",
    "Exif.Image.StripByteCounts",
    "Exif.Image.RowsPerStrip",
    "Exif.Image.TileOffsets",
    "Exif.Image.TileByteCounts",
    "Exif.Photo.PixelXDimension",
    "Exif.Photo.PixelYDimension",
    "Exif.Image.MakerNote",
    "Exif.Photo.MakerNote",
    "Exif.Image.JPEGInterchangeFormat",
    "Exif.Image.JPEGInterchangeFormatLength",
})

# What a JPEG or WebP keeps of a RAW's main tags. The rest describes the RAW file.
_CAMERA_EXIF = frozenset({
    "Exif.Image.Make",
    "Exif.Image.Model",
    "Exif.Image.DateTime",
    "Exif.Image.Artist",
    "Exif.Image.Copyright",
    "Exif.Image.ImageDescription",
})


def _copy_source_exif(
    source_path: str, output_path: str, *, strip_gps: bool, camera_only: bool = False,
    keep_ppi: bool = False,
) -> None:
    """Copy the source's EXIF into an exported photo.

    ``camera_only`` keeps camera, exposure, lens and place; a JPEG has room for
    64 KB of EXIF, and the export is sRGB whatever the camera was set to.
    ``keep_ppi``: the pixel density in the exported photo was chosen by the user.
    """
    if not source_path or not os.path.isfile(source_path):
        return
    try:
        from metadata_backend import exiv2_image, has_metadata_engine

        if not has_metadata_engine():
            logger.warning("Could not copy EXIF from %s: metadata library unavailable", source_path)
            return

        with exiv2_image(source_path) as src_meta:
            exif = src_meta.read_exif() or {}
        keep = {}
        for key, value in exif.items():
            key = str(key)
            if key in _SOURCE_ONLY_EXIF or "Thumbnail" in key or key.endswith(".MakerNote"):
                continue
            if strip_gps and key.startswith("Exif.GPSInfo."):
                continue
            if keep_ppi and key.startswith("Exif.Image.") and "Resolution" in key:
                continue
            # The export is sRGB; "Interoperability" is how cameras mark Adobe RGB.
            if key.startswith("Exif.Iop.") or key == "Exif.Photo.InteroperabilityTag":
                continue
            if key == "Exif.Photo.ColorSpace":
                value = "1"
            if camera_only and (
                not (key in _CAMERA_EXIF or key.startswith(("Exif.Photo.", "Exif.GPSInfo.")))
                or key == "Exif.Photo.ColorSpace"
                or len(str(value)) >= 512
            ):
                continue
            keep[key] = value
        if keep:
            with exiv2_image(output_path, write=True) as dst_meta:
                dst_meta.modify_exif(keep)
    except Exception:
        logger.warning("Could not copy EXIF from %s to %s", source_path, output_path, exc_info=True)
        raise


def _write_16bit_rgb_tiff(
    output_path: str,
    rgb_uint16: np.ndarray,
    *,
    embed_xmp_path: Optional[str] = None,
    strip_gps: bool = False,
    ppi: int = 0,
) -> None:
    """
    Write a genuine 16-bit-per-channel, 3-sample RGB TIFF via ``tifffile``.

    Pillow's ``"RGB"`` mode is defined as 8-bit-per-channel -- there is no
    Pillow mode for 16-bit 3-channel data, so ``Image.fromarray(arr,
    mode="RGB")`` with a uint16 array has no valid type-lookup entry. On
    Pillow >=~10 (this project pins ">=10.0.0" with no upper bound) that
    raises outright; workarounds via ``Image.frombuffer`` with a "RGB;16*"
    raw mode "succeed" but silently discard the low byte, since the
    underlying storage is 8-bit regardless. Both are unacceptable for a
    "16-bit TIFF" export, so this path bypasses Pillow's Image model
    entirely for 16-bit RGB. ``compression="deflate"`` (not the previous
    LZW) needs no extra codec package; ``lzw`` requires ``imagecodecs``,
    which isn't a project dependency.
    """
    import tifffile

    from color_profiles import srgb_icc

    extratags = _xmp_extratags(embed_xmp_path, strip_gps=strip_gps)
    _ensure_parent_dir(output_path)
    tifffile.imwrite(
        output_path,
        rgb_uint16,
        photometric="rgb",
        compression="deflate",
        iccprofile=srgb_icc(),
        extratags=extratags or None,
        **({"resolution": (ppi, ppi), "resolutionunit": "INCH"} if ppi else {}),
    )


def turn_clockwise(rgb: np.ndarray, degrees: int) -> np.ndarray:
    """The picture turned by the user's rotation (0, 90, 180 or 270)."""
    orientation = {90: 6, 180: 3, 270: 8}.get(int(degrees or 0) % 360)
    if orientation is None:
        return rgb
    from common_image_loader import _turned

    return _turned(rgb, orientation)


_SHARPEN_AMOUNTS = {"off": 0.0, "standard": 0.35, "strong": 0.8}


def _finished_pixels(
    processed: np.ndarray, adj: dict, rotate_degrees: int, resize, output_sharpen: str, deep: bool = False
) -> np.ndarray:
    """The edited photo turned and in its final size: 8-bit, or 16-bit if ``deep``.

    ``output_sharpen`` "auto" sharpens the photos that get smaller.
    """
    from export_options import export_size

    size = processed.shape[1::-1]
    if int(rotate_degrees or 0) % 180:
        size = size[::-1]
    target = export_size(*size, resize)
    if output_sharpen == "auto":
        output_sharpen = "off" if target == size else "standard"
    amount = _SHARPEN_AMOUNTS[output_sharpen or "off"]
    if target == size and not amount:
        encode = linear_to_export_uint16_srgb if deep else linear_to_display_uint8
        return turn_clockwise(encode(processed, adj), rotate_degrees)
    out = turn_clockwise(linear_to_export_uint16_srgb(processed, adj), rotate_degrees)
    if target != size:
        out = _make_smaller(out, target)
    return _sharpen_and_store(out, amount, deep)


def _make_smaller(encoded: np.ndarray, size: tuple) -> np.ndarray:
    """16-bit RGB in fewer pixels, averaged as light so that fine bright detail
    keeps its brightness."""
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    from PIL import Image

    from fast_raw_decode import gamma_curve16
    from unified_image_processor import _encoded_uint16_to_linear

    filters = (Image.Resampling.LANCZOS, Image.Resampling.HAMMING)
    out = np.empty((size[1], size[0], 3), np.uint16)
    with ThreadPoolExecutor(2) as pool:
        for c in range(3):
            light = Image.fromarray(_encoded_uint16_to_linear(encoded[..., c]))
            sharp, soft = pool.map(
                lambda f: np.asarray(light.resize(size, f, reducing_gap=3.0)), filters
            )
            # Lanczos keeps the most detail but draws a dark line along bright
            # edges: hold it within what the plain average has nearby.
            near = np.ones((3, 3), np.uint8)
            sharp = np.clip(sharp, cv2.erode(soft, near), cv2.dilate(soft, near))
            out[..., c] = gamma_curve16()[_quantize_linear16(sharp)]
    return out


def _sharpen_and_store(encoded: np.ndarray, amount: float, deep: bool) -> np.ndarray:
    """Sharpen the brightness of 16-bit RGB for its final size; 8-bit unless ``deep``."""
    import cv2

    edges = 0.0
    if amount:
        luma = cv2.cvtColor(encoded, cv2.COLOR_RGB2GRAY).astype(np.float32)
        edges = (luma - cv2.GaussianBlur(luma, (0, 0), 0.8)) * np.float32(amount)
    elif deep:
        return encoded
    h, w = encoded.shape[:2]
    if not deep:
        # As _encode_dithered_uint8_rows: smooth skies stay smooth in 8 bits.
        tile = _dither_tile_256()
        rows = tile[np.arange(h) % tile.shape[0]]
        edges = edges + rows[:, np.arange(w) % tile.shape[1]]
    out = np.empty(encoded.shape, np.uint16 if deep else np.uint8)
    for c in range(3):
        plane = np.clip(encoded[..., c] + edges, 0.0, 65535.0)
        out[..., c] = plane + 0.5 if deep else plane.astype(np.uint16) >> 8
    return out


def export_adjusted_tiff16(
    rgb_linear: np.ndarray,
    adj: dict[str, float],
    output_path: str,
    *,
    embed_xmp_path: Optional[str] = None,
    use_ai_denoise: bool = False,
    use_ai_upscale: bool = False,
    ai_upscale_strength: Optional[float] = None,
    cancel_check=None,
    progress_cb=None,
    strip_gps: bool = True,
    watermark_text: str = "",
    watermark_signature: str = "",
    watermark_font: str = "",
    watermark_corner: str = "",
    source_path: str = "",
    copy_metadata: bool = True,
    rotate_degrees: int = 0,
    resize: Optional[tuple] = None,
    output_sharpen: str = "off",
    ppi: int = 0,
) -> None:
    """Bake adjustments to 16-bit sRGB TIFF; optionally embed XMP packet."""
    processed = _process_for_export(
        rgb_linear, adj, use_ai_denoise=use_ai_denoise, use_ai_upscale=use_ai_upscale,
        ai_upscale_strength=ai_upscale_strength,
        cancel_check=cancel_check, progress_cb=progress_cb,
    )
    if progress_cb is not None:
        try:
            progress_cb(0.5, "tonemap")
        except TypeError:
            progress_cb(0.85)
    out = _finished_pixels(processed, adj, rotate_degrees, resize, output_sharpen, deep=True)
    if watermark_text or watermark_signature:
        # Apply watermark onto a uint8 preview of the image and transfer
        # only the modified watermark pixels into uint16 so 16-bit
        # precision is preserved everywhere outside the watermark stamp.
        # A failure must fail the export: a TIFF without the requested mark
        # is not the file the user asked to write.
        u8_base = (out >> 8).astype(np.uint8)
        u8_wm = _watermark_uint8(
            u8_base,
            watermark_text=watermark_text,
            watermark_signature=watermark_signature,
            watermark_font=watermark_font,
            watermark_corner=watermark_corner,
        )
        changed = np.any(u8_wm != u8_base, axis=-1)
        if np.any(changed):
            out = out.copy()
            out[changed] = u8_wm[changed].astype(np.uint16) * np.uint16(257)
    if progress_cb is not None:
        try:
            progress_cb(0.5, "encode")
        except TypeError:
            progress_cb(0.95)
    _write_16bit_rgb_tiff(
        output_path, out, embed_xmp_path=embed_xmp_path, strip_gps=strip_gps, ppi=ppi
    )
    if copy_metadata:
        _copy_source_exif(source_path, output_path, strip_gps=strip_gps, keep_ppi=bool(ppi))
        _copy_photo_info(source_path, output_path)


def _copy_photo_info(source_path: str, output_path: str) -> None:
    """Title, caption, creator, copyright and corrected time from the sidecar."""
    if not source_path:
        return
    try:
        from photo_info import info_for_export, write_info_to_export

        write_info_to_export(output_path, info_for_export(source_path))
    except Exception:
        logger.warning("Photo information not written to %s", output_path, exc_info=True)


def _save_with_metadata(
    im, output_path: str, save_kw: dict, source_path: str, *, strip_gps: bool,
    copy_metadata: bool, ppi: int, max_bytes: int, cancel_check,
) -> None:
    """Write a JPEG or WebP with the source's EXIF.

    ``max_bytes``: lower the quality as far as needed for the file to fit.
    """
    from PIL import Image

    exif_bytes = _export_exif_bytes(
        source_path, strip_gps=strip_gps, copy_metadata=copy_metadata, ppi=ppi
    )
    from_raw = copy_metadata and not exif_bytes  # Pillow cannot open most RAW files
    if ppi:
        save_kw["dpi"] = (ppi, ppi)
        if not exif_bytes:  # the only place for it in a WebP
            exif = Image.Exif()
            _set_ppi(exif, ppi)
            exif_bytes = exif.tobytes()
    if exif_bytes:
        save_kw["exif"] = exif_bytes

    def add_metadata() -> None:
        if from_raw:
            _copy_source_exif(
                source_path, output_path, strip_gps=strip_gps, camera_only=True, keep_ppi=bool(ppi)
            )
        if copy_metadata:
            _copy_photo_info(source_path, output_path)

    if not max_bytes:
        im.save(output_path, **save_kw)
        add_metadata()
        return
    room = max_bytes
    for _ in range(3):
        data = _encode_to_fit(im, save_kw, room, cancel_check)
        with open(output_path, "wb") as fh:
            fh.write(data)
        add_metadata()
        size = os.path.getsize(output_path)
        if size <= max_bytes:
            return
        room = max_bytes - (size - len(data))  # leave space for what was added
    raise RuntimeError(_TOO_BIG)


_TOO_BIG = "The photo does not fit in this file size. Choose a smaller size in pixels or a larger limit."
_LOWEST_QUALITY = 10  # below this a photo falls apart into blocks


def _encode_to_fit(im, save_kw: dict, max_bytes: int, cancel_check) -> bytes:
    """The file with the highest quality, up to the chosen one, within ``max_bytes``."""
    import io

    def encode(quality: int) -> bytes:
        if cancel_check is not None and cancel_check():
            raise ExportCancelled()
        buf = io.BytesIO()
        im.save(buf, **{**save_kw, "quality": quality})
        return buf.getvalue()

    high = save_kw["quality"]
    best = encode(high)
    if len(best) <= max_bytes:
        return best
    best, low = None, min(_LOWEST_QUALITY, high)
    while low < high:  # ``high`` itself is known to be too big
        middle = (low + high) // 2
        data = encode(middle)
        if len(data) <= max_bytes:
            best, low = data, middle + 1
        else:
            high = middle
    if best is None:
        raise RuntimeError(_TOO_BIG)
    return best


def export_adjusted_jpeg(
    rgb_linear: np.ndarray,
    adj: dict[str, float],
    output_path: str,
    *,
    quality: int = 92,
    max_bytes: int = 0,
    use_ai_denoise: bool = False,
    use_ai_upscale: bool = False,
    ai_upscale_strength: Optional[float] = None,
    cancel_check=None,
    progress_cb=None,
    strip_gps: bool = True,
    watermark_text: str = "",
    watermark_signature: str = "",
    watermark_font: str = "",
    watermark_corner: str = "",
    source_path: str = "",
    copy_metadata: bool = True,
    rotate_degrees: int = 0,
    resize: Optional[tuple] = None,
    output_sharpen: str = "off",
    ppi: int = 0,
) -> None:
    """Bake adjustments to 8-bit JPEG."""
    processed = _process_for_export(
        rgb_linear, adj, use_ai_denoise=use_ai_denoise, use_ai_upscale=use_ai_upscale,
        ai_upscale_strength=ai_upscale_strength,
        cancel_check=cancel_check, progress_cb=progress_cb,
    )
    if progress_cb is not None:
        try:
            progress_cb(0.5, "tonemap")
        except TypeError:
            progress_cb(0.85)
    out = _finished_pixels(processed, adj, rotate_degrees, resize, output_sharpen)
    out = _watermark_uint8(
        out, watermark_text, watermark_signature, watermark_font, watermark_corner
    )
    from PIL import Image

    from color_profiles import srgb_icc

    im = Image.fromarray(out, mode="RGB")
    _ensure_parent_dir(output_path)
    if progress_cb is not None:
        try:
            progress_cb(0.5, "encode")
        except TypeError:
            progress_cb(0.95)
    save_kw: dict = {
        "format": "JPEG",
        "quality": max(1, min(100, int(quality))),
        "subsampling": 0,
        "icc_profile": srgb_icc(),
    }
    _save_with_metadata(
        im, output_path, save_kw, source_path, strip_gps=strip_gps,
        copy_metadata=copy_metadata, ppi=ppi, max_bytes=max_bytes, cancel_check=cancel_check,
    )


def export_adjusted_webp(
    rgb_linear: np.ndarray,
    adj: dict[str, float],
    output_path: str,
    *,
    quality: int = 95,
    max_bytes: int = 0,
    use_ai_denoise: bool = False,
    use_ai_upscale: bool = False,
    ai_upscale_strength: Optional[float] = None,
    cancel_check=None,
    progress_cb=None,
    strip_gps: bool = True,
    watermark_text: str = "",
    watermark_signature: str = "",
    watermark_font: str = "",
    watermark_corner: str = "",
    source_path: str = "",
    copy_metadata: bool = True,
    rotate_degrees: int = 0,
    resize: Optional[tuple] = None,
    output_sharpen: str = "off",
    ppi: int = 0,
) -> None:
    """Bake adjustments to 8-bit WebP.

    Default quality 95: at q88 lossy WebP flattens smooth denoised gradients into
    visible 16x16 macroblock grid banding. The encoder's speed setting does not matter.
    """
    processed = _process_for_export(
        rgb_linear, adj, use_ai_denoise=use_ai_denoise, use_ai_upscale=use_ai_upscale,
        ai_upscale_strength=ai_upscale_strength,
        cancel_check=cancel_check, progress_cb=progress_cb,
    )
    if progress_cb is not None:
        try:
            progress_cb(0.5, "tonemap")
        except TypeError:
            progress_cb(0.85)
    out = _finished_pixels(processed, adj, rotate_degrees, resize, output_sharpen)
    out = _watermark_uint8(
        out, watermark_text, watermark_signature, watermark_font, watermark_corner
    )
    from PIL import Image

    from color_profiles import srgb_icc

    im = Image.fromarray(out, mode="RGB")
    _ensure_parent_dir(output_path)
    if progress_cb is not None:
        try:
            progress_cb(0.5, "encode")
        except TypeError:
            progress_cb(0.95)
    save_kw: dict = {
        "format": "WEBP",
        "quality": max(1, min(100, int(quality))),
        # 6 takes up to 15 times as long on a detailed 30 MP photo, for a file 3-17%
        # smaller of the same quality.
        "method": 2,
        "icc_profile": srgb_icc(),
    }
    _save_with_metadata(
        im, output_path, save_kw, source_path, strip_gps=strip_gps,
        copy_metadata=copy_metadata, ppi=ppi, max_bytes=max_bytes, cancel_check=cancel_check,
    )


EXPORT_FORMAT_TIFF16 = "tiff16"
EXPORT_FORMAT_JPEG = "jpeg"
EXPORT_FORMAT_WEBP = "webp"


class ExportCancelled(Exception):
    """Raised when the user cancels an in-progress export."""


def export_adjusted_image(
    export_format: str,
    *,
    output_path: str,
    rgb_linear: Optional[np.ndarray],
    adj: dict[str, float],
    embed_xmp_path: Optional[str] = None,
    cancel_check=None,
    progress_cb=None,
    use_ai_denoise: bool = False,
    use_ai_upscale: bool = False,
    ai_upscale_strength: Optional[float] = None,
    strip_gps: bool = True,
    watermark_text: str = "",
    watermark_signature: str = "",
    watermark_font: str = "",
    watermark_corner: str = "",
    source_path: str = "",
    copy_metadata: bool = True,
    rotate_degrees: int = 0,
    resize: Optional[tuple] = None,
    output_sharpen: str = "off",
    ppi: int = 0,
    quality: Optional[int] = None,
    max_bytes: int = 0,
) -> None:
    """Dispatch baked export (TIFF16 / JPEG / WebP).

    ``rotate_degrees``: the user's clockwise rotation of the photo, applied
    last (before the watermark), as the viewer shows it.
    ``resize``: see ``export_options.export_size``. ``output_sharpen``: "off",
    "standard", "strong" or "auto" (sharpen what gets smaller). ``ppi``: written
    into the file; 0 leaves it as it was. ``quality`` (1-100; None: 92 for JPEG,
    95 for WebP) and ``max_bytes`` (0: any) are for JPEG and WebP.
    """
    fmt = (export_format or EXPORT_FORMAT_TIFF16).strip().lower()
    if rgb_linear is None:
        raise RuntimeError("Full-resolution RAW decode failed")
    if source_path:
        from camera_match import ensure_curve, with_camera_match

        if float(adj.get("CameraMatch", 1.0) or 0.0) >= 0.5:
            ensure_curve(source_path, rgb_linear)
        adj = with_camera_match(adj, source_path)
    if cancel_check is not None and cancel_check():
        raise ExportCancelled()
    extra = dict(
        use_ai_denoise=use_ai_denoise,
        use_ai_upscale=use_ai_upscale,
        ai_upscale_strength=ai_upscale_strength,
        cancel_check=cancel_check,
        progress_cb=progress_cb,
        strip_gps=strip_gps,
        watermark_text=watermark_text,
        watermark_signature=watermark_signature,
        watermark_font=watermark_font,
        watermark_corner=watermark_corner,
        source_path=source_path,
        copy_metadata=copy_metadata,
        rotate_degrees=rotate_degrees,
        resize=resize,
        output_sharpen=output_sharpen,
        ppi=ppi,
    )
    if fmt in (EXPORT_FORMAT_JPEG, EXPORT_FORMAT_WEBP):
        extra["max_bytes"] = max_bytes
        if quality is not None:
            extra["quality"] = quality
    if fmt == EXPORT_FORMAT_JPEG:
        export_adjusted_jpeg(rgb_linear, adj, output_path, **extra)
    elif fmt == EXPORT_FORMAT_WEBP:
        export_adjusted_webp(rgb_linear, adj, output_path, **extra)
    else:
        export_adjusted_tiff16(
            rgb_linear, adj, output_path, embed_xmp_path=embed_xmp_path, **extra
        )
