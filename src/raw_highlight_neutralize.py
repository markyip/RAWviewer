"""Neutralize clipped RAW browse highlights that decode as purple or cyan.

Browse RAW uses LibRaw highlight clip: white-balanced camera channels are
saturated *before* the colour matrix. When red and blue reach the clip
point and green does not, the matrix turns those highlights magenta.
Water sparkles on Sony files are the usual case; the camera JPEG renders
the same sparkles white.

This pass runs on the browse decode. It finds locally bright sparkles and
near-clipped low-chroma highlights, then lifts the lagging channels toward
white. Saturated colour, skin, and sky stay put.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - browse already requires cv2
    cv2 = None  # type: ignore[assignment]


def _channel_max_min(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx = cv2.max(cv2.max(img[:, :, 0], img[:, :, 1]), img[:, :, 2])
    mn = cv2.min(cv2.min(img[:, :, 0], img[:, :, 1]), img[:, :, 2])
    return mx, mn


def _as_detect_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.clip((img.astype(np.uint32) + 128) // 257, 0, 255).astype(np.uint8)


def neutralize_browse_highlights(
    rgb: Optional[np.ndarray], *, encoded: bool = False
) -> Optional[np.ndarray]:
    """Return an RGB copy with clipped speculars pulled toward white.

    uint8 browse buffers are always eligible. uint16 buffers are treated as
    scene-linear edit bases and left unchanged unless ``encoded=True``, which
    marks a BT.709-encoded 16-bit browse frame.
    """
    if rgb is None or cv2 is None:
        return rgb
    if not isinstance(rgb, np.ndarray):
        return rgb
    if rgb.dtype == np.uint8:
        peak = 255.0
    elif encoded and rgb.dtype == np.uint16:
        peak = 65535.0
    else:
        return rgb
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.size == 0:
        return rgb

    img = rgb[:, :, :3]
    detect = _as_detect_u8(img)
    h, w = img.shape[:2]
    scale = 4 if max(h, w) >= 1600 else (2 if max(h, w) >= 400 else 1)
    sw, sh = max(1, w // scale), max(1, h // scale)
    small = detect if scale == 1 else cv2.resize(detect, (sw, sh), interpolation=cv2.INTER_AREA)

    mx_s, mn_s = _channel_max_min(small)
    chroma_s = cv2.subtract(mx_s, mn_s)
    luma = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    local = cv2.GaussianBlur(luma, (0, 0), 1.2 if scale > 1 else 2.0)
    sparkle = (cv2.subtract(luma, local) >= 14) & (mx_s >= 145) & (chroma_s <= 170)
    # Clip cores are detected on the full frame so a one-pixel magenta
    # sparkle is not lost in the downsample.
    mx, mn = _channel_max_min(detect)
    chroma = cv2.subtract(mx, mn)
    clip_full = (mx >= 248) & (chroma <= 150)
    clip_small = (
        clip_full
        if scale == 1
        else cv2.resize(
            clip_full.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    )
    # A sparkle has a clipped channel in it. Without one it is only a bright
    # edge, and whitening that draws an outline around coloured things.
    reach = 2 * scale + 1
    clipped = cv2.dilate((mx >= 245).astype(np.uint8), np.ones((reach, reach), np.uint8))
    if scale > 1:
        clipped = cv2.resize(clipped, (sw, sh), interpolation=cv2.INTER_NEAREST)
    sparkle &= clipped.astype(bool)
    weight_s = np.where(
        sparkle | clip_small,
        np.clip((mx_s.astype(np.float32) - 145.0) / 50.0, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    weight_s = cv2.dilate(
        weight_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    weight_s = cv2.GaussianBlur(weight_s, (0, 0), 0.6)
    weight_s *= np.clip((175.0 - chroma_s.astype(np.float32)) / 30.0, 0.0, 1.0)
    if float(weight_s.max()) <= 0.0 and not bool(clip_full.any()):
        return rgb

    weight = (
        weight_s
        if scale == 1
        else cv2.resize(weight_s, (w, h), interpolation=cv2.INTER_LINEAR)
    )
    weight = np.maximum(weight, clip_full.astype(np.float32))
    selected = weight > 0.04
    if not bool(selected.any()):
        return rgb

    out = np.array(img, copy=True, order="C")
    pix = out[selected].astype(np.float32)
    peak_ch = pix.max(axis=1)
    ww = weight[selected][:, None]
    pix = pix + ww * (peak_ch[:, None] - pix)
    lift_start = 190.0 if peak <= 255.0 else 190.0 * 257.0
    lift_span = 50.0 if peak <= 255.0 else 50.0 * 257.0
    lift = np.clip((peak_ch - lift_start) / lift_span, 0.0, 1.0)[:, None]
    pix = pix + ww * lift * (peak - pix)
    out[selected] = np.clip(pix, 0, peak).astype(rgb.dtype)
    if rgb.shape[2] == 3:
        return out
    merged = np.array(rgb, copy=True, order="C")
    merged[:, :, :3] = out
    return merged
