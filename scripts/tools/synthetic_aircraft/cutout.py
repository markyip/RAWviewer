"""Turn a transparent aircraft render into the picture the classifier sees.

RAWviewer (``custom_models._extract_subject_crop``) and SkySpotter's training
both cut the subject out, keep the largest blob, crop to it and put it on white.
The sky never reaches the model, except as a tint along the cut edge, so that
is all this module simulates of it. Needs only numpy and OpenCV, not Blender.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# SkySpotter skips crops when both sides are below this.
MIN_LONG_SIDE = 400


def _sky(rng: np.random.Generator) -> np.ndarray:
    palette = np.array(
        [[88, 140, 205], [150, 185, 220], [205, 210, 215], [120, 125, 132], [235, 190, 150]],
        np.float32,
    )
    return palette[rng.integers(len(palette))] * rng.uniform(0.8, 1.1)


def _motion_kernel(length: int, angle: float) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    c = (length - 1) / 2
    dx, dy = np.cos(angle) * c, np.sin(angle) * c
    cv2.line(k, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0)
    return k / k.sum()


def _obstruct(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Hide part of the aircraft: cut by the frame edge, or behind a treeline."""
    ys, xs = np.where(alpha > 0.2)
    if not len(xs):
        return alpha
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    out = alpha.copy()
    if rng.random() < 0.6:
        cut = int((x1 - x0) * rng.uniform(0.08, 0.30))
        if rng.random() < 0.5:
            out[:, : x0 + cut] = 0
        else:
            out[:, x1 - cut :] = 0
    else:
        x = np.arange(alpha.shape[1])
        wave = sum(
            np.sin(x / rng.uniform(8, 70) + rng.uniform(0, 6.28)) * rng.uniform(1, 5)
            for _ in range(5)
        )
        line = y1 - (y1 - y0) * rng.uniform(0.08, 0.25) + wave
        out[np.arange(alpha.shape[0])[:, None] > line[None, :]] = 0
    return out


def _largest_blob(alpha: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0.2).astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v) for v in stats[i, :4])
    return np.where(labels == i, alpha, 0)[y : y + h, x : x + w], (x, y, w, h)


def make_cutout(
    rgba: np.ndarray, rng: np.random.Generator, *, degrade: bool = True
) -> Optional[np.ndarray]:
    """uint8 straight-alpha RGBA in, uint8 RGB cutout on white out (None = unusable)."""
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3].astype(np.float32) / 255.0

    if degrade:
        if rng.random() < 0.15:
            alpha = _obstruct(alpha, rng)
        img = rgb * alpha[..., None] + _sky(rng) * (1 - alpha[..., None])

        if rng.random() < 0.35:  # distant subject: lose real detail
            f = rng.uniform(0.3, 0.8)
            h, w = img.shape[:2]
            small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        if rng.random() < 0.25:
            k = _motion_kernel(int(rng.integers(3, 12)), rng.uniform(0, np.pi))
            img, alpha = cv2.filter2D(img, -1, k), cv2.filter2D(alpha, -1, k)
        img *= rng.uniform(0.75, 1.2) * rng.uniform(0.94, 1.06, 3)
        img = (img - 128) * rng.uniform(0.8, 1.15) + 128
        img += rng.normal(0, rng.uniform(0, 9), img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        q = int(rng.integers(55, 96))
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
        rgb = img.astype(np.float32)

        # Real masks run slightly wide or tight and are a little soft.
        r = int(rng.integers(-1, 3))
        if r:
            kernel = np.ones((2 * abs(r) + 1,) * 2, np.uint8)
            alpha = (cv2.dilate if r > 0 else cv2.erode)(alpha, kernel)
        alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(0.3, 1.2))

    found = _largest_blob(alpha)
    if found is None:
        return None
    a, (x, y, w, h) = found
    if max(w, h) < MIN_LONG_SIDE:
        return None
    a = a[..., None]
    out = rgb[y : y + h, x : x + w] * a + 255.0 * (1 - a)
    return np.clip(out, 0, 255).astype(np.uint8)
