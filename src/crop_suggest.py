"""Suggest a crop that puts the subject on a composition line.

The same maths as the Android app's CropSuggest.kt, so both suggest the same
crop. No model of its own: a face if one was found, else whatever stands out.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import numpy as np

# How far in from an edge the subject goes.
CROP_RULES = {"thirds": 1.0 / 3.0, "golden": 0.381966, "centre": 0.5}
_MAX_INSET = 0.45


class Interest(NamedTuple):
    """The subject's middle and the box holding most of it, all 0..1."""

    x: float
    y: float
    left: float
    top: float
    right: float
    bottom: float


# How far from the middle things still count, as a share of the picture.
_CENTRE_REACH = 0.28


def interest_map(rgb: np.ndarray) -> np.ndarray:
    """Where the eye goes: what differs from the rest AND has detail in it.

    A bright sky differs too, but is empty. The middle counts more than the edges.
    """
    import cv2

    img = rgb[..., :3].astype(np.float32)
    if rgb.dtype == np.uint8:
        img /= 255.0
    elif rgb.dtype == np.uint16:
        img /= 65535.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    h, w = img.shape[:2]
    edge = float(max(h, w))

    def blur(c, sigma):
        return cv2.GaussianBlur(c, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)

    differs = np.zeros((h, w), np.float32)
    detail = np.zeros((h, w), np.float32)
    # Opponent colour, so a red coat on grey rock counts as much as a bright one.
    for c in ((r + g + b) / 3.0, r - g, (r + g) / 2.0 - b):
        soft = blur(c, edge / 48.0)
        differs += (soft - soft.mean()) ** 2
        detail += np.abs(blur(c, 1.0) - blur(c, edge / 64.0))
    x = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
    y = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
    middle = np.exp(-(x[None, :] ** 2 + y[:, None] ** 2) / (2 * _CENTRE_REACH ** 2))
    return np.sqrt(np.sqrt(differs) * blur(detail, edge / 32.0)) * middle


def find_interest(weights: np.ndarray) -> Optional[Interest]:
    """The one thing that stands out most, or None in an even texture."""
    import cv2

    top = float(weights.max())
    if top < 0.02:
        return None
    h, w = weights.shape
    found = None
    # Narrows down while what it finds is too much of the picture to be a subject.
    for share in (0.5, 0.6, 0.7, 0.8):
        over = np.maximum(weights - top * share, 0.0).astype(np.float64)
        _, parts = cv2.connectedComponents((over > 0).astype(np.uint8), connectivity=4)
        sums = np.bincount(parts.ravel(), weights=over.ravel())
        sums[0] = 0.0
        over = np.where(parts == int(sums.argmax()), over, 0.0)
        cols, rows, total = over.sum(axis=0), over.sum(axis=1), float(over.sum())
        if total <= 0:
            return found

        def at(a: np.ndarray, part: float) -> int:
            return min(len(a) - 1, int(np.searchsorted(np.cumsum(a), part * total)))

        found = Interest(
            float(((np.arange(w) + 0.5) * cols).sum()) / total / w,
            float(((np.arange(h) + 0.5) * rows).sum()) / total / h,
            at(cols, 0.05) / w, at(rows, 0.05) / h,
            (at(cols, 0.95) + 1) / w, (at(rows, 0.95) + 1) / h,
        )
        if (found.right - found.left) * (found.bottom - found.top) < 0.25:
            break
    return found


def face_interest(faces) -> Optional[Interest]:
    """The largest face, placed by its eyes."""
    if not faces:
        return None
    face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
    x, y, w, h = face.bbox
    eyes = [p for k in ("left_eye", "right_eye") for p in (face.regions.get(k) or [])]
    ex = sum(p[0] for p in eyes) / len(eyes) if eyes else x + w / 2
    ey = sum(p[1] for p in eyes) / len(eyes) if eyes else y + 0.42 * h
    return Interest(ex, ey, max(0.0, x), max(0.0, y - 0.15 * h), min(1.0, x + w), min(1.0, y + h))


def suggest_crop(s: Interest, rule: str, ratio: float = 1.0):
    """Largest crop with ``s`` whole and on the rule's lines, or as nearly as
    the picture allows, as (left, right, top, bottom).

    ``ratio`` is the crop's width/height over the picture's (1 keeps its shape).
    None when the subject is too near an edge for the rule.
    """
    line = CROP_RULES[rule]
    lines = (0.5,) if rule == "centre" else (line, 1.0 - line)
    best, best_score, fit = None, float("inf"), None
    area = max((s.right - s.left) * (s.bottom - s.top), 1e-6)

    def start(at: float, on: float, size: float) -> float:
        # No side may lose more than the crop tool allows.
        return min(max(at - on * size, 0.0, 1.0 - size - _MAX_INSET), 1.0 - size, _MAX_INSET)

    for step in range(26):
        size = 1.0 - 0.02 * step
        cw = size if ratio >= 1 else size * ratio
        ch = size / ratio if ratio >= 1 else size
        if min(cw, ch) < 1.0 - 2 * _MAX_INSET:
            continue
        for lx in lines:
            for ly in lines:
                left, top = start(s.x, lx, cw), start(s.y, ly, ch)
                keep_x = max(0.0, min(s.right, left + cw) - max(s.left, left))
                keep_y = max(0.0, min(s.bottom, top + ch) - max(s.top, top))
                cut = 1.0 - keep_x * keep_y / area
                dx, dy = abs((s.x - left) / cw - lx), abs((s.y - top) / ch - ly)
                score = float(np.hypot(dx, dy)) * 4.0 + (1.0 - size) + 3.0 * cut
                if score < best_score - 1e-5:
                    best_score, fit = score, (min(dx, dy), max(dx, dy), cut)
                    best = (left, max(0.0, 1.0 - left - cw), top, max(0.0, 1.0 - top - ch))
    if best is None or fit[0] >= 0.06 or fit[1] >= 0.2 or fit[2] >= 0.35:
        return None
    return best
