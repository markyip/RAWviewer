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


def interest_map(rgb: np.ndarray) -> np.ndarray:
    """How much each pixel differs from the picture as a whole."""
    import cv2

    img = rgb[..., :3].astype(np.float32)
    if rgb.dtype == np.uint8:
        img /= 255.0
    elif rgb.dtype == np.uint16:
        img /= 65535.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    total = np.zeros(img.shape[:2], np.float32)
    # Opponent colour, so a red coat on grey rock counts as much as a bright one.
    for c in ((r + g + b) / 3.0, r - g, (r + g) / 2.0 - b):
        c = cv2.GaussianBlur(c, (0, 0), max(img.shape[:2]) / 48.0,
                             borderType=cv2.BORDER_REPLICATE)
        total += (c - c.mean()) ** 2
    return np.sqrt(total)


def find_interest(weights: np.ndarray) -> Optional[Interest]:
    """What stands out, or None: an even texture has no subject to place."""
    top, mean = float(weights.max()), float(weights.mean())
    if top < 0.04 or mean <= 0:
        return None
    over = np.maximum(weights - max(top * 0.5, mean * 1.5), 0.0)
    count = int(np.count_nonzero(over))
    if count == 0 or count > 0.35 * weights.size:
        return None
    h, w = weights.shape
    cols, rows, total = over.sum(axis=0), over.sum(axis=1), float(over.sum())

    def at(a: np.ndarray, share: float) -> int:
        return min(len(a) - 1, int(np.searchsorted(np.cumsum(a), share * total)))

    found = Interest(
        float(((np.arange(w) + 0.5) * cols).sum()) / total / w,
        float(((np.arange(h) + 0.5) * rows).sum()) / total / h,
        at(cols, 0.05) / w, at(rows, 0.05) / h,
        (at(cols, 0.95) + 1) / w, (at(rows, 0.95) + 1) / h,
    )
    # Spread over most of the picture means several things, not one subject.
    area = (found.right - found.left) * (found.bottom - found.top)
    return found if area < 0.5 else None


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
    """Largest crop with ``s`` on the rule's lines, as (left, right, top, bottom).

    ``ratio`` is the crop's width/height over the picture's (1 keeps its shape).
    None when the subject cannot be put there without cutting into it.
    """
    line = CROP_RULES[rule]
    lines = (0.5,) if rule == "centre" else (line, 1.0 - line)
    best, best_score = None, float("inf")
    margin = 0.02
    for step in range(26):
        size = 1.0 - 0.02 * step
        cw = size if ratio >= 1 else size * ratio
        ch = size / ratio if ratio >= 1 else size
        for lx in lines:
            for ly in lines:
                left = min(max(s.x - lx * cw, 0.0), 1.0 - cw)
                top = min(max(s.y - ly * ch, 0.0), 1.0 - ch)
                right, bottom = 1.0 - left - cw, 1.0 - top - ch
                inside = (
                    (s.left - margin >= left or left == 0)
                    and (s.top - margin >= top or top == 0)
                    and (s.right + margin <= left + cw or right <= 1e-4)
                    and (s.bottom + margin <= top + ch or bottom <= 1e-4)
                )
                if not inside or max(left, right, top, bottom) > _MAX_INSET:
                    continue
                miss = float(np.hypot((s.x - left) / cw - lx, (s.y - top) / ch - ly))
                score = miss * 4.0 + (1.0 - size)
                if score < best_score - 1e-5:
                    best_score, best = score, (left, max(0.0, right), top, max(0.0, bottom))
    if best is None:
        return None
    left, right, top, bottom = best
    off_x = min(abs((s.x - left) / (1 - left - right) - v) for v in lines)
    off_y = min(abs((s.y - top) / (1 - top - bottom) - v) for v in lines)
    return best if off_x < 0.06 and off_y < 0.12 else None
