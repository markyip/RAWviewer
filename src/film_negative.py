"""Turn a camera scan of a film negative into a positive.

Film records the log of the light that hit it, upside down: the clearest part
of the frame (the orange base on colour film) was the darkest part of the scene.
Each channel is therefore read as density between two measured ends and turned
back into light. Measuring the ends per channel is also what removes the orange
cast. The ends are stored with the photo, so every size of preview and the
export convert identically, and one frame's settings can be pasted onto a roll.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

NEGATIVE_KEY = "FilmNegative"
# Scene white (densest) and scene black (clear film), in log2 of linear light.
_DENSE_KEYS = ("FilmNegDenseR", "FilmNegDenseG", "FilmNegDenseB")
_CLEAR_KEYS = ("FilmNegClearR", "FilmNegClearG", "FilmNegClearB")
NEGATIVE_KEYS = (NEGATIVE_KEY, *_DENSE_KEYS, *_CLEAR_KEYS)
NEGATIVE_DEFAULTS = {key: 0.0 for key in NEGATIVE_KEYS}

_FLOOR = 2.0 ** -14
# Colour film holds the scene at roughly 0.6 of its contrast.
_FILM_GAMMA = 0.6
_WHITE = 0.9  # measured scene white lands just under clipping


def is_negative(adj: Optional[dict]) -> bool:
    try:
        return bool(adj) and float(adj.get(NEGATIVE_KEY, 0.0) or 0.0) >= 0.5
    except (TypeError, ValueError):
        return False


def measure_negative(linear: np.ndarray) -> Optional[dict]:
    """Settings for this scan, or None when the frame holds no usable range.

    ``linear`` is scene-linear RGB. The outer tenth is left out: scans usually
    include the film holder or the clear rebate there.
    """
    if linear is None or getattr(linear, "ndim", 0) != 3 or linear.shape[2] < 3:
        return None
    h, w = linear.shape[:2]
    core = linear[h // 10 : h - h // 10, w // 10 : w - w // 10, :3]
    step = max(1, int(max(core.shape[:2]) // 700))
    core = core[::step, ::step].reshape(-1, 3)
    if core.shape[0] < 64:
        return None
    logs = np.log2(np.maximum(core.astype(np.float32), _FLOOR))
    dense, clear = np.percentile(logs, (0.5, 99.5), axis=0)
    if float((clear - dense).min()) < 0.25:
        return None
    out = {NEGATIVE_KEY: 1.0}
    for i in range(3):
        # Two decimals is what the sidecar keeps; round here so the live
        # preview and a reopened photo are the same picture.
        out[_DENSE_KEYS[i]] = round(float(dense[i]), 2)
        out[_CLEAR_KEYS[i]] = round(float(clear[i]), 2)
    return out


def apply_film_negative(img: np.ndarray, adj: Optional[dict]) -> np.ndarray:
    """Scene-linear negative -> scene-linear positive. A new array, or ``img``."""
    if not is_negative(adj):
        return img
    dense = np.array([float(adj.get(k, 0.0) or 0.0) for k in _DENSE_KEYS], np.float32)
    clear = np.array([float(adj.get(k, 0.0) or 0.0) for k in _CLEAR_KEYS], np.float32)
    span = clear - dense
    if float(span.min()) < 0.05:
        return img
    import cv2

    stops = float(np.clip(float(span.mean()) / _FILM_GAMMA, 4.0, 9.0))
    top = 2.0 ** stops - 1.0
    out = np.empty((*img.shape[:2], 3), np.float32)
    for i in range(3):
        # 2 ** (stops * (clear - log2 x) / span) is a plain power of x.
        power = stops / float(span[i])
        scale = 2.0 ** (power * float(clear[i]))
        light = cv2.pow(np.maximum(img[..., i], _FLOOR, dtype=np.float32), -power)
        # Densities past the measured white may run on for two more stops.
        out[..., i] = np.clip((light * scale - 1.0) * (_WHITE / top), 0.0, 4.0)
    return out
