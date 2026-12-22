"""Guided Upright: straighten and square a photo from lines drawn on it.

The user draws lines along edges that should be exactly vertical or
horizontal. ``solve_guides`` finds the Straighten, Vertical and Horizontal
slider values that bring them closest to that, by running the guides through
the same warp the photo goes through. The result is ordinary slider values:
nothing new is stored.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

from raw_transform import _warped_quad

MAX_GUIDES = 4
MIN_GUIDE_SHARE = 0.04  # of the short edge; a shorter line says little
_LIMITS = np.array([45.0, 100.0, 100.0])

Guide = Tuple[float, float, float, float]  # x0, y0, x1, y1 as shares of the frame


def guide_is_vertical(guide: Guide, w: float, h: float) -> bool:
    return abs((guide[3] - guide[1]) * h) >= abs((guide[2] - guide[0]) * w)


def _tilts(params, guides, vertical, w: float, h: float) -> np.ndarray:
    """How far each guide is from its axis after the warp, in degrees."""
    import cv2

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(
        src, _warped_quad(w, h, params[0], params[1] / 100.0, params[2] / 100.0)
    )
    pts = guides.reshape(-1, 2) * (w, h)
    hom = np.c_[pts, np.ones(len(pts))] @ m.T
    d = np.diff((hom[:, :2] / hom[:, 2:]).reshape(-1, 2, 2), axis=1)[:, 0]
    along = np.where(vertical, d[:, 1], d[:, 0])
    across = np.where(vertical, -d[:, 0], d[:, 1])
    return np.degrees(np.arctan2(across * np.sign(along), np.abs(along)))


def solve_guides(guides: Iterable[Guide], w: float, h: float) -> dict | None:
    """{CropAngle, PerspectiveVertical, PerspectiveHorizontal, error} or None.

    ``w`` x ``h`` is the frame before any straighten or keystone. Two lines the
    same way fix that way's keystone; otherwise only the angle moves, since one
    line cannot tell a leaning photo from a converging one. ``error`` is the
    worst remaining tilt in degrees.
    """
    guides = np.array(list(guides), dtype=np.float64).reshape(-1, 4)
    if not len(guides) or w <= 0 or h <= 0:
        return None
    scale = 1000.0 / max(w, h)
    w, h = w * scale, h * scale
    vertical = np.array([guide_is_vertical(g, w, h) for g in guides])
    free = [0]
    if vertical.sum() >= 2:
        free.append(1)
    if (~vertical).sum() >= 2:
        free.append(2)

    # Damped least squares; the light pull to zero only decides between
    # answers the guides cannot tell apart.
    pull = np.array([0.0, 0.002, 0.002])

    def residual(p):
        return np.r_[_tilts(p, guides, vertical, w, h), p * pull]

    p = np.zeros(3)
    r, damp = residual(p), 1e-3
    for _ in range(60):
        jac = np.stack(
            [(residual(p + e) - r) / 0.05 for e in (np.eye(3)[i] * 0.05 for i in free)],
            axis=1,
        )
        a = jac.T @ jac
        step = np.linalg.solve(a + damp * np.diag(np.diag(a) + 1e-9), -jac.T @ r)
        trial = p.copy()
        trial[free] += step
        trial = np.clip(trial, -_LIMITS, _LIMITS)
        r2 = residual(trial)
        if r2 @ r2 < r @ r:
            moved = np.abs(trial - p).max()
            p, r, damp = trial, r2, max(damp * 0.3, 1e-9)
            if moved < 1e-4:
                break
        else:
            damp *= 8.0
            if damp > 1e8:
                break
    # As the sliders store them, so the reported error is the one on screen.
    p = np.array([round(p[0], 1), round(p[1]), round(p[2])]) + 0.0
    return {
        "CropAngle": float(p[0]),
        "PerspectiveVertical": float(p[1]),
        "PerspectiveHorizontal": float(p[2]),
        "error": float(np.abs(_tilts(p, guides, vertical, w, h)).max()),
    }
