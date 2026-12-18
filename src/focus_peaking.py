"""Focus peaking (sharp-edge highlight) overlay for culling and Compare mode.

Highlights high-contrast in-focus edges in bright cyan/amber using the hybrid
Rust multi-threaded Sobel kernel (~3.8ms at 1.5MP), with an OpenCV fallback.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

DEFAULT_PEAKING_THRESHOLD = 46.0
DEFAULT_PEAKING_COLOR = (0, 230, 255)  # Electric cyan — high contrast on skin & foliage
DEFAULT_PEAKING_MAX_ALPHA = 210
PEAKING_MAX_EDGE = 1536


def compute_focus_peaking_rgba(
    rgb: np.ndarray,
    *,
    threshold: float = DEFAULT_PEAKING_THRESHOLD,
    color: Tuple[int, int, int] = DEFAULT_PEAKING_COLOR,
    max_alpha: int = DEFAULT_PEAKING_MAX_ALPHA,
    max_edge: int = PEAKING_MAX_EDGE,
) -> Optional[np.ndarray]:
    """Return an (H, W, 4) uint8 RGBA focus-peaking overlay for ``rgb``."""
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] < 3:
        return None
    src = rgb[:, :, :3]
    if src.dtype != np.uint8:
        src = np.clip(src, 0, 255).astype(np.uint8)
    h, w = src.shape[:2]
    if h < 3 or w < 3:
        return None

    if max_edge > 0 and max(h, w) > max_edge:
        import cv2

        scale = float(max_edge) / float(max(h, w))
        nw = max(3, int(round(w * scale)))
        nh = max(3, int(round(h * scale)))
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)

    # Fast path: hybrid Rust core (~3.8ms for 1536x1024).
    try:
        from rawviewer_core_bridge import rust_focus_peaking_rgba

        out = rust_focus_peaking_rgba(
            src, threshold=threshold, color=color, max_alpha=max_alpha
        )
        if out is not None:
            return out
    except Exception:
        pass

    # OpenCV fallback.
    import cv2

    gray = cv2.cvtColor(np.ascontiguousarray(src), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) * 0.25
    thr = max(1.0, float(threshold))
    span = max(1.0, thr * 2.0)
    mask = mag >= thr
    rgba = np.zeros((src.shape[0], src.shape[1], 4), dtype=np.uint8)
    if np.any(mask):
        t = np.clip((mag[mask] - thr) / span, 0.25, 1.0)
        rgba[mask, 0] = int(color[0])
        rgba[mask, 1] = int(color[1])
        rgba[mask, 2] = int(color[2])
        rgba[mask, 3] = (t * float(max_alpha)).astype(np.uint8)
    return rgba


def build_focus_peaking_qimage(
    rgb: np.ndarray,
    *,
    threshold: float = DEFAULT_PEAKING_THRESHOLD,
    color: Tuple[int, int, int] = DEFAULT_PEAKING_COLOR,
):
    """Build a QImage (Format_RGBA8888) focus-peaking overlay."""
    from PyQt6.QtGui import QImage

    rgba = compute_focus_peaking_rgba(rgb, threshold=threshold, color=color)
    if rgba is None:
        return None
    h, w = rgba.shape[:2]
    buf = np.ascontiguousarray(rgba)
    return QImage(buf.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
