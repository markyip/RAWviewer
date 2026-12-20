"""Slider-driven geometry stage: straighten, crop insets, keystone perspective.

Applied ONCE at the head of both edit pipelines (scene-linear and the legacy
gamma path), before any tone/color work, so dodge/burn strokes and every
downstream stage operate in the transformed frame.

Hard constraint (by design, per user requirement): the output never contains
pixels that were not in the source frame. Rotation/keystone warp within the
original canvas, then the result is cropped to the largest centered
original-aspect rectangle that lies fully inside the transformed image quad
(binary-search inscribed rect), so no border fill, no canvas expansion, no
inpainting -- output dimensions are always <= the input's.

Slider model (matches Lightroom's Transform panel, which is also
slider-based -- no corner-drag UI needed):
  CropAngle              degrees, +CCW, straighten
  PerspectiveVertical    +100 tilts the top away (converging verticals fix)
  PerspectiveHorizontal  +100 tilts the right side away
  Distortion             +100 corrects pincushion, -100 corrects barrel
  CropLeft/Right/Top/Bottom  additional user crop, inset fraction per edge
  AnamorphicRatio        desqueeze factor (1.0 = none)

Order matters: distortion is undone FIRST, because it is a property of the
capture. Straightening a frame whose lines are still bowed leaves the horizon
fighting the curve.
"""

from __future__ import annotations

import numpy as np

TRANSFORM_KEYS = (
    "CropAngle",
    "PerspectiveVertical",
    "PerspectiveHorizontal",
    "CropLeft",
    "CropRight",
    "CropTop",
    "CropBottom",
    "AnamorphicRatio",
    "Distortion",
)

# Keystone strength at slider 100: the far edge shrinks by this fraction.
_KEYSTONE_MAX = 0.35

# Radial k1 at slider +/-100. 0.30 covers the pincushion of a consumer
# telephoto zoom and the barrel of a wide prime with headroom to spare; past
# that, corner resampling softens enough that the cure shows more than the
# disease did.
_DISTORTION_MAX = 0.30


def has_geometry(adj: dict | None) -> bool:
    if not adj:
        return False
    try:
        if any(abs(float(adj.get(k, 0.0) or 0.0)) > 1e-4 for k in (
            "CropAngle",
            "PerspectiveVertical",
            "PerspectiveHorizontal",
            "CropLeft",
            "CropRight",
            "CropTop",
            "CropBottom",
        )):
            return True
        if abs(float(adj.get("Distortion", 0.0) or 0.0)) > 1e-4:
            return True
        ratio = float(adj.get("AnamorphicRatio", 1.0) or 1.0)
        return abs(ratio - 1.0) > 1e-4
    except Exception:
        return False


def _distortion_valid_scale(k: float) -> float:
    """Largest centred fraction of the frame that samples only real pixels.

    With k > 0 an output pixel samples *outward* of itself, so the corners
    reach past the frame and would come back as border fill. This module's
    hard rule is that output never contains pixels the source did not have, so
    the corrected frame is cropped to the region that stays inside.

    The corner is the worst case: a centred box scaled by s has corner radius s
    in normalised units, and samples at s*(1 + k*s^2). Solve s*(1 + k*s^2) = 1
    by bisection -- three lines and exact, versus a cubic root's sign analysis.
    k <= 0 samples inward everywhere, so nothing needs cropping.
    """
    if k <= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if mid * (1.0 + k * mid * mid) < 1.0:
            lo = mid
        else:
            hi = mid
    return lo


def _apply_distortion(img: np.ndarray, k: float, *, preview: bool) -> np.ndarray:
    """Radial distortion correction, single k1 term, in place of a full profile.

    Output pixel at normalised radius r samples the source at r*(1 + k*r^2)
    (Brown-Conrady with one term, which is what a single slider can honestly
    express):

    * k > 0 samples outward, pulling the corners in -- corrects PINCUSHION,
      where a telephoto bows straight lines inward.
    * k < 0 samples inward, pushing the corners out -- corrects BARREL, the
      wide-angle bulge.

    Radius is normalised so the corner is 1.0, which keeps the slider's effect
    the same on any aspect ratio rather than depending on frame shape.
    """
    import cv2

    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return img

    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    norm = float(np.hypot(cx, cy)) or 1.0

    # 1D broadcast coordinate vectors avoid allocating two extra full-frame 2D
    # grids (cuts transient RAM ~50% on 45+ MP full-resolution exports).
    dx_1d = ((np.arange(w, dtype=np.float32) - np.float32(cx)) / np.float32(norm))[None, :]
    dy_1d = ((np.arange(h, dtype=np.float32) - np.float32(cy)) / np.float32(norm))[:, None]
    r2 = dx_1d * dx_1d + dy_1d * dy_1d
    factor = np.float32(1.0) + np.float32(k) * r2
    del r2

    map_x = np.float32(cx) + dx_1d * factor * np.float32(norm)
    map_y = np.float32(cy) + dy_1d * factor * np.float32(norm)
    del factor

    # BORDER_REPLICATE, not CONSTANT: any out-of-frame sample that survives the
    # crop below (rounding at the boundary) should smear the edge pixel rather
    # than introduce a black line the crop was meant to prevent.
    out = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR if preview else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    scale = _distortion_valid_scale(k)
    if scale < 0.999:
        keep_w = max(8, int(round(w * scale)))
        keep_h = max(8, int(round(h * scale)))
        x0 = (w - keep_w) // 2
        y0 = (h - keep_h) // 2
        out = out[y0 : y0 + keep_h, x0 : x0 + keep_w]
    return out


def _warped_quad(w: float, h: float, angle_deg: float, pv: float, ph: float) -> np.ndarray:
    """Destination positions of the 4 source corners (TL, TR, BR, BL)."""
    corners = np.array(
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float64
    )
    cx, cy = w / 2.0, h / 2.0
    # Rotation about the center.
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pts = (corners - (cx, cy)) @ rot.T + (cx, cy)
    # Keystone: shrink the far edge toward the center line. pv > 0 pulls the
    # TOP corners inward horizontally (verticals converge less after warp);
    # ph > 0 pulls the RIGHT corners inward vertically.
    kv = pv * _KEYSTONE_MAX
    kh = ph * _KEYSTONE_MAX
    for i in range(4):
        x, y = pts[i]
        fy = 1.0 - (y / h)  # 1 at top, 0 at bottom
        fx = x / w          # 0 at left, 1 at right
        if kv >= 0:
            pts[i, 0] = cx + (x - cx) * (1.0 - kv * fy)
        else:
            pts[i, 0] = cx + (x - cx) * (1.0 + kv * (1.0 - fy))
        if kh >= 0:
            pts[i, 1] = cy + (y - cy) * (1.0 - kh * fx)
        else:
            pts[i, 1] = cy + (y - cy) * (1.0 + kh * (1.0 - fx))
    return pts.astype(np.float32)


def _point_in_quad(px: np.ndarray, quad: np.ndarray) -> bool:
    """All points inside the convex quad (winding cross-product test)."""
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        cross = (b[0] - a[0]) * (px[:, 1] - a[1]) - (b[1] - a[1]) * (px[:, 0] - a[0])
        # TL->TR->BR->BL is clockwise in y-DOWN image coordinates, which makes
        # the interior the POSITIVE-cross side of every edge.
        if np.any(cross < -1e-6):
            return False
    return True


def _inscribed_rect(
    w: int, h: int, quad: np.ndarray, *, iterations: int = 24
) -> tuple[int, int, int, int]:
    """Largest centered rect of the ORIGINAL aspect fully inside ``quad``.

    Binary search on scale -- ~24 iterations bound the error under a pixel at
    any realistic size, and the centered-original-aspect constraint is what
    guarantees "no pixels invented": every point of the returned rect maps
    from real source content. Live preview may pass fewer iterations.
    """
    cx, cy = w / 2.0, h / 2.0
    lo, hi = 0.0, 1.0
    n = max(8, min(24, int(iterations)))
    for _ in range(n):
        mid = (lo + hi) / 2.0
        hw, hh = cx * mid, cy * mid
        pts = np.array(
            [
                [cx - hw, cy - hh],
                [cx + hw, cy - hh],
                [cx + hw, cy + hh],
                [cx - hw, cy + hh],
            ]
        )
        if _point_in_quad(pts, quad):
            lo = mid
        else:
            hi = mid
    hw, hh = cx * lo, cy * lo
    x0, y0 = int(np.ceil(cx - hw)), int(np.ceil(cy - hh))
    x1, y1 = int(np.floor(cx + hw)), int(np.floor(cy + hh))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def apply_geometry(
    img: np.ndarray,
    adj: dict | None,
    *,
    preview: bool = False,
) -> np.ndarray:
    """Straighten + keystone + crop a (H, W, 3) buffer; dtype preserved.

    No-op (identity, same object) when no transform keys are set. Works on
    uint8 display buffers and float linear edit bases alike.

    ``preview=True`` uses a cheaper warp (nearest) and a shorter inscribed-rect
    search — for live Transform-slider ticks only. Export / settle keep the
    default high-quality path.
    """
    if not has_geometry(adj):
        return img
    try:
        import cv2

        h, w = img.shape[:2]
        angle = float(adj.get("CropAngle", 0.0) or 0.0)
        pv = float(adj.get("PerspectiveVertical", 0.0) or 0.0) / 100.0
        ph = float(adj.get("PerspectiveHorizontal", 0.0) or 0.0) / 100.0
        pv = max(-1.0, min(1.0, pv))
        ph = max(-1.0, min(1.0, ph))

        out = img
        # Lens distortion first: it is a property of how the frame was
        # captured, so it has to be undone before straighten/keystone measure
        # anything against it. Correcting after rotation would straighten lines
        # that are still bowed and leave the horizon fighting the curve.
        dist = float(adj.get("Distortion", 0.0) or 0.0) / 100.0
        dist = max(-1.0, min(1.0, dist))
        if abs(dist) > 1e-4:
            out = _apply_distortion(out, dist * _DISTORTION_MAX, preview=preview)
            h, w = out.shape[:2]

        if abs(angle) > 1e-4 or abs(pv) > 1e-4 or abs(ph) > 1e-4:
            src = np.array(
                [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
            )
            dst = _warped_quad(w, h, angle, pv, ph)
            m = cv2.getPerspectiveTransform(src, dst)
            # INTER_LINEAR avoids severe nearest-neighbor staircase aliasing
            # along straight lines during live-drag rotation/keystone at only
            # ~0.6 ms extra cost on the preview buffer.
            flags = cv2.INTER_LINEAR
            out = cv2.warpPerspective(
                out, m, (w, h), flags=flags,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            iters = 12 if preview else 24
            x0, y0, x1, y1 = _inscribed_rect(w, h, dst, iterations=iters)
            out = out[y0:y1, x0:x1]

        # User crop insets, applied within whatever survived the warp crop.
        ch, cw = out.shape[:2]
        li = max(0.0, min(0.45, float(adj.get("CropLeft", 0.0) or 0.0)))
        ri = max(0.0, min(0.45, float(adj.get("CropRight", 0.0) or 0.0)))
        ti = max(0.0, min(0.45, float(adj.get("CropTop", 0.0) or 0.0)))
        bi = max(0.0, min(0.45, float(adj.get("CropBottom", 0.0) or 0.0)))
        if li + ri + ti + bi > 1e-4:
            x0 = int(cw * li)
            x1 = cw - int(cw * ri)
            y0 = int(ch * ti)
            y1 = ch - int(ch * bi)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                out = out[y0:y1, x0:x1]

        # Anamorphic lens desqueeze: stretch width by ratio (1.33x, 1.5x, 1.6x, 2.0x).
        ratio = float(adj.get("AnamorphicRatio", 1.0) or 1.0)
        if abs(ratio - 1.0) > 1e-4 and ratio > 0.1:
            ch, cw = out.shape[:2]
            new_w = max(1, int(round(cw * ratio)))
            interp = cv2.INTER_LINEAR if preview else (cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_CUBIC)
            out = cv2.resize(out, (new_w, ch), interpolation=interp)

        return np.ascontiguousarray(out)
    except Exception:
        # Same reasoning as unified_image_processor's apply fallback: an
        # untransformed frame is indistinguishable from an uncropped one, so
        # say why rather than letting a geometry failure look like intent.
        import logging

        logging.getLogger(__name__).warning(
            "[TRANSFORM] geometry stage failed; returning the untransformed "
            "image", exc_info=True,
        )
        return img


def map_display_point_to_buffer(
    x: float,
    y: float,
    *,
    display_w: int,
    display_h: int,
    buffer_w: int,
    buffer_h: int,
) -> tuple[float, float]:
    """Scale a display-pixmap point into a same-framing buffer (D&B / WB pick).

    Adjust live-drag may show a 640px lite tier while the sample/mask buffer
    is half-res or post-geometry; both share the same crop/framing, so a
    uniform scale is the correct mapping (same approach as dodge/burn strokes).
    """
    sx = float(buffer_w) / float(max(1, int(display_w)))
    sy = float(buffer_h) / float(max(1, int(display_h)))
    return float(x) * sx, float(y) * sy
