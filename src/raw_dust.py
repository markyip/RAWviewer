"""Sensor dust: make it visible, and find it.

Dust on a sensor is a soft, round, slightly darker dot that only shows on
smooth areas such as sky. The finder looks for exactly that and prefers to
miss a spot over healing a bird, an eye or a window.
"""

from __future__ import annotations

import numpy as np

SENSITIVITY_DEFAULT = 50
_WORK_LONG = 2400  # detection size; radii below are at this size
_RADII = (2.2, 3.2, 4.6, 6.6, 9.5, 13.5)
MAX_SPOTS = 150


def render_spot_view(gray: np.ndarray, sensitivity: float) -> np.ndarray:
    """uint8 view with anything that differs from its surroundings in white."""
    import cv2

    g = gray.astype(np.float32)
    long_edge = max(g.shape)
    fine = cv2.GaussianBlur(g, (0, 0), max(0.6, long_edge / 3500.0))  # hide noise
    base = cv2.GaussianBlur(g, (0, 0), max(3.0, long_edge / 160.0))
    d = np.abs(fine - base)
    # 14 levels at the low end of the slider down to under 1 at the high end.
    limit = 14.0 * 0.06 ** (float(np.clip(sensitivity, 0, 100)) / 100.0)
    return np.clip((d - limit * 0.6) * (255.0 / (limit * 0.9)), 0, 255).astype(np.uint8)


def _display_gray(rgb: np.ndarray) -> np.ndarray:
    """Work-size grey on a 0..255 display scale, evenly exposed."""
    import cv2

    h, w = rgb.shape[:2]
    s = min(1.0, _WORK_LONG / max(h, w))
    if s < 1.0:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    scale = 1.0
    if rgb.dtype == np.uint8:
        scale = 1 / 255.0
    elif rgb.dtype == np.uint16:
        scale = 1 / 65535.0
    x = rgb[..., :3].astype(np.float32) * scale
    y = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    if rgb.dtype == np.uint8:
        return y * 255.0
    y /= max(1e-4, float(np.percentile(y[::4, ::4], 99.0)))
    return np.clip(y, 0.0, 1.2) ** (1 / 2.2) * 235.0


def find_dust(rgb: np.ndarray, sensitivity: float = SENSITIVITY_DEFAULT) -> list:
    """[(x, y, radius)], x/y as a share of width/height, radius of the long edge.

    ``rgb`` is uint8 display data, or linear uint16/float.
    """
    import cv2

    g = _display_gray(np.asarray(rgb))
    h, w = g.shape
    if min(h, w) < 64:
        return []
    k = float(np.clip(sensitivity, 0, 100)) / 100.0
    min_depth = 5.5 * 0.3**k  # levels a spot must be darker by
    min_ratio = 6.0 * 0.55**k  # and how far it stands out from local texture
    max_rough = 1.0 + 2.2 * k
    high = g - cv2.GaussianBlur(g, (0, 0), 1.6)
    high2 = high * high
    # Texture of the wider area. Dust can only be told apart on smooth ones.
    flat = g - cv2.GaussianBlur(g, (0, 0), 14.0)
    rough = np.sqrt(cv2.blur(np.minimum(flat * flat, 25.0), (91, 91)))
    found = []
    for r in _RADII:
        blob = cv2.GaussianBlur(g, (0, 0), r * 0.5)
        around = cv2.GaussianBlur(g, (0, 0), r * 1.6)
        depth = around - blob
        n = int(r) * 2 + 1
        peak = (depth >= cv2.dilate(depth, np.ones((n, n), np.uint8)) - 1e-6) & (
            depth > min_depth * 0.45
        )
        m = int(3 * r) + 2
        peak[:m] = peak[-m:] = False
        peak[:, :m] = peak[:, -m:] = False
        ys, xs = np.nonzero(peak)
        if len(ys) > 6000:  # foliage, gravel: keep the strongest
            keep = np.argsort(depth[ys, xs])[-6000:]
            ys, xs = ys[keep], xs[keep]
        for y, x in zip(ys, xs):
            if rough[y, x] > max_rough or depth[y, x] < rough[y, x] * 0.8:
                continue
            hit = _check_spot(g, high2, int(x), int(y), r, min_depth, min_ratio)
            if hit is not None:
                found.append(hit)
    found.sort(reverse=True)  # by how clearly each stands out
    out = []
    for score, x, y, r in found:
        if all((x - a) ** 2 + (y - b) ** 2 > (r + c) ** 2 for a, b, c in out):
            out.append((x, y, r))
            if len(out) >= MAX_SPOTS:
                break
    long_edge = float(max(h, w))
    return [((x + 0.5) / w, (y + 0.5) / h, r / long_edge) for x, y, r in out]


def _check_spot(g, high2, x, y, r, min_depth, min_ratio):
    """(score, x, y, radius) if this dark dot looks like dust."""
    import cv2

    h, w = g.shape
    m = int(np.ceil(4.0 * r)) + 2
    x0, x1, y0, y1 = max(0, x - m), min(w, x + m + 1), max(0, y - m), min(h, y + m + 1)
    p = g[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)
    d2 = xx * xx + yy * yy
    ring = (d2 > (2.0 * r) ** 2) & (d2 < (4.0 * r) ** 2)
    if ring.sum() < 24:
        return None
    # Flatten a smooth gradient (sky) before judging anything.
    a = np.stack([xx[ring], yy[ring], np.ones(int(ring.sum()), np.float32)], 1)
    coef, *_ = np.linalg.lstsq(a, p[ring], rcond=None)
    diff = coef[0] * xx + coef[1] * yy + coef[2] - p  # positive = darker
    level = float(coef[2])
    if not 45.0 < level < 254.0:
        return None
    core = d2 <= max(1.0, (0.5 * r) ** 2)
    depth = float(diff[core].mean())
    if depth < min_depth or depth > 0.33 * level:
        return None  # invisible, or far too dark for dust
    noise = float(np.sqrt(high2[y0:y1, x0:x1][ring].mean()))
    uneven = float(diff[ring].std())
    # Averaging over the core beats pixel noise down; unevenness it does not.
    stands_out = depth / max(0.35, uneven * 0.75 + noise / max(1.0, r * 0.6))
    if stands_out < min_ratio or uneven > 5.0:
        return None
    if float(diff[ring].max()) > 0.75 * depth + 3.0 * noise:
        return None  # something as dark right next to it: part of a pattern
    soft = cv2.GaussianBlur(diff, (0, 0), max(0.6, r * 0.25))
    _n, lab, stats, cent = cv2.connectedComponentsWithStats(
        (soft > depth * 0.45).astype(np.uint8), connectivity=4
    )
    i = lab[y - y0, x - x0]
    if i == 0:
        return None
    bx, by, bw, bh, area = stats[i]
    if bx == 0 or by == 0 or bx + bw == p.shape[1] or by + bh == p.shape[0]:
        return None
    if min(bw, bh) / max(bw, bh) < 0.62 or area / (bw * bh) < 0.6:
        return None  # a line or an odd shape
    own = np.sqrt(area / np.pi)
    if not 0.45 * r < own < 2.2 * r:
        return None
    return (stands_out, float(cent[i][0] + x0), float(cent[i][1] + y0), float(own * 1.5 + 1.0))


def add_spots(mask, spots) -> int:
    """Mark spots in a HealMask. Returns how many were not covered already."""
    from raw_spot_heal import stamp_heal_brush

    h, w = mask.data.shape
    added = 0
    for x, y, r in spots:
        cx, cy = x * w, y * h
        if mask.data[min(h - 1, int(cy)), min(w - 1, int(cx))] > 0.5:
            continue
        stamp_heal_brush(mask, cx, cy, max(2.0, r * max(h, w)), 1.0, feather=0.35)
        added += 1
    return added
