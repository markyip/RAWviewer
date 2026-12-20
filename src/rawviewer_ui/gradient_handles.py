"""Editable gradient masks: the geometry behind their on-photo handles.

Lightroom-style handles for a placed Linear or Radial Gradient:

Linear -- three lines across the photo. Full effect at the start line, none
at the end line, half way at the centre line, which carries the pin.
  * drag the pin                 -> move the whole gradient
  * drag the centre line         -> rotate about the pin
  * drag the start or end line   -> widen / narrow the fade (feather)

Radial -- an ellipse with a dashed inner ellipse where the fade starts.
  * drag the pin                 -> move
  * drag a side handle           -> resize that axis (Shift: both, in proportion)
  * drag the outline             -> resize both axes together
  * drag the inner ellipse       -> feather
  * drag just outside the outline -> rotate

Shift snaps any angle to 15 degree steps.

Everything here is plain geometry on the normalized parameter dicts the mask
layers already store (``gradient_params``), so it can be tested without a
window. Linear: ``x0, y0, x1, y1``. Radial: ``cx, cy, rx, ry, feather,
invert``, plus ``angle`` in degrees (absent means 0). Positions are fractions
of the image width / height; rx is a fraction of the width and ry of the
height, as ``raw_range_masks.radial_gradient_alpha`` reads them.
"""

from __future__ import annotations

import math

ANGLE_SNAP_DEG = 15.0
PIN_HIT_PX = 10.0
LINE_HIT_PX = 6.0
SIDE_HANDLE_HIT_PX = 9.0
ROTATE_BAND_PX = (6.0, 26.0)  # outside a radial outline: where rotate starts / ends
MIN_SPAN_PX = 4.0

# Parts a press can grab.
MOVE = "move"
ROTATE = "rotate"
LINEAR_START = "start"
LINEAR_END = "end"
RADIAL_RX_POS = "rx+"
RADIAL_RX_NEG = "rx-"
RADIAL_RY_POS = "ry+"
RADIAL_RY_NEG = "ry-"
RADIAL_SCALE = "scale"
RADIAL_FEATHER = "feather"


def snap_angle(rad: float, step_deg: float = ANGLE_SNAP_DEG) -> float:
    step = math.radians(step_deg)
    return round(rad / step) * step


def snap_direction(p0: tuple, p1: tuple, step_deg: float = ANGLE_SNAP_DEG) -> tuple:
    """``p1`` moved so p0->p1 points at the nearest ``step_deg`` angle."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return p1
    a = snap_angle(math.atan2(dy, dx), step_deg)
    return (p0[0] + length * math.cos(a), p0[1] + length * math.sin(a))


# ----------------------------------------------------------------- linear
def linear_points(params: dict, w: float, h: float) -> tuple:
    """(start, end) in image pixels."""
    return (
        (float(params.get("x0", 0.5)) * w, float(params.get("y0", 0.0)) * h),
        (float(params.get("x1", 0.5)) * w, float(params.get("y1", 1.0)) * h),
    )


def _linear_params(p0: tuple, p1: tuple, w: float, h: float, base: dict) -> dict:
    out = dict(base)
    out.update(x0=p0[0] / w, y0=p0[1] / h, x1=p1[0] / w, y1=p1[1] / h)
    return out


def _axis(p0: tuple, p1: tuple) -> tuple:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (0.0, 1.0), 0.0
    return (dx / length, dy / length), length


def linear_hit(params: dict, w: float, h: float, q: tuple, scale: float) -> str | None:
    """Which part of a linear gradient a press at image point ``q`` grabs.

    ``scale`` is screen pixels per image pixel, so tolerances stay a constant
    size on screen at any zoom.
    """
    p0, p1 = linear_points(params, w, h)
    c = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
    s = max(1e-6, float(scale))
    if math.hypot(q[0] - c[0], q[1] - c[1]) * s <= PIN_HIT_PX:
        return MOVE
    u, _length = _axis(p0, p1)
    # Distance to each line (they run perpendicular to the axis) is the
    # point's offset ALONG the axis.
    d_start = abs((q[0] - p0[0]) * u[0] + (q[1] - p0[1]) * u[1]) * s
    d_end = abs((q[0] - p1[0]) * u[0] + (q[1] - p1[1]) * u[1]) * s
    d_mid = abs((q[0] - c[0]) * u[0] + (q[1] - c[1]) * u[1]) * s
    best = min(
        ((d_start, LINEAR_START), (d_end, LINEAR_END), (d_mid, ROTATE)),
        key=lambda t: t[0],
    )
    return best[1] if best[0] <= LINE_HIT_PX else None


def linear_drag(
    part: str,
    start: dict,
    w: float,
    h: float,
    q0: tuple,
    q: tuple,
    *,
    shift: bool = False,
) -> dict:
    """New params after dragging ``part`` from ``q0`` to ``q`` (image pixels)."""
    p0, p1 = linear_points(start, w, h)
    if part == MOVE:
        dx, dy = q[0] - q0[0], q[1] - q0[1]
        return _linear_params(
            (p0[0] + dx, p0[1] + dy), (p1[0] + dx, p1[1] + dy), w, h, start
        )
    if part == ROTATE:
        c = ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)
        turn = math.atan2(q[1] - c[1], q[0] - c[0]) - math.atan2(q0[1] - c[1], q0[0] - c[0])
        u, length = _axis(p0, p1)
        a = math.atan2(u[1], u[0]) + turn
        if shift:
            a = snap_angle(a)
        half = length / 2.0
        ca, sa = math.cos(a), math.sin(a)
        return _linear_params(
            (c[0] - half * ca, c[1] - half * sa),
            (c[0] + half * ca, c[1] + half * sa),
            w,
            h,
            start,
        )
    if part in (LINEAR_START, LINEAR_END):
        # Slide the grabbed line along the axis; the other stays put. It may
        # not cross over (that would flip which side gets the effect).
        moving, fixed = (p0, p1) if part == LINEAR_START else (p1, p0)
        u, _length = _axis(fixed, moving)
        t = (q[0] - fixed[0]) * u[0] + (q[1] - fixed[1]) * u[1]
        t = max(MIN_SPAN_PX, t)
        moved = (fixed[0] + t * u[0], fixed[1] + t * u[1])
        if part == LINEAR_START:
            return _linear_params(moved, fixed, w, h, start)
        return _linear_params(fixed, moved, w, h, start)
    return dict(start)


# ----------------------------------------------------------------- radial
def radial_geometry(params: dict, w: float, h: float) -> tuple:
    """(centre, rx_px, ry_px, angle_rad) in image pixels."""
    c = (float(params.get("cx", 0.5)) * w, float(params.get("cy", 0.5)) * h)
    rx = max(1e-3, abs(float(params.get("rx", 0.25))) * w)
    ry = max(1e-3, abs(float(params.get("ry", 0.25))) * h)
    return c, rx, ry, math.radians(float(params.get("angle", 0.0) or 0.0))


def radial_side_points(params: dict, w: float, h: float) -> dict:
    """Image-pixel positions of the four side handles."""
    c, rx, ry, a = radial_geometry(params, w, h)
    ca, sa = math.cos(a), math.sin(a)
    return {
        RADIAL_RX_POS: (c[0] + rx * ca, c[1] + rx * sa),
        RADIAL_RX_NEG: (c[0] - rx * ca, c[1] - rx * sa),
        RADIAL_RY_POS: (c[0] - ry * sa, c[1] + ry * ca),
        RADIAL_RY_NEG: (c[0] + ry * sa, c[1] - ry * ca),
    }


def _radial_local(c: tuple, a: float, q: tuple) -> tuple:
    """``q`` in the ellipse's own (unrotated) frame, centred on ``c``."""
    dx, dy = q[0] - c[0], q[1] - c[1]
    ca, sa = math.cos(a), math.sin(a)
    return dx * ca + dy * sa, -dx * sa + dy * ca


def _radial_dist(c, rx, ry, a, q) -> float:
    """1.0 on the outline, 0 at the centre."""
    lx, ly = _radial_local(c, a, q)
    return math.hypot(lx / rx, ly / ry)


def radial_hit(params: dict, w: float, h: float, q: tuple, scale: float) -> str | None:
    c, rx, ry, a = radial_geometry(params, w, h)
    s = max(1e-6, float(scale))
    if math.hypot(q[0] - c[0], q[1] - c[1]) * s <= PIN_HIT_PX:
        return MOVE
    for part, pt in radial_side_points(params, w, h).items():
        if math.hypot(q[0] - pt[0], q[1] - pt[1]) * s <= SIDE_HANDLE_HIT_PX:
            return part
    d = _radial_dist(c, rx, ry, a, q)
    # Screen distance from the outline, measured along the ray from the centre.
    ray_px = math.hypot(q[0] - c[0], q[1] - c[1]) * s
    per_unit = ray_px / d if d > 1e-6 else 0.0  # screen px per unit of d on this ray
    outline_px = (d - 1.0) * per_unit
    feather = max(0.02, min(1.0, float(params.get("feather", 0.5))))
    inner_px = (d - (1.0 - feather)) * per_unit
    if abs(outline_px) <= LINE_HIT_PX:
        return RADIAL_SCALE
    if feather < 0.98 and abs(inner_px) <= LINE_HIT_PX:
        return RADIAL_FEATHER
    if ROTATE_BAND_PX[0] < outline_px <= ROTATE_BAND_PX[1]:
        return ROTATE
    return None


def radial_drag(
    part: str,
    start: dict,
    w: float,
    h: float,
    q0: tuple,
    q: tuple,
    *,
    shift: bool = False,
) -> dict:
    c, rx, ry, a = radial_geometry(start, w, h)
    out = dict(start)
    if part == MOVE:
        out["cx"] = (c[0] + q[0] - q0[0]) / w
        out["cy"] = (c[1] + q[1] - q0[1]) / h
        return out
    if part == ROTATE:
        turn = math.atan2(q[1] - c[1], q[0] - c[0]) - math.atan2(q0[1] - c[1], q0[0] - c[0])
        na = a + turn
        if shift:
            na = snap_angle(na)
        deg = math.degrees(na)
        deg = (deg + 180.0) % 360.0 - 180.0
        out["angle"] = round(deg, 4)
        return out
    if part in (RADIAL_RX_POS, RADIAL_RX_NEG, RADIAL_RY_POS, RADIAL_RY_NEG):
        lx, ly = _radial_local(c, a, q)
        if part in (RADIAL_RX_POS, RADIAL_RX_NEG):
            nrx = max(MIN_SPAN_PX, abs(lx))
            nry = ry * (nrx / rx) if shift else ry
        else:
            nry = max(MIN_SPAN_PX, abs(ly))
            nrx = rx * (nry / ry) if shift else rx
        out["rx"] = nrx / w
        out["ry"] = nry / h
        return out
    if part == RADIAL_SCALE:
        d0 = math.hypot(q0[0] - c[0], q0[1] - c[1])
        d1 = math.hypot(q[0] - c[0], q[1] - c[1])
        if d0 < 1e-6:
            return out
        f = d1 / d0
        f = max(f, MIN_SPAN_PX / max(1e-6, min(rx, ry)))
        out["rx"] = rx * f / w
        out["ry"] = ry * f / h
        return out
    if part == RADIAL_FEATHER:
        d = _radial_dist(c, rx, ry, a, q)
        inner = max(0.0, min(0.98, d))
        out["feather"] = round(max(0.02, min(1.0, 1.0 - inner)), 4)
        return out
    return out


def hit(kind: str, params: dict, w: float, h: float, q: tuple, scale: float) -> str | None:
    if kind == "linear":
        return linear_hit(params, w, h, q, scale)
    if kind == "radial":
        return radial_hit(params, w, h, q, scale)
    return None


def drag(kind, part, start, w, h, q0, q, *, shift=False) -> dict:
    if kind == "linear":
        return linear_drag(part, start, w, h, q0, q, shift=shift)
    if kind == "radial":
        return radial_drag(part, start, w, h, q0, q, shift=shift)
    return dict(start)


def clip_line_to_rect(p: tuple, d: tuple, w: float, h: float) -> tuple | None:
    """The segment of the infinite line through ``p`` along ``d`` inside [0,w]x[0,h]."""
    t_lo, t_hi = -1e12, 1e12
    for pc, dc, lo, hi in ((p[0], d[0], 0.0, w), (p[1], d[1], 0.0, h)):
        if abs(dc) < 1e-12:
            if pc < lo or pc > hi:
                return None
            continue
        t1, t2 = (lo - pc) / dc, (hi - pc) / dc
        if t1 > t2:
            t1, t2 = t2, t1
        t_lo, t_hi = max(t_lo, t1), min(t_hi, t2)
    if t_lo > t_hi:
        return None
    return (p[0] + t_lo * d[0], p[1] + t_lo * d[1]), (p[0] + t_hi * d[0], p[1] + t_hi * d[1])
