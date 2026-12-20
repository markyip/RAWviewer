"""Composition guide overlays (rule of thirds, phi grid, golden spiral) for single-image view."""

from __future__ import annotations

import math
from typing import List, Tuple

from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsItem

from app_settings import COMPOSITION_GRIDS as _COMPOSITION_GRIDS

# Cycle order and labels come from app_settings.COMPOSITION_GRIDS so the
# Settings picker and the overlay can never disagree. "fine" is the dense
# alignment grid used while dragging Transform sliders (straighten /
# keystone); it is reachable through the normal grid cycle too.
GRID_MODES: Tuple[str, ...] = tuple(k for k, _ in _COMPOSITION_GRIDS)
_GRID_LABELS = dict(_COMPOSITION_GRIDS)
_GRID_LINE = QColor(200, 200, 200, 175)
_GRID_LINE_WIDTH_COSMETIC = 2  # screen pixels (GPU overlay)
_GRID_LINE_WIDTH_IMAGE = 2  # image pixels (legacy QLabel path)

# Phi grid (golden-ratio grid): divide each axis so the long : short segment ratio is φ.
# φ = (1 + √5) / 2  →  lines at 1/φ ≈ 0.618 and (1 − 1/φ) = 1/φ² ≈ 0.382 of width/height.
_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_INV_PHI = 1.0 / _PHI
_PHI_MINOR = 1.0 - _INV_PHI


def phi_grid_positions() -> Tuple[float, float]:
    """Normalized positions (minor, major) for vertical and horizontal phi-grid lines."""
    return _PHI_MINOR, _INV_PHI


# Golden spiral: which corner it winds into. 0..3 = no flip, flip
# horizontally, flip vertically, both (Shift+G cycles). Module state so every
# view (single, both compare panes, legacy QLabel path) draws the same one.
SPIRAL_ORIENTATIONS = 4
_spiral_orientation = 0
_SPIRAL_ARC_POINTS = 24  # polyline points per quarter arc


def set_spiral_orientation(orientation: int) -> int:
    global _spiral_orientation
    _spiral_orientation = int(orientation) % SPIRAL_ORIENTATIONS
    return _spiral_orientation


def spiral_orientation() -> int:
    return _spiral_orientation


def golden_spiral_geometry(
    width: float, height: float, orientation: int = 0, *, min_size: float = 2.0
) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[float, float]]]:
    """Golden-section subdivision of THIS frame and the spiral through it.

    Returns (divider lines as (x0, y0, x1, y1), spiral polyline points), in
    pixel coordinates of a ``width`` x ``height`` frame.

    The frame is split, not a golden rectangle letterboxed into it: each step
    cuts the current rectangle at 1/phi along one axis, alternating axes and
    turning inward (left, top, right, bottom), and draws a quarter arc across
    the piece cut off. On a 1.618:1 frame the pieces are squares and the arcs
    circles (the classic spiral); on 3:2, 16:9, 4:5 ... they stretch with the
    frame, Lightroom-style. The first cut runs across the long side, so a
    portrait photo gets the spiral turned 90 degrees, not squashed. Its eye
    is where the frame's diagonal crosses the first remainder's diagonal:
    phi^2 / (1 + phi^2) ~ 72.4% along each axis, on any aspect ratio;
    ``orientation`` mirrors it to the other three corners.
    """
    w, h = float(width), float(height)
    if w <= 0 or h <= 0:
        return [], []
    x0, y0, x1, y1 = 0.0, 0.0, w, h
    # Cut order turning clockwise inward; start across the long side.
    order = ("L", "T", "R", "B") if w >= h else ("T", "R", "B", "L")
    # Arc per cut side: corner that is its centre, and start angle (screen
    # coords, y down) -- consecutive arcs meet end to start.
    t_start = {"L": math.pi, "T": 1.5 * math.pi, "R": 0.0, "B": 0.5 * math.pi}
    lines: List[Tuple[float, float, float, float]] = []
    pts: List[Tuple[float, float]] = []
    for step in range(64):
        side = order[step % 4]
        if side in ("L", "R"):
            cut = (x1 - x0) * _INV_PHI
            if cut < min_size or (y1 - y0) < min_size:
                break
            if side == "L":
                px0, px1, x0 = x0, x0 + cut, x0 + cut
                cx, cy = px1, y1  # centre: bottom-right of the piece
                lines.append((px1, y0, px1, y1))
            else:
                px0, px1, x1 = x1 - cut, x1, x1 - cut
                cx, cy = px0, y0  # top-left
                lines.append((px0, y0, px0, y1))
            rx, ry = px1 - px0, y1 - y0
        else:
            cut = (y1 - y0) * _INV_PHI
            if cut < min_size or (x1 - x0) < min_size:
                break
            if side == "T":
                py0, py1, y0 = y0, y0 + cut, y0 + cut
                cx, cy = x0, py1  # bottom-left
                lines.append((x0, py1, x1, py1))
            else:
                py0, py1, y1 = y1 - cut, y1, y1 - cut
                cx, cy = x1, py0  # top-right
                lines.append((x0, py0, x1, py0))
            rx, ry = x1 - x0, py1 - py0
        a0 = t_start[side]
        first = 0 if not pts else 1  # arcs share their joining point
        for i in range(first, _SPIRAL_ARC_POINTS + 1):
            t = a0 + 0.5 * math.pi * i / _SPIRAL_ARC_POINTS
            pts.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
    o = int(orientation) % SPIRAL_ORIENTATIONS
    fx, fy = o in (1, 3), o in (2, 3)
    if fx or fy:
        def m(x, y):
            return (w - x if fx else x, h - y if fy else y)

        lines = [(*m(a, b), *m(c, d)) for a, b, c, d in lines]
        pts = [m(x, y) for x, y in pts]
    return lines, pts


def _draw_golden_spiral(painter: QPainter, w: float, h: float, *, cosmetic: bool) -> None:
    lines, pts = golden_spiral_geometry(w, h, _spiral_orientation)
    # Section lines fainter than the spiral, so the curve reads first.
    pen = _grid_pen(cosmetic=cosmetic)
    c = QColor(_GRID_LINE)
    c.setAlpha(110)
    pen.setColor(c)
    painter.setPen(pen)
    for a, b, cc, d in lines:
        painter.drawLine(QPointF(a, b), QPointF(cc, d))
    if len(pts) > 1:
        path = QPainterPath(QPointF(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(x, y)
        painter.setPen(_grid_pen(cosmetic=cosmetic))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)


def next_grid_mode(mode: str) -> str:
    try:
        idx = GRID_MODES.index(mode)
    except ValueError:
        idx = 0
    return GRID_MODES[(idx + 1) % len(GRID_MODES)]


def grid_mode_label(mode: str) -> str:
    return _GRID_LABELS.get(mode, "Off")


def _grid_pen(*, cosmetic: bool) -> QPen:
    pen = QPen(_GRID_LINE)
    pen.setWidth(_GRID_LINE_WIDTH_COSMETIC if cosmetic else _GRID_LINE_WIDTH_IMAGE)
    pen.setStyle(Qt.PenStyle.SolidLine)
    if cosmetic:
        pen.setCosmetic(True)
    return pen


def draw_composition_grid(
    painter: QPainter,
    width: int,
    height: int,
    mode: str,
    *,
    cosmetic: bool = False,
) -> None:
    """Draw guide lines in image pixel coordinates (0,0)–(width,height)."""
    if mode == "off" or width <= 0 or height <= 0:
        return
    w, h = float(width), float(height)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(_grid_pen(cosmetic=cosmetic))
    if mode in ("thirds", "thirds_diagonal"):
        for i in (1, 2):
            x = w * i / 3.0
            y = h * i / 3.0
            painter.drawLine(int(round(x)), 0, int(round(x)), height)
            painter.drawLine(0, int(round(y)), width, int(round(y)))
    if mode in ("diagonal", "thirds_diagonal"):
        painter.drawLine(0, 0, width, height)
        painter.drawLine(width, 0, 0, height)
    if mode == "golden":
        for t in phi_grid_positions():
            x = w * t
            y = h * t
            painter.drawLine(int(round(x)), 0, int(round(x)), height)
            painter.drawLine(0, int(round(y)), width, int(round(y)))
    if mode == "golden_spiral":
        _draw_golden_spiral(painter, w, h, cosmetic=cosmetic)
    if mode == "fine":
        # ~9x9 mesh with slightly fainter lines so it reads as a reference
        # lattice rather than competing with the image.
        pen = _grid_pen(cosmetic=cosmetic)
        c = QColor(_GRID_LINE)
        c.setAlpha(120)
        pen.setColor(c)
        painter.setPen(pen)
        n = 9
        for i in range(1, n):
            x = w * i / n
            y = h * i / n
            painter.drawLine(int(round(x)), 0, int(round(x)), height)
            painter.drawLine(0, int(round(y)), width, int(round(y)))
    painter.restore()


class CompositionGridGraphicsItem(QGraphicsItem):
    """Non-interactive grid overlay in GPU image scene coordinates (image pixels)."""

    def __init__(self) -> None:
        super().__init__()
        self._mode = "off"
        self._w = 0
        self._h = 0
        self.setZValue(8)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, False)

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, max(0.0, self._w), max(0.0, self._h))

    def paint(self, painter: QPainter, option, widget=None) -> None:
        draw_composition_grid(
            painter, int(self._w), int(self._h), self._mode, cosmetic=True
        )

    def set_grid(self, width: int, height: int, mode: str) -> None:
        if mode not in GRID_MODES:
            mode = "off"
        self.prepareGeometryChange()
        self._w = max(0, int(width))
        self._h = max(0, int(height))
        self._mode = mode
        visible = mode != "off" and self._w > 0 and self._h > 0
        self.setVisible(visible)
        self.update()
