"""Minimalist geometric line-icon library for RAWviewer.

Every icon is rendered on a crisp 16×16 logical grid at 2× HiDPI using a unified
1.45px rounded stroke weight and clean darkroom geometry — replacing mixed
FontAwesome solid/regular weights and raw Unicode glyphs with one consistent
visual language.

Each icon returns a multi-state ``QIcon``:
- ``Normal / Off``: muted warm ink (``theme.INK_MUTED`` or caller color)
- ``Active / Off``: bright ink (``theme.INK``)
- ``Normal / On`` & ``Active / On``: warm Ember accent (``theme.EMBER``)
- ``Disabled``: faint ink (``theme.INK_FAINT``)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

import theme

_ICON_CACHE: Dict[Tuple[str, int, str, str], QIcon] = {}


def _draw_glyph(p: QPainter, name: str, color: QColor) -> None:
    """Draw a 16×16 logical-space minimalist line glyph."""
    pen = QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    if name == "dodge":
        # Minimalist sun — bright central ring + 8 short cardinal/diagonal rays
        p.drawEllipse(QPointF(8.0, 8.0), 3.0, 3.0)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            p.drawLine(
                QPointF(8.0 + 4.8 * math.cos(rad), 8.0 + 4.8 * math.sin(rad)),
                QPointF(8.0 + 6.4 * math.cos(rad), 8.0 + 6.4 * math.sin(rad)),
            )

    elif name == "burn":
        # Minimalist waxing crescent / darken moon
        path = QPainterPath()
        path.moveTo(10.8, 3.2)
        path.arcTo(QRectF(3.0, 3.0, 10.0, 10.0), 58, 224)
        path.cubicTo(11.4, 12.6, 8.2, 10.6, 8.2, 7.6)
        path.cubicTo(8.2, 5.2, 9.4, 3.9, 10.8, 3.2)
        p.drawPath(path)

    elif name == "eye_shut":
        # Closed lid with three lashes
        path = QPainterPath()
        path.moveTo(1.8, 6.4)
        path.quadTo(8.0, 12.6, 14.2, 6.4)
        p.drawPath(path)
        p.drawLine(QPointF(8.0, 9.6), QPointF(8.0, 12.4))
        p.drawLine(QPointF(4.3, 8.4), QPointF(2.9, 10.8))
        p.drawLine(QPointF(11.7, 8.4), QPointF(13.1, 10.8))

    elif name == "erase":
        # Minimalist angled eraser block + baseline
        path = QPainterPath()
        path.moveTo(4.0, 12.8)
        path.lineTo(13.2, 12.8)
        p.drawPath(path)
        body = QPainterPath()
        body.moveTo(5.2, 12.6)
        body.lineTo(2.8, 10.2)
        body.lineTo(8.8, 4.2)
        body.lineTo(12.6, 8.0)
        body.lineTo(8.0, 12.6)
        body.closeSubpath()
        p.drawPath(body)
        p.drawLine(QPointF(6.2, 6.8), QPointF(10.0, 10.6))

    elif name == "heal":
        # Clean diagonal plaster / healing capsule with 2 subtle dots
        p.save()
        p.translate(8.0, 8.0)
        p.rotate(-45.0)
        p.drawRoundedRect(QRectF(-6.0, -2.7, 12.0, 5.4), 2.7, 2.7)
        p.drawLine(QPointF(-2.2, -2.5), QPointF(-2.2, 2.5))
        p.drawLine(QPointF(2.2, -2.5), QPointF(2.2, 2.5))
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(0.0, -0.8), 0.75, 0.75)
        p.drawEllipse(QPointF(0.0, 0.9), 0.75, 0.75)
        p.restore()

    elif name == "brush":
        # Tapered minimalist artist brush
        p.drawLine(QPointF(12.8, 3.2), QPointF(7.2, 8.8))
        tip = QPainterPath()
        tip.moveTo(7.2, 8.8)
        tip.cubicTo(5.6, 8.8, 4.4, 10.0, 4.0, 11.4)
        tip.cubicTo(3.8, 12.2, 3.2, 12.6, 2.6, 12.8)
        tip.cubicTo(4.4, 13.2, 6.6, 12.6, 7.6, 11.2)
        tip.cubicTo(8.2, 10.4, 8.0, 9.4, 7.2, 8.8)
        p.drawPath(tip)

    elif name == "linear":
        # Parallel graduated bars inside an open frame
        p.drawLine(QPointF(2.8, 4.2), QPointF(13.2, 4.2))
        thin = QPen(color, 1.25, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
        p.setPen(thin)
        p.drawLine(QPointF(2.8, 8.0), QPointF(13.2, 8.0))
        p.setPen(pen)
        p.drawLine(QPointF(2.8, 11.8), QPointF(13.2, 11.8))
        p.drawLine(QPointF(8.0, 4.2), QPointF(8.0, 11.8))

    elif name == "radial":
        # Concentric ellipse + dashed outer halo
        p.drawEllipse(QPointF(8.0, 8.0), 2.4, 2.4)
        dashed = QPen(color, 1.35, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
        p.setPen(dashed)
        p.drawEllipse(QPointF(8.0, 8.0), 5.8, 4.6)

    elif name == "face":
        # Minimalist portrait head & shoulders inside subtle focus corners
        p.drawEllipse(QPointF(8.0, 6.0), 2.6, 2.6)
        arc = QPainterPath()
        arc.moveTo(3.6, 13.0)
        arc.cubicTo(4.0, 10.3, 6.0, 9.6, 8.0, 9.6)
        arc.cubicTo(10.0, 9.6, 12.0, 10.3, 12.4, 13.0)
        p.drawPath(arc)

    elif name == "luma":
        # Clean half-filled contrast / luminance circle
        p.drawEllipse(QPointF(8.0, 8.0), 5.4, 5.4)
        half = QPainterPath()
        half.moveTo(8.0, 2.6)
        half.arcTo(QRectF(2.6, 2.6, 10.8, 10.8), 90, -180)
        half.closeSubpath()
        p.fillPath(half, QBrush(color))

    elif name == "color":
        # Minimalist precision eyedropper
        p.drawLine(QPointF(10.2, 3.0), QPointF(13.0, 5.8))
        p.drawLine(QPointF(8.8, 4.4), QPointF(11.6, 7.2))
        body = QPainterPath()
        body.moveTo(9.4, 5.0)
        body.lineTo(4.4, 10.0)
        body.lineTo(3.4, 12.6)
        body.lineTo(6.0, 11.6)
        body.lineTo(11.0, 6.6)
        p.drawPath(body)

    elif name == "ai_click":
        # Precision crosshair target
        p.drawEllipse(QPointF(8.0, 8.0), 4.0, 4.0)
        p.drawLine(QPointF(8.0, 2.2), QPointF(8.0, 4.6))
        p.drawLine(QPointF(8.0, 11.4), QPointF(8.0, 13.8))
        p.drawLine(QPointF(2.2, 8.0), QPointF(4.6, 8.0))
        p.drawLine(QPointF(11.4, 8.0), QPointF(13.8, 8.0))
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(8.0, 8.0), 1.1, 1.1)

    elif name == "subject":
        # Minimalist subject-frame brackets + 4-point spark
        c = 3.2
        p.drawLine(QPointF(2.6, 5.4), QPointF(2.6, 2.6))
        p.drawLine(QPointF(2.6, 2.6), QPointF(5.4, 2.6))
        p.drawLine(QPointF(10.6, 2.6), QPointF(13.4, 2.6))
        p.drawLine(QPointF(13.4, 2.6), QPointF(13.4, 5.4))
        p.drawLine(QPointF(2.6, 10.6), QPointF(2.6, 13.4))
        p.drawLine(QPointF(2.6, 13.4), QPointF(5.4, 13.4))
        p.drawLine(QPointF(10.6, 13.4), QPointF(13.4, 13.4))
        p.drawLine(QPointF(13.4, 13.4), QPointF(13.4, 10.6))
        spark = QPainterPath()
        spark.moveTo(8.0, 8.0 - c)
        spark.quadTo(8.0, 8.0, 8.0 + c, 8.0)
        spark.quadTo(8.0, 8.0, 8.0, 8.0 + c)
        spark.quadTo(8.0, 8.0, 8.0 - c, 8.0)
        spark.quadTo(8.0, 8.0, 8.0, 8.0 - c)
        p.drawPath(spark)

    elif name == "sky":
        # Clean minimalist cloud silhouette
        path = QPainterPath()
        path.moveTo(4.6, 11.6)
        path.lineTo(11.6, 11.6)
        path.cubicTo(13.2, 11.6, 13.8, 10.2, 13.4, 9.0)
        path.cubicTo(13.0, 7.9, 11.9, 7.5, 11.1, 7.6)
        path.cubicTo(10.7, 5.6, 8.9, 4.4, 7.0, 4.9)
        path.cubicTo(5.5, 5.3, 4.6, 6.6, 4.6, 8.0)
        path.cubicTo(3.2, 8.2, 2.5, 9.3, 2.8, 10.5)
        path.cubicTo(3.0, 11.2, 3.8, 11.6, 4.6, 11.6)
        p.drawPath(path)

    elif name == "depth":
        # Stacked isometric depth planes
        top = QPainterPath()
        top.moveTo(8.0, 3.0)
        top.lineTo(13.2, 5.8)
        top.lineTo(8.0, 8.6)
        top.lineTo(2.8, 5.8)
        top.closeSubpath()
        p.drawPath(top)
        p.drawLine(QPointF(2.8, 8.4), QPointF(8.0, 11.2))
        p.drawLine(QPointF(8.0, 11.2), QPointF(13.2, 8.4))
        p.drawLine(QPointF(2.8, 10.8), QPointF(8.0, 13.6))
        p.drawLine(QPointF(8.0, 13.6), QPointF(13.2, 10.8))

    elif name == "bokeh":
        # Sharp inner circle + soft dotted outer bokeh ring
        p.drawEllipse(QPointF(8.0, 8.0), 2.5, 2.5)
        dotted = QPen(color, 1.45, Qt.PenStyle.DotLine, Qt.PenCapStyle.RoundCap)
        p.setPen(dotted)
        p.drawEllipse(QPointF(8.0, 8.0), 5.6, 5.6)

    elif name == "eye":
        # Clean minimalist open eye
        path = QPainterPath()
        path.moveTo(2.2, 8.0)
        path.quadTo(8.0, 3.0, 13.8, 8.0)
        path.quadTo(8.0, 13.0, 2.2, 8.0)
        p.drawPath(path)
        p.drawEllipse(QPointF(8.0, 8.0), 1.9, 1.9)

    elif name == "edge_assist":
        # Magnetic edge-snap frame (clean rounded square + corner nodes)
        p.drawRoundedRect(QRectF(3.4, 3.4, 9.2, 9.2), 1.8, 1.8)
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        for cx, cy in ((3.4, 3.4), (12.6, 3.4), (3.4, 12.6), (12.6, 12.6)):
            p.drawEllipse(QPointF(cx, cy), 1.15, 1.15)

    elif name == "invert":
        # Square with diagonal half-fill (distinct from circular luma)
        p.drawRoundedRect(QRectF(3.0, 3.0, 10.0, 10.0), 2.0, 2.0)
        tri = QPainterPath()
        tri.moveTo(12.6, 3.4)
        tri.lineTo(12.6, 12.6)
        tri.lineTo(3.4, 12.6)
        tri.closeSubpath()
        p.fillPath(tri, QBrush(color))

    elif name == "effect":
        # Minimalist power / bypass glyph
        p.drawLine(QPointF(8.0, 2.6), QPointF(8.0, 7.6))
        arc = QPainterPath()
        arc.arcMoveTo(QRectF(3.2, 3.6, 9.6, 9.6), 52)
        arc.arcTo(QRectF(3.2, 3.6, 9.6, 9.6), 52, -284)
        p.drawPath(arc)

    elif name == "duplicate":
        # Clean overlapping twin squares
        p.drawRoundedRect(QRectF(5.6, 5.6, 7.4, 7.4), 1.5, 1.5)
        back = QPainterPath()
        back.moveTo(5.6, 10.4)
        back.lineTo(4.0, 10.4)
        back.quadTo(3.0, 10.4, 3.0, 9.4)
        back.lineTo(3.0, 4.0)
        back.quadTo(3.0, 3.0, 4.0, 3.0)
        back.lineTo(9.4, 3.0)
        back.quadTo(10.4, 3.0, 10.4, 4.0)
        back.lineTo(10.4, 5.6)
        p.drawPath(back)

    elif name == "delete":
        # Clean minimalist trash can
        p.drawLine(QPointF(3.2, 4.6), QPointF(12.8, 4.6))
        p.drawLine(QPointF(6.2, 3.0), QPointF(9.8, 3.0))
        body = QPainterPath()
        body.moveTo(4.6, 4.6)
        body.lineTo(5.2, 12.8)
        body.quadTo(5.3, 13.4, 6.0, 13.4)
        body.lineTo(10.0, 13.4)
        body.quadTo(10.7, 13.4, 10.8, 12.8)
        body.lineTo(11.4, 4.6)
        p.drawPath(body)
        p.drawLine(QPointF(6.8, 7.2), QPointF(6.8, 11.0))
        p.drawLine(QPointF(9.2, 7.2), QPointF(9.2, 11.0))

    elif name == "add":
        p.drawLine(QPointF(8.0, 3.4), QPointF(8.0, 12.6))
        p.drawLine(QPointF(3.4, 8.0), QPointF(12.6, 8.0))

    elif name == "subtract":
        p.drawLine(QPointF(3.4, 8.0), QPointF(12.6, 8.0))

    elif name == "intersect":
        # Minimalist overlapping circles (Venn intersection)
        p.drawEllipse(QPointF(6.2, 8.0), 3.6, 3.6)
        p.drawEllipse(QPointF(9.8, 8.0), 3.6, 3.6)

    elif name == "compare":
        # Split before/after frame
        p.drawRoundedRect(QRectF(2.4, 3.4, 11.2, 9.2), 1.6, 1.6)
        p.drawLine(QPointF(8.0, 2.4), QPointF(8.0, 13.6))

    elif name == "export":
        # Clean share / export tray + upward arrow
        tray = QPainterPath()
        tray.moveTo(3.4, 9.6)
        tray.lineTo(3.4, 12.2)
        tray.quadTo(3.4, 13.0, 4.2, 13.0)
        tray.lineTo(11.8, 13.0)
        tray.quadTo(12.6, 13.0, 12.6, 12.2)
        tray.lineTo(12.6, 9.6)
        p.drawPath(tray)
        p.drawLine(QPointF(8.0, 10.2), QPointF(8.0, 3.2))
        p.drawLine(QPointF(5.4, 5.8), QPointF(8.0, 3.2))
        p.drawLine(QPointF(10.6, 5.8), QPointF(8.0, 3.2))

    elif name == "dock_left":
        p.drawRoundedRect(QRectF(2.6, 3.2, 10.8, 9.6), 1.6, 1.6)
        p.drawLine(QPointF(6.4, 3.4), QPointF(6.4, 12.6))
        p.drawLine(QPointF(10.6, 8.0), QPointF(8.2, 8.0))
        p.drawLine(QPointF(9.4, 6.7), QPointF(8.1, 8.0))
        p.drawLine(QPointF(9.4, 9.3), QPointF(8.1, 8.0))

    elif name == "dock_right":
        p.drawRoundedRect(QRectF(2.6, 3.2, 10.8, 9.6), 1.6, 1.6)
        p.drawLine(QPointF(9.6, 3.4), QPointF(9.6, 12.6))
        p.drawLine(QPointF(5.4, 8.0), QPointF(7.8, 8.0))
        p.drawLine(QPointF(6.6, 6.7), QPointF(7.9, 8.0))
        p.drawLine(QPointF(6.6, 9.3), QPointF(7.9, 8.0))

    elif name == "reset":
        # Clean counter-clockwise reset arc
        arc = QPainterPath()
        arc.arcMoveTo(QRectF(3.2, 3.2, 9.6, 9.6), 45)
        arc.arcTo(QRectF(3.2, 3.2, 9.6, 9.6), 45, -295)
        p.drawPath(arc)
        p.drawLine(QPointF(3.2, 3.4), QPointF(3.2, 6.6))
        p.drawLine(QPointF(3.2, 6.6), QPointF(6.4, 6.6))

    elif name == "wand":
        # Clean magic wand + spark
        p.drawLine(QPointF(3.2, 12.8), QPointF(10.4, 5.6))
        p.drawLine(QPointF(11.4, 2.6), QPointF(11.4, 4.6))
        p.drawLine(QPointF(10.4, 3.6), QPointF(12.4, 3.6))
        p.drawLine(QPointF(12.6, 7.6), QPointF(12.6, 9.0))
        p.drawLine(QPointF(11.9, 8.3), QPointF(13.3, 8.3))

    elif name == "copy":
        _draw_glyph(p, "duplicate", color)

    elif name == "paste":
        # Clean clipboard
        p.drawRoundedRect(QRectF(3.8, 4.2, 8.4, 9.2), 1.4, 1.4)
        p.drawRoundedRect(QRectF(6.0, 2.6, 4.0, 2.2), 0.8, 0.8)

    elif name == "tool_light":
        p.drawEllipse(QPointF(8.0, 8.0), 2.7, 2.7)
        for i in range(8):
            a = i * math.pi / 4
            c, sn = math.cos(a), math.sin(a)
            p.drawLine(QPointF(8 + 4.7 * c, 8 + 4.7 * sn), QPointF(8 + 6.1 * c, 8 + 6.1 * sn))

    elif name == "tool_color":
        # Thermometer: white balance
        p.drawRoundedRect(QRectF(5.6, 1.9, 3.2, 8.6), 1.6, 1.6)
        p.setBrush(QBrush(color))
        p.drawEllipse(QPointF(7.2, 11.6), 2.1, 2.1)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for y in (3.8, 6.2, 8.6):
            p.drawLine(QPointF(11.0, y), QPointF(12.8, y))

    elif name == "tool_curve":
        p.drawRoundedRect(QRectF(2.2, 2.2, 11.6, 11.6), 1.6, 1.6)
        path = QPainterPath(QPointF(4.4, 11.6))
        path.cubicTo(QPointF(7.4, 11.4), QPointF(8.4, 4.8), QPointF(11.6, 4.4))
        p.drawPath(path)

    elif name == "tool_mixer":
        # Three faders at different heights
        for x, y in ((3.8, 9.8), (8.0, 5.4), (12.2, 8.6)):
            p.drawLine(QPointF(x, 2.6), QPointF(x, y - 1.6))
            p.drawLine(QPointF(x, y + 1.6), QPointF(x, 13.4))
            p.drawEllipse(QPointF(x, y), 1.5, 1.5)

    elif name == "tool_grade":
        # Three overlapping wheels: shadows, midtones, highlights
        p.drawEllipse(QPointF(8.0, 5.7), 3.3, 3.3)
        p.drawEllipse(QPointF(5.7, 9.9), 3.3, 3.3)
        p.drawEllipse(QPointF(10.3, 9.9), 3.3, 3.3)

    elif name == "tool_detail":
        path = QPainterPath(QPointF(8.0, 2.8))
        path.lineTo(13.8, 13.0)
        path.lineTo(2.2, 13.0)
        path.closeSubpath()
        p.drawPath(path)

    elif name == "tool_effects":
        for cx, cy, r in ((6.4, 8.8, 4.4), (12.2, 4.0, 2.1)):
            path = QPainterPath(QPointF(cx, cy - r))
            path.quadTo(QPointF(cx, cy), QPointF(cx + r, cy))
            path.quadTo(QPointF(cx, cy), QPointF(cx, cy + r))
            path.quadTo(QPointF(cx, cy), QPointF(cx - r, cy))
            path.quadTo(QPointF(cx, cy), QPointF(cx, cy - r))
            p.drawPath(path)

    elif name == "tool_crop":
        p.drawLine(QPointF(4.6, 1.8), QPointF(4.6, 11.4))
        p.drawLine(QPointF(4.6, 11.4), QPointF(14.2, 11.4))
        p.drawLine(QPointF(1.8, 4.6), QPointF(11.4, 4.6))
        p.drawLine(QPointF(11.4, 4.6), QPointF(11.4, 14.2))

    elif name == "tool_local":
        _draw_glyph(p, "brush", color)

    elif name == "tool_masks":
        pen.setDashPattern([1.6, 2.0])
        p.setPen(pen)
        p.drawEllipse(QPointF(8.0, 8.0), 5.8, 5.8)

    elif name == "tool_looks":
        # A stack of prints
        p.drawRoundedRect(QRectF(2.2, 5.0, 8.8, 8.8), 1.4, 1.4)
        path = QPainterPath(QPointF(5.0, 2.4))
        path.lineTo(12.0, 2.4)
        path.quadTo(QPointF(13.8, 2.4), QPointF(13.8, 4.2))
        path.lineTo(13.8, 11.0)
        p.drawPath(path)

    elif name == "tool_favorites":
        path = QPainterPath()
        for i in range(10):
            a = -math.pi / 2 + i * math.pi / 5
            r = 6.2 if i % 2 == 0 else 2.7
            pt = QPointF(8 + r * math.cos(a), 8.5 + r * math.sin(a))
            path.moveTo(pt) if i == 0 else path.lineTo(pt)
        path.closeSubpath()
        p.drawPath(path)

    elif name in ("undo", "redo"):
        # An arrow that turns back (or on)
        if name == "redo":
            p.translate(16.0, 0.0)
            p.scale(-1.0, 1.0)
        path = QPainterPath(QPointF(3.0, 6.2))
        path.lineTo(QPointF(9.4, 6.2))
        path.cubicTo(QPointF(14.0, 6.2), QPointF(14.0, 12.8), QPointF(9.4, 12.8))
        path.lineTo(QPointF(6.0, 12.8))
        p.drawPath(path)
        p.drawLine(QPointF(3.0, 6.2), QPointF(5.8, 3.4))
        p.drawLine(QPointF(3.0, 6.2), QPointF(5.8, 9.0))

    elif name in ("fold_left", "fold_right"):
        # Double chevron: the way the panel goes
        d = 1.0 if name == "fold_right" else -1.0
        for x in (-3.9, 0.7):
            p.drawLine(QPointF(8.0 + d * x, 4.6), QPointF(8.0 + d * (x + 3.2), 8.0))
            p.drawLine(QPointF(8.0 + d * (x + 3.2), 8.0), QPointF(8.0 + d * x, 11.4))

    elif name == "float":
        # A card lifted off its frame
        p.drawRoundedRect(QRectF(2.2, 2.8, 11.6, 10.4), 1.6, 1.6)
        p.setBrush(QBrush(color))
        p.drawRoundedRect(QRectF(8.6, 5.0, 3.0, 6.0), 0.6, 0.6)
        p.setBrush(Qt.BrushStyle.NoBrush)

    else:
        # Clean neutral dot fallback
        p.drawEllipse(QPointF(8.0, 8.0), 3.6, 3.6)


def _render_pixmap(name: str, size: int, color_hex: str) -> QPixmap:
    dpr = 2
    px = max(12, int(size))
    pm = QPixmap(px * dpr, px * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = px / 16.0
    p.scale(scale, scale)
    _draw_glyph(p, name, QColor(color_hex))
    p.end()
    return pm


def minimal_icon(
    name: str,
    *,
    size: int = 14,
    color: Optional[str] = None,
    active_color: Optional[str] = None,
) -> QIcon:
    """Return a cached minimalist multi-state QIcon."""
    c_norm = str(color or theme.INK_MUTED)
    c_on = str(active_color or theme.EMBER)
    key = (name, int(size), c_norm, c_on)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached

    icon = QIcon()
    pm_norm = _render_pixmap(name, size, c_norm)
    pm_hover = _render_pixmap(name, size, theme.INK)
    pm_on = _render_pixmap(name, size, c_on)
    pm_dis = _render_pixmap(name, size, theme.INK_FAINT)

    icon.addPixmap(pm_norm, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(pm_hover, QIcon.Mode.Active, QIcon.State.Off)
    icon.addPixmap(pm_on, QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(pm_on, QIcon.Mode.Active, QIcon.State.On)
    icon.addPixmap(pm_on, QIcon.Mode.Selected, QIcon.State.On)
    icon.addPixmap(pm_dis, QIcon.Mode.Disabled, QIcon.State.Off)
    icon.addPixmap(pm_dis, QIcon.Mode.Disabled, QIcon.State.On)

    _ICON_CACHE[key] = icon
    return icon
