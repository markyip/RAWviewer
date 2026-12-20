"""Google Photos-style interactive Gallery Timeline Scrubber.

Floats along the right edge of the gallery viewport:
- Auto-fades in smoothly when scrolling or hovering the right edge, and fades
  out after ~1s of idle so the photo grid remains completely uncluttered.
- Automatically adapts tick granularity to the folder's date span:
  - Multi-year folder  -> Year labels (e.g. 2026, 2025) + subtle month ticks
  - Multi-month folder -> Month labels (e.g. Aug, Jul, Jun)
  - Multi-day shoot    -> Day labels (e.g. 14 Aug, 12 Aug)
- Click or drag anywhere along the timeline rail to scrub instantaneously to
  that date with a live darkroom smoked-glass date callout bubble.
"""

from __future__ import annotations

import calendar
import datetime
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from PyQt6.QtCore import (
    QEasingCurve,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt6.QtGui import QBrush, QColor, QCursor, QFontMetrics, QPainter, QPen
from PyQt6.QtWidgets import QWidget

import theme


@dataclass(frozen=True)
class TimelineTick:
    fraction: float  # 0.0 (top) .. 1.0 (bottom)
    label: str
    major: bool = True


def _parse_date_tuple(raw) -> Optional[Tuple[int, int, int]]:
    """Parse EXIF string ('YYYY:MM:DD ...'), ISO string, datetime, or epoch float."""
    if raw is None:
        return None
    if isinstance(raw, datetime.datetime):
        return (raw.year, raw.month, raw.day)
    if isinstance(raw, datetime.date):
        return (raw.year, raw.month, raw.day)
    if isinstance(raw, (int, float)) and raw > 100000:
        try:
            dt = datetime.datetime.fromtimestamp(float(raw))
            return (dt.year, dt.month, dt.day)
        except Exception:
            return None
    s = str(raw).strip()
    if len(s) >= 10:
        head = s[:10].replace(":", "-").replace("/", "-")
        parts = head.split("-")
        if len(parts) == 3:
            try:
                y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
                if 1970 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31:
                    return (y, m, d)
            except ValueError:
                pass
    return None


def _month_abbr(m: int) -> str:
    if 1 <= m <= 12:
        return calendar.month_abbr[m]
    return str(m)


def build_timeline_ticks(
    dates: Sequence[Optional[Tuple[int, int, int]]],
    *,
    max_labels: int = 10,
) -> Tuple[List[TimelineTick], str]:
    """Compute adaptive timeline ticks from an ordered sequence of (y, m, d) dates.

    Returns ``(ticks, granularity)`` where granularity is ``"year"|"month"|"day"|"index"``.
    """
    n = len(dates)
    if n < 2:
        return [], "index"

    valid = [(i, d) for i, d in enumerate(dates) if d is not None]
    if len(valid) < 2:
        return [], "index"

    years = {d[0] for _, d in valid}
    ym_set = {(d[0], d[1]) for _, d in valid}
    ymd_set = {d for _, d in valid}

    if len(years) >= 2:
        gran = "year"
        key_fn = lambda d: (d[0],)
        fmt_fn = lambda d: str(d[0])
    elif len(ym_set) >= 2:
        gran = "month"
        key_fn = lambda d: (d[0], d[1])
        fmt_fn = lambda d: f"{_month_abbr(d[1])}"
    elif len(ymd_set) >= 2:
        gran = "day"
        key_fn = lambda d: d
        fmt_fn = lambda d: f"{d[2]} {_month_abbr(d[1])}"
    else:
        return [
            TimelineTick(0.0, f"{valid[0][1][2]} {_month_abbr(valid[0][1][1])}", True)
        ], "day"

    raw_ticks: List[TimelineTick] = []
    seen = set()
    denom = float(max(1, n - 1))
    for i, d in valid:
        k = key_fn(d)
        if k in seen:
            continue
        seen.add(k)
        raw_ticks.append(TimelineTick(i / denom, fmt_fn(d), True))

    # Thin labels that sit too close vertically (< 1 / max_labels apart)
    min_gap = 1.0 / float(max(3, max_labels))
    pruned: List[TimelineTick] = []
    for t in raw_ticks:
        if not pruned or (t.fraction - pruned[-1].fraction) >= min_gap:
            pruned.append(t)
        else:
            # Keep as minor dot tick without overlapping label
            pruned.append(TimelineTick(t.fraction, "", False))
    return pruned, gran


class _TimelineCalloutBubble(QWidget):
    """Non-interactive floating smoked-glass date pill pointing at the scrubber handle."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._text = ""
        self._subtext = ""
        self._opacity = 0.0
        self.hide()

    def set_content(self, text: str, subtext: str = "") -> None:
        if text == self._text and subtext == self._subtext:
            return
        self._text = text
        self._subtext = subtext
        fm1 = QFontMetrics(theme.ui_font(12))
        fm2 = QFontMetrics(theme.ui_font(10))
        w = max(fm1.horizontalAdvance(text), fm2.horizontalAdvance(subtext)) + 30
        h = 38 if subtext else 28
        self.setFixedSize(max(86, w), h)
        self.update()

    def set_alpha_factor(self, factor: float) -> None:
        self._opacity = max(0.0, min(1.0, float(factor)))
        if self._opacity <= 0.01 or not self._text:
            self.hide()
        else:
            self.show()
            self.raise_()
            self.update()

    def paintEvent(self, event) -> None:
        if self._opacity <= 0.01 or not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setOpacity(self._opacity)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        p.setBrush(QBrush(QColor(*theme.SURFACE_RGB, 236)))
        p.setPen(QPen(QColor(*theme.EMBER_RGB, 165), 1.0))
        p.drawRoundedRect(rect, rect.height() * 0.45, rect.height() * 0.45)

        # Warm EMBER indicator dot on left
        dot_y = rect.center().y()
        p.setBrush(QBrush(QColor(*theme.EMBER_RGB)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(rect.left() + 11.0, dot_y), 3.0, 3.0)

        text_rect = rect.adjusted(20.0, 0.0, -10.0, 0.0)
        if self._subtext:
            top_r = QRectF(text_rect.left(), rect.top() + 3.0, text_rect.width(), 17.0)
            bot_r = QRectF(text_rect.left(), rect.top() + 20.0, text_rect.width(), 14.0)
            p.setPen(QColor(*theme.INK_RGB))
            p.setFont(theme.ui_font(12))
            p.drawText(top_r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._text)
            p.setPen(QColor(*theme.INK_MUTED_RGB))
            p.setFont(theme.ui_font(10))
            p.drawText(bot_r, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._subtext)
        else:
            p.setPen(QColor(*theme.INK_RGB))
            p.setFont(theme.ui_font(12))
            p.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self._text)
        p.end()


class GalleryTimelineScrubber(QWidget):
    """Right-edge Google Photos-style interactive timeline scrubber."""

    scrub_requested = pyqtSignal(float)  # normalized scroll fraction 0.0 .. 1.0

    _RAIL_W = 58
    _PAD_TOP = 58  # clear floating top search pill
    _PAD_BOT = 18
    _HANDLE_H = 30
    _HANDLE_W = 14

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        self._dates: List[Optional[Tuple[int, int, int]]] = []
        self._ticks: List[TimelineTick] = []
        self._granularity: str = "index"
        self._fraction: float = 0.0
        self._dragging: bool = False
        self._hovered: bool = False
        self._vis_alpha: float = 0.0
        self._enabled_for_folder: bool = False

        self._callout = _TimelineCalloutBubble(parent)

        self._fade_anim = QVariantAnimation(self)
        self._fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade_anim.valueChanged.connect(self._on_fade_val)

        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(1000)
        self._idle_timer.timeout.connect(self._on_idle_timeout)

        self.setFixedWidth(self._RAIL_W)
        self.hide()

    def set_items_dates(self, raw_dates: Sequence[object]) -> None:
        """Populate ordered capture dates matching the gallery's current image order."""
        parsed = [_parse_date_tuple(d) for d in (raw_dates or [])]
        self._dates = parsed
        self._ticks, self._granularity = build_timeline_ticks(parsed)
        self._enabled_for_folder = len(parsed) >= 12
        if not self._enabled_for_folder:
            self._vis_alpha = 0.0
            self.hide()
            self._callout.hide()
        else:
            self.show()
            self.reposition_in_parent()
            self.update()

    def set_scroll_fraction(self, fraction: float, *, reveal: bool = True) -> None:
        self._fraction = max(0.0, min(1.0, float(fraction)))
        if not self._enabled_for_folder:
            return
        if reveal:
            self._reveal()
            self._sync_callout()
        else:
            # Silent tracking (e.g. while another date indicator is showing):
            # keep the rail's position current but no second date callout.
            self._callout.hide()
        self.update()

    def reposition_in_parent(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pw, ph = max(1, parent.width()), max(1, parent.height())
        # Sit cleanly inside the right edge, leaving native scrollbar margin clear
        top = self._PAD_TOP
        h = max(80, ph - self._PAD_TOP - self._PAD_BOT)
        self.setGeometry(pw - self._RAIL_W - 4, top, self._RAIL_W, h)
        self.raise_()
        self._sync_callout()

    # -------------------------------------------------------- visibility

    def _reveal(self) -> None:
        if not self._enabled_for_folder:
            return
        self.show()
        self.raise_()
        if self._vis_alpha < 0.98:
            self._fade_anim.stop()
            self._fade_anim.setDuration(140)
            self._fade_anim.setStartValue(self._vis_alpha)
            self._fade_anim.setEndValue(1.0)
            self._fade_anim.start()
        if not self._dragging and not self._hovered:
            self._idle_timer.start()

    def _on_idle_timeout(self) -> None:
        if self._dragging or self._hovered:
            return
        self._fade_anim.stop()
        self._fade_anim.setDuration(260)
        self._fade_anim.setStartValue(self._vis_alpha)
        self._fade_anim.setEndValue(0.0)
        self._fade_anim.start()

    def _on_fade_val(self, val) -> None:
        self._vis_alpha = max(0.0, min(1.0, float(val)))
        self._callout.set_alpha_factor(self._vis_alpha if (self._dragging or self._vis_alpha > 0.25) else 0.0)
        self.update()

    # -------------------------------------------------------- interaction

    def _track_bounds(self) -> Tuple[float, float]:
        top = self._HANDLE_H * 0.5 + 4.0
        bot = max(top + 1.0, float(self.height()) - self._HANDLE_H * 0.5 - 4.0)
        return top, bot

    def _y_to_fraction(self, y: float) -> float:
        top, bot = self._track_bounds()
        return max(0.0, min(1.0, (float(y) - top) / max(1.0, bot - top)))

    def _fraction_to_y(self, frac: float) -> float:
        top, bot = self._track_bounds()
        return top + max(0.0, min(1.0, float(frac))) * (bot - top)

    def current_date_label(self) -> Tuple[str, str]:
        n = len(self._dates)
        if n <= 0:
            return "", ""
        idx = min(n - 1, max(0, int(round(self._fraction * (n - 1)))))
        d = self._dates[idx]
        # Nearest valid date if this specific tile has no EXIF yet
        if d is None:
            for offset in range(1, min(15, n)):
                if idx - offset >= 0 and self._dates[idx - offset] is not None:
                    d = self._dates[idx - offset]
                    break
                if idx + offset < n and self._dates[idx + offset] is not None:
                    d = self._dates[idx + offset]
                    break
        sub = f"{idx + 1} / {n}"
        if d is None:
            return f"Photo {idx + 1}", sub
        y, m, day = d
        return f"{day} {_month_abbr(m)} {y}", sub

    def _sync_callout(self) -> None:
        if not self._enabled_for_folder or self._vis_alpha <= 0.05:
            self._callout.hide()
            return
        title, sub = self.current_date_label()
        self._callout.set_content(title, sub)
        cy = self.y() + self._fraction_to_y(self._fraction)
        bx = max(8, self.x() - self._callout.width() - 8)
        by = int(round(cy - self._callout.height() * 0.5))
        parent = self.parentWidget()
        if parent is not None:
            by = max(self._PAD_TOP, min(parent.height() - self._callout.height() - 8, by))
        self._callout.move(bx, by)
        self._callout.set_alpha_factor(self._vis_alpha)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._idle_timer.stop()
        self._reveal()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if not self._dragging:
            self._idle_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._enabled_for_folder:
            self._dragging = True
            self._idle_timer.stop()
            frac = self._y_to_fraction(event.position().y())
            self._fraction = frac
            self._sync_callout()
            self.scrub_requested.emit(frac)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            frac = self._y_to_fraction(event.position().y())
            self._fraction = frac
            self._sync_callout()
            self.scrub_requested.emit(frac)
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging:
            self._dragging = False
            if not self._hovered:
                self._idle_timer.start()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:
        if not self._enabled_for_folder or self._vis_alpha <= 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setOpacity(self._vis_alpha)

        top, bot = self._track_bounds()
        rail_x = float(self.width()) - 12.0

        # Subtle vertical spine
        p.setPen(QPen(QColor(*theme.INK_RGB, 36), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(rail_x, top), QPointF(rail_x, bot))

        # Tick markers + compact year/month/day labels
        p.setFont(theme.ui_font(10))
        for tick in self._ticks:
            ty = self._fraction_to_y(tick.fraction)
            if tick.major and tick.label:
                p.setBrush(QBrush(QColor(*theme.INK_MUTED_RGB, 190)))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(rail_x, ty), 2.5, 2.5)
                lbl_r = QRectF(0.0, ty - 8.0, rail_x - 8.0, 16.0)
                p.setPen(QColor(*theme.INK_RGB, 210))
                p.drawText(lbl_r, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tick.label)
            else:
                p.setBrush(QBrush(QColor(*theme.INK_FAINT_RGB, 150)))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(rail_x, ty), 1.5, 1.5)

        # Draggable EMBER-accented glass pill handle
        hy = self._fraction_to_y(self._fraction)
        hw = float(self._HANDLE_W + (2 if self._dragging else 0))
        hh = float(self._HANDLE_H)
        h_rect = QRectF(rail_x - hw * 0.5, hy - hh * 0.5, hw, hh)
        fill = QColor(*theme.EMBER_RGB, 240) if (self._dragging or self._hovered) else QColor(*theme.RAISED_HI_RGB, 230)
        border = QColor(*theme.INK_RGB, 210) if self._dragging else QColor(*theme.EMBER_RGB, 200)
        p.setBrush(QBrush(fill))
        p.setPen(QPen(border, 1.2))
        p.drawRoundedRect(h_rect, hw * 0.5, hw * 0.5)

        # Tiny grip lines inside handle
        p.setPen(QPen(QColor(*theme.INK_RGB, 210), 1.0))
        for dy in (-3.0, 0.0, 3.0):
            p.drawLine(QPointF(rail_x - 3.0, hy + dy), QPointF(rail_x + 3.0, hy + dy))
        p.end()
