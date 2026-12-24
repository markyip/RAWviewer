"""A short tour for the first launch: five moving pictures, a line each.

Everything is painted, so the pictures are sharp at any scale and the words
come from the catalog like the rest of the interface.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

import theme
from i18n import get_language, translate_message as _msg
from rawviewer_ui.minimal_icons import minimal_icon
from rawviewer_ui.motion import GLIDE_MS, Tween, reduced_motion

SEEN_KEY = "tour_seen"
LOOP_S = 5.0

_INK = QColor(theme.INK)
_EMBER = QColor(theme.EMBER)


def _ease(t: float, start: float, length: float) -> float:
    """0 before ``start``, 1 after ``start + length`` seconds, smooth between."""
    x = min(max((t - start) / length, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _between(a: str, b: str, t: float) -> QColor:
    x, y = QColor(a), QColor(b)
    return QColor(*(round(i + (j - i) * t) for i, j in zip(x.getRgb()[:3], y.getRgb()[:3])))


# Sky top, sky bottom, far hills, near hills.
_VIEWS = (
    ("#33506b", "#d98f5c", "#4a4c5e", "#23262c"),
    ("#5a86a8", "#cfdde2", "#6f8a86", "#33493f"),
    ("#2a2f52", "#7d5a86", "#3d3a5c", "#1b1b2b"),
    ("#7c9cb0", "#e6d3b0", "#a08767", "#5a4632"),
    ("#3f6b74", "#b7d3c0", "#52796c", "#24382f"),
    ("#6a4a52", "#e8b27a", "#7a5350", "#33262a"),
)


def _photo(p: QPainter, r: QRectF, view: int, light: float = 1.0, sky: float = 0.0, radius: float = 6) -> None:
    """A landscape. ``light`` 0 is flat and dark; ``sky`` 1 deepens the sky alone."""
    flat = ("#3a4148", "#6d6762", "#40413f", "#24241f")
    top, low, far, near = (_between(a, b, light) for a, b in zip(flat, _VIEWS[view % len(_VIEWS)]))
    top = _between(top.name(), "#1c3f74", 0.85 * sky)
    low = _between(low.name(), "#e8803a", 0.6 * sky)
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(r, radius, radius)
    p.setClipPath(clip, Qt.ClipOperation.IntersectClip)
    g = QLinearGradient(r.topLeft(), r.bottomLeft())
    g.setColorAt(0, top)
    g.setColorAt(0.75, low)
    p.fillRect(r, g)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 236, 205, round(90 + 150 * light)))
    p.drawEllipse(QPointF(r.x() + r.width() * (0.3 + 0.08 * (view % 5)), r.y() + r.height() * 0.36), r.height() * 0.07, r.height() * 0.07)
    for color, base, high, shift in ((far, 0.62, 0.16, view * 1.3), (near, 0.80, 0.10, view * 2.1 + 1)):
        hill = QPainterPath(r.bottomLeft())
        for i in range(25):
            x = i / 24
            y = base - high * (0.6 * math.sin(x * 5.1 + shift) + 0.4 * math.sin(x * 11.3 + shift * 2))
            hill.lineTo(r.x() + r.width() * x, r.y() + r.height() * y)
        hill.lineTo(r.bottomRight())
        p.setBrush(color)
        p.drawPath(hill)
    p.restore()


def _text(p: QPainter, r: QRectF, s: str, size: int, color, flags=Qt.AlignmentFlag.AlignCenter, bold=False) -> None:
    f = QFont(p.font())
    f.setPixelSize(size)
    f.setBold(bold)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(r, int(flags), s)


def _star(p: QPainter, c: QPointF, size: float, filled: float) -> None:
    path = QPainterPath()
    for i in range(10):
        a, k = -math.pi / 2 + i * math.pi / 5, size if i % 2 == 0 else size * 0.45
        q = QPointF(c.x() + k * math.cos(a), c.y() + k * math.sin(a))
        path.lineTo(q) if i else path.moveTo(q)
    path.closeSubpath()
    p.setPen(QPen(_between(theme.INK_FAINT, theme.DODGE, filled), 1.4))
    c = QColor(theme.DODGE)
    c.setAlphaF(filled)
    p.setBrush(c)
    p.drawPath(path)


def _key(p: QPainter, r: QRectF, label: str, down: float) -> None:
    r = r.translated(0, 2 * down)
    p.setPen(QPen(_between(theme.LINE, theme.EMBER, down), 1.5))
    p.setBrush(QColor(theme.RAISED_HI))
    p.drawRoundedRect(r, 7, 7)
    _text(p, r, label, 15, theme.INK, bold=True)


def _open(p: QPainter, w: float, h: float, t: float) -> None:
    """Photos settle into a gallery."""
    gap, rows, cols = 8, 2, 4
    cw, ch = (w - 60 - gap * (cols - 1)) / cols, (h - 50 - gap * (rows - 1)) / rows
    for i in range(rows * cols):
        k = _ease(t, 0.15 + i * 0.11, 0.5)
        r = QRectF(30 + (i % cols) * (cw + gap), 25 + (i // cols) * (ch + gap) + 26 * (1 - k), cw, ch)
        p.setOpacity(k)
        _photo(p, r, i * 5 + i // 4)
    p.setOpacity(1)


def _pick(p: QPainter, w: float, h: float, t: float) -> None:
    """Arrow to the next photo, then four stars."""
    go, stars = _ease(t, 0.7, 0.45), _ease(t, 2.0, 0.5)
    pw, ph = w * 0.56, h * 0.66
    p.save()
    p.setClipRect(QRectF((w - pw) / 2, 18, pw, ph))
    for i in (0, 1):
        _photo(p, QRectF((w - pw) / 2 + (i - go) * (pw + 14), 18, pw, ph), i + 3)
    p.restore()
    y = 18 + ph + (h - 18 - ph) / 2
    for i in range(5):
        on = min(max(stars * 5 - i, 0), 1) if i < 4 else 0
        _star(p, QPointF(w / 2 + (i - 2) * 25, y), 9 * (1 + 0.35 * math.sin(math.pi * on)), on)
    down = lambda at: _ease(t, at, 0.1) - _ease(t, at + 0.2, 0.12)  # noqa: E731
    _key(p, QRectF(w * 0.11 - 18, y - 19, 36, 36), "←", 0)
    _key(p, QRectF(w * 0.11 + 24, y - 19, 36, 36), "→", down(0.55))
    _key(p, QRectF(w * 0.89 - 36, y - 19, 36, 36), "4", down(1.85))


def _slider(p: QPainter, x: float, y: float, w: float, v: float) -> None:
    p.setPen(QPen(QColor(theme.LINE), 3, cap=Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(x, y), QPointF(x + w, y))
    p.setPen(QPen(_EMBER, 3, cap=Qt.PenCapStyle.RoundCap))
    p.drawLine(QPointF(x + w / 2, y), QPointF(x + w * v, y))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_INK)
    p.drawEllipse(QPointF(x + w * v, y), 7, 7)


def _adjust(p: QPainter, w: float, h: float, t: float) -> None:
    """Sliders move and a flat photo comes to life."""
    a, b, c = _ease(t, 0.6, 0.8), _ease(t, 1.4, 0.8), _ease(t, 2.2, 0.8)
    _photo(p, QRectF(30, 22, w * 0.62, h - 44), 0, (a + b + c) / 3)
    x, sw = w * 0.62 + 56, w * 0.38 - 86
    for i, (icon, v) in enumerate((("tool_light", 0.5 + 0.28 * a), ("tool_color", 0.5 + 0.22 * b), ("tool_curve", 0.5 - 0.18 * c))):
        y = h * (0.26 + 0.24 * i)
        minimal_icon(icon, size=16, color=theme.INK_MUTED).paint(p, QRectF(x - 2, y - 9, 18, 18).toRect())
        _slider(p, x + 28, y, sw - 28, v)


def _mask(p: QPainter, w: float, h: float, t: float) -> None:
    """The sky is chosen, then changed by itself."""
    r = QRectF(w * 0.17, 20, w * 0.66, h - 40)
    chosen, done = _ease(t, 0.7, 0.7), _ease(t, 1.9, 1.0)
    _photo(p, r, 0, 0.75, sky=done)
    glow = chosen * (1 - _ease(t, 1.7, 0.5))
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(r, 6, 6)
    p.setClipPath(clip)
    top = QRectF(r.x(), r.y(), r.width() * chosen, r.height() * 0.5)
    g = QLinearGradient(top.topLeft(), top.bottomLeft())
    g.setColorAt(0, QColor(*theme.EMBER_RGB, round(150 * glow)))
    g.setColorAt(1, QColor(*theme.EMBER_RGB, 0))
    p.fillRect(top, g)
    p.restore()
    chip = QRectF(r.right() - 48, r.y() + 12, 36, 36)
    p.setPen(QPen(_between(theme.LINE, theme.EMBER, chosen), 1.6))
    p.setBrush(QColor(20, 18, 15, 215))
    p.drawRoundedRect(chip, 9, 9)
    minimal_icon("sky", size=18, color=theme.INK).paint(p, chip.adjusted(8, 8, -8, -8).toRect())


def _find(p: QPainter, w: float, h: float, t: float) -> None:
    """A place is typed; the photos taken there stay."""
    # Not a catalog entry: that would also translate a folder or person of this name.
    word = "Kyoto" if get_language() == "en" else "京都"
    bar = QRectF(w * 0.2, 22, w * 0.6, 38)
    p.setPen(QPen(QColor(theme.LINE), 1.2))
    p.setBrush(QColor(theme.RAISED))
    p.drawRoundedRect(bar, 10, 10)
    p.setPen(QPen(QColor(theme.INK_MUTED), 1.8, cap=Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(bar.x() + 20, bar.center().y() - 1), 5.5, 5.5)
    p.drawLine(QPointF(bar.x() + 24.5, bar.center().y() + 3.5), QPointF(bar.x() + 28, bar.center().y() + 7))
    n = round(len(word) * _ease(t, 0.6, 0.9))
    typed = QRectF(bar.x() + 40, bar.y(), bar.width() - 50, bar.height())
    _text(p, typed, word[:n], 15, theme.INK, Qt.AlignmentFlag.AlignVCenter)
    gone = _ease(t, 1.8, 0.5)
    gap, cw, ch, y = 8, (w - 60 - 24) / 4, (h - 60 - 22 - 14 - 20 - 8) / 2, 74
    kept = (1, 2, 4, 7)
    for i in range(8):
        r = QRectF(30 + (i % 4) * (cw + gap), y + (i // 4) * (ch + gap), cw, ch)
        if i in kept:
            j = kept.index(i)
            to = QRectF(30 + j * (cw + gap), y + (ch + gap) / 2, cw, ch)
            r.moveTopLeft(r.topLeft() + (to.topLeft() - r.topLeft()) * _ease(t, 2.1, 0.6))
            p.setOpacity(1)
        else:
            p.setOpacity(1 - gone)
        _photo(p, r, i)
    p.setOpacity(1)


SLIDES = (
    (_open, "Open a folder of photos", "Your photos stay where they are and are never changed. Edits are saved in small files beside them."),
    (_pick, "Pick the best ones", "Move through photos with the arrow keys and give stars with 1–5."),
    (_adjust, "Bring out light and colour", "Press E on a photo to edit it, RAW or JPEG. You can always go back to the original."),
    (_mask, "Change just one part", "Masks pick out the sky, a person or anything you paint, so the rest stays as it is."),
    (_find, "Find any photo", "Search by place, camera, date or stars, in English, Chinese or Japanese."),
)


class _Stage(QWidget):
    """Plays one slide; the next slides in from the side."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(292)
        self.index = 0
        self._from = 0
        self._slide = Tween(self, lambda _v: self.update(), value=1.0)
        self._clock = QElapsedTimer()
        self._clock.start()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def _seconds(self) -> float:
        """Pictures play once, rest, and start again; without motion they show the end."""
        return LOOP_S if reduced_motion() else (self._clock.elapsed() / 1000) % (LOOP_S + 0.8)

    def _tick(self) -> None:
        # Nothing moves while a picture rests.
        if self._slide.running() or self._seconds() < 3.4:
            self.update()

    def showEvent(self, e):  # noqa: N802
        super().showEvent(e)
        self._clock.restart()
        if not reduced_motion():
            self._timer.start()

    def hideEvent(self, e):  # noqa: N802
        self._timer.stop()
        super().hideEvent(e)

    def go(self, index: int) -> None:
        self._from, self.index = self.index, index
        self._clock.restart()
        self._slide.value = 0.0
        self._slide.to(1.0, GLIDE_MS + 80)

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        frame = QPainterPath()
        frame.addRoundedRect(QRectF(self.rect()), 12, 12)
        p.fillPath(frame, QColor(theme.VOID))
        p.setClipPath(frame)
        v, way = self._slide.value, 1 if self.index >= self._from else -1
        if v < 1:
            p.save()
            p.translate(-way * w * v, 0)
            SLIDES[self._from][0](p, w, h, LOOP_S)
            p.restore()
        p.translate(way * w * (1 - v), 0)
        SLIDES[self.index][0](p, w, h, self._seconds())


class _Dots(QWidget):
    """Where the tour is; a click goes there."""

    def __init__(self, go, parent=None):
        super().__init__(parent)
        self._go = go
        self.setFixedSize(len(SLIDES) * 16 + 12, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.at = Tween(self, lambda _v: self.update())

    def mousePressEvent(self, e):  # noqa: N802
        self._go(min(max(int((e.position().x() - 6) // 16), 0), len(SLIDES) - 1))

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(len(SLIDES)):
            near = max(0.0, 1 - abs(i - self.at.value))
            p.setBrush(_between(theme.LINE, theme.EMBER, near))
            wide = 6 + 6 * near
            p.drawRoundedRect(QRectF(14 + i * 16 - wide / 2, 9, wide, 6), 3, 3)


class TourDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setAccessibleName(_msg("Quick Tour"))
        self.setFixedWidth(620)

        col = QVBoxLayout(self)
        col.setContentsMargins(18, 18, 18, 16)
        col.setSpacing(0)
        self.stage = _Stage(self)
        col.addWidget(self.stage)
        col.addSpacing(20)
        self._title = QLabel(self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setStyleSheet(f"color: {theme.INK}; font-size: 20px; font-weight: 600; background: transparent;")
        col.addWidget(self._title)
        col.addSpacing(8)
        self._line = QLabel(self)
        self._line.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self._line.setWordWrap(True)
        self._line.setFixedHeight(44)
        self._line.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 13px; background: transparent; padding: 0 40px;")
        col.addWidget(self._line)
        col.addSpacing(12)

        row = QHBoxLayout()
        self._skip = self._button("Skip", self.reject, quiet=True)
        self._back = self._button("Back", lambda: self.go(self.stage.index - 1), quiet=True)
        self._next = self._button("Next", self._forward)
        self._dots = _Dots(self.go, self)
        left, right = QWidget(self), QWidget(self)
        for side, widgets in ((left, (self._skip,)), (right, (self._back, self._next))):
            side.setFixedWidth(220)
            line = QHBoxLayout(side)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(6)
            if side is right:
                line.addStretch(1)
            for b in widgets:
                line.addWidget(b)
            if side is left:
                line.addStretch(1)
        row.addWidget(left)
        row.addStretch(1)
        row.addWidget(self._dots)
        row.addStretch(1)
        row.addWidget(right)
        col.addLayout(row)
        self._show_words()
        self._next.setFocus()

    def _button(self, text: str, action, quiet: bool = False) -> QPushButton:
        b = QPushButton(_msg(text), self)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setAutoDefault(not quiet)
        b.setMinimumHeight(34)
        back, ink, over = ("transparent", theme.INK_MUTED, theme.RAISED) if quiet else (theme.INK, theme.VOID, "#ffffff")
        b.setStyleSheet(
            f"QPushButton {{ background-color: {back}; color: {ink}; border: 1px solid transparent; border-radius: 8px;"
            " padding: 0 16px; font-size: 13px; font-weight: 600; }"
            f" QPushButton:hover {{ background-color: {over}; }}"
            f" QPushButton:focus {{ border: 1px solid {theme.EMBER}; }}"
            " QPushButton:pressed { padding-top: 2px; }"
        )
        b.clicked.connect(lambda _c=False: action())
        return b

    def _show_words(self) -> None:
        _, title, line = SLIDES[self.stage.index]
        last = self.stage.index == len(SLIDES) - 1
        self._title.setText(_msg(title))
        self._line.setText(_msg(line))
        self._next.setText(_msg("Get Started" if last else "Next"))
        self._back.setVisible(self.stage.index > 0)
        self._skip.setVisible(not last)

    def go(self, index: int) -> None:
        if index == self.stage.index or not 0 <= index < len(SLIDES):
            return
        self.stage.go(index)
        self._dots.at.to(index, GLIDE_MS + 80)
        self._show_words()

    def _forward(self) -> None:
        if self.stage.index == len(SLIDES) - 1:
            self.accept()
        else:
            self.go(self.stage.index + 1)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() in (Qt.Key.Key_Right, Qt.Key.Key_Space):
            self._forward() if e.key() == Qt.Key.Key_Space else self.go(self.stage.index + 1)
        elif e.key() == Qt.Key.Key_Left:
            self.go(self.stage.index - 1)
        else:
            super().keyPressEvent(e)  # Return: the button with the focus; Escape: skip

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(theme.LINE), 1))
        p.setBrush(QColor(theme.SURFACE))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 16, 16)
