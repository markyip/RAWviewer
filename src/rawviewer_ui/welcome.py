"""What the window shows before any photo is open: a place to drop photos,
two buttons, and the folders opened last."""

from __future__ import annotations

import os

from PyQt6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

import theme
from i18n import translate_message as _msg
from rawviewer_ui.motion import FAST_MS, GLIDE_MS, Tween

RECENT_KEY = "recent_folders"
RECENT_MAX = 8
RECENT_SHOWN = 4


def recent_folders(settings) -> list[str]:
    """Folders opened before that are still there, the latest first."""
    saved = settings.value(RECENT_KEY, []) or []
    if isinstance(saved, str):  # QSettings returns a one-item list as text
        saved = [saved]
    if not saved:
        last = settings.value("last_opened_dir", "") or ""
        saved = [last] if last else []
    return [p for p in saved if isinstance(p, str) and os.path.isdir(p)]


def remember_folder(settings, folder: str) -> None:
    folder = os.path.abspath(folder)
    saved = settings.value(RECENT_KEY, []) or []
    if isinstance(saved, str):
        saved = [saved]
    settings.setValue(RECENT_KEY, [folder, *(p for p in saved if p != folder)][:RECENT_MAX])


def _mix(a: tuple, b: tuple, t: float, alpha: int = 255) -> QColor:
    return QColor(*(round(x + (y - x) * t) for x, y in zip(a, b)), alpha)


class _RecentRow(QPushButton):
    """A folder's name and where it is. Painted, so that the name is never
    taken for interface text and translated."""

    def __init__(self, folder: str, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.setAccessibleName(folder)
        self.setToolTip(folder)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._hover = Tween(self, lambda _v: self.update())

    def enterEvent(self, e):  # noqa: N802
        self._hover.to(1.0, FAST_MS)
        super().enterEvent(e)

    def leaveEvent(self, e):  # noqa: N802
        self._hover.to(0.0, GLIDE_MS)
        super().leaveEvent(e)

    def focusInEvent(self, e):  # noqa: N802
        super().focusInEvent(e)
        self.update()

    def paintEvent(self, _e):  # noqa: N802
        t = self._hover.value
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        box = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self.isDown():
            t = 1.0
        if t > 0:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(*theme.INK_RGB, round(20 * t)))
            p.drawRoundedRect(box, 8, 8)
        if self.hasFocus():
            p.setPen(QPen(QColor(theme.EMBER), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(box, 8, 8)
        x, right = 14, self.width() - 30
        name = os.path.basename(self.folder.rstrip("/\\")) or self.folder
        where = os.path.dirname(self.folder.rstrip("/\\"))
        home = os.path.expanduser("~")
        if where.startswith(home):
            where = "~" + where[len(home):]
        f = QFont(self.font())
        f.setPixelSize(14)
        p.setFont(f)
        p.setPen(QColor(theme.INK))
        fm = QFontMetrics(f)
        p.drawText(QRectF(x, 5, right - x, 18), int(Qt.AlignmentFlag.AlignVCenter),
                   fm.elidedText(name, Qt.TextElideMode.ElideMiddle, right - x))
        f.setPixelSize(11)
        p.setFont(f)
        p.setPen(QColor(theme.INK_MUTED))
        fm = QFontMetrics(f)
        p.drawText(QRectF(x, 23, right - x, 15), int(Qt.AlignmentFlag.AlignVCenter),
                   fm.elidedText(where, Qt.TextElideMode.ElideMiddle, right - x))
        # An arrow that moves a little towards where the click leads.
        cx, cy = self.width() - 20 + 4 * t, self.height() / 2
        p.setPen(QPen(_mix(theme.INK_FAINT_RGB, theme.INK_RGB, t), 1.6,
                      Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline([QPointF(cx - 3, cy - 4), QPointF(cx + 1, cy), QPointF(cx - 3, cy + 4)])


class _PhotosIcon(QWidget):
    """Two prints; they fan out while photos are held over the window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(QSize(104, 72))
        self.open = 0.0

    def paintEvent(self, _e):  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        line = _mix(theme.INK_MUTED_RGB, theme.EMBER_RGB, self.open)
        for angle, dx in ((-6 - 8 * self.open, -9 - 7 * self.open), (5 + 7 * self.open, 8 + 7 * self.open)):
            p.save()
            p.translate(self.width() / 2 + dx, self.height() / 2 + 3 - 3 * self.open)
            p.rotate(angle)
            card = QRectF(-24, -18, 48, 36)
            p.setPen(QPen(line, 1.8))
            p.setBrush(QColor(theme.SURFACE))
            p.drawRoundedRect(card, 5, 5)
            hills = QPainterPath(QPointF(-19, 12))
            hills.lineTo(-7, -2)
            hills.lineTo(1, 7)
            hills.lineTo(8, 0)
            hills.lineTo(19, 12)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(hills)
            p.setBrush(line)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(12, -9), 2.6, 2.6)
            p.restore()


class WelcomeView(QWidget):
    open_folder = pyqtSignal()
    open_photo = pyqtSignal()
    show_shortcuts = pyqtSignal()
    show_tour = pyqtSignal()
    folder_chosen = pyqtSignal(str)

    def __init__(self, parent, accepts, drop):
        """``accepts`` and ``drop`` take the dragged QMimeData."""
        super().__init__(parent)
        self._accepts, self._drop = accepts, drop
        self.setObjectName("welcome_view")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(f"QWidget#welcome_view {{ background-color: {theme.VOID}; }}")
        self.setAcceptDrops(True)
        self._over = Tween(self, self._over_changed)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch(1)
        col = QVBoxLayout()
        col.setSpacing(0)
        self._column = QWidget(self)
        self._column.setFixedWidth(440)
        self._column.setLayout(col)
        outer.addWidget(self._column, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(1)

        self._icon = _PhotosIcon(self)
        col.addSpacing(30)
        col.addWidget(self._icon, 0, Qt.AlignmentFlag.AlignHCenter)
        col.addSpacing(14)
        title = QLabel(_msg("Drop photos or a folder here"), self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(f"color: {theme.INK}; font-size: 19px; font-weight: 600; background: transparent;")
        col.addWidget(title)
        self._note = QLabel(self)
        self._note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._note.setStyleSheet(f"color: {theme.DODGE}; font-size: 13px; background: transparent; padding-top: 8px;")
        col.addWidget(self._note)
        col.addSpacing(18)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addStretch(1)
        for text, signal, strong in (
            ("Open Folder", self.open_folder, True),
            ("Open Photo", self.open_photo, False),
        ):
            b = QPushButton(_msg(text), self)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setMinimumSize(124, 36)
            back, ink = (theme.INK, theme.VOID) if strong else (theme.RAISED, theme.INK)
            over = "#ffffff" if strong else theme.RAISED_HI
            b.setStyleSheet(
                f"QPushButton {{ background-color: {back}; color: {ink}; border: 1px solid {theme.LINE};"
                " border-radius: 8px; padding: 0 16px; font-size: 13px; font-weight: 600; }"
                f" QPushButton:hover {{ background-color: {over}; }}"
                f" QPushButton:focus {{ border: 1px solid {theme.EMBER}; }}"
                " QPushButton:pressed { padding-top: 2px; }"
            )
            b.clicked.connect(lambda _c=False, s=signal: s.emit())
            row.addWidget(b)
        row.addStretch(1)
        col.addLayout(row)
        col.addSpacing(30)
        self._zone_end = QWidget(self)
        self._zone_end.setFixedHeight(0)
        col.addWidget(self._zone_end)

        self._recent_title = QLabel(_msg("Recent folders"), self)
        self._recent_title.setStyleSheet(
            f"color: {theme.INK_MUTED}; font-size: 12px; font-weight: 600; background: transparent; padding: 22px 0 6px 11px;"
        )
        col.addWidget(self._recent_title)
        self._recent = QVBoxLayout()
        self._recent.setSpacing(0)
        col.addLayout(self._recent)

        links = QHBoxLayout()
        links.setSpacing(0)
        links.addStretch(1)
        for text, signal in (("Quick Tour", self.show_tour), ("Keyboard shortcuts", self.show_shortcuts)):
            b = QPushButton(_msg(text), self)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(
                f"QPushButton {{ color: {theme.INK_MUTED}; background: transparent; border: none; font-size: 12px; padding: 14px; }}"
                f" QPushButton:hover, QPushButton:focus {{ color: {theme.INK}; }}"
            )
            b.clicked.connect(lambda _c=False, s=signal: s.emit())
            links.addWidget(b)
        links.addStretch(1)
        col.addLayout(links)
        self.hide()

    def set_note(self, note: str) -> None:
        """Why nothing is open, when a folder was just tried."""
        self._note.setText(_msg(note) if note else "")
        self._note.setVisible(bool(note))

    def set_recent(self, folders: list[str]) -> None:
        while self._recent.count():
            w = self._recent.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        for f in folders[:RECENT_SHOWN]:
            r = _RecentRow(f, self)
            r.clicked.connect(lambda _c=False, path=f: self.folder_chosen.emit(path))
            self._recent.addWidget(r)
        self._recent_title.setVisible(bool(folders))

    def cover(self, area) -> None:
        """Show over ``area()`` (a rectangle in the parent) and follow it."""
        first = not self.isVisible()
        self._area = area
        self._place()
        self.show()
        self.raise_()
        if first:
            self.parentWidget().installEventFilter(self)

    def _place(self) -> None:
        self.setGeometry(self._area())

    def eventFilter(self, watched, event):  # noqa: N802
        if (
            watched is self.parentWidget()
            and self.isVisible()
            and event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest)
        ):
            QTimer.singleShot(0, self._place)
        return False

    # ------------------------------------------------------------- drag, drop

    def _over_changed(self, v: float) -> None:
        self._icon.open = v
        self._icon.update()
        self.update()

    def dragEnterEvent(self, e):  # noqa: N802
        if self._accepts(e.mimeData()):
            e.acceptProposedAction()
            self._over.to(1.0, GLIDE_MS)
        else:
            e.ignore()

    def dragMoveEvent(self, e):  # noqa: N802
        e.acceptProposedAction()

    def dragLeaveEvent(self, _e):  # noqa: N802
        self._over.to(0.0, GLIDE_MS)

    def dropEvent(self, e):  # noqa: N802
        self._over.to(0.0, GLIDE_MS)
        if self._drop(e.mimeData()):
            e.acceptProposedAction()
        else:
            e.ignore()

    def paintEvent(self, e):  # noqa: N802
        super().paintEvent(e)
        t = self._over.value
        top = self._column.mapTo(self, self._column.rect().topLeft())
        zone = QRectF(top.x(), top.y(), self._column.width(), self._zone_end.y()).adjusted(1, 1, -1, -1)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QColor(*theme.EMBER_RGB, round(26 * t)))
        pen = QPen(_mix(theme.LINE_RGB, theme.EMBER_RGB, t), 1.5 + 0.5 * t)
        pen.setDashPattern([5, 4])
        p.setPen(pen)
        p.drawRoundedRect(zone, 14, 14)
