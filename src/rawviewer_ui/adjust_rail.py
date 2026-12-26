"""Icon layout for the Adjust panel: one tool at a time, picked from a column
of icons, with the panel beside the photo or floating over it.

The classic layout stacks every section in one long page. This one shows the
same sections one tool at a time. Nothing is rebuilt: sections are shown and
hidden where they already are, and the (hidden) tab bar stays the one place
that knows which page is open, so shortcuts and the host work as before.

``adjust/layout`` holds the choice: ``classic``, ``rail`` or ``floating``.
"""

from __future__ import annotations

import sys

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

import theme
from app_settings import (
    ADJUST_LAYOUT_CLASSIC,
    ADJUST_LAYOUT_FLOATING,
    ADJUST_LAYOUT_RAIL,
    ADJUST_TOOL_ORDER,
    normalize_adjust_tool_order,
)

RAIL_PANEL_W = 356
RAIL_PANEL_MAX_W = 460
RAIL_W = 46
FLOATING_MAX_H = 700

# key, name, page index (0 Global, 1 Masks, 2 Looks, 3 Local), Global sections
TOOLS = (
    ("light", "Light", 0, ("light",)),
    ("color", "Color / WB", 0, ("color",)),
    ("curve", "Tone Curve", 0, ("curve",)),
    ("mixer", "Color Mixer", 0, ("hsl", "point_color")),
    ("grade", "Color Grading", 0, ("grade",)),
    ("detail", "Detail", 0, ("detail", "noise")),
    ("effects", "Effects", 0, ("effects",)),
    ("crop", "Transform", 0, ("transform", "anamorphic")),
    ("local", "Local", 3, ()),
    ("masks", "Masks", 1, ()),
    ("looks", "Looks", 2, ()),
    ("favorites", "Favorites", 0, ("favorites",)),
)
_TOOL = {t[0]: t for t in TOOLS}
_MAC = sys.platform == "darwin"
UNDO_TIP = "Undo (⌘Z)" if _MAC else "Undo (Ctrl+Z)"
REDO_TIP = "Redo (⇧⌘Z)" if _MAC else "Redo (Ctrl+Y)"
_PAGE_TOOL = {3: "local", 1: "masks", 2: "looks"}


class SliderRow(QHBoxLayout):
    """name | control | value on one line, or the control under the other two.

    The control is the slider, or a nested layout of buttons.

    A plain QHBoxLayout until ``set_stacked(True)``, which the narrow layouts
    use: beside a name and a value there, the slider would be ~100 px long.
    """

    _GAP = 1

    def __init__(self, *args):
        super().__init__(*args)
        self._stacked = False

    def set_stacked(self, on: bool) -> None:
        if self._stacked == bool(on):
            return
        self._stacked = bool(on)
        for w in self._parts()[2]:
            if isinstance(w, QLabel):  # the value ends where the slider ends
                if on:
                    w.setProperty("row_align", w.alignment())
                    w.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                elif w.property("row_align") is not None:
                    w.setAlignment(w.property("row_align"))
        self.invalidate()

    def _parts(self):
        """(widgets before the control, the control, widgets after it)."""
        before, control, after = [], None, []
        for i in range(self.count()):
            item = self.itemAt(i)
            w = item.widget() or item.layout()
            if w is None or (isinstance(w, QWidget) and w.isHidden()):
                continue
            if control is None and isinstance(w, (QSlider, QLayout)):
                control = w
            else:
                (before if control is None else after).append(w)
        return before, control, after

    @staticmethod
    def _size(w) -> QSize:
        return w.sizeHint().expandedTo(w.minimumSize()).boundedTo(w.maximumSize())

    def _gap(self, control) -> int:
        return 0 if control is None else 5 if isinstance(control, QLayout) else self._GAP

    def _stacked_size(self, slider_w: int) -> QSize:
        before, slider, after = self._parts()
        head = [self._size(w) for w in before + after]
        m = self.contentsMargins()
        h = max((s.height() for s in head), default=0)
        w = sum(s.width() for s in head) + self.spacing() * max(0, len(head) - 1)
        if slider is not None:
            h += self._gap(slider) + self._size(slider).height()
            w = max(w, slider.minimumSize().width() if isinstance(slider, QLayout) else slider_w)
        return QSize(w + m.left() + m.right(), h + m.top() + m.bottom())

    def sizeHint(self) -> QSize:  # noqa: N802
        return self._stacked_size(120) if self._stacked else super().sizeHint()

    def minimumSize(self) -> QSize:  # noqa: N802
        return self._stacked_size(60) if self._stacked else super().minimumSize()

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        if not self._stacked:
            super().setGeometry(rect)
            return
        QLayout.setGeometry(self, rect)
        r = rect.marginsRemoved(self.contentsMargins())
        before, slider, after = self._parts()
        slider_h = self._size(slider).height() if slider is not None else 0
        head_h = max(0, r.height() - slider_h - self._gap(slider))
        x = r.left()
        for w in before:
            s = self._size(w)
            w.setGeometry(x, r.top(), s.width(), head_h)
            x += s.width() + self.spacing()
        # The value keeps the right edge, so values line up between rows that
        # have a button after them and rows that do not.
        x = r.right() + 1
        for w in after:
            s = self._size(w)
            h = min(head_h, s.height())
            w.setGeometry(x - s.width(), r.top() + (head_h - h) // 2, s.width(), h)
            x -= s.width() + self.spacing()
        if slider is not None:
            slider.setGeometry(QRect(r.left(), r.bottom() + 1 - slider_h, r.width(), slider_h))


class _RailButton(QPushButton):
    """One tool. The mask count, when there is one, sits in its corner."""

    def __init__(self, icon_name: str, parent=None, *, checkable: bool = True):
        super().__init__(parent)
        from rawviewer_ui.minimal_icons import minimal_icon

        self.icon_name = icon_name
        self._badge = ""
        self._alert = False
        self.setCheckable(checkable)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setIcon(minimal_icon(icon_name, size=18, color=theme.INK_MUTED, active_color=theme.VOID))
        self.setIconSize(QSize(18, 18))
        self.setObjectName("rail_btn")

    def set_badge(self, text: str, alert: bool) -> None:
        self._badge, self._alert = text or "", bool(alert)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._badge:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(9)
        font.setBold(True)
        p.setFont(font)
        w = min(self.width(), max(13, p.fontMetrics().horizontalAdvance(self._badge) + 6))
        box = QRectF(self.width() - w, 0, w, 13)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.DODGE if self._alert else theme.RAISED_HI))
        p.drawRoundedRect(box, 6.5, 6.5)
        p.setPen(QColor(theme.VOID if self._alert else theme.INK))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self._badge)


class ToolRail(QWidget):
    """The icon column on the panel's outer edge."""

    picked = pyqtSignal(str)
    float_clicked = pyqtSignal()
    undo_clicked = pyqtSignal()
    redo_clicked = pyqtSignal()
    fold_clicked = pyqtSignal()

    _PAD = 6
    _GAP = 2

    def __init__(self, tools, parent=None):
        super().__init__(parent)
        from rawviewer_ui.adjust_panel import _set_tr_tip

        self.setObjectName("adjust_rail")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._left = False
        self._folded = False
        self.buttons: dict[str, _RailButton] = {}
        for key, name, *_rest in tools:
            btn = _RailButton(f"tool_{key}", self)
            _set_tr_tip(btn, name)
            btn.setAccessibleName(name)
            btn.clicked.connect(lambda _c=False, k=key: self.picked.emit(k))
            self.buttons[key] = btn
        self.undo_btn = _RailButton("undo", self, checkable=False)
        self.undo_btn.clicked.connect(lambda _c=False: self.undo_clicked.emit())
        self.redo_btn = _RailButton("redo", self, checkable=False)
        self.redo_btn.clicked.connect(lambda _c=False: self.redo_clicked.emit())
        for btn, tip in ((self.undo_btn, UNDO_TIP), (self.redo_btn, REDO_TIP)):
            _set_tr_tip(btn, tip)
            btn.setAccessibleName(tip)
            btn.setEnabled(False)  # nothing to go back to yet
        self.float_btn = _RailButton("float", self, checkable=False)
        self.float_btn.clicked.connect(lambda _c=False: self.float_clicked.emit())
        self.fold_btn = _RailButton("fold_right", self, checkable=False)
        self.fold_btn.clicked.connect(lambda _c=False: self.fold_clicked.emit())
        self.set_side("right")

    def set_side(self, side: str) -> None:
        from rawviewer_ui.adjust_panel import _apply_tool_icon

        self._left = side == "left"
        edge = "right" if self._left else "left"
        self.setStyleSheet(
            f"""
            QWidget#adjust_rail {{
                background: transparent;
                border: none;
                border-{edge}: 1px solid {theme.rgba(theme.INK_RGB, 28)};
            }}
            QPushButton#rail_btn {{
                background: transparent;
                border: none;
                border-radius: 8px;
                padding: 0;
            }}
            QPushButton#rail_btn:hover {{
                background: {theme.rgba(theme.INK_RGB, 26)};
            }}
            QPushButton#rail_btn:checked {{
                background: {theme.EMBER};
            }}
            """
        )
        _apply_tool_icon(self.float_btn, "float", color=theme.INK_FAINT, size=16)
        self.set_folded(self._folded)

    def set_folded(self, on: bool) -> None:
        """Point the arrows the way the panel will go: to its edge, or back out."""
        from rawviewer_ui.adjust_panel import _apply_tool_icon

        self._folded = bool(on)
        _apply_tool_icon(
            self.fold_btn, "fold_left" if self._left != self._folded else "fold_right",
            color=theme.INK_MUTED, size=16,
        )

    def set_order(self, keys) -> None:
        self.buttons = {k: self.buttons[k] for k in keys if k in self.buttons}
        self._place()

    def set_current(self, key: str | None) -> None:
        for k, btn in self.buttons.items():
            btn.setChecked(k == key)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        # Shrink before clipping: a short window keeps every tool reachable.
        foot = (self.undo_btn, self.redo_btn, self.float_btn, self.fold_btn)
        n = len(self.buttons) + len(foot)
        room = self.height() - 2 * self._PAD - self._GAP * (n - 1) - 10
        side = self.width() - 2 * 5
        h = max(20, min(side, room // max(1, n)))
        y = self._PAD
        for btn in self.buttons.values():
            btn.setGeometry(5, y, side, h)
            y += h + self._GAP
        y = max(y + 6, self.height() - self._PAD - len(foot) * (h + self._GAP) + self._GAP)
        for btn in foot:
            btn.setGeometry(5, y, side, h)
            y += h + self._GAP


class MaskStrip(QWidget):
    """The photo's masks as small previews, after a + tile.

    A view of the mask list, which stays the model: this draws ``tiles`` and
    says what was clicked, dropped or right-clicked.
    """

    add_clicked = pyqtSignal(QPoint)  # where to open the menu, global
    picked = pyqtSignal(int)
    renamed = pyqtSignal(int)  # double-click
    menu_requested = pyqtSignal(int, QPoint)
    hovered = pyqtSignal(int)
    group_requested = pyqtSignal(int, int)  # source, target
    reorder_requested = pyqtSignal(int, int)  # source, new position

    TILE = 56
    GAP = 7

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tiles: list[dict] = []  # icon, name, on, parts
        self.selected = -1
        self._hover = None  # 0 is the + tile, mask i is i + 1
        self._press = None
        self._press_pos = QPoint()
        self._drag_to = None  # ("on" | "before", mask index)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._fit()

    def set_tiles(self, tiles: list[dict], selected: int) -> None:
        self.tiles, self.selected = tiles, selected
        self._fit()
        self.update()

    def _columns(self) -> int:
        return max(1, (max(self.TILE, self.width()) + self.GAP) // (self.TILE + self.GAP))

    def _fit(self) -> None:
        rows = -(-(len(self.tiles) + 1) // self._columns())
        h = rows * (self.TILE + self.GAP) - self.GAP
        if self.height() != h or self.minimumHeight() != h:
            self.setFixedHeight(h)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(4 * (self.TILE + self.GAP) - self.GAP, self.height())

    def tile_rect(self, slot: int) -> QRect:
        cols = self._columns()
        step = self.TILE + self.GAP
        return QRect((slot % cols) * step, (slot // cols) * step, self.TILE, self.TILE)

    def _slot_at(self, pos: QPoint):
        for slot in range(len(self.tiles) + 1):
            if self.tile_rect(slot).contains(pos):
                return slot
        return None

    def _drop_at(self, pos: QPoint):
        """On the middle of a tile groups; near its edge, or past it, reorders."""
        half = self.GAP // 2 + 1
        for slot in range(1, len(self.tiles) + 1):
            r = self.tile_rect(slot)
            if r.adjusted(-half, -half, half, half).contains(pos):
                edge = self.TILE // 5
                if pos.x() < r.left() + edge:
                    return ("before", slot - 1)
                if pos.x() > r.right() - edge:
                    return ("before", slot)
                return ("on", slot - 1)
        return None

    # -- pointer -------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        event.accept()
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._press = self._slot_at(event.position().toPoint())
        self._press_pos = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        event.accept()
        pos = event.position().toPoint()
        if self._press and event.buttons() & Qt.MouseButton.LeftButton:
            if self._drag_to is None and (pos - self._press_pos).manhattanLength() < 10:
                return
            self._drag_to = self._drop_at(pos) or ("none", -1)
            self.update()
            return
        self._set_hover(self._slot_at(pos))

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        event.accept()
        press, drag = self._press, self._drag_to
        self._press = self._drag_to = None
        self.update()
        if event.button() != Qt.MouseButton.LeftButton or press is None:
            return
        if drag is not None:
            kind, target = drag
            src = press - 1
            if kind == "on" and target != src:
                self.group_requested.emit(src, target)
            elif kind == "before" and target not in (src, src + 1):
                self.reorder_requested.emit(src, target)
            return
        if self._slot_at(event.position().toPoint()) != press:
            return
        if press == 0:
            self.add_clicked.emit(self.mapToGlobal(self.tile_rect(0).bottomLeft()))
        else:
            self.picked.emit(press - 1)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        event.accept()
        slot = self._slot_at(event.position().toPoint())
        if slot and event.button() == Qt.MouseButton.LeftButton:
            self.renamed.emit(slot - 1)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        slot = self._slot_at(event.pos())
        if slot:
            self.menu_requested.emit(slot - 1, event.globalPos())
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_hover(None)
        super().leaveEvent(event)

    def _set_hover(self, slot) -> None:
        if slot == self._hover:
            return
        self._hover = slot
        self.setCursor(
            QCursor(Qt.CursorShape.ArrowCursor if slot is None else Qt.CursorShape.PointingHandCursor)
        )
        self.hovered.emit(slot - 1 if slot else -1)
        self.update()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            from rawviewer_ui.adjust_panel import _ui_tr

            slot = self._slot_at(event.pos())
            if slot is None:
                QToolTip.hideText()
            else:
                text = _ui_tr("New mask") if slot == 0 else self.tiles[slot - 1]["name"]
                QToolTip.showText(event.globalPos(), text, self, self.tile_rect(slot))
            return True
        return super().event(event)

    # -- drawing -------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.tile_rect(0)).adjusted(0.5, 0.5, -0.5, -0.5)
        hot = self._hover == 0
        p.setPen(QPen(QColor(theme.INK_MUTED if hot else theme.LINE), 1, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(r, 7, 7)
        p.setPen(QPen(QColor(theme.INK if hot else theme.INK_MUTED), 1.6))
        c = r.center()
        p.drawLine(QRectF(c.x() - 7, c.y(), 14, 0).topLeft(), QRectF(c.x() - 7, c.y(), 14, 0).topRight())
        p.drawLine(QRectF(c.x(), c.y() - 7, 0, 14).topLeft(), QRectF(c.x(), c.y() - 7, 0, 14).bottomLeft())
        for i, tile in enumerate(self.tiles):
            self._paint_tile(p, i, tile)
        if self._drag_to and self._drag_to[0] == "before":
            slot = self._drag_to[1] + 1
            if slot <= len(self.tiles):
                q = self.tile_rect(slot)
                x = max(1, q.left() - self.GAP // 2 - 1)
            else:
                q = self.tile_rect(slot - 1)
                x = min(self.width() - 2, q.right() + self.GAP // 2 + 1)
            p.setPen(QPen(QColor(theme.EMBER), 2))
            p.drawLine(x, q.top() + 2, x, q.bottom() - 2)

    def _paint_tile(self, p: QPainter, i: int, tile: dict) -> None:
        r = QRectF(self.tile_rect(i + 1))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.VOID))
        p.drawRoundedRect(r, 7, 7)
        icon = tile.get("icon")
        if icon is not None:
            p.setOpacity(1.0 if tile.get("on", True) else 0.35)
            icon.paint(p, r.adjusted(4, 4, -4, -4).toRect())
            p.setOpacity(1.0)
        parts = int(tile.get("parts", 0))
        if parts:
            box = QRectF(r.right() - 19, r.bottom() - 17, 16, 14)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.RAISED_HI))
            p.drawRoundedRect(box, 4, 4)
            font = p.font()
            font.setPixelSize(9)
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(theme.INK))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, str(parts))
        lit = i == self.selected or self._drag_to == ("on", i)
        hot = self._hover == i + 1
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(
            QColor(theme.EMBER if lit else theme.INK_FAINT if hot else theme.LINE), 2 if lit else 1
        ))
        inset = 1.0 if lit else 0.5
        p.drawRoundedRect(r.adjusted(inset, inset, -inset, -inset), 7 - inset, 7 - inset)


class _PanelMover(QObject):
    """Drags the floating panel by the empty parts of its header or icon column."""

    moved = pyqtSignal()

    def __init__(self, panel, handle):
        super().__init__(panel)
        self._panel = panel
        self._grab = None
        handle.installEventFilter(self)

    def eventFilter(self, _obj, event) -> bool:  # noqa: N802
        panel = self._panel
        t = event.type()
        if t == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            if not panel.is_floating():
                return False
            self._grab = event.globalPosition().toPoint() - panel.pos()
            return True
        if t == QEvent.Type.MouseMove and self._grab is not None:
            host = panel.parentWidget()
            to = event.globalPosition().toPoint() - self._grab
            panel.move(
                max(0, min(to.x(), host.width() - panel.width())),
                max(0, min(to.y(), host.height() - panel.height())),
            )
            return True
        if t == QEvent.Type.MouseButtonRelease and self._grab is not None:
            self._grab = None
            self.moved.emit()
            return True
        return False


class RailLayoutMixin:
    """The Adjust panel's icon layout. ``apply_layout`` switches both ways."""

    _layout_mode = ADJUST_LAYOUT_CLASSIC
    _rail = None
    _rail_tool = "light"
    _rail_folded = False
    _tool_order = ADJUST_TOOL_ORDER
    _mask_card = None

    def layout_mode(self) -> str:
        return self._layout_mode

    def is_rail(self) -> bool:
        return self._layout_mode != ADJUST_LAYOUT_CLASSIC

    def is_floating(self) -> bool:
        return self._layout_mode == ADJUST_LAYOUT_FLOATING

    def rail_tool(self) -> str:
        return self._rail_tool

    # -- switching -------------------------------------------------------------
    def apply_layout(self, mode: str) -> None:
        if mode not in (ADJUST_LAYOUT_CLASSIC, ADJUST_LAYOUT_RAIL, ADJUST_LAYOUT_FLOATING):
            mode = ADJUST_LAYOUT_CLASSIC
        if mode == self._layout_mode:
            return
        was_rail = self.is_rail()
        if mode == ADJUST_LAYOUT_CLASSIC:
            self.set_rail_folded(False)
        self._layout_mode = mode
        rail = self.is_rail()
        if rail and self._rail is None:
            self._build_rail()
        if rail != was_rail:
            self._PANEL_W = RAIL_PANEL_W if rail else type(self)._PANEL_W
            self.setMaximumWidth(16777215)
            self.setMinimumWidth(self._PANEL_W)
            self.setMaximumWidth(RAIL_PANEL_MAX_W if rail else 620)
            self._rail.setVisible(rail)
            self._tabs_wrap.setVisible(not rail)
            self._rail_header(rail)
            self._rail_sections(rail)
            self._rail_rows(rail)
            self._rail_mask_card(rail)
            self._refresh_looks_list()
            if rail:
                self._on_rail_page(self.panel_tab())
        self._set_see_through(self.is_floating())
        self._rail_margins()
        self._sync_rail_tips()

    def _build_rail(self) -> None:
        tools = [
            t for t in TOOLS
            if not t[3] or any(not self._sect(k).property("feature_off") for k in t[3])
        ]
        self._rail = ToolRail(tools, self._card)
        self._rail.set_order(self._tool_order)
        self._rail.fold_clicked.connect(lambda: self.set_rail_folded(not self._rail_folded))
        self._rail.picked.connect(self._on_rail_clicked)
        self._rail.undo_clicked.connect(self.undo_requested)
        self._rail.redo_clicked.connect(self.redo_requested)
        self.set_undo_state(*self._undo_state)
        self._rail.float_clicked.connect(
            lambda: self.layout_requested.emit(
                ADJUST_LAYOUT_RAIL if self.is_floating() else ADJUST_LAYOUT_FLOATING
            )
        )
        self._card.installEventFilter(self)
        tabs = self._panel_tabs
        tabs.changed.connect(self._on_rail_page)
        tabs.badge_changed.connect(self._on_rail_badge)
        self._on_rail_badge(1, *tabs.badge_state(1))
        # Whatever starts a tool, the panel shows the controls that go with it.
        for signal, tool in (
            (self.crop_mode_changed, "crop"),
            (self.upright_toggled, "crop"),
            (self.wb_picker_toggled, "color"),
            (self.point_color_picker_toggled, "mixer"),
        ):
            signal.connect(
                lambda on, k=tool: self.set_rail_tool(k) if on and self.is_rail() else None
            )
        self._panel_movers = [_PanelMover(self, h) for h in (self._pinned_header, self._rail)]
        for mover in self._panel_movers:
            mover.moved.connect(self.floating_moved)

    def set_tool_order(self, keys) -> None:
        """Stand the icons in this order. The classic list keeps its own."""
        self._tool_order = normalize_adjust_tool_order(keys)
        if self._rail is not None:
            self._rail.set_order(self._tool_order)

    def _sect(self, key: str):
        return self.sect_favorites if key == "favorites" else self._global_sections[key]

    def _on_rail_badge(self, index: int, text: str, alert: bool) -> None:
        if index == 1 and self._rail is not None:
            self._rail.buttons["masks"].set_badge(text, alert)

    def _rail_margins(self) -> None:
        left = self.dock_side() == "left"
        w = RAIL_W if self.is_rail() else 0
        self._card.layout().setContentsMargins(w if left else 0, 0, 0 if left else w, 0)
        if self._rail is not None:
            self._rail.set_side(self.dock_side())
            self._rail.setGeometry(
                0 if left else self._card.width() - RAIL_W, 0, RAIL_W, self._card.height()
            )

    def _sync_rail_tips(self) -> None:
        if self._rail is None:
            return
        from rawviewer_ui.adjust_panel import _set_tr_tip

        _set_tr_tip(
            self._rail.float_btn,
            "Put the panel beside the photo" if self.is_floating() else "Float the panel over the photo",
        )
        _set_tr_tip(
            self._rail.fold_btn,
            "Open the panel" if self._rail_folded else "Fold the panel to its icons",
        )

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._card and event.type() == QEvent.Type.Resize and self.is_rail():
            self._rail_margins()
        return False

    # -- folding ------------------------------------------------------------------
    def is_rail_folded(self) -> bool:
        return self._rail_folded

    def _on_rail_clicked(self, key: str) -> None:
        """The lit icon folds the panel away; any icon opens it again."""
        fold = key == self._rail_tool and not self._rail_folded
        self.set_rail_tool(key)
        self.set_rail_folded(fold)

    def set_rail_folded(self, on: bool) -> None:
        """Leave only the icon column, so more of the photo shows.

        A running crop or brush carries on: folding is for seeing the photo
        while working on it.
        """
        on = bool(on)
        if on == self._rail_folded or not self.is_rail():
            return
        edge = self.x() + self.width()  # the icons stay where they are
        self._rail_folded = on
        self._PANEL_W = RAIL_W if on else RAIL_PANEL_W
        self._pinned_header.setVisible(not on)
        self._scroll_area.setVisible(not on)
        self.setMaximumWidth(16777215)
        self.setMinimumWidth(self._PANEL_W)
        self.setMaximumWidth(RAIL_W if on else RAIL_PANEL_MAX_W)
        if self.is_floating():
            self.resize(self._PANEL_W, self.height())
            if self.dock_side() != "left":
                self.move(edge - self._PANEL_W, self.y())
        self._rail.set_current(None if on else self._rail_tool)
        self._rail.set_folded(on)
        self._sync_rail_tips()
        self.rail_folded_changed.emit(on)

    _undo_state = (False, False)

    def set_undo_state(self, can_undo: bool, can_redo: bool) -> None:
        self._undo_state = (bool(can_undo), bool(can_redo))
        if self._rail is not None:
            self._rail.undo_btn.setEnabled(self._undo_state[0])
            self._rail.redo_btn.setEnabled(self._undo_state[1])

    # -- picking a tool ----------------------------------------------------------
    def set_rail_tool(self, key: str) -> None:
        """Show one tool. Tools on another page go through the tab bar."""
        if not self.is_rail() or key not in self._rail.buttons:
            return
        if key == self._rail_tool:
            self._rail.set_current(None if self._rail_folded else key)
            return
        self._rail_put_away(key)
        self._rail_tool = key
        page = _TOOL[key][2]
        if self.panel_tab() != page:
            self._panel_tabs.set_current(page)  # comes back through _on_rail_page
        else:
            self._show_rail_tool()

    def _on_rail_page(self, page: int) -> None:
        if not self.is_rail():
            return
        if _TOOL[self._rail_tool][2] != page:
            self._rail_tool = _PAGE_TOOL.get(page) or self._rail_last_global()
        self._show_rail_tool()

    def _rail_last_global(self) -> str:
        return getattr(self, "_rail_global_tool", "light")

    def _show_rail_tool(self) -> None:
        from rawviewer_ui.adjust_panel import _set_tr_text

        key, name, page, sections = _TOOL[self._rail_tool]
        if page == 0:
            self._rail_global_tool = key
            for k in (*self._global_sections, "favorites"):
                sect = self._sect(k)
                sect.setVisible(k in sections and not sect.property("feature_off"))
        self._rail.set_current(None if self._rail_folded else key)
        _set_tr_text(self._title_lbl, name)
        self._scroll_area.verticalScrollBar().setValue(0)

    def _rail_put_away(self, new_key: str) -> None:
        """Finish whatever waits for the photo and is about to lose its controls."""
        if new_key != "crop":
            if self.is_crop_mode():
                self.crop_apply_requested.emit()
            self.cancel_upright()
        if new_key != "color" and self._wb_picker_btn.isChecked():
            self._wb_picker_btn.setChecked(False)
        if new_key != "mixer" and self._point_color.pick_btn.isChecked():
            self._point_color.pick_btn.setChecked(False)

    # -- the pieces that change shape ----------------------------------------------
    def _rail_header(self, rail: bool) -> None:
        """Header buttons as icons: the tool's name needs the room."""
        from rawviewer_ui.adjust_panel import _apply_tool_icon, _set_tr_text

        self._header_row.setSpacing(4 if rail else self._header_spacing)
        for btn, text, icon in (
            (self._copy_btn, "Copy", "copy"),
            (self._paste_btn, "Paste", "paste"),
            (self._reset_btn, "Reset", "reset"),
        ):
            _set_tr_text(btn, "" if rail else text)
            btn.setAccessibleName(text)
            btn.setObjectName("adjust_compare_btn" if rail else "adjust_reset_btn")
            if rail:
                _apply_tool_icon(btn, icon, color=theme.INK_MUTED, size=14)
                btn.setFixedSize(24, 24)
            else:
                from PyQt6.QtGui import QIcon

                btn.setIcon(QIcon())
                btn.setMinimumSize(0, 0)
                btn.setMaximumSize(16777215, 16777215)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._header_dock_btn.setVisible(not rail)
        self._export_btn.setVisible(not rail)
        # "Saved" takes what is left and never pushes the buttons out.
        self._saved_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored if rail else QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Preferred,
        )
        self._header_row.setStretchFactor(self._saved_lbl, 100 if rail else 0)
        if not rail:
            _set_tr_text(self._title_lbl, "Adjust")

    def _rail_sections(self, rail: bool) -> None:
        from rawviewer_ui.adjust_panel import CollapsibleSection

        for sect in self.findChildren(CollapsibleSection):
            sect.set_compact(rail)
        for keys in (t[3] for t in TOOLS):
            for k in keys:
                sect = self._sect(k)
                sect.set_pinned_open(rail, header=len(keys) > 1)
                if not rail:
                    sect.setVisible(not sect.property("feature_off"))

    def _rail_rows(self, rail: bool) -> None:
        for row in self.findChildren(SliderRow):
            row.set_stacked(rail)
        self.updateGeometry()

    def _set_see_through(self, on: bool) -> None:
        """Let the photo show faintly behind every layer the panel is made of."""
        from rawviewer_ui.adjust_panel import CollapsibleSection

        solid = f"background-color: {theme.SURFACE};"
        layers = [
            self, self._card, self._scroll_area, self._scroll_area.viewport(),
            self._pinned_header, self._scroll_area.widget(),
            *(s.content for s in self.findChildren(CollapsibleSection)),
        ]
        for w in layers:
            saved = w.property("solid_qss")
            if saved is None:
                w.setProperty("solid_fill", w.autoFillBackground())
                saved = w.styleSheet()
                w.setProperty("solid_qss", saved)
            w.setAutoFillBackground(bool(w.property("solid_fill")) and not on)
            if not saved:
                continue
            clear = (
                f"background-color: {theme.rgba(theme.SURFACE_RGB, 218)};"
                if w is self._card else "background-color: transparent;"
            )
            qss = saved.replace(solid, clear) if on else saved
            if on:
                qss = qss.replace(f"background: {theme.SURFACE};", "background: transparent;")
            if w is self._card and self.is_rail():
                if on:
                    qss = qss.replace("border-radius: 8px;", "border-radius: 12px;", 1)
                qss = qss.replace("padding: 4px 8px;", "padding: 4px 4px;")
            if w is self._scroll_area.viewport() and self.is_rail() and not on:
                # Unscoped, this paints behind every label on the mask card too.
                qss = f"QWidget#{w.objectName()} {{ {saved} }}"
            if w.styleSheet() != qss:
                w.setStyleSheet(qss)

    def floating_size(self, room_w: int, room_h: int) -> QSize:
        return QSize(min(self._PANEL_W, max(1, room_w)), min(FLOATING_MAX_H, max(1, room_h)))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        # Over the photo, a click the panel has no use for is still the panel's.
        event.setAccepted(self.is_floating())

    def wheelEvent(self, event) -> None:  # noqa: N802
        event.setAccepted(self.is_floating())

    # -- masks ---------------------------------------------------------------------
    def _rail_mask_card(self, rail: bool) -> None:
        """Previews, parts and mask actions together on their own shade."""
        from rawviewer_ui.adjust_panel import _set_tr_text

        col = self._mask_page_layout
        inside = (
            self._mask_list, self._mask_group_notice, self._mask_compose_wrap, self._mask_this_wrap,
        )
        if rail:
            self._mask_card_home = [(col.indexOf(w), w) for w in inside]
            card = QFrame()
            card.setObjectName("mask_card")
            card.setStyleSheet(
                f"QFrame#mask_card {{ background-color: {theme.rgba(theme.RAISED_HI_RGB, 190)};"
                f" border: 1px solid {theme.LINE}; border-radius: 10px; }}"
            )
            box = QVBoxLayout(card)
            box.setContentsMargins(9, 9, 9, 9)
            box.setSpacing(8)
            strip = MaskStrip()
            strip.add_clicked.connect(self._open_create_new_mask_menu)
            strip.picked.connect(self._on_strip_picked)
            strip.renamed.connect(self._rename_mask)
            strip.hovered.connect(self.mask_row_hovered.emit)
            strip.group_requested.connect(self.mask_group_requested.emit)
            strip.reorder_requested.connect(self.mask_reorder_requested.emit)
            strip.menu_requested.connect(self._on_strip_menu)
            box.addWidget(strip)
            head = QHBoxLayout()
            head.setSpacing(5)
            name = QLabel("")
            name.setStyleSheet(f"color: {theme.INK}; font-size: 12px; font-weight: 600;")
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            head.addWidget(name, 1)
            for btn in (self._mask_dup_btn, self._mask_del_btn):
                self._mask_state_row.removeWidget(btn)
                btn.setFixedSize(28, 24)
                head.addWidget(btn)
            for w in inside:
                col.removeWidget(w)
            box.addLayout(head)
            for w in inside:
                box.addWidget(w)
            col.insertWidget(0, card)
            self._mask_card, self._mask_strip, self._mask_name_lbl = card, strip, name
        elif self._mask_card is not None:
            for btn in (self._mask_dup_btn, self._mask_del_btn):
                btn.setMinimumSize(0, 0)
                btn.setMaximumSize(16777215, 16777215)
                btn.setFixedWidth(34)
                self._mask_state_row.addWidget(btn)
            col.removeWidget(self._mask_card)
            for index, w in sorted(self._mask_card_home, key=lambda t: t[0]):
                col.insertWidget(index, w)
            self._mask_card.hide()
            self._mask_card.deleteLater()
            self._mask_card = None
            for i in range(self._mask_list.topLevelItemCount()):
                self._mask_list.topLevelItem(i).setHidden(False)
        self._mask_list.rename_handler = self._rename_mask_item if rail else None
        # The key stays in the tooltip; two or three to a row leaves no room.
        for btn, wide, short in (
            (self._mask_paint_btn, "Paint this mask (P)", "Paint (P)"),
            (self._mask_show_overlay_btn, "Overlay (O)", "Overlay"),
            (self._mask_invert_btn, "Invert (I)", "Invert"),
        ):
            _set_tr_text(btn, short if rail else wide)
        self._sync_mask_list_height()
        self._sync_mask_controls_enabled()

    def _sync_mask_strip(self) -> None:
        """Bring the previews in line with the mask list."""
        if self._mask_card is None:
            return
        layers = getattr(self._mask_stack, "layers", None) or []
        current = self.active_mask_index()
        tiles = []
        for i, layer in enumerate(layers):
            item = self._mask_list.topLevelItem(i)
            tiles.append({
                "icon": self._mask_row_icon(layer, 96),
                "name": item.text(0) if item is not None else "",
                "on": bool(getattr(layer, "enabled", True)),
                "parts": len(layer.components) if getattr(layer, "is_group", False) else 0,
            })
        picked = current if current is not None and self.mask_is_picked() else -1
        self._mask_strip.set_tiles(tiles, picked)
        self._mask_name_lbl.setText(tiles[current]["name"] if current is not None else "")

        # A combined mask lists its parts; a plain one has nothing to list.
        for i in range(self._mask_list.topLevelItemCount()):
            self._mask_list.topLevelItem(i).setHidden(i != current)
        group = current is not None and tiles[current]["parts"] > 0
        self._mask_list.setVisible(group)
        self._sync_mask_list_height()
        # No masks yet: the named buttons. After that the + tile opens the list.
        self._mask_card.setVisible(bool(layers))
        self._mask_create_wrap.setVisible(not layers)
        self._mask_stack_head.setVisible(False)
        self._mask_drag_hint.setVisible(False)

    def _on_strip_picked(self, index: int) -> None:
        self.select_mask_index(index)
        self._reveal_mask_params()
        # Picking a mask shows where it is.
        self.show_only_mask_overlay(index)
        self._set_mask_overlay_visible(True)
        self.mask_coverage_changed.emit()
        self._sync_mask_strip()

    def _on_strip_menu(self, index: int, pos: QPoint) -> None:
        item = self._mask_list.topLevelItem(index)
        if item is not None:
            self._reveal_mask_params()
            self._mask_list.open_row_menu(item, pos)

    def _rename_mask(self, index: int) -> None:
        item = self._mask_list.topLevelItem(index)
        if item is not None:
            self._rename_mask_item(item)

    def _rename_mask_item(self, item) -> None:
        """The list's own in-place editor needs a visible row; this does not."""
        if self._mask_list.isVisible() and not item.isHidden():
            self._mask_list.editItem(item, 0)
            return
        from PyQt6.QtWidgets import QInputDialog

        from rawviewer_ui.adjust_panel import _ui_tr

        text, ok = QInputDialog.getText(
            self.window(), _ui_tr("Rename"), _ui_tr("Name"), text=item.text(0)
        )
        if ok and text.strip():
            item.setText(0, text.strip())
            self._sync_mask_strip()
