"""Draggable RAW adjustment panel for single-image view (E to toggle)."""

from __future__ import annotations

import os
from collections import OrderedDict
from contextlib import contextmanager
from typing import Callable, Dict, Sequence

from PyQt6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRectF,
    QRunnable,
    QSettings,
    Qt,
    QSize,
    QThreadPool,
    QTimer,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPalette,
    QPixmap,
    QPen,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QAbstractItemView,
    QGridLayout,
    QHeaderView,
    QLabel,
    QCheckBox,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QSizePolicy,
    QStyle,
    QStyleOptionSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import theme
from i18n import translate_message as _msg


def _ui_tr(text: str) -> str:
    """Translate an Adjust-panel English label into the active UI language."""
    try:
        from i18n import translate_text

        return translate_text(text)
    except Exception:
        return text


def _set_tr_text(widget, english: str) -> None:
    """Keep the English source on ``widget`` and show the active translation."""
    widget.setText(english)
    try:
        widget.setProperty("_i18n_en_text", english)
        widget.setText(_ui_tr(english))
    except Exception:
        widget.setText(english)


def _set_tr_tip(widget, english: str) -> None:
    """Keep the English tooltip source on ``widget`` and show the translation."""
    try:
        from i18n import set_translated_tooltip

        set_translated_tooltip(widget, english)
    except Exception:
        widget.setToolTip(english or "")


from raw_adjustments import (
    AS_SHOT_TEMP_KEY,
    CHROMA_NR_ON_VALUE,
    DEFAULT_ADJUSTMENTS,
    RECOVERY_BASELINE_KEY,
    SLIDER_SPECS,
    WB_PRESETS,
    is_pv2012_tone_slider,
    recovery_baseline_slider_hints,
)
from raw_dodge_burn import DEFAULT_STRENGTH as DB_DEFAULT_STRENGTH
from raw_dodge_burn import STRENGTH_KEY as DB_STRENGTH_KEY
from raw_color_grade import GRADE_BALANCE_KEY, GRADE_BLENDING_KEY, GRADE_REGIONS
from raw_effects import GRAIN_KEYS
from raw_hsl import HSL_COLOR_NAMES
from raw_lut import LUT_IMPORT_SUFFIXES
from rawviewer_ui.adjust_rail import RailLayoutMixin, SliderRow
from rawviewer_ui.motion import GLIDE_MS, Tween, reduced_motion
from raw_tone_curve import (
    TONE_CURVE_BLUE_KEY,
    TONE_CURVE_GREEN_KEY,
    TONE_CURVE_RED_KEY,
    TONE_CURVE_SERIAL_KEY,
)

_CHANNEL_CURVE_KEYS_BY_NAME = {
    "RGB": TONE_CURVE_SERIAL_KEY,
    "R": TONE_CURVE_RED_KEY,
    "G": TONE_CURVE_GREEN_KEY,
    "B": TONE_CURVE_BLUE_KEY,
}

# Point-curve + parametric PV rows.
_SHOW_TONE_CURVE_UI = True

_TRANSFORM_SLIDER_KEYS = frozenset(
    {"CropAngle", "PerspectiveVertical", "PerspectiveHorizontal", "Distortion"}
)

# Session-wide copy/paste clipboard for edit settings (survives navigation and
# panel rebuilds; intentionally not persisted across app restarts).
_EDIT_SETTINGS_CLIPBOARD: dict | None = None


def _edit_settings_clipboard() -> dict | None:
    return _EDIT_SETTINGS_CLIPBOARD


# Groups the last "Copy..." chose; plain Ctrl/Cmd+C repeats them.
_COPY_GROUPS: tuple | None = None


def copy_groups() -> tuple:
    from edit_settings import DEFAULT_GROUPS

    return DEFAULT_GROUPS if _COPY_GROUPS is None else _COPY_GROUPS


def set_edit_settings_clipboard(adj: dict, groups: tuple | None = None) -> None:
    """Copy ``adj``'s settings (a full load of one photo) for pasting."""
    global _EDIT_SETTINGS_CLIPBOARD, _COPY_GROUPS
    from edit_settings import capture_settings

    if groups is not None:
        _COPY_GROUPS = tuple(groups)
    _EDIT_SETTINGS_CLIPBOARD = capture_settings(adj, copy_groups())


# One label column and one control height for every labelled row, so the
# sliders, combos and buttons of all sections start and end on the same
# lines. Sized for the longest label ("Chroma Amount" ~91 px at 12 px).
_ROW_LABEL_W = 96
_ROW_CONTROL_H = 25


def _adjust_combo_stylesheet() -> str:
    """Shared QComboBox chrome: no separate drop-down button (click anywhere)."""
    return f"""
        QComboBox {{
            background-color: {theme.RAISED};
            border: 1px solid {theme.LINE};
            border-radius: 3px;
            color: {theme.INK};
            font-size: 12px;
            padding: 3px 8px;
            min-height: 18px;
        }}
        QComboBox:hover {{
            border-color: {theme.rgba(theme.INK_RGB, 70)};
        }}
        QComboBox::drop-down {{
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 0px;
            border: none;
            background: transparent;
        }}
        QComboBox::down-arrow {{
            image: none;
            width: 0px;
            height: 0px;
            border: none;
        }}
        QComboBox QAbstractItemView {{
            background-color: {theme.SURFACE};
            border: 1px solid {theme.LINE};
            color: {theme.INK};
            selection-background-color: {theme.rgba(theme.EMBER_RGB, 140)};
            selection-color: {theme.INK};
            outline: none;
            font-size: 12px;
            padding: 2px;
        }}
        QComboBox QAbstractItemView::item {{
            min-height: 22px;
            padding: 2px 6px;
        }}
        QComboBox QAbstractItemView::item:hover {{
            background-color: {theme.rgba(theme.EMBER_RGB, 90)};
            color: {theme.INK};
        }}
    """


# HSL section — hidden pending a saturation/vibrance review (see docs).
_SHOW_HSL_UI = True
# Dodge & burn brush — disabled pending a brush-shape/intensity-accumulation
# rework (brush currently paints a hard square instead of a soft circular
# falloff, and stops accumulate strength too fast). Widgets are still built
# (so main.py's wiring/attribute access stays valid) but hidden.
# Hidden until soft-brush + accumulation were tuned (see stamp strength in
# main._on_dodge_burn_stroke). Re-enabled 2026-07 with lower per-stamp delta
# and live patch preview so full pipeline isn't paid on every mouse move.
_SHOW_DODGE_BURN_UI = True

if _SHOW_TONE_CURVE_UI:
    from rawviewer_ui.tone_curve_widget import ToneCurveEditorRow, ToneCurveWidget

_PARAMETRIC_TONE_KEYS = frozenset(
    {
        "ParametricShadows",
        "ParametricDarks",
        "ParametricLights",
        "ParametricHighlights",
    }
)

# Dim background hint of what direction a slider pushes -- kept muted (not
# the saturated hues a web mockup can get away with) so it reads as a subtle
# cue under the solid accent fill, not a second, competing signal.
_SLIDER_TRACK_GRADIENTS: dict[str, list[tuple[float, str]]] = {
    "Temperature": [(0.0, "#4A73B5"), (0.5, theme.LINE), (1.0, "#C98A46")],
    "Tint": [(0.0, "#4A9B5E"), (0.5, theme.LINE), (1.0, "#B457A0")],
}
_HUE_GRADIENT = [
    (0.0, "#B85450"), (1 / 6, "#B0A045"), (2 / 6, "#4F9B58"), (3 / 6, "#4A9FA5"),
    (4 / 6, "#5268B8"), (5 / 6, "#A552A8"), (1.0, "#B85450"),
]
_SLIDER_TRACK_GRADIENTS.update({region[2]: _HUE_GRADIENT for region in GRADE_REGIONS})


def _qta_icon_safe(name: str, *, color: str, size: int = 20) -> QIcon:
    from rawviewer_ui.chrome_icons import icon as chrome_icon

    return chrome_icon(name, color=color, size=size)


def _apply_tool_icon(
    btn: QPushButton,
    name: str,
    *,
    color: str | None = None,
    size: int = 13,
) -> None:
    """Leading minimalist geometric line glyph for a tool button — text stays the name."""
    icon = QIcon()
    if name and not name.startswith("fa5"):
        try:
            from rawviewer_ui.minimal_icons import minimal_icon

            icon = minimal_icon(name, size=size, color=color or theme.INK_MUTED)
        except Exception:
            icon = QIcon()
    if icon.isNull():
        icon = _qta_icon_safe(name, color=color or theme.INK_MUTED, size=size)
    if icon.isNull():
        return
    btn.setIcon(icon)
    btn.setIconSize(QSize(size, size))


# Unified minimalist geometric line icons for every Adjust & Mask tool.
_MASK_CREATE_ICONS = {
    "brush": "brush",
    "linear": "linear",
    "radial": "radial",
    "face": "face",
    "ai_click": "ai_click",
    "subject": "subject",
    "sky": "sky",
    "depth": "depth",
    "bokeh": "bokeh",
    "luma": "luma",
    "color": "color",
}
_MASK_EDIT_ICONS = {
    "paint": "brush",
    "erase": "erase",
    "invert": "invert",
    "duplicate": "duplicate",
    "delete": "delete",
}
_LOCAL_BRUSH_ICONS = {
    "dodge": "dodge",
    "burn": "burn",
    "erase": "erase",
    "heal": "heal",
}


class AdjustValueLabel(QLabel):
    """Clickable value readout — resets the slider to its default."""

    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class _DoubleClickFilter(QObject):
    """Turns a double-click on a plain label into ``slider``'s reset."""

    def __init__(self, slider):
        super().__init__(slider)
        self._slider = slider

    def eventFilter(self, _obj, event) -> bool:
        if (
            event.type() == QEvent.Type.MouseButtonDblClick
            and event.button() == Qt.MouseButton.LeftButton
            and self._slider.isEnabled()
        ):
            self._slider.reset_requested.emit()
            return True
        return False


def _wire_reset(slider: AdjustSlider, name_label, reset) -> None:
    """Double-clicking a slider or its name does what its value's click does."""

    def _reset_gliding() -> None:
        shown = slider.shown_value()
        reset()
        slider.glide_from(shown)

    slider.reset_requested.connect(_reset_gliding)
    name_label.installEventFilter(_DoubleClickFilter(slider))


# Which sections stand open the first time the editor is opened in a run.
# Everything else starts collapsed: the panel has a dozen sections, and a
# fully-expanded column meant scrolling past HSL, Tone Curve and Looks to
# reach anything, every single launch. Histogram and Light are the two you
# read or reach for immediately on opening an image.
#
# The mask groups start open, unlike most Global sections. The Masks page
# holds only the mask stack and these three, so there is nothing to scroll
# past -- and adjusting the selected mask is the reason you are on the page.
# Collapsed by default would have hidden every slider behind a header the
# moment the groups became foldable.
_SECTION_DEFAULT_EXPANDED = frozenset(
    {"histogram", "versions", "light", "mask_light", "mask_color", "mask_detail"}
)

# Collapse state for the rest of the run, keyed by section settings_key.
#
# Deliberately in-process rather than QSettings: persisted across restarts,
# one session spent opening every section to find something left the panel
# fully expanded forever after. Session-scoped gives both halves of what is
# actually wanted -- a predictable starting shape each launch, and a panel
# that stays exactly as arranged while working through a folder. It survives
# image navigation and closing/reopening the editor because it outlives the
# panel widget, not because the widget remembers anything.
_SECTION_EXPANDED_SESSION: dict[str, bool] = {}


def reset_section_expanded_session() -> None:
    """Forget this run's collapse state (tests; a genuinely fresh panel)."""
    _SECTION_EXPANDED_SESSION.clear()


# The order the Global sections stand in, top to bottom. Unlike collapse state
# above, this one IS persisted across restarts, and the difference is
# deliberate rather than an inconsistency:
#
#   collapse state is something you fall into -- open six sections hunting for
#   a slider and you did not choose that shape, so restoring it next launch
#   restores a mess. ORDER is something you sit down and arrange, once, and
#   having it reset every launch would make arranging it pointless.
#
# Stored in QSettings, which is also where the answer to "does clearing the
# image cache lose this" comes from: it does not. Caches are separate storage,
# and nothing in the app clears QSettings wholesale.
_GLOBAL_SECTION_ORDER_SETTING = "adjust_panel/global_section_order"

# Canonical order: the fallback, the Reset Order target, and the sequence new
# sections are slotted into when a saved order predates them.
_GLOBAL_SECTION_DEFAULT_ORDER = (
    "light",
    "curve",
    "color",
    "hsl",
    "point_color",
    "grade",
    "detail",
    "noise",
    "effects",
    "transform",
    "anamorphic",
)


def _sanitize_section_order(saved) -> list:
    """A saved order → a usable one, dropping junk and appending what is new.

    Two failure modes this exists to survive, both of which produce a panel
    with sections missing rather than an exception, which is why neither would
    be obvious in testing:

      * a key that no longer exists (a section was renamed or removed) --
        dropped;
      * a key that did not exist when the order was saved (a section was ADDED
        in a later version) -- placed after its canonical neighbour, because a section
        absent from the saved list would otherwise never be laid out at all.
    """
    known = list(_GLOBAL_SECTION_DEFAULT_ORDER)
    if not isinstance(saved, (list, tuple)):
        return known
    seen = set()
    order = []
    for key in saved:
        if isinstance(key, str) and key in known and key not in seen:
            order.append(key)
            seen.add(key)
    for i, key in enumerate(known):
        if key not in seen:
            # New since the order was saved: next to its usual neighbour.
            before = known[i - 1] if i else None
            order.insert(order.index(before) + 1 if before in order else 0, key)
    return order


# Keys of the sliders repeated in the Favorites section, as a JSON list.
_FAVORITE_SLIDERS_SETTING = "adjust/favorite_sliders"


class _FileDropFrame(QFrame):
    """Drop target for files ending in ``suffixes``.

    Always accepts URL drags so unsupported drops can surface a warning
    instead of the OS silently refusing the drop.
    """

    files_dropped = pyqtSignal(list)
    unsupported_dropped = pyqtSignal(list)  # rejected local paths (basenames ok)

    def __init__(self, suffixes: tuple[str, ...], parent=None):
        super().__init__(parent)
        self._suffixes = tuple(s.lower() for s in suffixes)

    def _accepts(self, path: str) -> bool:
        pl = path.lower()
        return any(pl.endswith(s) for s in self._suffixes)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        ok: list[str] = []
        bad: list[str] = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if not p:
                continue
            if self._accepts(p):
                ok.append(p)
            else:
                bad.append(p)
        if ok:
            self.files_dropped.emit(ok)
        if bad:
            self.unsupported_dropped.emit(bad)
        if ok or bad:
            event.acceptProposedAction()
        else:
            event.ignore()


# Back-compat alias
class _LutDropFrame(_FileDropFrame):
    def __init__(self, parent=None):
        super().__init__(LUT_IMPORT_SUFFIXES, parent)


_LOOKS_NAME_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_LOOKS_NONE_KIND = "none"
_LOOKS_THUMB_PX = 72  # legacy; tiles below are what the Looks page draws
# Looks are chosen by eye, so the page is a grid of the photo rendered
# through each look, two across, with the name as a caption underneath.
_LOOKS_TILE_W = 190
_LOOKS_TILE_H = 127
_LOOKS_CAPTION_H = 24
_LOOKS_GRID_GAP = 8
_LUT_THUMB_CACHE_MAX = 64
_LUT_THUMB_DEBOUNCE_MS = 140


class _LutThumbSignals(QObject):
    finished = pyqtSignal(int, object)  # token, dict[lut_id -> ndarray]|None


class _LutThumbWorker(QRunnable):
    """Apply each .cube to a tiny as-shot display copy. No RAW decode, no user adj."""

    def __init__(
        self,
        token: int,
        display_u8,
        lut_names: list[str],
        amount: float,
        space: str,
        signals: _LutThumbSignals,
        *,
        is_cancelled=None,
        chunk_size: int = 6,
    ):
        super().__init__()
        self.setAutoDelete(True)
        self.token = int(token)
        self.display_u8 = display_u8
        self.lut_names = list(lut_names)
        self.amount = float(amount)
        self.space = str(space)
        self.signals = signals
        self.is_cancelled = is_cancelled
        self.chunk_size = max(1, int(chunk_size))

    def run(self) -> None:
        try:
            import numpy as np

            from raw_lut import render_lut_chooser_previews

            base = self.display_u8
            if base is None:
                self.signals.finished.emit(self.token, None)
                return
            tiny = np.asarray(base)
            if str(getattr(tiny, "dtype", "")) != "uint8":
                tiny = np.clip(
                    np.asarray(tiny, dtype=np.float32) * 255.0 + 0.5, 0, 255
                ).astype(np.uint8)

            names = self.lut_names
            if not names:
                out = render_lut_chooser_previews(
                    tiny, [], amount=self.amount, space=self.space
                )
                self.signals.finished.emit(self.token, out)
                return

            # Emit incremental chunks so the first visible LUT cards paint
            # immediately and switching photos cancels stale work early.
            for start in range(0, len(names), self.chunk_size):
                if self.is_cancelled is not None and self.is_cancelled():
                    return
                chunk = names[start : start + self.chunk_size]
                batch = render_lut_chooser_previews(
                    tiny, chunk, amount=self.amount, space=self.space,
                    is_cancelled=self.is_cancelled,
                )
                if start > 0 and isinstance(batch, dict):
                    batch.pop("", None)
                if self.is_cancelled is not None and self.is_cancelled():
                    return
                if batch:
                    self.signals.finished.emit(self.token, batch)
        except Exception:
            try:
                self.signals.finished.emit(self.token, None)
            except RuntimeError:
                pass  # panel destroyed while a cube was loading


def _u8_rgb_to_pixmap(rgb) -> QPixmap | None:
    """GUI-thread QPixmap from contiguous uint8 HxWx3."""
    try:
        import numpy as np

        if rgb is None or getattr(rgb, "ndim", 0) != 3:
            return None
        arr = np.ascontiguousarray(rgb)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h < 1 or w < 1 or int(arr.shape[2]) < 3:
            return None
        img = QImage(arr.data, w, h, int(arr.strides[0]), QImage.Format.Format_RGB888)
        return QPixmap.fromImage(img.copy())
    except Exception:
        return None


class _LooksNameEdit(QLineEdit):
    """The name in a Looks row: a label until double-clicked, then a field.

    A permanently-editable field in a list whose rows are also click-to-apply
    would swallow the click that applies the look, so it stays read-only and
    frameless until the user asks to rename.
    """

    rename_committed = pyqtSignal(str)

    def __init__(self, name: str, parent=None):
        super().__init__(name, parent)
        self._original = name
        self.setReadOnly(True)
        self.setFrame(False)
        self.setCursorPosition(0)  # a long name shows its start
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setStyleSheet(
            f"QLineEdit {{ color: {theme.INK}; font-size: 12px; "
            f"background: transparent; border: none; padding: 0; }}"
            f"QLineEdit:!read-only {{ background: {theme.VOID}; "
            f"border: 1px solid {theme.EMBER}; border-radius: 3px; padding: 0 2px; }}"
        )
        self.editingFinished.connect(self._commit)

    def mouseDoubleClickEvent(self, event):  # noqa: N802 (Qt naming)
        self.begin_edit()

    def begin_edit(self) -> None:
        self._original = self.text()
        self.setReadOnly(False)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        # Select the stem, not the extension: the extension is part of what
        # the file IS, and typing over it would silently change the format.
        stem = self.text().rsplit(".", 1)[0]
        self.setSelection(0, len(stem))

    def keyPressEvent(self, event):  # noqa: N802 (Qt naming)
        if event.key() == Qt.Key.Key_Escape and not self.isReadOnly():
            self.setText(self._original)
            self._finish()
            return
        super().keyPressEvent(event)

    def _finish(self) -> None:
        self.setReadOnly(True)
        self.deselect()
        self.clearFocus()

    def _commit(self) -> None:
        if self.isReadOnly():
            return
        new = self.text().strip()
        self._finish()
        if new and new != self._original:
            self.rename_committed.emit(new)
        else:
            self.setText(self._original)


def _same_settings(a: dict, b: dict) -> bool:
    for key in a.keys() | b.keys():
        x, y = a.get(key) or 0, b.get(key) or 0  # unset and 0 mean the same
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if abs(x - y) > 1e-6:
                return False
        elif x != y:
            return False
    return True


class _LooksRowWidget(QWidget):
    """One Looks list row: optional LUT thumb + name + type badge + remove (×)."""

    remove_clicked = pyqtSignal()
    rename_requested = pyqtSignal(str)
    hover_changed = pyqtSignal(bool)

    def enterEvent(self, event):
        self._ring.to(1.0)
        self.hover_changed.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._ring.to(0.0)
        self.hover_changed.emit(False)
        super().leaveEvent(event)

    def _on_ring(self, value: float) -> None:
        # Answers the pointer at once; the photo itself follows a moment later.
        rgb = tuple(
            round(a + (b - a) * value)
            for a, b in zip(theme.LINE_RGB, theme.EMBER_RGB)
        )
        self._preview.setStyleSheet(
            f"background: {theme.VOID}; border-radius: 4px;"
            f" border: 1px solid rgb{rgb}; color: {theme.INK_FAINT}; font-size: 11px;"
        )

    def __init__(
        self, name: str, kind: str, parent=None, *, tile=(_LOOKS_TILE_W, _LOOKS_TILE_H)
    ):
        super().__init__(parent)
        self._tile = QSize(*tile)
        self._suppress_item_click = False
        self._kind = kind
        self._ring = Tween(self, self._on_ring)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)

        # The photo through this look. Until the render lands (or for an
        # .xmp preset, which is a whole develop recipe rather than a colour
        # table) it shows a quiet placeholder rather than collapsing, so the
        # grid never jumps.
        self._preview = QLabel()
        self._preview.setFixedSize(self._tile)
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setStyleSheet(
            f"background: {theme.VOID}; border-radius: 4px; border: 1px solid {theme.LINE};"
            f" color: {theme.INK_FAINT}; font-size: 11px;"
        )
        col.addWidget(self._preview)

        cap = QHBoxLayout()
        cap.setContentsMargins(2, 0, 0, 0)
        cap.setSpacing(4)
        if kind == _LOOKS_NONE_KIND:
            title = QLabel(name)
            title.setStyleSheet(
                f"color: {theme.INK_MUTED}; font-size: 11px; background: transparent;"
            )
            title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._title = title
            cap.addWidget(title, 1)
        else:
            title = _LooksNameEdit(name)
            title.setToolTip(_msg(f"{name}\nDouble-click to rename"))
            title.rename_committed.connect(self.rename_requested.emit)
            title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            self._title = title
            cap.addWidget(title, 1)

            rem = QPushButton("×")
            rem.setFixedSize(20, 20)
            rem.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            rem.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            rem.setToolTip("Remove from library")
            rem.setStyleSheet(
                f"""
                QPushButton {{
                    background: transparent;
                    color: {theme.INK_MUTED};
                    border: none;
                    border-radius: 4px;
                    font-size: 14px;
                    padding: 0;
                }}
                QPushButton:hover {{
                    background: {theme.RAISED_HI};
                    color: {theme.INK};
                }}
                """
            )
            rem.clicked.connect(self._on_remove_clicked)
            cap.addWidget(rem)
        col.addLayout(cap)
        self.setFixedSize(self._tile + QSize(0, _LOOKS_CAPTION_H))
        self._show_placeholder()

    def _show_placeholder(self) -> None:
        self._preview.clear()
        if self._kind == "xmp":
            self._preview.setText(_msg("XMP preset"))
        elif self._kind == _LOOKS_NONE_KIND:
            self._preview.setText("Original")
        else:
            self._preview.setText("…")

    def set_preview(self, pixmap: QPixmap | None) -> None:
        """Show the photo through this look; placeholder when there is none."""
        if pixmap is None or pixmap.isNull():
            self._show_placeholder()
            return
        dpr = 1.0
        try:
            dpr = float(self.devicePixelRatioF()) or 1.0
        except Exception:
            pass
        # Fill the tile (crop the overflow) so every tile is the same shape.
        target = QSize(int(self._tile.width() * dpr), int(self._tile.height() * dpr))
        scaled = pixmap.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = max(0, (scaled.width() - target.width()) // 2)
        y = max(0, (scaled.height() - target.height()) // 2)
        scaled = scaled.copy(x, y, target.width(), target.height())
        scaled.setDevicePixelRatio(dpr)
        self._preview.setText("")
        self._preview.setPixmap(scaled)

    def _sync_list_item_size(self) -> None:
        """Tiles are a fixed size; kept for callers of the old row widget."""
        return

    def _on_remove_clicked(self) -> None:
        self._suppress_item_click = True
        self.remove_clicked.emit()


# The eye as drawn, and the column it sits in. The column has to clear the
# tree's icon size, not the eye's: setIconSize is per widget, not per column,
# so column 1 is handed the same 34px box the mask thumbnails use. At 24 the
# eye was drawn at 34 into 24 and came out oversized and clipped at the panel
# edge.
_MASK_EYE_PX = 15
# 34 (the icon box Qt hands every column) + 11 (the item padding in the tree's
# stylesheet, 7 left + 4 right). Anything less clips the canvas at the panel
# edge. The eye itself is only _MASK_EYE_PX; the rest is transparent, so this
# reads as a small eye with room around it rather than a 34px one.
_MASK_EYE_COL_W = 45


def _mask_eye_icon(visible: bool, box: int) -> QIcon:
    """The visibility eye for a mask row, centred in a ``box``-sized canvas.

    Composited onto a transparent square rather than returned as-is because
    the row's icon size is set for the mask thumbnail beside it. Handing back
    a bare icon would draw the eye at thumbnail size, which is far too heavy
    for a toggle and does not fit the column.

    A hidden mask reads as struck through rather than merely dimmer: dimmer
    alone is how a *deselected* row already looks, and the two states have to
    be told apart across a stack of rows at a glance.
    """
    icon = (
        _qta_icon_safe("fa5.eye", color=theme.INK_MUTED)
        if visible
        else _qta_icon_safe("fa5.eye-slash", color=theme.INK_FAINT)
    )
    box = max(int(box), _MASK_EYE_PX)
    glyph = icon.pixmap(_MASK_EYE_PX, _MASK_EYE_PX)
    # Device pixel ratio, or the eye lands high and left of centre on every
    # retina screen: pixmap(15, 15) hands back a 30x30 buffer with dpr 2, so
    # width() is 30 while the space it occupies is still 15. Centring on the
    # raw width offsets by half the difference and the glyph creeps toward
    # the top-left corner of its cell.
    dpr = float(glyph.devicePixelRatio() or 1.0) if not glyph.isNull() else 1.0
    canvas = QPixmap(int(round(box * dpr)), int(round(box * dpr)))
    canvas.setDevicePixelRatio(dpr)
    canvas.fill(Qt.GlobalColor.transparent)
    if not glyph.isNull():
        # The canvas carries the ratio, so the painter works in logical units
        # and these are the sizes the glyph actually occupies.
        gw = glyph.width() / dpr
        gh = glyph.height() / dpr
        painter = QPainter(canvas)
        painter.drawPixmap(int(round((box - gw) / 2.0)), int(round((box - gh) / 2.0)), glyph)
        painter.end()
    return QIcon(canvas)


class MaskTreeWidget(QTreeWidget):
    """Mask rows, two levels deep: masks, and the components inside a group.

    Drag one mask onto another to group them. The drop is *not* performed
    here -- it is reported to the host, which owns the stack and the undo
    entry. Letting the widget move rows itself would leave the tree and the
    model briefly disagreeing, and the host has to rebuild the tree anyway.

    Only drops ONTO a row group. Dropping between rows is a reorder, which
    is a different action, so the indicator position is checked rather than
    treating every drop as a grouping.
    """

    group_requested = pyqtSignal(int, int)  # (source top-level, target top-level)
    reorder_requested = pyqtSignal(int, int)  # (source top-level, new position)
    # Drag a component out of its group: (group index, component index,
    # where it lands as a top-level mask).
    ungroup_requested = pyqtSignal(int, int, int)
    # Drag a component directly onto a different top-level mask/group:
    # (source group index, component index, target top-level index).
    move_component_requested = pyqtSignal(int, int, int)
    # Context-menu actions on rows
    component_blend_toggled = pyqtSignal(int, int)  # (group index, component index)
    component_blend_set = pyqtSignal(int, int, str)  # (group, comp, "add"|"subtract"|"intersect")
    component_duplicate_requested = pyqtSignal(int, int)
    component_delete_requested = pyqtSignal(int, int)
    row_duplicate_requested = pyqtSignal(int)
    row_duplicate_invert_requested = pyqtSignal(int)
    row_invert_requested = pyqtSignal(int)
    row_reset_requested = pyqtSignal(int)
    row_delete_requested = pyqtSignal(int)
    copy_masks_requested = pyqtSignal()
    paste_masks_requested = pyqtSignal()
    row_copy_settings_requested = pyqtSignal(int)
    row_paste_settings_requested = pyqtSignal(int)
    # Lightroom Hover-to-Peek: hovered top-level mask index, or -1 on leave.
    row_hovered = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        # Column 1 is the visibility eye. A second column rather than a check
        # box on the label: the check box used to double as the enable toggle
        # and made a single click ambiguous -- "did I select this row or turn
        # it off?". Giving the toggle its own narrow column keeps the two
        # actions in two places, so neither can be mistaken for the other.
        self.setColumnCount(2)
        self.setRootIsDecorated(True)
        self.setIndentation(14)
        self.setExpandsOnDoubleClick(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._hovered_top_row = -1
        # Set by the panel: top-level index -> whether that mask is inverted,
        # so the context menu's Invert Mask shows a check mark.
        self.invert_state_getter = None
        # Panel-provided: True when mask settings have been copied.
        self.settings_clipboard_getter = None
        # Set by the panel when rows may be out of sight: renames this item.
        self.rename_handler = None
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.setColumnWidth(1, _MASK_EYE_COL_W)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().mouseMoveEvent(event)
        item = self.itemAt(event.position().toPoint())
        top = self._top_index(item) if item is not None else -1
        if top != self._hovered_top_row:
            self._hovered_top_row = top
            self.row_hovered.emit(top)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().leaveEvent(event)
        if self._hovered_top_row != -1:
            self._hovered_top_row = -1
            self.row_hovered.emit(-1)

    def _top_index(self, item) -> int:
        """Index of item's top-level ancestor, or -1."""
        while item is not None and item.parent() is not None:
            item = item.parent()
        return self.indexOfTopLevelItem(item) if item is not None else -1

    def dropEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        source = self.currentItem()
        target = self.itemAt(event.position().toPoint())
        position = self.dropIndicatorPosition()

        if source is None:
            event.ignore()
            return

        # Dragging a component out of its group promotes it back to its own
        # mask, or moves it directly into another group if dropped ON another
        # top-level mask/group. Dropping it inside its own group is a no-op.
        if source.parent() is not None:
            parent = source.parent()
            group_index = self.indexOfTopLevelItem(parent)
            comp_index = parent.indexOfChild(source)
            if group_index < 0 or comp_index < 0:
                event.ignore()
                return
            if target is not None and self._top_index(target) == group_index:
                event.ignore()
                return
            dst = self._top_index(target)
            event.setDropAction(Qt.DropAction.IgnoreAction)
            event.accept()
            if (
                dst >= 0
                and dst != group_index
                and position == QAbstractItemView.DropIndicatorPosition.OnItem
            ):
                self.move_component_requested.emit(group_index, comp_index, dst)
                return
            if dst < 0:
                dst = self.topLevelItemCount()
            elif position == QAbstractItemView.DropIndicatorPosition.BelowItem:
                dst += 1
            self.ungroup_requested.emit(group_index, comp_index, dst)
            return

        src_index = self._top_index(source)
        if src_index < 0:
            event.ignore()
            return
        # Dropping a top-level mask into the empty area below the last row
        # moves it to the end of the stack rather than silently ignoring it.
        if target is None:
            count = self.topLevelItemCount()
            if src_index >= count - 1:
                event.ignore()
                return
            event.setDropAction(Qt.DropAction.IgnoreAction)
            event.accept()
            self.reorder_requested.emit(src_index, count)
            return

        dst_index = self._top_index(target)
        if dst_index < 0 or src_index == dst_index:
            event.ignore()
            return

        event.setDropAction(Qt.DropAction.IgnoreAction)
        event.accept()
        if position == QAbstractItemView.DropIndicatorPosition.OnItem:
            self.group_requested.emit(src_index, dst_index)
        else:
            below = position == QAbstractItemView.DropIndicatorPosition.BelowItem
            self.reorder_requested.emit(src_index, dst_index + (1 if below else 0))

    def contextMenuEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        item = self.itemAt(event.pos())
        if item is not None:
            self.open_row_menu(item, event.globalPos())

    def _rename(self, item) -> None:
        if callable(self.rename_handler):
            self.rename_handler(item)
        else:
            self.editItem(item, 0)

    def open_row_menu(self, item, global_pos) -> None:
        self.setCurrentItem(item)
        menu = QMenu(self)
        parent = item.parent()
        if parent is not None:
            g_idx = self.indexOfTopLevelItem(parent)
            c_idx = parent.indexOfChild(item)
            if g_idx < 0 or c_idx < 0:
                return
            txt = item.text(0)
            cur_blend = (
                "subtract" if txt.startswith("−")
                else ("intersect" if txt.startswith("∩") else "add")
            )
            for mode_key, label in (
                ("add", "Blend: Add (+)"),
                ("subtract", "Blend: Subtract (−)"),
                ("intersect", "Blend: Intersect (∩)"),
            ):
                act = menu.addAction(
                    _ui_tr(label),
                    lambda _c=False, g=g_idx, c=c_idx, m=mode_key: self.component_blend_set.emit(g, c, m),
                )
                act.setCheckable(True)
                act.setChecked(cur_blend == mode_key)
            menu.addSeparator()
            menu.addAction(
                _ui_tr("Rename"),
                lambda _c=False, it=item: self._rename(it),
            )
            menu.addSeparator()
            menu.addAction(
                _ui_tr("Move Out of Group"),
                lambda _c=False, g=g_idx, c=c_idx: self.ungroup_requested.emit(g, c, g + 1),
            )
            menu.addSeparator()
            menu.addAction(
                _ui_tr("Duplicate Component"),
                lambda _c=False, g=g_idx, c=c_idx: self.component_duplicate_requested.emit(g, c),
            )
            menu.addAction(
                _ui_tr("Delete Component"),
                lambda _c=False, g=g_idx, c=c_idx: self.component_delete_requested.emit(g, c),
            )
        else:
            idx = self.indexOfTopLevelItem(item)
            if idx < 0:
                return
            menu.addAction(
                _ui_tr("Rename"),
                lambda _c=False, it=item: self._rename(it),
            )
            if self.topLevelItemCount() > 1:
                group_menu = menu.addMenu(_ui_tr("Group with"))
                for other in range(self.topLevelItemCount()):
                    if other == idx:
                        continue
                    other_item = self.topLevelItem(other)
                    label = other_item.text(0) if other_item is not None else f"Mask {other + 1}"
                    group_menu.addAction(
                        label,
                        lambda _c=False, s=idx, d=other: self.group_requested.emit(s, d),
                    )
            menu.addSeparator()
            inv = menu.addAction(
                _ui_tr("Invert Mask (I)"),
                lambda _c=False, i=idx: self.row_invert_requested.emit(i),
            )
            inv.setCheckable(True)
            getter = self.invert_state_getter
            try:
                inv.setChecked(bool(getter(idx)) if callable(getter) else False)
            except Exception:
                inv.setChecked(False)
            menu.addSeparator()
            menu.addAction(
                _ui_tr("Duplicate Mask"),
                lambda _c=False, i=idx: self.row_duplicate_requested.emit(i),
            )
            menu.addAction(
                _ui_tr("Duplicate & Invert Mask").replace("&", "&&"),
                lambda _c=False, i=idx: self.row_duplicate_invert_requested.emit(i),
            )
            menu.addSeparator()
            # Settings, not masks: the sliders of this mask onto another mask
            # (here or on another photo). Copying the mask itself is what
            # Duplicate is for; resetting is the Adjust section's Reset.
            menu.addAction(
                _ui_tr("Copy Mask Settings"),
                lambda _c=False, i=idx: self.row_copy_settings_requested.emit(i),
            )
            paste = menu.addAction(
                _ui_tr("Paste Mask Settings"),
                lambda _c=False, i=idx: self.row_paste_settings_requested.emit(i),
            )
            getter = self.settings_clipboard_getter
            try:
                paste.setEnabled(bool(getter()) if callable(getter) else False)
            except Exception:
                paste.setEnabled(False)
            menu.addSeparator()
            menu.addAction(
                _ui_tr("Delete Mask"),
                lambda _c=False, i=idx: self.row_delete_requested.emit(i),
            )
        menu.exec(global_pos)


class PanelTabBar(QWidget):
    """Top-level page selector for the Adjust panel.

    Not a QTabWidget: that owns its own page stack and draws OS-native tab
    chrome that fights the panel's flat styling. This is a row of checkable
    buttons that emits an index -- the caller keeps its pages as ordinary
    widgets in the existing scroll area, so scroll position, section
    collapse state and every existing widget reference survive unchanged.

    Styling: the row sits on a 1px LINE rule, and the active tab's 2px EMBER
    segment lands ON that rule rather than floating below it, so the rule
    reads as one continuous line with a lit section -- a switch on an
    instrument, not a browser tab. That flushness is the whole detail: it
    only works while the button's bottom edge and the rule share a baseline,
    which is why the wrapper carries no bottom padding.

    Type is small, heavily tracked and uppercase, matching the section
    headers below it, so the panel reads as one typographic system rather
    than a navigation bar bolted onto a list of controls.

    Colour follows theme.py's rule that EMBER means "currently active", so
    it appears exactly once here -- on the lit segment. Everything else is
    carried by weight and value: INK for the active label, INK_FAINT for the
    rest, which is a wide enough gap to read at a glance without a second
    accent competing with the photo.
    """

    changed = pyqtSignal(int)
    badge_changed = pyqtSignal(int, str, bool)  # index, text, alert

    def __init__(
        self,
        labels: Sequence[str],
        parent=None,
        *,
        display_order: Sequence[int] | None = None,
    ):
        """``display_order`` lists indices left to right. Indices are what
        callers test and set, so a tab can be shown in a new place without
        renumbering every caller."""
        super().__init__(parent)
        self._buttons: list[QPushButton] = []
        self._current = 0

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(24)
        self._badges: list[QLabel] = []
        self._badge_alerts: dict[int, bool] = {}
        self._badge_texts: dict[int, str] = {}

        self._labels = [label.upper() for label in labels]
        for index, label in enumerate(labels):
            btn = QPushButton(label.upper())
            btn.setObjectName("adjust_tab_btn")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setStyleSheet(
                f"""
                QPushButton#adjust_tab_btn {{
                    background: transparent;
                    border: none;
                    border-bottom: 2px solid transparent;
                    color: {theme.INK_FAINT};
                    font-size: 11px;
                    font-weight: 700;
                    letter-spacing: 1.6px;
                    padding: 9px 1px 8px 1px;
                    text-align: left;
                }}
                QPushButton#adjust_tab_btn:hover {{
                    color: {theme.INK_MUTED};
                }}
                QPushButton#adjust_tab_btn:checked {{
                    color: {theme.INK};
                    border-bottom: 2px solid {theme.EMBER};
                }}
                """
            )
            _set_tr_text(btn, label.upper())
            btn.clicked.connect(lambda _checked=False, i=index: self.set_current(i))

            # The count rides inside the button so the whole thing stays one
            # target, and is a separate label so it can be typed as data --
            # tabular, unspaced, quieter -- instead of inheriting the tab's
            # tracked display setting and reading as part of the word.
            badge = QLabel("", btn)
            badge.setObjectName("adjust_tab_badge")
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            badge.hide()
            self._badges.append(badge)

            self._buttons.append(btn)

        order = list(display_order) if display_order else list(range(len(labels)))
        order += [i for i in range(len(labels)) if i not in order]
        for i in order:
            if 0 <= i < len(self._buttons):
                row.addWidget(self._buttons[i])

        row.addStretch(1)
        if self._buttons:
            self._buttons[0].setChecked(True)

    def _tab_label(self, index: int) -> str:
        """Return the tab caption in the active UI language."""
        label = self._labels[index]
        try:
            from i18n import translate_text

            return translate_text(label)
        except Exception:
            return label

    def set_badge(self, index: int, text: str, *, alert: bool = False) -> None:
        """Set a tab's count chip, or clear it with "".

        ``alert`` recolours the chip for a state the user needs to know about
        from whichever tab they are on -- currently only "these masks did not
        all load, so they are not being saved". That is the whole point of
        putting it here: the banner explaining it lives on the Masks tab, and
        someone working on Global would never see it.
        """
        if not (0 <= index < len(self._buttons)):
            return
        self._badge_alerts[index] = bool(alert)
        badge = self._badges[index]
        self._badge_texts[index] = text or ""
        self.badge_changed.emit(index, text or "", bool(alert))
        if not text:
            badge.hide()
            self._buttons[index].setText(self._tab_label(index))
            self._layout_badge(index)
            return
        badge.setText(text)
        badge.show()
        self._buttons[index].setText(self._tab_label(index))
        self._layout_badge(index)

    def set_tab_tooltip(self, index: int, tip: str) -> None:
        """Explain a tab's state on hover; "" clears it."""
        if not (0 <= index < len(self._buttons)):
            return
        _set_tr_tip(self._buttons[index], tip or "")

    def badge_text(self, index: int) -> str:
        """The count currently shown on a tab ("" when none)."""
        if not (0 <= index < len(self._badges)):
            return ""
        badge = self._badges[index]
        return badge.text() if badge.isVisible() else ""

    def badge_state(self, index: int) -> tuple[str, bool]:
        """(text, alert) as last set, whether or not the tab is on screen."""
        return self._badge_texts.get(index, ""), self._badge_alerts.get(index, False)

    def _badge_style(self, index: int) -> None:
        active = index == self._current
        # Not EMBER even when active: theme.py reserves that for the one lit
        # element, and a count is data, not the thing you are editing.
        colour = theme.INK_MUTED if active else theme.INK_FAINT
        if self._badge_alerts.get(index):
            # DODGE, not EMBER and not a new red: theme.py gives DODGE to
            # "status already decided about this photo", which is exactly what
            # a locked mask stack is. EMBER stays reserved for what is active.
            colour = theme.DODGE
        self._badges[index].setStyleSheet(
            f"""
            QLabel#adjust_tab_badge {{
                color: {colour};
                background: {theme.LINE_SOFT};
                border-radius: 3px;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0px;
                padding: 1px 4px 1px 4px;
            }}
            """
        )

    _BADGE_GAP = 7

    def _layout_badge(self, index: int) -> None:
        badge = self._badges[index]
        btn = self._buttons[index]
        if not badge.isVisible():
            btn.setMinimumWidth(0)
            return
        self._badge_style(index)
        badge.adjustSize()
        # Reserve the chip's width by measuring, not by padding the label with
        # spaces: Qt trims trailing whitespace when it computes a button's
        # size hint, so the chip landed on top of the last letters ("MAS 3").
        metrics = btn.fontMetrics()
        text_w = metrics.horizontalAdvance(self._tab_label(index))
        btn.setMinimumWidth(text_w + self._BADGE_GAP + badge.width() + 4)
        # Optically centred against the cap height of a 10px uppercase label,
        # which sits above the button's vertical centre once the 2px rule and
        # its padding are taken off the bottom.
        badge.move(
            btn.width() - badge.width() - 1,
            max(0, (btn.height() - badge.height()) // 2 - 1),
        )

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().resizeEvent(event)
        for i in range(len(self._buttons)):
            self._layout_badge(i)

    def current(self) -> int:
        return self._current

    def set_current(self, index: int) -> None:
        if not self._buttons:
            return
        index = max(0, min(len(self._buttons) - 1, int(index)))
        # Re-assert the checked states even when the index is unchanged: a
        # click on the already-selected tab would otherwise leave it toggled
        # off, since these are checkable buttons rather than a button group.
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == index)
        if index == self._current:
            return
        self._current = index
        for i in range(len(self._buttons)):
            self._layout_badge(i)
        self.changed.emit(index)


class _SectionGrip(QLabel):
    """Drag handle for reordering a section.

    A dedicated widget rather than a drag gesture on the header, because the
    header already owns mouse-press for click-to-collapse
    (``CollapsibleSection._on_header_pressed``). Teasing a drag out of that by
    distance and timing would put the gesture people use constantly --
    collapsing -- at risk to add one they use rarely. A grip has its own
    events and cannot be confused with anything.

    It accepts its presses rather than ignoring them, which is what stops the
    press reaching the header underneath and toggling the section every time
    someone grabs the handle.
    """

    grab_started = pyqtSignal()
    grab_moved = pyqtSignal(int)  # global Y of the pointer
    grab_ended = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__("⣿", parent)
        self.setObjectName("section_grip")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        self.setToolTip(
            "Drag to reorder this section.\n\n"
            "Your arrangement is saved between launches. Right-click the "
            "header to reset it."
        )
        self._dragging = False
        self._restyle(False)

    def _restyle(self, active: bool) -> None:
        color = theme.EMBER if active else theme.INK_FAINT
        self.setStyleSheet(
            f"color: {color}; font-size: 11px; background: transparent;"
            " border: none; letter-spacing: -1px;"
        )

    def enterEvent(self, event):
        if not self._dragging:
            self._restyle(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._dragging:
            self._restyle(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        self._dragging = True
        self._restyle(True)
        self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
        self.grab_started.emit()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging:
            event.ignore()
            return
        self.grab_moved.emit(int(event.globalPosition().y()))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if not self._dragging:
            event.ignore()
            return
        self._dragging = False
        self.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        self._restyle(self.underMouse())
        self.grab_ended.emit()
        event.accept()


_PANEL_SIDE_MARGIN = 14
_PANEL_SCROLLBAR_W = 10


class _ScrollbarGutter(QObject):
    """Keep the scrolled content the same width with or without a scroll bar.

    The vertical bar only appears once expanded sections overflow, and it
    took its 10 px out of the content: every slider shrank and every value
    label and button jumped left the moment a second section opened. While
    the bar shows, it sits in the right margin instead (14 -> 4 px), so the
    rows never reflow and still end where the pinned header does.
    """

    def __init__(self, scrollbar, layout, parent=None):
        super().__init__(parent)
        self._layout = layout
        scrollbar.installEventFilter(self)
        self._apply(scrollbar.isVisible())

    def _apply(self, bar_visible: bool) -> None:
        m = self._layout.contentsMargins()
        right = _PANEL_SIDE_MARGIN - (_PANEL_SCROLLBAR_W if bar_visible else 0)
        if m.right() != right:
            self._layout.setContentsMargins(m.left(), m.top(), max(0, right), m.bottom())

    def eventFilter(self, obj, event):
        et = event.type()
        if et == QEvent.Type.Show:
            self._apply(True)
        elif et == QEvent.Type.Hide:
            self._apply(False)
        return False


class CollapsibleSection(QWidget):
    """A clean, Lightroom-style collapsible accordion section for PyQt6.

    With a ``settings_key``, the expanded/collapsed state is remembered for
    the rest of the run (see ``_SECTION_EXPANDED_SESSION``): rearranging the
    panel survives switching image and closing/reopening the editor, but each
    launch starts from the same predictable shape rather than from whatever
    state a previous session happened to end in.
    """
    def __init__(self, title: str, parent=None, *, settings_key: str | None = None):
        super().__init__(parent)
        self._settings_key = settings_key
        self._expanded = self._load_expanded_default()
        self._pinned_open = False
        self._unroll_tween: Tween | None = None

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        self.setLayout(main_layout)

        # Header button/panel
        self.header = QWidget()
        self.header.setObjectName("accordion_header")
        self.header.setStyleSheet(f"""
            QWidget#accordion_header {{
                background-color: transparent;
                border: none;
                border-bottom: 1px solid {theme.LINE};
            }}
            QWidget#accordion_header:hover {{
                background-color: {theme.rgba(theme.INK_RGB, 10)};
            }}
            QWidget#accordion_header QLabel {{
                background: transparent;
                border: none;
            }}
        """)
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(8)

        # Arrow label
        self.arrow = QLabel("▼")
        self.arrow.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.arrow.setAutoFillBackground(False)
        self.arrow.setStyleSheet(
            f"color: {theme.INK_FAINT}; font-size: 11px; font-weight: bold;"
            " background: transparent; border: none;"
        )
        header_layout.addWidget(self.arrow)

        # Title label
        self.title_lbl = QLabel(title.upper())
        self.title_lbl.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.title_lbl.setAutoFillBackground(False)
        self.title_lbl.setStyleSheet(f"""
            color: {theme.INK};
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1px;
            background: transparent;
            border: none;
        """)
        header_layout.addWidget(self.title_lbl, 1)

        # Reorder handle, created only for sections the user may rearrange
        # (see enable_reorder_grip). Trailing rather than leading so it does
        # not push the arrow and title out of line with the sections that
        # have no grip.
        self.grip: _SectionGrip | None = None
        self._header_layout = header_layout

        # Enable clicking on header
        self.header.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.header.mousePressEvent = self._on_header_pressed
        
        main_layout.addWidget(self.header)

        # Content container — opaque Surface so macOS light-mode scroll
        # viewports cannot wash out cream INK labels (white-on-white).
        self.content = QWidget()
        self.content.setObjectName("accordion_content")
        self.content.setAutoFillBackground(True)
        self.content.setStyleSheet(
            f"""
            QWidget#accordion_content {{
                background-color: {theme.SURFACE};
            }}
            """
        )
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(12, 8, 12, 8)
        self.content_layout.setSpacing(10)
        main_layout.addWidget(self.content)

        self.content.setVisible(self._expanded)
        self.arrow.setText("▼" if self._expanded else "▶")

    def _load_expanded_default(self) -> bool:
        if not self._settings_key:
            return True
        remembered = _SECTION_EXPANDED_SESSION.get(self._settings_key)
        if remembered is not None:
            return remembered
        return self._settings_key in _SECTION_DEFAULT_EXPANDED

    def _on_header_pressed(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._pinned_open:
            self.set_expanded(not self._expanded)
            if self._expanded and self.isVisible():
                self._unroll()

    def _unroll(self) -> None:
        """Let a section the user just opened grow to its height."""
        full = self.content.sizeHint().height()
        if self._unroll_tween is None:
            self._unroll_tween = Tween(
                self,
                lambda h: self.content.setMaximumHeight(round(h)),
                finished=lambda: self.content.setMaximumHeight(16777215),
            )
        if full > 0 and not reduced_motion():
            self._unroll_tween.value = 0.0
            self.content.setMaximumHeight(0)
            self._unroll_tween.to(float(full), GLIDE_MS)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        if self._unroll_tween is not None and self._unroll_tween.running():
            self._unroll_tween.jump(0.0)  # finished: lifts the height limit
        self.content.setVisible(self._expanded or self._pinned_open)
        self.arrow.setText("▼" if self._expanded else "▶")
        if self._settings_key:
            _SECTION_EXPANDED_SESSION[self._settings_key] = self._expanded

    def set_pinned_open(self, on: bool, *, header: bool = True) -> None:
        """Icon layout: always open, its header a plain title or gone.

        Leaves the remembered open / closed state alone, so the classic
        layout comes back exactly as it was arranged.
        """
        self._pinned_open = bool(on)
        self.content.setVisible(self._expanded or self._pinned_open)
        self.header.setVisible(header or not on)
        self.arrow.setVisible(not on)
        if self.grip is not None:
            self.grip.setVisible(not on)
        self.header.setCursor(QCursor(
            Qt.CursorShape.ArrowCursor if on else Qt.CursorShape.PointingHandCursor
        ))

    def set_compact(self, on: bool) -> None:
        """Drop the side margins; the narrow panel has none to spare."""
        side = 0 if on else 12
        self._header_layout.setContentsMargins(side, 8, side, 8)
        self.content_layout.setContentsMargins(side, 8, side, 8)

    def enable_reorder_grip(self) -> "_SectionGrip":
        """Give this section a drag handle, once."""
        if self.grip is None:
            self.grip = _SectionGrip(self.header)
            self._header_layout.addWidget(self.grip)
        return self.grip

    def add_widget(self, widget: QWidget) -> None:
        self.content_layout.addWidget(widget)

    def add_layout(self, layout: QHBoxLayout | QVBoxLayout) -> None:
        self.content_layout.addLayout(layout)


class AdjustSlider(QSlider):
    """
    Custom-painted slider: fill grows from a center reference point (0 for a
    bipolar -X..+X range) rather than from the left edge, plus a compact
    rectangular thumb -- the Lightroom-style visual language a stock
    QSlider/QSS combination can't express (QSS's sub-page/add-page can only
    fill from one edge, never an interior point). An optional background
    gradient hints at a slider's effect (warm/cool for Temperature, etc.).

    Hit-testing/dragging is untouched -- this only overrides paintEvent, and
    positions everything from the *same* QStyle rects
    (subControlRect/sliderPositionFromValue) Qt's own default mouse handling
    already uses internally, so the painted thumb and the actual click/drag
    target stay pixel-exact without reimplementing any mouse logic.
    """

    _TRACK_HEIGHT = 4
    _THUMB_W = 10
    _THUMB_H = 14

    reset_requested = pyqtSignal()  # double-click

    def mouseDoubleClickEvent(self, event) -> None:
        # Not passed on: Qt treats it as another press, which would jump the
        # value to the pointer right after the reset.
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.reset_requested.emit()
        event.accept()

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setMinimumHeight(22)
        self.setMouseTracking(True)
        # Click-to-focus: while a slider has focus, Left/Right arrows nudge
        # its value by one step (the main window's image-navigation shortcuts
        # defer to a focused AdjustSlider -- see _nav_shortcut_defers_to_
        # slider in main.py). Clicking anywhere else returns focus, and with
        # it arrow-key navigation.
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        # Hover-focus: pointing at a slider is enough for Left/Right (and the
        # wheel) to address it; moving the pointer off hands arrow keys back
        # to image navigation. Focus follows the mouse only over sliders --
        # nothing else in the app uses hover focus, so navigation is never
        # stolen without the pointer visibly resting on a control.
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._center_value: float | None = None  # None -> auto (0 if bipolar, else minimum)
        self._track_gradient: list[tuple[float, str]] | None = None
        self._accent = QColor(theme.EMBER)
        # Paint only: 0..1 thumb highlight, and how far the thumb is still
        # drawn from value() while it glides there (see glide_from).
        self._lit = Tween(self, lambda _v: self.update())
        self._glide_off = Tween(self, lambda _v: self.update())
        self.sliderPressed.connect(self._sync_lit)
        self.sliderReleased.connect(self._sync_lit)

    def _sync_lit(self) -> None:
        self._lit.to(1.0 if self.isSliderDown() else 0.6 if self.underMouse() else 0.0)

    def shown_value(self) -> float:
        """Where the thumb is painted; value() except during a glide."""
        return float(self.value()) + self._glide_off.value

    def glide_from(self, shown: float) -> None:
        """Paint the thumb travelling from ``shown`` to value(), which has
        already changed. A thumb being dragged always stays on the pointer."""
        if self.isSliderDown() or not self.isVisible():
            return
        self._glide_off.jump(float(shown) - self.value())
        self._glide_off.to(0.0, GLIDE_MS)

    def sliderChange(self, change) -> None:
        # Any other move (drag, wheel, arrow key, next photo) is immediate.
        if change == QSlider.SliderChange.SliderValueChange and self._glide_off.value:
            self._glide_off.jump(0.0)
        super().sliderChange(change)

    def enterEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._lit.to(0.6)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if self.hasFocus() and not self.isSliderDown():
            self.clearFocus()
        if not self.isSliderDown():
            self._lit.to(0.0)
        super().leaveEvent(event)

    def wheelEvent(self, event) -> None:
        # One minimum step per wheel notch: Qt's default is
        # singleStep * wheelScrollLines (3x) which overshoots fine-grained
        # sliders like Straighten's 0.1-degree steps.
        #
        # On a trackpad only the HORIZONTAL axis moves the slider. These
        # sliders run left to right, so a two-finger swipe up or down changing
        # a horizontal control never matched the gesture -- and it stole the
        # vertical scroll the pointer was hovering over, so scrolling the panel
        # snagged and silently edited whichever slider sat under the cursor.
        # Vertical is now ignored and propagates to the scroll area, which is
        # what the gesture looks like it should do. The axis is locked to the
        # dominant component so a slightly diagonal swipe does not do both.
        #
        # A real mouse wheel is exempt: it reports vertical only, so applying
        # this rule to it would leave those users unable to move any slider.
        # Trackpads report pixelDelta and/or a scroll phase; wheels report
        # neither.
        angle = event.angleDelta()
        pixel = event.pixelDelta()
        try:
            phased = event.phase() != Qt.ScrollPhase.NoScrollPhase
        except (AttributeError, TypeError):
            phased = False
        if not pixel.isNull() or phased:
            dx = angle.x() or pixel.x()
            dy = angle.y() or pixel.y()
            if abs(dy) > abs(dx):
                event.ignore()  # vertical belongs to the panel's scroll area
                return
            delta = dx
        else:
            delta = angle.y() or angle.x()
        if delta == 0:
            event.ignore()
            return
        self.setValue(self.value() + (self.singleStep() if delta > 0 else -self.singleStep()))
        # Wheel adjustments never pass through sliderReleased, so persist the
        # same way a click-release does.
        self.sliderReleased.emit()
        event.accept()

    def set_center_value(self, value: float | None) -> None:
        """Override the fill's zero/reference point (e.g. as-shot Temperature
        instead of a literal 0, which isn't in-range for an absolute-Kelvin
        slider). None restores the automatic bipolar/left-edge default."""
        self._center_value = value
        self.update()

    def set_track_gradient(self, stops: list[tuple[float, str]] | None) -> None:
        """stops: [(0.0, '#4080ff'), (0.5, '#3A332A'), (1.0, '#ffb040')] --
        a dim always-visible hint of what direction does what, independent
        of the solid accent fill drawn on top for the actual value."""
        self._track_gradient = stops
        self.update()

    def _effective_center(self) -> float:
        if self._center_value is not None:
            return max(float(self.minimum()), min(float(self.maximum()), self._center_value))
        if self.minimum() < 0 < self.maximum():
            return 0.0
        return float(self.minimum())

    def _handle_center_x(self, value: float, groove: QRectF, handle_w: float, upside_down: bool) -> float:
        span = max(1, int(round(groove.width() - handle_w)))
        pos = QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), int(round(value)), span, upside_down
        )
        return groove.x() + pos + handle_w / 2.0

    def paintEvent(self, _event) -> None:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self
        )

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        track_y = groove.center().y() - self._TRACK_HEIGHT / 2.0
        # Inset the painted track to the thumb's actual travel range
        # [groove.x + handle_w/2, groove.right - handle_w/2]: Qt's value
        # mapping reserves half a *style* handle width (much wider than the
        # 10px painted thumb on macOS) at each end, so a full-groove track
        # left dead-looking zones the thumb could never reach -- reported as
        # "cannot slide to the edge of the slider".
        half_handle = handle.width() / 2.0
        track_rect = QRectF(
            groove.x() + half_handle,
            track_y,
            max(1.0, groove.width() - handle.width()),
            self._TRACK_HEIGHT,
        )

        painter.setPen(Qt.PenStyle.NoPen)
        if self._track_gradient:
            grad = QLinearGradient(track_rect.left(), 0, track_rect.right(), 0)
            for pos, color_str in self._track_gradient:
                grad.setColorAt(pos, QColor(color_str))
            painter.setBrush(grad)
        else:
            painter.setBrush(QColor(theme.LINE))
        painter.drawRoundedRect(track_rect, 2, 2)

        value_x = self._handle_center_x(self.shown_value(), QRectF(groove), handle.width(), opt.upsideDown)
        center_x = self._handle_center_x(
            self._effective_center(), QRectF(groove), handle.width(), opt.upsideDown
        )
        fill_left, fill_right = (value_x, center_x) if value_x < center_x else (center_x, value_x)
        if fill_right - fill_left > 0.5 and self._track_gradient is not _HUE_GRADIENT:
            fill_rect = QRectF(fill_left, track_y, fill_right - fill_left, self._TRACK_HEIGHT)
            painter.setBrush(self._accent)
            painter.drawRoundedRect(fill_rect, 2, 2)

        lit = self._lit.value
        grow = 2.0 * lit
        thumb_rect = QRectF(
            value_x - (self._THUMB_W + grow) / 2.0,
            groove.center().y() - (self._THUMB_H + grow) / 2.0,
            self._THUMB_W + grow,
            self._THUMB_H + grow,
        )
        painter.setPen(QPen(QColor(*theme.LINE_RGB), 1))
        t = min(1.0, lit / 0.6)
        ink, accent = QColor(theme.INK), self._accent
        painter.setBrush(
            QColor(
                *(
                    round(a + (b - a) * t)
                    for a, b in zip(ink.getRgb()[:3], accent.getRgb()[:3])
                )
            )
        )
        painter.drawRoundedRect(thumb_rect, 1.5, 1.5)
        painter.end()


ADJUST_DOCK_SETTINGS_KEY = "adjust/dock"
ADJUST_DOCK_DEFAULT = "right"


def normalize_adjust_dock(value) -> str:
    """``left`` or ``right`` (default). Unknown values fall back to right."""
    side = str(value or "").strip().lower()
    return "left" if side == "left" else ADJUST_DOCK_DEFAULT


def apply_adjust_splitter_dock(splitter: QSplitter, image_widget, panel, side: str) -> str:
    """Put the Adjust panel on the left or right of a horizontal QSplitter.

    Same layout model as today: the panel is a splitter child and reserves
    width. Hidden panels keep order so the next open lands on the saved side.
    """
    side = normalize_adjust_dock(side)
    if splitter is None or image_widget is None or panel is None:
        return side
    if splitter.indexOf(image_widget) < 0 or splitter.indexOf(panel) < 0:
        return side
    sizes = splitter.sizes()
    pan_i = splitter.indexOf(panel)
    old_panel_w = sizes[pan_i] if 0 <= pan_i < len(sizes) else 0
    target = 0 if side == "left" else 1
    if splitter.indexOf(panel) != target:
        splitter.insertWidget(target, panel)
    img_i = splitter.indexOf(image_widget)
    pan_i = splitter.indexOf(panel)
    splitter.setStretchFactor(img_i, 1)
    splitter.setStretchFactor(pan_i, 0)
    if panel.isVisible() and splitter.width() > 1:
        # Browse may pin the image child at 400px. That floor plus the panel
        # is wider than an 800px window, so drop it while the editor is open.
        if int(image_widget.minimumWidth() or 0) > 120:
            handle_guess = max(0, int(splitter.handleWidth() or 0))
            panel_need = max(
                int(panel.minimumWidth() or 0),
                int(getattr(panel, "_PANEL_W", 468) or 468),
            )
            if int(image_widget.minimumWidth()) + panel_need + handle_guess > splitter.width():
                image_widget.setMinimumWidth(120)
        handle = max(0, int(splitter.handleWidth() or 0))
        avail = max(1, int(splitter.width()) - handle)
        panel_min = max(
            int(panel.minimumWidth() or 0),
            int(getattr(panel, "_PANEL_W", 468) or 468),
        )
        panel_max = int(panel.maximumWidth() or 0)
        preferred = max(panel_min, int(old_panel_w or 0))
        if panel_max > 0:
            preferred = min(preferred, panel_max)
        # The photo yields first. Clipping Reset / slider values is worse
        # than a narrower image well, and a 400px label minimum must not
        # steal the panel's reserved width on an 800px window.
        image_floor = 120
        if avail >= panel_min + image_floor:
            panel_w = max(panel_min, min(preferred, avail - image_floor))
        elif avail >= panel_min:
            panel_w = panel_min
        else:
            panel_w = max(1, avail)
        image_w = max(1, avail - panel_w)
        if side == "left":
            splitter.setSizes([panel_w, image_w])
        else:
            splitter.setSizes([image_w, panel_w])
    return side


class ImageAdjustPanelWidget(RailLayoutMixin, QWidget):
    """Floating adjustment card; drag anywhere except sliders / Reset.

  Slider tracking (UI vs preview):
  - ``valueChanged`` (tracking on): numeric readout updates immediately; preview is throttled.
  - Throttled ``preview_changed`` while dragging (image work runs off the GUI thread).
  - ``sliderReleased``: final preview + ``editing_finished`` (XMP write).
    """

    # Wide enough for label + slider + value (+ AUTO / picker) and 2-column
    # tool grids without clipping or forcing horizontal scroll.
    _PANEL_W = 468
    _PANEL_H = 520
    _PREVIEW_THROTTLE_MS = 80

    editing_finished = pyqtSignal(dict)
    preview_changed = pyqtSignal(dict)
    reset_requested = pyqtSignal()
    export_requested = pyqtSignal(str, dict, bool, bool)  # format id, adjustments, use_ai_denoise, use_ai_upscale
    recovery_baseline_requested = pyqtSignal()
    point_color_picker_toggled = pyqtSignal(bool)  # same, for Point Color
    wb_picker_toggled = pyqtSignal(bool)  # True: arm the WB dropper; False: cancel
    compare_toggled = pyqtSignal(bool)  # True: show compare-with-original split view
    # Host should dock the panel: "left" or "right" (QSplitter, not a window).
    dock_side_requested = pyqtSignal(str)
    # Host should switch layout: "classic", "rail" or "floating" (adjust_rail).
    layout_requested = pyqtSignal(str)
    floating_moved = pyqtSignal()  # the user dragged the floating panel
    rail_folded_changed = pyqtSignal(bool)
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    # True/False: re-decode the edit base with/without lens-profile correction
    # baked in (see main.py._on_adjust_lens_correction_toggled) -- unlike other
    # toggles, this needs a full re-decode, not just a preview-pipeline rerun.
    lens_correction_toggled = pyqtSignal(bool)
    # A saved camera calibration profile was deleted; the host re-reads the
    # image's defaults so the preview drops the profile's colour shift.
    camera_profile_removed = pyqtSignal()
    # "dodge" / "burn" / None (disarmed) -- see main.py._on_dodge_burn_mode_changed.
    # True while the user is interacting with a Transform slider (straighten/
    # perspective); the host shows an alignment grid overlay for the duration.
    transform_interaction = pyqtSignal(bool)
    # One-shot auto adjustments (see raw_auto_adjust.py); the host computes
    # from the edit base and writes the result back through the sliders.
    auto_wb_requested = pyqtSignal()
    auto_tone_requested = pyqtSignal()
    auto_straighten_requested = pyqtSignal()
    # Guided Upright: tool on/off, then solve or drop the drawn guides.
    upright_toggled = pyqtSignal(bool)
    upright_apply_requested = pyqtSignal()
    upright_clear_requested = pyqtSignal()
    # Named versions of this photo's edit (id, except save: name).
    version_save_requested = pyqtSignal(str)
    version_apply_requested = pyqtSignal(str)
    version_update_requested = pyqtSignal(str)
    version_rename_requested = pyqtSignal(str)
    version_delete_requested = pyqtSignal(str)
    dodge_burn_mode_changed = pyqtSignal(object)
    dodge_burn_clear_requested = pyqtSignal()
    # Masks section (raw_mask_layers.MaskLayerStack). Structure ops go
    # through the host because only main.py knows the edit-base resolution
    # a new layer's alpha buffer must be allocated at; in-place edits
    # (sliders / invert / enable / rename) mutate the live stack directly
    # and ride the normal preview_changed / editing_finished flow.
    mask_add_requested = pyqtSignal()
    mask_delete_requested = pyqtSignal(int)
    mask_duplicate_requested = pyqtSignal(int)
    # "subject" / "sky" -- one-shot AI mask generation (raw_ai_masks). Goes
    # through the host for the same reason add does (it owns the edit-base
    # resolution and the RGB the model runs on), plus inference is slow
    # enough to need a worker thread and a busy state.
    mask_ai_requested = pyqtSignal(str)
    # Face / Portrait anatomical sub-mask picker (Face Skin, Eyes, Lips, Teeth, Full Face).
    mask_face_requested = pyqtSignal()
    # Selected mask row changed -- the host refreshes the visible overlay/state.
    mask_selection_changed = pyqtSignal()
    # What the mask COVERS changed while the stack's structure did not, so the
    # "show what is masked" overlay has to be rebuilt. Invert is the case that
    # needs it: it rewrites coverage in place, and the preview/save flow the
    # other in-place edits ride only re-renders the photo -- it never touches
    # the overlay, which left an inverted mask still tinting its old region
    # while the image underneath showed the new one.
    mask_coverage_changed = pyqtSignal()
    # Multi-cue Smart Object refinement changed: (layer_index, params_dict).
    mask_smart_refine_changed = pyqtSignal(int, dict)
    # Drag one mask onto another to group them: (source index, target index).
    # The host owns the stack, so it performs the move and the undo entry.
    mask_group_requested = pyqtSignal(int, int)
    # Undo button on the grouping notice. The host owns the undo stack.
    mask_group_undo_requested = pyqtSignal()
    # Drag between rows to reorder: (source index, new position).
    mask_reorder_requested = pyqtSignal(int, int)
    # Drag a component out of its group: (group, component, new position).
    mask_ungroup_requested = pyqtSignal(int, int, int)
    mask_component_move_requested = pyqtSignal(int, int, int)
    mask_component_blend_toggled = pyqtSignal(int, int)
    mask_component_blend_set = pyqtSignal(int, int, str)
    mask_component_add_requested = pyqtSignal(int, str, str)  # (mask_idx, blend, tool_kind)
    mask_component_duplicate_requested = pyqtSignal(int, int)
    mask_component_delete_requested = pyqtSignal(int, int)
    mask_duplicate_invert_requested = pyqtSignal(int)
    mask_reset_requested = pyqtSignal(int)
    mask_copy_requested = pyqtSignal()
    mask_paste_requested = pyqtSignal()
    # (mask index, {"adjustments": {...}, "amount": float}) -- apply to that mask.
    mask_settings_paste_requested = pyqtSignal(int, dict)
    mask_overlay_mode_changed = pyqtSignal(str)
    mask_overlay_color_changed = pyqtSignal(str)
    mask_row_hovered = pyqtSignal(int)
    # A Looks rename could not be completed (name taken, unwritable, ...).
    looks_rename_failed = pyqtSignal(str)
    # "paint" / "erase" / "ai_click" / None -- see main.py._on_mask_layer_mode_changed.
    mask_layer_mode_changed = pyqtSignal(object)
    spot_heal_clear_requested = pyqtSignal()
    dust_find_requested = pyqtSignal(int)  # sensitivity 0..100
    dodgeBurnMaskToggled = pyqtSignal(bool)
    dodge_burn_brush_changed = pyqtSignal()  # size/flow changed — refresh brush cursor
    # Fired when an XMP preset is applied so the host can drop per-image local
    # state (dodge/burn mask) that should not ride along with a global look.
    xmp_preset_applied = pyqtSignal()
    # (temporary settings, local masks still apply) while a look is pointed
    # at; (None, True) when the pointer leaves. Nothing is saved.
    look_hovered = pyqtSignal(object, bool)
    mask_edge_changed = pyqtSignal()
    # "luma" / "spots" / "" -- show the photo in a form that helps one tool.
    inspection_requested = pyqtSignal(str)
    # Fired when user requests applying fundamental edits to an entire burst group (adj, member_paths).
    apply_burst_group_requested = pyqtSignal(dict, list)
    # User dropped files that are not .cube / .xmp onto the Looks panel.
    looks_drop_rejected = pyqtSignal(str)
    # Crop overlay (Transform): enter/exit mode, aspect lock, apply/cancel/reset.
    crop_mode_changed = pyqtSignal(bool)
    crop_aspect_changed = pyqtSignal(object)  # float|None
    crop_swap_requested = pyqtSignal()
    crop_suggest_requested = pyqtSignal(str)  # "thirds" | "golden" | "centre"
    depth_look_requested = pyqtSignal(str)  # "fog" | "light_near" | "light_far"
    film_negative_toggled = pyqtSignal(bool)
    crop_apply_requested = pyqtSignal()
    crop_cancel_requested = pyqtSignal()
    crop_reset_requested = pyqtSignal()

    def __init__(self, parent=None, histogram_widget=None):
        super().__init__(parent)
        self._sliders: Dict[str, QSlider] = {}
        self._value_labels: Dict[str, QLabel] = {}
        self._block_emit = False
        self._mask_user_hidden = False
        self._as_shot_temperature = float(DEFAULT_ADJUSTMENTS["Temperature"])
        self._recovery_baseline = False
        self._current_hsl_color = HSL_COLOR_NAMES[0]
        self._hsl_cache: Dict[str, float] = {
            k: float(v)
            for k, v in DEFAULT_ADJUSTMENTS.items()
            if k.startswith("HueAdjustment")
            or k.startswith("SaturationAdjustment")
            or k.startswith("LuminanceAdjustment")
        }
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._emit_live_preview)
        self._dock_side = ADJUST_DOCK_DEFAULT

        self.setMinimumWidth(self._PANEL_W)
        self.setMaximumWidth(620)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        # Inherit darkroom palette so any child without an explicit color
        # still gets cream ink on Surface — never system light WindowText.
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(*theme.SURFACE_RGB))
        pal.setColor(QPalette.ColorRole.Base, QColor(*theme.SURFACE_RGB))
        pal.setColor(QPalette.ColorRole.AlternateBase, QColor(*theme.RAISED_RGB))
        pal.setColor(QPalette.ColorRole.WindowText, QColor(*theme.INK_RGB))
        pal.setColor(QPalette.ColorRole.Text, QColor(*theme.INK_RGB))
        pal.setColor(QPalette.ColorRole.ButtonText, QColor(*theme.INK_RGB))
        pal.setColor(QPalette.ColorRole.BrightText, QColor(*theme.INK_RGB))
        self.setPalette(pal)
        self.setAutoFillBackground(True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        card = QWidget(self)
        card.setObjectName("adjust_panel_card")
        card.setStyleSheet(
            f"""
            QWidget#adjust_panel_card {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.rgba(theme.INK_RGB, 45)};
                border-radius: 8px;
            }}
            QLabel#adjust_panel_title {{
                color: {theme.INK};
                font-size: 14px;
                font-weight: 600;
            }}
            QLabel[class="adjust_slider_label"] {{
                color: {theme.INK};
                font-size: 12px;
            }}
            QLabel[class="adjust_slider_value"] {{
                color: {theme.EMBER};
                font-size: 12px;
                min-width: 48px;
            }}
            QLabel[class="adjust_slider_value"]:hover {{
                color: {theme.INK};
            }}
            QPushButton#adjust_reset_btn {{
                color: {theme.INK};
                font-size: 12px;
                border: none;
                background: transparent;
                padding: 2px 6px;
                /* 24 px like the icon buttons beside it in the header. */
                min-height: 20px;
            }}
            QPushButton#adjust_reset_btn:hover {{
                color: {theme.EMBER};
            }}
            QPushButton#adjust_export_btn {{
                color: {theme.INK};
                font-size: 14px;
                font-weight: 600;
                border: 1px solid {theme.rgba(theme.EMBER_RGB, 120)};
                border-radius: 6px;
                background: {theme.rgba(theme.EMBER_RGB, 70)};
                padding: 10px 14px;
                min-height: 22px;
            }}
            /* setMenu() draws a native caret; on dark chrome it reads as a
               stray white speck on the right. Hide it — whole button still opens the menu. */
            QPushButton#adjust_export_btn::menu-indicator {{
                image: none;
                width: 0px;
                height: 0px;
                padding: 0px;
                border: none;
            }}
            QPushButton#adjust_export_btn:hover {{
                background: {theme.rgba(theme.EMBER_RGB, 110)};
                color: {theme.INK};
                border-color: {theme.EMBER};
            }}
            QPushButton#adjust_export_btn:disabled {{
                color: {theme.INK_FAINT};
                border-color: {theme.rgba(theme.INK_RGB, 20)};
                background: transparent;
                font-weight: 400;
            }}
            QPushButton#adjust_nr_btn,
            QPushButton#adjust_db_btn,
            QPushButton#adjust_db_clear_btn,
            QPushButton#adjust_db_show_mask_btn {{
                color: {theme.INK};
                font-size: 12px;
                border: 1px solid {theme.rgba(theme.INK_RGB, 35)};
                border-radius: 4px;
                background: {theme.rgba(theme.INK_RGB, 12)};
                padding: 4px 8px;
            }}
            QPushButton#adjust_nr_btn:checked,
            QPushButton#adjust_db_btn:checked,
            QPushButton#adjust_db_show_mask_btn:checked {{
                color: {theme.EMBER};
                border-color: {theme.rgba(theme.EMBER_RGB, 90)};
                background: {theme.rgba(theme.EMBER_RGB, 30)};
            }}
            QPushButton#adjust_nr_btn:hover,
            QPushButton#adjust_db_btn:hover,
            QPushButton#adjust_db_clear_btn:hover,
            QPushButton#adjust_db_show_mask_btn:hover {{
                color: {theme.INK};
                background: {theme.rgba(theme.INK_RGB, 24)};
            }}
            /* Brush | Erase: one control with two modes, so the pair is
               joined -- Erase is the brush's eraser, not a mask operation
               like Subtract. */
            QPushButton#adjust_db_btn[segment="left"] {{
                border-top-right-radius: 0px;
                border-bottom-right-radius: 0px;
            }}
            QPushButton#adjust_db_btn[segment="right"] {{
                border-top-left-radius: 0px;
                border-bottom-left-radius: 0px;
                border-left: none;
            }}
            QPushButton#adjust_db_clear_btn:disabled,
            QPushButton#adjust_db_show_mask_btn:disabled,
            QPushButton#adjust_db_btn:disabled {{
                color: {theme.INK_FAINT};
                border-color: {theme.rgba(theme.INK_RGB, 20)};
                background: transparent;
            }}
            QPushButton#adjust_wb_picker_btn, QPushButton#adjust_auto_btn {{
                border: 1px solid {theme.rgba(theme.INK_RGB, 35)};
                border-radius: 4px;
                background: {theme.rgba(theme.INK_RGB, 12)};
                padding: 0px;
            }}
            QPushButton#adjust_auto_btn {{
                padding: 0px 4px;
                color: {theme.INK};
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#adjust_wb_picker_btn:checked, QPushButton#adjust_auto_btn:checked {{
                border-color: {theme.rgba(theme.EMBER_RGB, 90)};
                background: {theme.rgba(theme.EMBER_RGB, 30)};
                color: {theme.EMBER};
            }}
            QPushButton#adjust_wb_picker_btn:hover, QPushButton#adjust_auto_btn:hover {{
                background: {theme.rgba(theme.INK_RGB, 24)};
            }}
            QPushButton#adjust_compare_btn {{
                border: 1px solid {theme.rgba(theme.INK_RGB, 35)};
                border-radius: 4px;
                background: {theme.rgba(theme.INK_RGB, 12)};
                padding: 0px;
            }}
            QPushButton#adjust_compare_btn::menu-indicator {{
                image: none;
                width: 0px;
                height: 0px;
                padding: 0px;
                margin: 0px;
                border: none;
            }}
            QPushButton#adjust_compare_btn:checked {{
                border-color: {theme.rgba(theme.EMBER_RGB, 90)};
                background: {theme.rgba(theme.EMBER_RGB, 30)};
            }}
            QPushButton#adjust_compare_btn:hover {{
                background: {theme.rgba(theme.INK_RGB, 24)};
            }}
            """
        )
        # AdjustSlider paints its own groove/fill/handle (paintEvent override,
        # not QSS) so its center-out fill can start from an interior point --
        # QSS's sub-page/add-page can only fill from one edge. See its
        # docstring / docs/EDIT_PIPELINE.md "Slider visual language".
        outer.addWidget(card)
        self._card = card

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        scroll = QScrollArea(card)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # macOS Qt leaves the scroll viewport on the system light Base color
        # when only the QScrollArea itself is styled transparent — cream INK
        # labels then vanish. Paint Surface all the way through.
        scroll.setAutoFillBackground(True)
        scroll.setStyleSheet(
            f"""
            QScrollArea {{
                background-color: {theme.SURFACE};
                border: none;
            }}
            QScrollBar:vertical {{
                background: {theme.SURFACE};
                width: {_PANEL_SCROLLBAR_W}px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {theme.LINE};
                border-radius: 4px;
                min-height: 24px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            """
        )
        vp = scroll.viewport()
        vp.setAutoFillBackground(True)
        vp.setStyleSheet(f"background-color: {theme.SURFACE};")

        # Pinned region, ABOVE the scroll area: panel header, shortcut hint,
        # the page tabs and the histogram. Everything here answers "where am I
        # and what am I looking at", which is exactly the thing that must not
        # scroll away while you work further down the panel -- the histogram
        # especially, since it is what you check after every slider move.
        #
        # The tabs come with it because a tab bar that scrolls out of reach is
        # worse than one that never moves, and the header because leaving it
        # behind would put the pinned histogram above the panel's own title.
        pinned = QWidget()
        pinned.setObjectName("adjust_panel_pinned")
        pinned.setAutoFillBackground(True)
        pinned.setStyleSheet(
            f"""
            QWidget#adjust_panel_pinned {{
                background-color: {theme.SURFACE};
            }}
            """
        )
        # Left/right margins match the scrolled content's so the pinned
        # histogram lines up with the sections under it rather than sitting
        # inset from them; no bottom margin, because the scroll area's own top
        # margin provides that gap.
        pinned_layout = QVBoxLayout(pinned)
        pinned_layout.setContentsMargins(14, 10, 14, 0)
        pinned_layout.setSpacing(6)
        card_layout.addWidget(pinned)
        self._pinned_header = pinned

        card_layout.addWidget(scroll)
        self._scroll_area = scroll

        inner = QWidget()
        inner.setObjectName("adjust_panel_inner")
        inner.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        inner.setAutoFillBackground(True)
        inner.setStyleSheet(
            f"""
            QWidget#adjust_panel_inner {{
                background-color: {theme.SURFACE};
            }}
            """
        )
        # Never shorter than its preferred height. With the default
        # (Preferred) policy QScrollArea sizes the content to
        # max(viewport, minimumSizeHint) -- so whenever the sections overflow
        # it squeezed every row down towards its minimum (~2 px a row), and
        # each expand / collapse that crossed the viewport height re-spaced
        # the whole panel, which read as the content scaling and flashing.
        # Minimum makes sizeHint the floor: overflow scrolls, rows keep their
        # height.
        inner.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        # Top margin is smaller than the pinned region's: the gap under the
        # pinned block is the sum of the two.
        layout.setContentsMargins(_PANEL_SIDE_MARGIN, 6, _PANEL_SIDE_MARGIN, 10)
        layout.setSpacing(6)
        self._scrollbar_gutter = _ScrollbarGutter(scroll.verticalScrollBar(), layout, self)

        header = QHBoxLayout()
        self._header_row, self._header_spacing = header, header.spacing()
        title = QLabel(_msg("Adjust"))
        self._title_lbl = title
        title.setObjectName("adjust_panel_title")
        header.addWidget(title)
        self._saved_lbl = QLabel("")
        self._saved_lbl.setObjectName("adjust_saved_lbl")
        self._saved_lbl.setStyleSheet(
            f"color: {theme.INK_FAINT}; font-size: 11px; font-weight: 600; padding: 0 4px;"
        )
        self._saved_fade = Tween(
            self, self._on_saved_fade, finished=self._on_saved_fade_done
        )
        self._saved_lbl.setVisible(False)
        header.addWidget(self._saved_lbl)
        header.addStretch(1)
        self._build_compare_button(header)
        self._build_header_export_button(header)
        self._build_header_dock_button(header)
        copy_btn = QPushButton("Copy")
        copy_btn.setObjectName("adjust_reset_btn")  # share Reset's compact style
        copy_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        copy_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        copy_btn.setToolTip(
            theme.with_shortcut(
                "Copy this image's edit settings (session clipboard)", "Ctrl", "C"
            )
        )
        copy_btn.clicked.connect(self._on_copy_settings_clicked)
        copy_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        copy_btn.customContextMenuRequested.connect(
            lambda _pos: self.choose_settings_to_copy()
        )
        header.addWidget(copy_btn)
        self._copy_btn = copy_btn
        self._paste_btn = QPushButton("Paste")
        self._paste_btn.setObjectName("adjust_reset_btn")
        self._paste_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._paste_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._paste_btn.setToolTip(
            theme.with_shortcut(
                "Apply the copied edit settings to this image", "Ctrl", "V"
            )
        )
        self._paste_btn.setEnabled(_edit_settings_clipboard() is not None)
        self._paste_btn.clicked.connect(self._on_paste_settings_clicked)
        header.addWidget(self._paste_btn)
        reset_btn = QPushButton("Reset")
        reset_btn.setObjectName("adjust_reset_btn")
        reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        reset_btn.setToolTip(
            "Reset every adjustment on this photo to its defaults, including "
            "as-shot white balance.\n\n"
            "Double-click a slider, or click its value, to reset just that one."
        )
        reset_btn.clicked.connect(self._on_reset_clicked)
        header.addWidget(reset_btn)
        self._reset_btn = reset_btn
        pinned_layout.addLayout(header)

        # Set per page below: Global only needs the close key. Masks lists
        # the paint keys that page actually uses. Same header, so it has to
        # follow the page.
        hint = QLabel(self._HEADER_HINTS[0])
        self._header_hint = hint
        # 9px and faint on purpose: it is discoverability for shortcuts, not
        # content. At 10px across two wrapped lines it was the largest text
        # block in the header and outweighed the controls underneath. The full
        # detail lives in this label's tooltip, which is where someone who
        # actually wants it will look.
        hint.setStyleSheet(
            f"color: {theme.INK_FAINT}; font-size: 10px; letter-spacing: 0.2px;"
        )
        hint.setWordWrap(True)
        hint.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        hint.setToolTip(self._HEADER_HINT_TIPS[0])
        pinned_layout.addWidget(hint)
        # The key reference now lives in Settings → Shortcuts (and the ?
        # overlay). Kept as a hidden widget so the per-page text and tooltip
        # still have somewhere to go.
        hint.setVisible(False)

        # Camera calibration profile banner. A saved profile is applied
        # automatically to every image from the same body that has no XMP
        # sidecar (raw_adjustments.load_adjustments_for_file), so without
        # this the user sees an unexplained colour shift and has no way back.
        self._camera_profile_row = QWidget()
        cp_row = QHBoxLayout(self._camera_profile_row)
        cp_row.setContentsMargins(0, 2, 0, 2)
        cp_row.setSpacing(6)
        self._camera_profile_lbl = QLabel("")
        self._camera_profile_lbl.setStyleSheet(
            f"color: {theme.EMBER}; font-size: 11px;"
        )
        self._camera_profile_lbl.setWordWrap(True)
        cp_row.addWidget(self._camera_profile_lbl, 1)
        self._camera_profile_reset_btn = QPushButton("Remove")
        self._camera_profile_reset_btn.setObjectName("adjust_reset_btn")
        self._camera_profile_reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._camera_profile_reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._camera_profile_reset_btn.setToolTip(
            "Delete this saved camera calibration profile and revert to the "
            "LibRaw baseline colour for this camera"
        )
        self._camera_profile_reset_btn.clicked.connect(
            self._on_camera_profile_remove_clicked
        )
        cp_row.addWidget(self._camera_profile_reset_btn)
        self._camera_profile_row.setVisible(False)

        # Top-level tabs. Masking earned its own page: a mask stack plus the
        # selected layer's own adjustments is a mode of its own, and buried
        # under a dozen global sections it read as one more slider group.
        #
        # Both pages live in the one existing scroll area as plain widgets and
        # switching toggles visibility. Every section keeps its identity, so
        # per-section collapse persistence and all existing widget references
        # survive the move untouched.
        # Looks (LUT / .xmp) has its own page: a library of imported looks
        # with a list, strength and space is managed, not dialled, and buried
        # among the Global sliders it was the one section you scrolled past
        # on every visit. Local (dodge / burn / heal brushes) has its own page
        # for the same reason: it is a set of brushes, not a slider stack.
        #
        # Index order matters: callers test current() == 1 for Masks. New
        # tabs get new indices and are placed with display_order instead.
        self._panel_tabs = PanelTabBar(
            ("Global", "Masks", "Looks", "Local"),
            display_order=(0, 3, 1, 2),  # Global · Local · Masks · Looks
        )
        self._panel_tabs.changed.connect(self._on_panel_tab_changed)
        self._panel_tabs.changed.connect(self._sync_inspection)
        tabs_wrap = QWidget()
        tabs_wrap.setObjectName("adjust_tabbar_wrap")
        tabs_wrap.setStyleSheet(
            f"""
            QWidget#adjust_tabbar_wrap {{
                border-bottom: 1px solid {theme.LINE};
            }}
            """
        )
        tabs_wrap_layout = QVBoxLayout(tabs_wrap)
        # No bottom padding: the active tab's ember segment has to land on the
        # wrapper's rule, not above it, or the line reads as two things.
        tabs_wrap_layout.setContentsMargins(0, 4, 0, 0)
        tabs_wrap_layout.setSpacing(0)
        tabs_wrap_layout.addWidget(self._panel_tabs)
        pinned_layout.addWidget(tabs_wrap)
        self._tabs_wrap = tabs_wrap

        self._tab_page_global = QWidget()
        global_layout = QVBoxLayout(self._tab_page_global)
        global_layout.setContentsMargins(0, 0, 0, 0)
        global_layout.setSpacing(6)
        layout.addWidget(self._tab_page_global)

        self._tab_page_masks = QWidget()
        masks_layout = QVBoxLayout(self._tab_page_masks)
        masks_layout.setContentsMargins(0, 0, 0, 0)
        masks_layout.setSpacing(6)
        # Without this the lone Masks section stretches to fill the viewport.
        masks_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._tab_page_masks)
        self._tab_page_masks.setVisible(False)

        self._tab_page_looks = QWidget()
        looks_layout = QVBoxLayout(self._tab_page_looks)
        looks_layout.setContentsMargins(0, 0, 0, 0)
        looks_layout.setSpacing(6)
        looks_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._tab_page_looks)
        self._tab_page_looks.setVisible(False)

        self._tab_page_local = QWidget()
        local_layout = QVBoxLayout(self._tab_page_local)
        local_layout.setContentsMargins(0, 0, 0, 0)
        local_layout.setSpacing(6)
        local_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._tab_page_local)
        self._tab_page_local.setVisible(False)

        # The calibration banner reports a global colour shift, so it stays
        # with Global rather than following the mask workflow.
        global_layout.addWidget(self._camera_profile_row)

        self._tone_curve_row = None

        # Build Collapsible Sections
        self.histogram_widget = histogram_widget
        self.sect_histogram = CollapsibleSection("Histogram", settings_key="histogram")
        if self.histogram_widget:
            # The floating card is a fixed 352 px; docked here it spans the
            # section like every other control (it stopped ~54 px short of
            # the right edge the sliders and buttons share).
            self.histogram_widget.setMinimumSize(200, 120)
            self.histogram_widget.setMaximumSize(16777215, self.histogram_widget.height())
            self.histogram_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
            self.sect_histogram.content_layout.addWidget(self.histogram_widget)
            if hasattr(self.histogram_widget, "set_tone_drag_enabled"):
                hw = self.histogram_widget
                hw.set_tone_drag_enabled(True)
                hw.tone_value_text = lambda k: self._value_labels[k].text()
                hw.tone_drag_started.connect(self._on_histogram_tone_started)
                hw.tone_dragged.connect(self._on_histogram_tone_dragged)
                hw.tone_drag_finished.connect(self._on_histogram_tone_finished)
        else:
            self.sect_histogram.hide()

        self.sect_light = CollapsibleSection("Light", settings_key="light")
        self.sect_color = CollapsibleSection("Color / WB", settings_key="color")
        self.sect_transform = CollapsibleSection("Transform", settings_key="transform")

        self.sect_curve = CollapsibleSection("Tone Curve", settings_key="curve")
        if not _SHOW_TONE_CURVE_UI:
            self.sect_curve.hide()
            self.sect_curve.setProperty("feature_off", True)

        self.sect_hsl = CollapsibleSection("HSL / Color Mixer", settings_key="hsl")
        if not _SHOW_HSL_UI:
            self.sect_hsl.hide()
            self.sect_hsl.setProperty("feature_off", True)

        self.sect_point_color = CollapsibleSection("Point Color", settings_key="point_color")
        self.sect_grade = CollapsibleSection("Color Grading", settings_key="grade")
        self.sect_detail = CollapsibleSection("Detail", settings_key="detail")
        self.sect_noise = CollapsibleSection("Noise Reduction", settings_key="noise")
        self.sect_effects = CollapsibleSection("Effects", settings_key="effects")
        self.sect_local = CollapsibleSection("Local", settings_key="local")
        if not _SHOW_DODGE_BURN_UI:
            self.sect_local.hide()
        self.sect_masks = CollapsibleSection("Masks", settings_key="masks")
        if not _SHOW_DODGE_BURN_UI:
            self.sect_masks.hide()
        self.sect_anamorphic = CollapsibleSection("Anamorphic", settings_key="anamorphic")
        self.sect_lut = CollapsibleSection("Looks (LUT / .xmp)", settings_key="lut")

        # Add Collapsible Sections to their tab pages.
        #
        # Histogram is the exception: it goes in the pinned region rather than
        # the scrolled list, so it stays on screen while you work further down
        # the panel. It keeps its collapse header -- pinning costs ~120px of
        # panel height, and someone who does not want to spend it can still
        # fold it away.
        pinned_layout.addWidget(self.sect_histogram)

        # Global sections are laid out from a LIST rather than by twelve
        # addWidget calls, because the user can rearrange them (right-click a
        # section header) and the arrangement is saved. The list is the single
        # source of truth for what order means; nothing here may assume a
        # section's position.
        self._global_layout = global_layout
        self._global_sections = {
            "light": self.sect_light,
            "color": self.sect_color,
            "curve": self.sect_curve,
            "hsl": self.sect_hsl,
            "point_color": self.sect_point_color,
            "grade": self.sect_grade,
            "detail": self.sect_detail,
            "noise": self.sect_noise,
            "effects": self.sect_effects,
            "transform": self.sect_transform,
            "anamorphic": self.sect_anamorphic,
        }
        # Above the arrangeable sections and not one of them: it stays on top.
        from rawviewer_ui.favorite_sliders import FavoriteSliders

        self.sect_favorites = CollapsibleSection("Favorites", settings_key="favorites")
        self._favorites = FavoriteSliders(
            self._new_adjust_slider, _wire_reset, _ROW_LABEL_W
        )
        self._favorites.menu_requested.connect(self._show_favorite_menu)
        self.sect_favorites.add_widget(self._favorites)
        global_layout.addWidget(self.sect_favorites)
        self._section_order = _sanitize_section_order(self._load_section_order())
        self._apply_section_order()
        self._section_drag_key = None
        for key, sect in self._global_sections.items():
            sect.header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            sect.header.customContextMenuRequested.connect(
                lambda _pos, k=key: self._on_section_context_menu(k)
            )
            # Drag the grip to reorder. That is the ONLY way to rearrange --
            # the header's right-click menu offers Reset Order and nothing
            # else, deliberately.
            grip = sect.enable_reorder_grip()
            grip.grab_started.connect(lambda k=key: self._begin_section_drag(k))
            grip.grab_moved.connect(lambda y, k=key: self._drag_section_to(k, y))
            grip.grab_ended.connect(self._end_section_drag)

        # Masks page. Dodge & burn stays on Global for now: it is a signed
        # exposure map, not a layer in the mask stack, and moving it would
        # change which tab a long-standing tool lives on rather than just
        # relocating the mask UI.
        masks_layout.addWidget(self.sect_masks)
        # The tab already says MASKS; a "MASKS" accordion header directly
        # under it is the same word twice, plus a collapse control for the
        # only thing on the page. Drop the header and keep the section --
        # its content layout is what every mask control is parented to.
        self.sect_masks.header.setVisible(False)
        self.sect_masks.set_expanded(True)

        # Looks page: same treatment -- the tab names it, so no accordion
        # header, and always open.
        from rawviewer_ui.versions_widget import VersionsWidget

        self.sect_versions = CollapsibleSection("Versions", settings_key="versions")
        self._versions = VersionsWidget()
        self._versions.save_requested.connect(self.version_save_requested)
        self._versions.apply_requested.connect(self._on_version_clicked)
        self._versions.update_requested.connect(self.version_update_requested)
        self._versions.rename_requested.connect(self.version_rename_requested)
        self._versions.delete_requested.connect(self.version_delete_requested)
        self._versions.hovered.connect(
            lambda vid, on: self._on_look_hover("version", vid, on)
        )
        self.sect_versions.add_widget(self._versions)
        looks_layout.addWidget(self.sect_versions)
        looks_layout.addWidget(self.sect_lut)
        self.sect_lut.header.setVisible(False)
        self.sect_lut.set_expanded(True)

        # Local page: the dodge / burn / heal brushes, likewise headerless.
        local_layout.addWidget(self.sect_local)
        self.sect_local.header.setVisible(False)
        self.sect_local.set_expanded(True)

        # Build tone curve editor row inside the curve section first
        if _SHOW_TONE_CURVE_UI:
            from PyQt6.QtWidgets import QStackedWidget
            
            self._tone_curve_tabs = QWidget()
            tabs_layout = QVBoxLayout(self._tone_curve_tabs)
            tabs_layout.setContentsMargins(0, 0, 0, 0)
            
            # Segmented control
            seg_layout = QHBoxLayout()
            seg_layout.setSpacing(0)
            
            self._btn_point = QPushButton("Point")
            self._btn_param = QPushButton("Parametric")
            
            seg_style = """
                QPushButton {
                    background: #272219;
                    color: #96897A;
                    border: 1px solid #404040;
                    padding: 6px 12px;
                    font-size: 12px;
                }
                QPushButton:checked {
                    background: #404040;
                    color: #FFFFFF;
                }
                QPushButton#btn_point {
                    border-top-left-radius: 4px;
                    border-bottom-left-radius: 4px;
                    border-right: none;
                }
                QPushButton#btn_param {
                    border-top-right-radius: 4px;
                    border-bottom-right-radius: 4px;
                }
            """
            
            self._btn_point.setObjectName("btn_point")
            self._btn_param.setObjectName("btn_param")
            self._btn_point.setCheckable(True)
            self._btn_param.setCheckable(True)
            self._btn_point.setChecked(True)
            self._btn_point.setStyleSheet(seg_style)
            self._btn_param.setStyleSheet(seg_style)
            self._btn_point.setCursor(Qt.CursorShape.PointingHandCursor)
            self._btn_param.setCursor(Qt.CursorShape.PointingHandCursor)
            
            seg_layout.addWidget(self._btn_point)
            seg_layout.addWidget(self._btn_param)
            tabs_layout.addLayout(seg_layout)
            
            self._tone_curve_stack = QStackedWidget()
            
            self._tone_curve_point_tab = QWidget()
            self._tone_curve_point_layout = QVBoxLayout(self._tone_curve_point_tab)
            self._tone_curve_point_layout.setContentsMargins(0, 8, 0, 0)
            
            self._tone_curve_param_tab = QWidget()
            self._tone_curve_param_layout = QVBoxLayout(self._tone_curve_param_tab)
            self._tone_curve_param_layout.setContentsMargins(0, 8, 0, 0)
            
            self._tone_curve_stack.addWidget(self._tone_curve_point_tab)
            self._tone_curve_stack.addWidget(self._tone_curve_param_tab)
            tabs_layout.addWidget(self._tone_curve_stack)
            
            self._btn_point.clicked.connect(lambda: (self._btn_point.setChecked(True), self._btn_param.setChecked(False), self._tone_curve_stack.setCurrentIndex(0)))
            self._btn_param.clicked.connect(lambda: (self._btn_param.setChecked(True), self._btn_point.setChecked(False), self._tone_curve_stack.setCurrentIndex(1)))
            
            self.sect_curve.add_widget(self._tone_curve_tabs)

            # Standard-mode R/G/B channel selector (Lightroom/RawTherapee
            # "Standard" style: each channel independently remapped, only
            # meaningful for the Point curve, not the Parametric sliders).
            self._channel_curve_cache: Dict[str, str] = {
                "RGB": "",
                "R": "",
                "G": "",
                "B": "",
            }
            self._current_curve_channel = "RGB"
            self._channel_btns: Dict[str, QPushButton] = {}

            channel_layout = QHBoxLayout()
            channel_layout.setSpacing(0)
            channel_style = """
                QPushButton {
                    background: #272219;
                    color: #96897A;
                    border: 1px solid #404040;
                    padding: 4px 10px;
                    font-size: 11px;
                }
                QPushButton:checked {
                    background: #404040;
                    color: #FFFFFF;
                }
                QPushButton#chan_RGB {
                    border-top-left-radius: 4px;
                    border-bottom-left-radius: 4px;
                }
                QPushButton#chan_B {
                    border-top-right-radius: 4px;
                    border-bottom-right-radius: 4px;
                    border-left: none;
                }
                QPushButton#chan_R, QPushButton#chan_G {
                    border-left: none;
                }
            """
            for name in ("RGB", "R", "G", "B"):
                btn = QPushButton(name)
                btn.setObjectName(f"chan_{name}")
                btn.setCheckable(True)
                btn.setChecked(name == "RGB")
                btn.setStyleSheet(channel_style)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda checked, n=name: self._on_curve_channel_selected(n))
                channel_layout.addWidget(btn)
                self._channel_btns[name] = btn
            self._tone_curve_point_layout.addLayout(channel_layout)

            self._tone_curve_row = ToneCurveEditorRow()
            self._tone_curve_row.points_changed.connect(self._on_tone_curve_changed)
            self._tone_curve_row.editing_finished.connect(self._on_tone_curve_finished)
            self._tone_curve_point_layout.addWidget(self._tone_curve_row)

        # Build HSL mixer inside the HSL section
        if _SHOW_HSL_UI:
            self._build_hsl_section(self.sect_hsl.content_layout)
        from rawviewer_ui.point_color import PointColorWidget

        self._point_color = PointColorWidget()
        self._point_color.changed.connect(self._schedule_live_preview)
        self._point_color.finished.connect(self._emit_preview_and_save)
        self._point_color.picker_toggled.connect(self.point_color_picker_toggled.emit)
        self.sect_point_color.add_widget(self._point_color)
        self._build_grade_regions(self.sect_grade)

        # WB situation presets (Daylight/Cloudy/…) sit above Temp/Tint.
        self._build_wb_preset_row(self.sect_color)
        # One Auto above Light: WB + tone + straighten in a single press.
        # Color (Saturation / Vibrance / HSL) is left for hand grading.
        self._build_auto_tone_row(self.sect_light)

        # Loop through sliders and assign to sections
        for spec in SLIDER_SPECS:
            if not _SHOW_TONE_CURVE_UI and spec.key in _PARAMETRIC_TONE_KEYS:
                continue
                
            target_layout = None
            if spec.key in {"Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012"}:
                target_sect = self.sect_light
            elif spec.key in {"Temperature", "Tint", "Saturation", "Vibrance"}:
                target_sect = self.sect_color
            elif spec.key in {"ParametricShadows", "ParametricDarks", "ParametricLights", "ParametricHighlights"}:
                if _SHOW_TONE_CURVE_UI:
                    target_sect = None
                    target_layout = self._tone_curve_param_layout
                else:
                    target_sect = self.sect_curve
            elif spec.key in self._grade_layouts:
                target_sect = None
                target_layout = self._grade_layouts[spec.key]
            elif spec.key in (GRADE_BALANCE_KEY, GRADE_BLENDING_KEY):
                target_sect = self.sect_grade
            elif spec.key in {"Sharpness", "Texture", "Clarity2012", "Defringe"}:
                target_sect = self.sect_detail
            elif spec.key in {"LuminanceNoiseReduction", "AIDenoiseAmount", "DenoiseDetail"}:
                target_sect = self.sect_noise
            elif spec.key in {
                "CropAngle", "PerspectiveVertical", "PerspectiveHorizontal",
                "Distortion",
            }:
                target_sect = self.sect_transform
            elif spec.key in {
                "PostCropVignetteAmount",
                "PostCropVignetteMidpoint",
                "Dehaze",
                *GRAIN_KEYS,
            }:
                target_sect = self.sect_effects
            else:
                target_sect = None
                
            if target_sect is None and target_layout is None:
                continue

            row = SliderRow()
            row.setSpacing(6)
            name_lbl = QLabel(spec.label)
            name_lbl.setProperty("class", "adjust_slider_label")
            name_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
            name_lbl.setFixedWidth(_ROW_LABEL_W)
            name_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            if spec.tooltip:
                name_lbl.setToolTip(spec.tooltip)
            row.addWidget(name_lbl)

            slider = self._new_adjust_slider(spec)
            if spec.tooltip:
                slider.setToolTip(spec.tooltip)
            if spec.key == "Temperature":
                self._temperature_slider = slider
            name_lbl.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            name_lbl.customContextMenuRequested.connect(
                lambda _pos, k=spec.key: self._show_favorite_menu(k)
            )
            slider.sliderMoved.connect(
                lambda _v, k=spec.key, fmt=spec.format_value: self._update_slider_label(
                    k, fmt
                )
            )
            slider.valueChanged.connect(
                lambda _v, k=spec.key, fmt=spec.format_value: self._on_slider_value_changed(
                    k, fmt
                )
            )
            slider.sliderReleased.connect(self._on_slider_released)
            if spec.key in _TRANSFORM_SLIDER_KEYS:
                # Alignment grid while straightening / correcting perspective:
                # pressed -> grid on; released -> grid off (host-side).
                slider.sliderPressed.connect(
                    lambda: self.transform_interaction.emit(True)
                )
                slider.sliderReleased.connect(
                    lambda: self.transform_interaction.emit(False)
                )
            row.addWidget(slider, 1)

            val_lbl = AdjustValueLabel()
            val_lbl.setProperty("class", "adjust_slider_value")
            val_lbl.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
            val_lbl.setFixedWidth(52)
            val_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setToolTip("Click to reset")
            val_lbl.clicked.connect(lambda k=spec.key: self._reset_slider(k))
            _wire_reset(slider, name_lbl, lambda k=spec.key: self._reset_slider(k))
            row.addWidget(val_lbl)

            if spec.key == "Temperature":
                self._build_wb_picker_button(row)

            if target_layout is not None:
                target_layout.addLayout(row)
            elif target_sect is not None:
                target_sect.add_layout(row)
            self._sliders[spec.key] = slider
            self._value_labels[spec.key] = val_lbl

        self._load_favorites()
        self._build_crop_controls(self.sect_transform)

        # Chroma NR
        method_row = QHBoxLayout()
        method_row.setSpacing(6)
        method_lbl = QLabel("Chroma NR")
        method_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        method_lbl.setFixedWidth(_ROW_LABEL_W)
        method_row.addWidget(method_lbl)
        
        self._denoise_method_combo = QComboBox()
        self._denoise_method_combo.addItems(["Off", "Bilateral filter", "Guided filter"])
        self._denoise_method_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._denoise_method_combo.currentIndexChanged.connect(self._on_denoise_method_changed)
        self._denoise_method_combo.setToolTip("Chroma-only denoise (luminance preserved)")
        self._denoise_method_combo.setStyleSheet(_adjust_combo_stylesheet())
        method_row.addWidget(self._denoise_method_combo, 1)
        self.sect_noise.add_layout(method_row)

        chroma_amt_row = SliderRow()
        chroma_amt_row.setSpacing(6)
        chroma_amt_lbl = QLabel("Chroma Amount")
        chroma_amt_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        chroma_amt_lbl.setFixedWidth(_ROW_LABEL_W)
        chroma_amt_row.addWidget(chroma_amt_lbl)
        self._chroma_nr_amount_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._chroma_nr_amount_slider.setRange(1, 100)
        self._chroma_nr_amount_slider.setValue(int(CHROMA_NR_ON_VALUE))
        self._chroma_nr_amount_slider.setToolTip(
            "Chroma denoise strength (0–100). Only applies when a method is selected."
        )
        self._chroma_nr_amount_value = AdjustValueLabel()
        self._chroma_nr_amount_value.setProperty("class", "adjust_slider_value")
        self._chroma_nr_amount_value.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        self._chroma_nr_amount_value.setFixedWidth(52)
        self._chroma_nr_amount_value.setText(str(int(CHROMA_NR_ON_VALUE)))
        self._chroma_nr_amount_value.setToolTip("Click to reset")
        self._chroma_nr_amount_value.clicked.connect(self._reset_chroma_nr_amount)
        _wire_reset(
            self._chroma_nr_amount_slider, chroma_amt_lbl, self._reset_chroma_nr_amount
        )
        self._chroma_nr_amount_slider.valueChanged.connect(self._on_chroma_nr_amount_changed)
        self._chroma_nr_amount_slider.sliderReleased.connect(self._on_slider_released)
        chroma_amt_row.addWidget(self._chroma_nr_amount_slider, 1)
        chroma_amt_row.addWidget(self._chroma_nr_amount_value)
        self._chroma_nr_amount_row = QWidget()
        self._chroma_nr_amount_row.setLayout(chroma_amt_row)
        self._chroma_nr_amount_row.setVisible(False)
        self.sect_noise.add_widget(self._chroma_nr_amount_row)

        self._preview_ai_denoise = QCheckBox(_msg("Preview AI denoise"))
        self._preview_ai_denoise.setToolTip(
            _msg("Show the AI denoise result on this photo. Amount and detail are saved with the edits.")
        )
        self._preview_ai_denoise.setStyleSheet(
            f"QCheckBox {{ color: {theme.INK}; font-size: 12px; spacing: 6px; }}"
        )
        self._preview_ai_denoise.toggled.connect(self._on_preview_ai_denoise_toggled)
        try:
            from rawviewer_profile import ai_export_available

            self._preview_ai_denoise.setVisible(ai_export_available())
        except Exception:
            self._preview_ai_denoise.setVisible(False)
        self.sect_noise.add_widget(self._preview_ai_denoise)

        # Lens correction (optics — lives with Transform / crop geometry)
        self._lens_correction_row = QHBoxLayout()
        self._lens_correction_row.setSpacing(6)
        
        lbl_vbox = QVBoxLayout()
        lbl_vbox.setSpacing(1)
        lbl_vbox.setContentsMargins(0, 0, 0, 0)
        
        lens_label = QLabel("Lens correction")
        lens_label.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        lbl_vbox.addWidget(lens_label)
        
        self._lens_profile_lbl = QLabel("")
        self._lens_profile_lbl.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        self._lens_profile_lbl.setWordWrap(True)
        lbl_vbox.addWidget(self._lens_profile_lbl)
        
        lbl_container = QWidget()
        lbl_container.setLayout(lbl_vbox)
        lbl_container.setFixedWidth(_ROW_LABEL_W)
        
        self._lens_correction_row.addWidget(lbl_container)
        self._lens_correction_btn = QPushButton("Off")
        self._lens_correction_btn.setObjectName("adjust_nr_btn")
        self._lens_correction_btn.setCheckable(True)
        self._lens_correction_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._lens_correction_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._lens_correction_btn.setToolTip(
            "Automatic distortion correction from a matched lens profile"
        )
        self._lens_correction_btn.toggled.connect(self._on_lens_correction_toggled)
        self._lens_correction_row.addWidget(self._lens_correction_btn, 1)
        self._lens_correction_row_widget = QWidget()
        self._lens_correction_row_widget.setLayout(self._lens_correction_row)
        self._lens_correction_row_widget.hide()  # shown only once a profile match is confirmed
        self.sect_transform.add_widget(self._lens_correction_row_widget)

        # Camera Match (camera_match.py): start from the camera JPEG's tone
        # instead of LibRaw's flat render. On by default for new edits.
        cm_row = QHBoxLayout()
        cm_row.setContentsMargins(0, 0, 0, 0)
        cm_row.setSpacing(6)
        cm_label = QLabel("Camera match")
        cm_label.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        cm_label.setFixedWidth(_ROW_LABEL_W)
        cm_row.addWidget(cm_label)
        self._camera_match_btn = QPushButton("On")
        self._camera_match_btn.setObjectName("adjust_nr_btn")
        self._camera_match_btn.setCheckable(True)
        self._camera_match_btn.setChecked(True)
        self._camera_match_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._camera_match_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._camera_match_btn.setToolTip(
            "Start from the camera's own tone (fitted to its embedded JPEG) "
            "instead of the flat RAW rendering. Sliders still edit the RAW data."
        )
        self._camera_match_btn.toggled.connect(self._on_camera_match_toggled)
        cm_row.addWidget(self._camera_match_btn, 1)
        cm_w = QWidget()
        cm_w.setLayout(cm_row)
        self.sect_light.add_widget(cm_w)

        # Film negative (film_negative.py): measured by the host, held here.
        neg_w = QWidget()
        neg_row = QHBoxLayout(neg_w)
        neg_row.setContentsMargins(0, 0, 0, 0)
        neg_row.setSpacing(6)
        neg_label = QLabel("Film negative")
        neg_label.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        neg_label.setFixedWidth(_ROW_LABEL_W)
        neg_row.addWidget(neg_label)
        self._film_negative_btn = QPushButton("Off")
        self._film_negative_btn.setObjectName("adjust_nr_btn")
        self._film_negative_btn.setCheckable(True)
        self._film_negative_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._film_negative_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._film_negative_btn.setToolTip(
            "Turns a photographed film negative into a positive and removes its "
            "orange cast.\n\nCopy the settings to the rest of the roll for a "
            "matching look."
        )
        self._film_negative_btn.clicked.connect(self._on_film_negative_clicked)
        neg_row.addWidget(self._film_negative_btn, 1)
        self.sect_light.add_widget(neg_w)
        self._set_film_negative(None)

        # Recovery-look button removed (2026-07): the editor's default
        # display transform now matches the browse render exactly (dcraw
        # BT.709 + highlight clip, see raw_edit_pipeline), which eliminated
        # the tonal gap the recovery baseline existed to bridge. The
        # pipeline still honors the flag for sessions/dicts that carry it
        # (set_recovery_baseline stays as a no-op-capable setter); nothing
        # in the UI can arm it anymore.
        self._recovery_btn = None

        # Dodge & burn brush (own Local accordion): mutually-exclusive
        # Dodge/Burn + Size/Flow. Mask persists via XMP; live strokes use a
        # cheap region patch (main._on_dodge_burn_stroke) so unrelated sliders
        # don't re-pay brush cost (gain map cached in raw_dodge_burn).
        db_container = QWidget()
        db_container_layout = QVBoxLayout(db_container)
        db_container_layout.setContentsMargins(0, 0, 0, 0)
        db_container_layout.setSpacing(6)

        db_row = SliderRow()
        db_row.setSpacing(6)
        db_mode_lbl = QLabel("Brush")
        db_mode_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_mode_lbl.setFixedWidth(_ROW_LABEL_W)
        db_row.addWidget(db_mode_lbl, 0, Qt.AlignmentFlag.AlignTop)
        self._dodge_btn = QPushButton("Dodge (D)")
        self._burn_btn = QPushButton("Burn (B)")
        # "Erase Strokes", not "Eraser": it rubs out YOUR dodge / burn / heal
        # paint. A bare "Eraser" beside Heal read as a tool that erases
        # things from the photo -- which is what Heal does.
        self._erase_btn = QPushButton("Erase Strokes (X)")
        self._heal_btn = QPushButton("Heal (H)")
        # Two groups. "Brush": the three that change the photo (Dodge, Burn,
        # Heal), one row. "Remove": the two that take your own paint away
        # again -- the stroke eraser and the clear-all buttons -- so nothing
        # that undoes paint sits among the tools that apply it.
        db_mode_grid = QGridLayout()
        db_mode_grid.setContentsMargins(0, 0, 0, 0)
        db_mode_grid.setSpacing(5)
        for idx_btn, (btn, tip) in enumerate(
            (
                (
                    self._dodge_btn,
                    "Dodge (D) — brush to brighten; soft falloff, edge-snaps on release.\n"
                    "Hold the key and sweep to paint — no mouse button needed.\n"
                    "Two-finger scroll changes Brush Size; Ctrl+scroll zooms.",
                ),
                (
                    self._burn_btn,
                    "Burn (B) — brush to darken; soft falloff, edge-snaps on release.\n"
                    "Hold the key and sweep to paint — no mouse button needed.\n"
                    "Two-finger scroll changes Brush Size; Ctrl+scroll zooms.",
                ),
                (
                    self._erase_btn,
                    "Erase Strokes (X) — rub out your own dodge / burn and heal\n"
                    "painting under the brush, and its effect with it. It does not\n"
                    "remove things from the photo; that is Heal (H).\n"
                    "Not limited by Edge Assist, so it reaches paint that spilled\n"
                    "across an edge.\n"
                    "Two-finger scroll changes Brush Size; Ctrl+scroll zooms.",
                ),
                (
                    self._heal_btn,
                    "Heal (H) — brush to remove smudges / dust (OpenCV inpaint at full strength).\n"
                    "Only Brush Size and Brush Flow apply; Effect Strength and Edge\n"
                    "Assist are for Dodge/Burn. Paint the defect; release to fill\n"
                    "from neighbors. Two-finger scroll changes Brush Size.",
                ),
            )
        ):
            btn.setObjectName("adjust_db_btn")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
        for col, btn in enumerate((self._dodge_btn, self._burn_btn, self._heal_btn)):
            db_mode_grid.addWidget(btn, 0, col)
            db_mode_grid.setColumnStretch(col, 1)
        db_row.addLayout(db_mode_grid, 1)
        _apply_tool_icon(self._dodge_btn, _LOCAL_BRUSH_ICONS["dodge"])
        _apply_tool_icon(self._burn_btn, _LOCAL_BRUSH_ICONS["burn"])
        _apply_tool_icon(self._erase_btn, _LOCAL_BRUSH_ICONS["erase"])
        _apply_tool_icon(self._heal_btn, _LOCAL_BRUSH_ICONS["heal"])
        self._dodge_btn.toggled.connect(lambda on: self._on_dodge_burn_toggled(self._dodge_btn, on))
        self._burn_btn.toggled.connect(lambda on: self._on_dodge_burn_toggled(self._burn_btn, on))
        self._erase_btn.toggled.connect(lambda on: self._on_dodge_burn_toggled(self._erase_btn, on))
        self._heal_btn.toggled.connect(lambda on: self._on_dodge_burn_toggled(self._heal_btn, on))
        db_container_layout.addLayout(db_row)

        # "Remove": the stroke eraser, then the two clear-alls under it.
        remove_row = SliderRow()
        remove_row.setSpacing(6)
        remove_lbl = QLabel("Remove")
        remove_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        remove_lbl.setFixedWidth(_ROW_LABEL_W)
        remove_row.addWidget(remove_lbl, 0, Qt.AlignmentFlag.AlignTop)
        remove_col = QVBoxLayout()
        remove_col.setContentsMargins(0, 0, 0, 0)
        remove_col.setSpacing(5)
        remove_col.addWidget(self._erase_btn)
        clear_row = QHBoxLayout()
        clear_row.setSpacing(5)
        remove_col.addLayout(clear_row)
        remove_row.addLayout(remove_col, 1)

        self._db_clear_btn = QPushButton("Clear Dodge / Burn")
        self._db_clear_btn.setObjectName("adjust_db_clear_btn")
        self._db_clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._db_clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._db_clear_btn.setToolTip("Erase the whole dodge/burn brush mask for this image")
        self._db_clear_btn.setEnabled(False)
        self._db_clear_btn.clicked.connect(self.dodge_burn_clear_requested.emit)
        clear_row.addWidget(self._db_clear_btn, 1)

        self._heal_clear_btn = QPushButton("Clear Heal")
        self._heal_clear_btn.setObjectName("adjust_db_clear_btn")
        self._heal_clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._heal_clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._heal_clear_btn.setToolTip("Erase the whole spot-heal mask for this image")
        self._heal_clear_btn.setEnabled(False)
        self._heal_clear_btn.clicked.connect(self.spot_heal_clear_requested.emit)
        clear_row.addWidget(self._heal_clear_btn, 1)
        db_container_layout.addLayout(remove_row)
        self._build_dust_rows(db_container_layout)

        db_actions_row = SliderRow()
        db_actions_row.setSpacing(6)
        db_actions_lbl = QLabel("Options")
        db_actions_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_actions_lbl.setFixedWidth(_ROW_LABEL_W)
        db_actions_row.addWidget(db_actions_lbl)
        db_actions_btns = QHBoxLayout()
        db_actions_btns.setSpacing(6)
        db_actions_row.addLayout(db_actions_btns, 1)

        self._db_show_mask_btn = QPushButton("Mask (M)")
        self._db_show_mask_btn.setObjectName("adjust_db_show_mask_btn")
        self._db_show_mask_btn.setCheckable(True)
        self._db_show_mask_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._db_show_mask_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._db_show_mask_btn.setToolTip(
            "Overlay the brush mask (red/blue = dodge/burn, green = heal).\n"
            "Always available, with or without a tool armed -- arming one just\n"
            "turns it on for you. Shortcut: M"
        )
        _apply_tool_icon(self._db_show_mask_btn, "eye")
        self._db_show_mask_btn.toggled.connect(self._on_mask_btn_toggled)
        db_actions_btns.addWidget(self._db_show_mask_btn, 1)

        self._db_edge_btn = QPushButton("Edge Assist")
        self._db_edge_btn.setObjectName("adjust_db_show_mask_btn")
        self._db_edge_btn.setCheckable(True)
        self._db_edge_btn.setChecked(True)
        self._db_edge_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._db_edge_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._db_edge_btn.setToolTip(
            "Keep brush paint on the subject under the cursor — flood-fills "
            "within similar luminance so strokes stop at subject edges "
            "instead of spilling onto neighbors.\n"
            "Shared by Dodge/Burn and Mask Add; not used by Heal or Erase "
            "(either brush system)."
        )
        _apply_tool_icon(self._db_edge_btn, "edge_assist")
        db_actions_btns.addWidget(self._db_edge_btn, 1)
        db_container_layout.addLayout(db_actions_row)

        db_size_row = SliderRow()
        db_size_row.setSpacing(6)
        db_size_lbl = QLabel("Brush Size")
        db_size_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_size_lbl.setFixedWidth(_ROW_LABEL_W)
        db_size_row.addWidget(db_size_lbl)
        self._db_size_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._db_size_slider.setRange(8, 400)
        self._db_size_slider.setValue(80)
        _wire_reset(
            self._db_size_slider,
            db_size_lbl,
            lambda v=80: self._db_size_slider.setValue(v),
        )
        self._db_size_slider.setToolTip(
            "Brush diameter in pixels.\n"
            "With Dodge/Burn armed: two-finger scroll up/down also changes size "
            "(does not navigate images). Ctrl+scroll still zooms."
        )
        self._db_size_slider.valueChanged.connect(
            lambda _v: self.dodge_burn_brush_changed.emit()
        )
        db_size_row.addWidget(self._db_size_slider, 1)
        # Reserve the value column so this track ends where Effect
        # Strength's (and every Global slider's) does.
        db_size_row.addSpacing(54)
        db_container_layout.addLayout(db_size_row)

        db_strength_row = SliderRow()
        db_strength_row.setSpacing(6)
        db_strength_lbl = QLabel("Brush Flow")
        db_strength_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_strength_lbl.setFixedWidth(_ROW_LABEL_W)
        db_strength_row.addWidget(db_strength_lbl)
        self._db_strength_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._db_strength_slider.setRange(5, 100)
        # Default was 28 * 0.12 stamp scale ≈ too subtle after full settle;
        # raise flow so a short stroke remains clearly visible after apply.
        self._db_strength_slider.setValue(55)
        _wire_reset(
            self._db_strength_slider,
            db_strength_lbl,
            lambda v=55: self._db_strength_slider.setValue(v),
        )
        self._db_strength_slider.setToolTip(
            "Per-stroke flow (low = build up gradually; high = stronger each pass).\n"
            "Also sets how opaque the on-image brush preview looks.\n"
            "In Heal mode this is the only intensity control (Effect Strength is off)."
        )
        self._db_strength_slider.valueChanged.connect(
            lambda _v: self.dodge_burn_brush_changed.emit()
        )
        db_strength_row.addWidget(self._db_strength_slider, 1)
        # Reserve the value column so this track ends where Effect
        # Strength's (and every Global slider's) does.
        db_strength_row.addSpacing(54)
        db_container_layout.addLayout(db_strength_row)

        # Brush Feather. Session tool state like Size and Flow -- it describes
        # the brush, not the photo, so it is not an adjustment key and is not
        # written to the sidecar (Lightroom treats brush feather the same way).
        db_feather_row = SliderRow()
        db_feather_row.setSpacing(6)
        db_feather_lbl = QLabel("Brush Feather")
        db_feather_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_feather_lbl.setFixedWidth(_ROW_LABEL_W)
        db_feather_row.addWidget(db_feather_lbl)
        self._db_feather_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._db_feather_slider.setRange(0, 100)
        from raw_dodge_burn import DEFAULT_BRUSH_FEATHER as _DEFAULT_FEATHER

        self._db_feather_slider.setValue(int(round(_DEFAULT_FEATHER * 100)))
        _wire_reset(
            self._db_feather_slider,
            db_feather_lbl,
            lambda v=int(round(_DEFAULT_FEATHER * 100)): self._db_feather_slider.setValue(v),
        )
        self._db_feather_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._db_feather_slider.setToolTip(
            "Edge softness: 0 paints a hard-edged circle, 100 fades from the "
            "very centre.\nThe brush was fixed at 100 before this slider "
            "existed, which is why solid coverage needed scrubbing."
        )
        self._db_feather_slider.valueChanged.connect(
            lambda _v: self.dodge_burn_brush_changed.emit()
        )
        db_feather_row.addWidget(self._db_feather_slider, 1)
        # Reserve the value column so this track ends where Effect
        # Strength's (and every Global slider's) does.
        db_feather_row.addSpacing(54)
        db_container_layout.addLayout(db_feather_row)

        # Stops-per-mask-unit (persisted as DodgeBurnStrength). Distinct from
        # Brush Flow, which only controls per-stroke accumulation while painting.
        # Heal mode disables this row — inpaint always runs at full strength.
        self._db_mask_strength_row = QWidget()
        db_mask_str_row = SliderRow(self._db_mask_strength_row)
        db_mask_str_row.setContentsMargins(0, 0, 0, 0)
        db_mask_str_row.setSpacing(6)
        db_mask_str_lbl = QLabel("Effect Strength")
        db_mask_str_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        db_mask_str_lbl.setFixedWidth(_ROW_LABEL_W)
        db_mask_str_row.addWidget(db_mask_str_lbl)
        self._db_mask_strength_slider = AdjustSlider(Qt.Orientation.Horizontal)
        # 0.50–3.00 stops in 0.05 steps → slider 10–60
        self._db_mask_strength_slider.setRange(10, 60)
        self._db_mask_strength_slider.setValue(int(round(DB_DEFAULT_STRENGTH * 20.0)))
        # While Heal is armed the slider is forced to max for display; this
        # holds the previous dodge/burn stops so leaving Heal restores them.
        self._db_mask_strength_saved_for_heal: int | None = None
        self._db_mask_strength_slider.setToolTip(
            "How many stops of exposure the painted dodge/burn mask applies at full strength.\n"
            "Not used by Heal (inpaint always runs at full strength)."
        )
        self._db_mask_strength_value = AdjustValueLabel()
        self._db_mask_strength_value.setProperty("class", "adjust_slider_value")
        self._db_mask_strength_value.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        self._db_mask_strength_value.setFixedWidth(52)
        self._db_mask_strength_value.setText(f"{DB_DEFAULT_STRENGTH:.2f}")
        self._db_mask_strength_value.setToolTip("Click to reset")
        self._db_mask_strength_value.clicked.connect(self._reset_db_mask_strength)
        _wire_reset(
            self._db_mask_strength_slider, db_mask_str_lbl, self._reset_db_mask_strength
        )
        self._db_mask_strength_slider.valueChanged.connect(self._on_db_mask_strength_changed)
        self._db_mask_strength_slider.sliderReleased.connect(self._on_slider_released)
        db_mask_str_row.addWidget(self._db_mask_strength_slider, 1)
        db_mask_str_row.addWidget(self._db_mask_strength_value)
        db_container_layout.addWidget(self._db_mask_strength_row)
        self.sect_local.add_widget(db_container)

        self._build_masks_section(self.sect_masks)

        self._build_anamorphic_section(self.sect_anamorphic)
        self._build_looks_section(self.sect_lut)

        export_btn = QPushButton("Export")
        export_btn.setObjectName("adjust_export_btn")
        export_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        export_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        export_btn.setMinimumHeight(40)
        # On the Global page only: it sat in the shared column below both
        # pages, so a big Export button followed the user into mask editing
        # where finishing the export is not the next thing they want.
        self._tab_page_global.layout().addWidget(export_btn)
        self._export_btn = export_btn
        self._is_raw_file = True
        self._rebuild_export_menu()

        # Burst group batch edit button (shown when active image belongs to a burst group)
        self._burst_group_btn = QPushButton("Apply to Burst Group")
        self._burst_group_btn.setObjectName("adjust_burst_group_btn")
        self._burst_group_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._burst_group_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._burst_group_btn.setMinimumHeight(36)
        self._burst_group_btn.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.EMBER};
                border-radius: 6px;
                color: {theme.EMBER};
                font-size: 13px;
                font-weight: 600;
                padding: 4px 8px;
            }}
            QPushButton:hover {{
                background-color: {theme.EMBER_DIM};
                color: {theme.INK};
            }}
            """
        )
        self._burst_group_btn.setIcon(_qta_icon_safe("fa5s.layer-group", color=theme.EMBER))
        self._burst_group_btn.setToolTip(
            "Apply fundamental adjustments (Exposure, WB, Tone, HSL, Denoise) "
            "to all photos in this burst group.\n"
            "Geometry, crop, and local brush strokes are preserved per-photo."
        )
        self._burst_group_btn.clicked.connect(self._on_apply_burst_group_clicked)
        self._burst_group_btn.hide()
        self._burst_group_members: list[str] = []
        layout.addWidget(self._burst_group_btn)

        layout.addStretch(1)
        self.set_adjustments(dict(DEFAULT_ADJUSTMENTS))
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
                tabs = getattr(self, "_panel_tabs", None)
                if tabs is not None:
                    for i, btn in enumerate(getattr(tabs, "_buttons", [])):
                        _set_tr_text(btn, tabs._labels[i])
        except Exception:
            pass

    def _build_compare_button(self, row: QHBoxLayout) -> None:
        """Small icon-only toggle in the header: split-view compare with the original."""
        btn = QPushButton()
        btn.setObjectName("adjust_compare_btn")
        btn.setCheckable(True)
        btn.setFixedSize(24, 24)
        btn.setIconSize(QSize(14, 14))
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setToolTip(
            "Compare with original — split view; drag the divider."
            " Click again to exit."
        )
        from rawviewer_ui.minimal_icons import minimal_icon

        self._compare_icon_default = minimal_icon("compare", size=14, color=theme.INK_MUTED)
        self._compare_icon_active = minimal_icon("compare", size=14, color=theme.EMBER)
        btn.setIcon(self._compare_icon_default)
        btn.toggled.connect(self._on_compare_toggled)
        row.addWidget(btn)
        self._compare_btn = btn

    def _build_header_export_button(self, row: QHBoxLayout) -> None:
        """Compact Export control present on both Global and Masks.

        The large Export button stays on Global only (finishing is not the
        next move while painting a mask). This header twin shares the same
        menu so Masks can still finish without switching pages.
        """
        btn = QPushButton()
        btn.setObjectName("adjust_compare_btn")
        btn.setFixedSize(24, 24)
        btn.setIconSize(QSize(14, 14))
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setToolTip("Export baked image — same formats as the Export button on Global.")
        _apply_tool_icon(btn, "export", color=theme.INK_MUTED, size=14)
        btn.clicked.connect(self._on_header_export_clicked)
        row.addWidget(btn)
        self._header_export_btn = btn
        self._header_export_menu = None

    def _on_header_export_clicked(self) -> None:
        btn = getattr(self, "_header_export_btn", None)
        menu = getattr(self, "_header_export_menu", None)
        if btn is None or menu is None:
            return
        menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))

    def _build_header_dock_button(self, row: QHBoxLayout) -> None:
        """Move the panel to the other splitter edge (left ↔ right)."""
        btn = QPushButton()
        btn.setObjectName("adjust_compare_btn")
        btn.setFixedSize(24, 24)
        btn.setIconSize(QSize(14, 14))
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.clicked.connect(self._on_dock_button_clicked)
        row.addWidget(btn)
        self._header_dock_btn = btn
        self.set_dock_side(self._dock_side)

    def dock_side(self) -> str:
        return normalize_adjust_dock(self._dock_side)

    def set_dock_side(self, side: str) -> None:
        """Update the header affordance; does not persist or relayout."""
        self._dock_side = normalize_adjust_dock(side)
        btn = getattr(self, "_header_dock_btn", None)
        if btn is None:
            return
        if self._dock_side == "left":
            _set_tr_tip(btn, "Move Adjust panel to the right")
            icon_name = "dock_right"
            fallback = "→"
        else:
            _set_tr_tip(btn, "Move Adjust panel to the left")
            icon_name = "dock_left"
            fallback = "←"
        btn.setText("")
        _apply_tool_icon(btn, icon_name, color=theme.INK_MUTED, size=14)
        if btn.icon().isNull():
            btn.setText(fallback)
        self._rail_margins()
        self._sync_rail_tips()

    def _on_dock_button_clicked(self) -> None:
        target = "left" if self.dock_side() == "right" else "right"
        self.dock_side_requested.emit(target)

    def flash_saved(self, *, cleared: bool = False, note: str = "") -> None:
        """Quiet header acknowledgement after a sidecar write."""
        lbl = getattr(self, "_saved_lbl", None)
        if lbl is None:
            return
        if not lbl.isVisible():
            self._saved_fade.jump(0.0)
        if note:
            lbl.setText(_msg(note))
        else:
            lbl.setText(_ui_tr("Cleared") if cleared else _ui_tr("Saved"))
        lbl.setVisible(True)
        self._saved_fade.to(1.0, GLIDE_MS)
        timer = getattr(self, "_saved_flash_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._clear_saved_flash)
            self._saved_flash_timer = timer
        timer.start(3200 if note else 2200)

    def _clear_saved_flash(self) -> None:
        self._saved_fade.to(0.0, GLIDE_MS)

    def _on_saved_fade(self, value: float) -> None:
        self._saved_lbl.setStyleSheet(
            f"color: {theme.rgba(theme.INK_FAINT_RGB, round(255 * value))};"
            " font-size: 11px; font-weight: 600; padding: 0 4px;"
        )

    def _on_saved_fade_done(self) -> None:
        if self._saved_fade.value <= 0.0:
            self._saved_lbl.clear()
            self._saved_lbl.setVisible(False)

    def _on_compare_toggled(self, checked: bool) -> None:
        self._sync_compare_icon(checked)
        self.compare_toggled.emit(bool(checked))

    def set_compare_active(self, active: bool) -> None:
        """Programmatically arm/disarm the compare toggle (e.g. on navigation)."""
        btn = getattr(self, "_compare_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        try:
            btn.setChecked(bool(active))
        finally:
            btn.blockSignals(False)
        self._sync_compare_icon(active)

    def _sync_compare_icon(self, active: bool) -> None:
        btn = getattr(self, "_compare_btn", None)
        if btn is None:
            return
        icon = (
            getattr(self, "_compare_icon_active", None)
            if active
            else getattr(self, "_compare_icon_default", None)
        )
        if icon is not None:
            btn.setIcon(icon)

    def _build_wb_preset_row(self, sect: CollapsibleSection) -> None:
        """Dropdown of common illuminants + As Shot (EXIF Kelvin when available)."""
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("WB")
        lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        lbl.setFixedWidth(_ROW_LABEL_W)
        row.addWidget(lbl)
        combo = QComboBox()
        combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        combo.setToolTip(
            "White-balance preset (Kelvin). As Shot uses the camera/EXIF "
            "color temperature when present; other entries are standard "
            "illuminant targets (not EXIF named modes)."
        )
        for name, kelvin in WB_PRESETS:
            if kelvin is None:
                combo.addItem(name, None)
            else:
                combo.addItem(f"{name} ({int(kelvin)}K)", float(kelvin))
        combo.addItem("Custom", -1.0)
        combo.setStyleSheet(_adjust_combo_stylesheet())
        combo.currentIndexChanged.connect(self._on_wb_preset_changed)
        row.addWidget(combo, 1)
        sect.add_layout(row)
        self._wb_preset_combo = combo
        self._wb_preset_block = False
        hint = QLabel(
            "After Auto: refine colour here (Temp / Tint, Vibrance) or in HSL."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 11px;")
        sect.add_widget(hint)

    # --- Global section order ------------------------------------------
    #
    # Reorder via right-click on a section header rather than drag-and-drop.
    # The header already owns mouse-press for click-to-collapse (see
    # CollapsibleSection._on_header_pressed), so a drag gesture would have to
    # be teased apart from a click by distance and timing -- and getting that
    # wrong breaks collapsing, which people use constantly, to add reordering,
    # which they do once. A context menu costs neither.

    def _settings(self) -> QSettings:
        return QSettings("RAWviewer", "RAWviewer")

    def _load_section_order(self) -> list:
        import json

        try:
            raw = self._settings().value(_GLOBAL_SECTION_ORDER_SETTING, "")
            if not raw:
                return []
            if isinstance(raw, (bytes, bytearray)):
                raw = raw.decode("utf-8", errors="ignore")
            if isinstance(raw, (list, tuple)):
                return list(raw)
            return json.loads(raw)
        except Exception:
            return []

    # -- favorites ---------------------------------------------------------
    def _new_adjust_slider(self, spec) -> AdjustSlider:
        slider = AdjustSlider(Qt.Orientation.Horizontal)
        slider.setTracking(True)
        slider.setRange(spec.minimum, spec.maximum)
        slider.setSingleStep(spec.single_step)
        slider.setPageStep(max(spec.single_step, (spec.maximum - spec.minimum) // 20))
        # ClickFocus (from AdjustSlider.__init__) stays: a clicked slider
        # owns Left/Right for value nudging until focus moves elsewhere.
        gradient = _SLIDER_TRACK_GRADIENTS.get(spec.key)
        if gradient is not None:
            slider.set_track_gradient(gradient)
        if spec.key == "Temperature":
            slider.set_center_value(self._as_shot_temperature)
        elif spec.key in {
            "PostCropVignetteMidpoint", "GrainSize", "GrainFrequency", GRADE_BLENDING_KEY,
        }:
            # Non-zero default: fill from there, so untouched looks untouched.
            slider.set_center_value(float(spec.default_value))
        return slider

    def _load_favorites(self) -> None:
        import json

        try:
            keys = json.loads(self._settings().value(_FAVORITE_SLIDERS_SETTING, "") or "[]")
        except Exception:
            keys = []
        for key in keys if isinstance(keys, list) else []:
            self._add_favorite(key)
        # Open once it holds something, unless it was folded away this run.
        if self._favorites.keys() and "favorites" not in _SECTION_EXPANDED_SESSION:
            self.sect_favorites.set_expanded(True)

    def _add_favorite(self, key: str) -> None:
        spec = next((s for s in SLIDER_SPECS if s.key == key), None)
        if spec is not None and key in self._sliders:
            self._favorites.add(spec, self._sliders[key])
            self._rail_rows(self.is_rail())

    def set_favorite(self, key: str, on: bool) -> None:
        import json

        if on:
            self._add_favorite(key)
            self.sect_favorites.set_expanded(True)
        else:
            self._favorites.remove(key)
        self._settings().setValue(
            _FAVORITE_SLIDERS_SETTING, json.dumps(self._favorites.keys())
        )
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self.sect_favorites)
        except Exception:
            pass

    def _show_favorite_menu(self, key: str) -> None:
        on = key in self._favorites.keys()
        menu = QMenu(self)
        act = menu.addAction(
            _ui_tr("Remove From Favorites") if on else _ui_tr("Add to Favorites")
        )
        # After the menu has closed: removing deletes the row it hangs from.
        act.triggered.connect(
            lambda: QTimer.singleShot(0, lambda: self.set_favorite(key, not on))
        )
        menu.exec(QCursor.pos())

    def _save_section_order(self) -> None:
        import json

        try:
            self._settings().setValue(
                _GLOBAL_SECTION_ORDER_SETTING, json.dumps(list(self._section_order))
            )
        except Exception:
            pass

    def _apply_section_order(self) -> None:
        """Lay the Global sections out in ``self._section_order``.

        removeWidget before addWidget, deliberately: QBoxLayout.addWidget on a
        widget the layout already holds appends a SECOND entry rather than
        moving the first, so re-adding without removing duplicates every
        section on the second call.

        Widgets in ``global_layout`` that are not sections -- the camera
        profile banner -- are never touched, so they keep their position
        instead of being pushed around by index arithmetic.
        """
        layout = getattr(self, "_global_layout", None)
        if layout is None:
            return
        for key in self._section_order:
            sect = self._global_sections.get(key)
            if sect is None:
                continue
            layout.removeWidget(sect)
            layout.addWidget(sect)
        # Export is in this same layout but is NOT a section, and re-adding the
        # sections above appends them to the end -- i.e. after it. Without this
        # it stays wherever it was first added and every section lands beneath
        # it, so the first drag teleported a 40px Export button to the top of
        # the page. Re-append it so it stays last however the sections move.
        export_btn = getattr(self, "_export_btn", None)
        if export_btn is not None and layout.indexOf(export_btn) != -1:
            layout.removeWidget(export_btn)
            layout.addWidget(export_btn)
        # Recompute geometry NOW rather than at the next event-loop pass.
        # _drag_section_to picks its target by comparing the pointer against
        # section midpoints, and it runs many times per drag -- if the widgets
        # still report the positions they held before this call, the next move
        # decides against a stale layout and the sections jitter back and
        # forth under the cursor.
        layout.activate()

    def _visible_section_order(self) -> list:
        """Order with build-time-hidden sections dropped.

        Tone Curve / HSL / Local / Masks can be compiled out
        (``_SHOW_TONE_CURVE_UI`` and friends). Moving a section past one of
        those must not cost a press that appears to do nothing, so the menu
        steps over them.
        """
        return [
            k
            for k in self._section_order
            if (s := self._global_sections.get(k)) is not None and not s.isHidden()
        ]

    def _set_visible_section_order(self, visible: list) -> None:
        """Write a reordered VISIBLE list back over the full order.

        Hidden sections keep their slots rather than being swept to the end:
        turning a compiled-out section back on should put it back where it
        was, not wherever the splice happened to leave it.
        """
        slots = [i for i, k in enumerate(self._section_order) if k in visible]
        for slot, k in zip(slots, visible):
            self._section_order[slot] = k

    def _begin_section_drag(self, key: str) -> None:
        self._section_drag_key = key

    def _drag_section_to(self, key: str, global_y: int) -> None:
        """Live-reorder while the grip is held.

        Reorders as you move rather than showing an insertion line and
        committing on release: the sections ARE the preview, and a drop
        indicator would be a second, less honest depiction of the same thing.

        The target is chosen by which section's vertical midpoint the pointer
        has passed, which is what makes the swap happen when the dragged
        header visually overtakes its neighbour rather than at the moment it
        first touches it.
        """
        if self._section_drag_key != key:
            return
        visible = self._visible_section_order()
        if key not in visible:
            return
        pos = visible.index(key)
        target = pos
        for i, k in enumerate(visible):
            sect = self._global_sections.get(k)
            if sect is None or i == pos:
                continue
            top = sect.mapToGlobal(sect.rect().topLeft()).y()
            mid = top + sect.height() // 2
            if i < pos and global_y < mid:
                target = min(target, i)
            elif i > pos and global_y > mid:
                target = max(target, i)
        if target == pos:
            return
        visible.insert(target, visible.pop(pos))
        self._set_visible_section_order(visible)
        self._apply_section_order()

    def _end_section_drag(self) -> None:
        if self._section_drag_key is None:
            return
        self._section_drag_key = None
        # Saved once on release, not on every move: a drag crosses many
        # positions and only the one it ends on is a decision.
        self._save_section_order()

    def _reset_section_order(self) -> None:
        self._section_order = list(_GLOBAL_SECTION_DEFAULT_ORDER)
        self._apply_section_order()
        self._save_section_order()

    def _on_section_context_menu(self, key: str) -> None:
        """Right-click a header: Reset Order only.

        Move Up / Move Down used to live here and were removed once the grip
        shipped -- two ways to do the same reordering, one of them strictly
        slower. Reset Order stays because it is not reordering: without it,
        undoing an arrangement would mean dragging every section back by hand
        to an order the user would have to remember.
        """
        if key not in self._global_sections:
            return
        menu = QMenu(self)
        reset = menu.addAction(_msg("Reset Order"))
        reset.setEnabled(list(self._section_order) != list(_GLOBAL_SECTION_DEFAULT_ORDER))
        reset.triggered.connect(self._reset_section_order)
        menu.exec(QCursor.pos())

    def _build_auto_tone_row(self, sect: CollapsibleSection) -> None:
        """One-press Auto: white balance, Light sliders, and straighten."""
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel("Auto")
        lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        lbl.setFixedWidth(_ROW_LABEL_W)
        row.addWidget(lbl)
        btn = QPushButton("AUTO")
        btn.setObjectName("adjust_auto_btn")
        btn.setFixedHeight(_ROW_CONTROL_H)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setToolTip(
            "Auto — white balance, Exposure / Contrast / Highlights / Shadows "
            "/ Whites / Blacks, and straighten from the unedited photo.\n\n"
            "Does not move Saturation, Vibrance, or HSL — grade colour there "
            "after Auto, or with the WB dropper.\n\n"
            "Not the P-key recovery preview. Ctrl+Z undoes the lot."
        )
        btn.clicked.connect(lambda: self.auto_tone_requested.emit())
        row.addWidget(btn, 1)
        sect.add_layout(row)
        self._auto_tone_btn = btn

    @contextmanager
    def gliding(self):
        """Show the sliders a one-off action moves travelling to their new
        values. Not for loading a photo: there every slider may differ."""
        before = [
            (s, s.shown_value())
            for s in self.findChildren(AdjustSlider)
            if s.isVisible()
        ]
        yield
        for slider, shown in before:
            if abs(shown - slider.value()) >= 1.0:
                slider.glide_from(shown)

    def apply_auto_tone(self, values: dict) -> None:
        """Overwrite Auto keys (WB, Light sliders, CropAngle) and save.

        An overwrite, not a merge: the estimators measured the UNEDITED base,
        so the numbers are absolute. Does not write Saturation, Vibrance, or
        HSL — those stay for hand colour grading.
        """
        current = self.get_adjustments()
        for key, value in values.items():
            current[key] = float(value)
        with self.gliding():
            self.set_adjustments(current)
        self._emit_preview_and_save()

    def _on_wb_preset_changed(self, _index: int) -> None:
        if getattr(self, "_wb_preset_block", False):
            return
        combo = getattr(self, "_wb_preset_combo", None)
        if combo is None:
            return
        data = combo.currentData()
        name = combo.currentText()
        if data == -1.0 or (isinstance(name, str) and name.startswith("Custom")):
            return
        if data is None:
            kelvin = float(
                getattr(self, "_as_shot_temperature", DEFAULT_ADJUSTMENTS["Temperature"])
            )
        else:
            kelvin = float(data)
        slider = self._sliders.get("Temperature")
        if slider is None:
            return
        spec = next(s for s in SLIDER_SPECS if s.key == "Temperature")
        self._block_emit = True
        try:
            slider.setValue(spec.value_to_slider(kelvin))
            self._update_slider_label("Temperature", spec.format_value)
        finally:
            self._block_emit = False
        self._emit_preview_and_save()

    def _sync_wb_preset_combo(self, temperature: float | None = None) -> None:
        """Match the WB dropdown to the current Kelvin (or Custom)."""
        combo = getattr(self, "_wb_preset_combo", None)
        if combo is None:
            return
        if temperature is None:
            slider = self._sliders.get("Temperature")
            if slider is None:
                return
            spec = next(s for s in SLIDER_SPECS if s.key == "Temperature")
            temperature = float(spec.slider_to_value(slider.value()))
        # Keep the current selection when it already matches (Daylight and Flash
        # share 5500K — don't flip the label on every slider tick).
        cur_data = combo.currentData()
        cur_text = str(combo.currentText())
        as_shot = float(
            getattr(self, "_as_shot_temperature", DEFAULT_ADJUSTMENTS["Temperature"])
        )
        if cur_data is None and not cur_text.startswith("Custom"):
            if abs(temperature - as_shot) <= 25.0:
                return
        elif cur_data is not None and cur_data != -1.0:
            if abs(temperature - float(cur_data)) <= 25.0:
                return
        target_idx = None
        for i in range(combo.count()):
            data = combo.itemData(i)
            text = combo.itemText(i)
            if text.startswith("Custom"):
                continue
            if data is None:
                if abs(temperature - as_shot) <= 25.0:
                    target_idx = i
                    break
            elif data != -1.0 and abs(temperature - float(data)) <= 25.0:
                target_idx = i
                break
        if target_idx is None:
            for i in range(combo.count()):
                if str(combo.itemText(i)).startswith("Custom"):
                    target_idx = i
                    break
        if target_idx is None:
            return
        self._wb_preset_block = True
        try:
            combo.setCurrentIndex(target_idx)
        finally:
            self._wb_preset_block = False

    def _build_depth_looks(self) -> None:
        """One-press Depth masks: fog far away, or light on the near / far half."""
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self._depth_look_btns: dict[str, QPushButton] = {}
        for look, label, tip in (
            ("fog", "Distant fog",
             "Adds a Depth mask with Fog that thickens with distance"),
            ("light_near", "Light near",
             "Adds a Depth mask that brightens what is close to the camera"),
            ("light_far", "Light far",
             "Adds a Depth mask that brightens the background"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("adjust_nr_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, k=look: self.depth_look_requested.emit(k))
            row.addWidget(btn, 1)
            self._depth_look_btns[look] = btn
        self.sect_effects.add_widget(wrap)

    def _on_film_negative_clicked(self, checked: bool) -> None:
        self._set_film_negative(None if not checked else self._film_negative)
        self.film_negative_toggled.emit(bool(checked))

    def _set_film_negative(self, values: Optional[dict]) -> None:
        from film_negative import NEGATIVE_DEFAULTS, NEGATIVE_KEYS, is_negative

        values = values or NEGATIVE_DEFAULTS
        self._film_negative = {k: float(values.get(k, 0.0) or 0.0) for k in NEGATIVE_KEYS}
        on = is_negative(self._film_negative)
        btn = getattr(self, "_film_negative_btn", None)
        if btn is not None:
            btn.setChecked(on)
            _set_tr_text(btn, "On" if on else "Off")

    def apply_film_negative(self, values: Optional[dict]) -> None:
        """Host's answer to ``film_negative_toggled``: the measured settings."""
        self._set_film_negative(values)
        self._emit_preview_and_save()

    def _build_crop_controls(self, sect: CollapsibleSection) -> None:
        """Crop mode entry + aspect pills + Apply/Cancel/Reset.

        Ratio and action rows stay hidden until Crop is toggled on — visible but
        disabled pills felt unresponsive. No ratio is pre-selected: entering crop
        starts unconstrained (free) until the user picks a lock.
        """
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self._crop_btn = QPushButton("Crop")
        self._crop_btn.setObjectName("adjust_nr_btn")
        self._crop_btn.setCheckable(True)
        self._crop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._crop_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._crop_btn.setToolTip(
            "Interactive crop on the image — drag handles; Apply writes Crop insets"
        )
        self._crop_btn.toggled.connect(self._on_crop_toggled)
        top_row.addWidget(self._crop_btn, 1)

        self._auto_straighten_btn = QPushButton("Auto Straighten")
        self._auto_straighten_btn.setObjectName("adjust_nr_btn")
        self._auto_straighten_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._auto_straighten_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._auto_straighten_btn.setToolTip(
            "Auto Straighten — detect dominant horizon or vertical lines and set Straighten angle"
        )
        self._auto_straighten_btn.clicked.connect(self.auto_straighten_requested.emit)
        top_row.addWidget(self._auto_straighten_btn, 1)

        layout.addLayout(top_row)

        self._upright_btn = QPushButton("Guided Upright")
        self._upright_btn.setToolTip(
            "Draw lines along edges that should be vertical or horizontal,\n"
            "then Apply to straighten and square the photo to them.\n"
            "Two lines the same way also correct converging edges."
        )
        self._upright_btn.setCheckable(True)
        self._upright_btn.toggled.connect(self._on_upright_toggled)
        layout.addWidget(self._upright_btn)
        self._upright_wrap = QWidget()
        up_row = QHBoxLayout(self._upright_wrap)
        up_row.setContentsMargins(0, 0, 0, 0)
        up_row.setSpacing(6)
        self._upright_apply_btn = QPushButton("Apply")
        self._upright_clear_btn = QPushButton("Clear Lines")
        self._upright_cancel_btn = QPushButton("Cancel")
        self._upright_apply_btn.clicked.connect(self.upright_apply_requested.emit)
        self._upright_clear_btn.clicked.connect(self.upright_clear_requested.emit)
        self._upright_cancel_btn.clicked.connect(self.cancel_upright)
        for btn in (self._upright_apply_btn, self._upright_clear_btn, self._upright_cancel_btn):
            up_row.addWidget(btn, 1)
        for btn in (
            self._upright_btn, self._upright_apply_btn,
            self._upright_clear_btn, self._upright_cancel_btn,
        ):
            btn.setObjectName("adjust_nr_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._upright_wrap.setVisible(False)
        self.set_upright_guide_count(0)
        layout.addWidget(self._upright_wrap)
        # Another tool on the photo takes over.
        for signal in (
            self.dodge_burn_mode_changed, self.mask_layer_mode_changed,
            self.wb_picker_toggled, self.point_color_picker_toggled,
            self.transform_interaction,
        ):
            signal.connect(lambda armed: self.cancel_upright() if armed else None)
        if hasattr(self, "_panel_tabs"):
            self._panel_tabs.changed.connect(lambda *_a: self.cancel_upright())

        self._crop_ratio_wrap = QWidget()
        ratio_row = QGridLayout(self._crop_ratio_wrap)
        ratio_row.setContentsMargins(0, 0, 0, 0)
        ratio_row.setSpacing(4)
        self._crop_ratio_btns: dict[str, QPushButton] = {}
        # label -> aspect (width/height) or None for free; "original" is special.
        self._crop_ratio_defs = (
            ("Free", None),
            ("Original", "original"),
            ("1:1", 1.0),
            ("5:4", 5.0 / 4.0),
            ("4:3", 4.0 / 3.0),
            ("7:5", 7.0 / 5.0),
            ("3:2", 3.0 / 2.0),
            ("16:9", 16.0 / 9.0),
            ("2:1", 2.0),
            ("65:24", 65.0 / 24.0),
        )
        for label, _aspect in self._crop_ratio_defs:
            btn = QPushButton(label)
            btn.setObjectName("adjust_nr_btn")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setAutoExclusive(True)
            btn.clicked.connect(lambda _=False, lab=label: self._on_crop_ratio(lab))
            i = len(self._crop_ratio_btns)
            ratio_row.addWidget(btn, i // 4, i % 4)
            self._crop_ratio_btns[label] = btn
        self._crop_swap_btn = QPushButton("Swap")
        self._crop_swap_btn.setObjectName("adjust_nr_btn")
        self._crop_swap_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._crop_swap_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._crop_swap_btn.setToolTip(
            "Turn the crop on its side: 3:2 becomes 2:3 and back (X)"
        )
        self._crop_swap_btn.clicked.connect(self.crop_swap_requested.emit)
        ratio_row.addWidget(self._crop_swap_btn, 2, 2, 1, 2)
        self._crop_ratio_wrap.setVisible(False)
        layout.addWidget(self._crop_ratio_wrap)

        self._crop_suggest_wrap = QWidget()
        suggest_row = QHBoxLayout(self._crop_suggest_wrap)
        suggest_row.setContentsMargins(0, 0, 0, 0)
        suggest_row.setSpacing(4)
        suggest_label = QLabel("Suggest")
        suggest_label.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        suggest_row.addWidget(suggest_label)
        self._crop_suggest_btns: dict[str, QPushButton] = {}
        for rule, label, tip in (
            ("thirds", "Thirds", "Crop so the face or main subject sits on a third"),
            ("golden", "Golden", "Crop so the face or main subject sits on the golden ratio"),
            ("centre", "Center", "Crop so the face or main subject sits in the middle"),
        ):
            btn = QPushButton(label)
            btn.setObjectName("adjust_nr_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _=False, k=rule: self.crop_suggest_requested.emit(k))
            suggest_row.addWidget(btn, 1)
            self._crop_suggest_btns[rule] = btn
        self._crop_suggest_wrap.setVisible(False)
        layout.addWidget(self._crop_suggest_wrap)

        self._crop_action_wrap = QWidget()
        action_row = QHBoxLayout(self._crop_action_wrap)
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)
        self._crop_apply_btn = QPushButton("Apply")
        self._crop_cancel_btn = QPushButton("Cancel")
        self._crop_reset_btn = QPushButton("Reset")
        for btn, tip, slot in (
            (self._crop_apply_btn, "Commit crop insets", self.crop_apply_requested.emit),
            (self._crop_cancel_btn, "Leave crop mode without saving", self.crop_cancel_requested.emit),
            (self._crop_reset_btn, "Clear crop insets", self.crop_reset_requested.emit),
        ):
            btn.setObjectName("adjust_nr_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            action_row.addWidget(btn, 1)
        self._crop_action_wrap.setVisible(False)
        layout.addWidget(self._crop_action_wrap)

        sect.add_widget(wrap)
        self._crop_active = False
        self._crop_insets = (0.0, 0.0, 0.0, 0.0)

    def _sync_crop_subcontrols_visible(self, active: bool) -> None:
        """Show ratio / Apply-Cancel-Reset only while crop mode is on."""
        on = bool(active)
        if hasattr(self, "_crop_ratio_wrap"):
            self._crop_ratio_wrap.setVisible(on)
        if hasattr(self, "_crop_suggest_wrap"):
            self._crop_suggest_wrap.setVisible(on)
        if hasattr(self, "_crop_action_wrap"):
            self._crop_action_wrap.setVisible(on)
        if not on:
            # autoExclusive blocks clearing the checked button; disable briefly.
            for btn in getattr(self, "_crop_ratio_btns", {}).values():
                btn.blockSignals(True)
                btn.setAutoExclusive(False)
                try:
                    btn.setChecked(False)
                finally:
                    btn.setAutoExclusive(True)
                    btn.blockSignals(False)

    def _on_upright_toggled(self, on: bool) -> None:
        self.end_look_hover()
        if on:
            self.disarm_dodge_burn()
        self.set_upright_guide_count(0)
        self._upright_wrap.setVisible(on)
        self.upright_toggled.emit(on)

    def is_upright_active(self) -> bool:
        btn = getattr(self, "_upright_btn", None)
        return btn is not None and btn.isChecked()

    def cancel_upright(self, *_a) -> None:
        if self.is_upright_active():
            self._upright_btn.setChecked(False)

    def set_upright_guide_count(self, count: int) -> None:
        self._upright_apply_btn.setEnabled(count > 0)
        self._upright_clear_btn.setEnabled(count > 0)

    def _on_crop_toggled(self, checked: bool) -> None:
        if checked:
            self.cancel_upright()
        self._crop_active = bool(checked)
        self._sync_crop_subcontrols_visible(self._crop_active)
        if self._crop_active:
            self.disarm_dodge_burn()
        self.crop_mode_changed.emit(self._crop_active)

    def _on_crop_ratio(self, label: str) -> None:
        if not getattr(self, "_crop_active", False):
            return
        for name, btn in self._crop_ratio_btns.items():
            btn.setChecked(name == label)
        aspect = None
        for name, value in self._crop_ratio_defs:
            if name == label:
                aspect = value
                break
        self.crop_aspect_changed.emit(aspect)

    def is_crop_mode(self) -> bool:
        return bool(getattr(self, "_crop_active", False))

    def set_crop_mode_ui(self, active: bool) -> None:
        """Sync Crop button without re-emitting (host cancel / apply)."""
        btn = getattr(self, "_crop_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        try:
            btn.setChecked(bool(active))
        finally:
            btn.blockSignals(False)
        self._crop_active = bool(active)
        self._sync_crop_subcontrols_visible(self._crop_active)

    def get_crop_insets(self) -> tuple[float, float, float, float]:
        return tuple(getattr(self, "_crop_insets", (0.0, 0.0, 0.0, 0.0)))

    def set_crop_insets(
        self, left: float, right: float, top: float, bottom: float, *, emit: bool = True
    ) -> None:
        self._crop_insets = (
            float(left),
            float(right),
            float(top),
            float(bottom),
        )
        if emit:
            self._emit_preview_and_save()

    def _build_wb_picker_button(self, row: QHBoxLayout) -> None:
        """Small icon-only dropper button, inline at the end of the Temperature row."""
        btn = QPushButton()
        btn.setObjectName("adjust_wb_picker_btn")
        btn.setCheckable(True)
        btn.setFixedSize(20, 20)
        btn.setIconSize(QSize(12, 12))
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        btn.setToolTip(
            "Pick white balance — click, then click a neutral gray/white area"
            " in the image. Esc cancels."
        )
        self._wb_picker_icon_default = _qta_icon_safe("fa5s.eye-dropper", color=theme.INK_MUTED)
        self._wb_picker_icon_active = _qta_icon_safe("fa5s.eye-dropper", color=theme.EMBER)
        btn.setIcon(self._wb_picker_icon_default)
        btn.toggled.connect(self._on_wb_picker_toggled)
        row.addWidget(btn)
        self._wb_picker_btn = btn

    def _on_wb_picker_toggled(self, checked: bool) -> None:
        self._sync_wb_picker_icon(checked)
        self.wb_picker_toggled.emit(bool(checked))

    def set_wb_picker_active(self, active: bool) -> None:
        """Programmatically arm/disarm the dropper button (e.g. after a pick completes)."""
        btn = getattr(self, "_wb_picker_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        try:
            btn.setChecked(bool(active))
        finally:
            btn.blockSignals(False)
        self._sync_wb_picker_icon(active)

    def _sync_wb_picker_icon(self, active: bool) -> None:
        btn = getattr(self, "_wb_picker_btn", None)
        if btn is None:
            return
        icon = (
            getattr(self, "_wb_picker_icon_active", None)
            if active
            else getattr(self, "_wb_picker_icon_default", None)
        )
        if icon is not None:
            btn.setIcon(icon)

    def apply_picked_white_balance(self, temperature: float, tint: float) -> None:
        """Set Temperature/Tint from an external sample (WB dropper) and save."""
        current = self.get_adjustments()
        current["Temperature"] = float(temperature)
        current["Tint"] = float(tint)
        with self.gliding():
            self.set_adjustments(current)
        self._emit_preview_and_save()

    def _build_anamorphic_section(self, sect: CollapsibleSection) -> None:
        """Desqueeze ratio as one row of exclusive buttons.

        Its own section rather than a row buried under Transform's crop
        controls: desqueeze is a property of the lens the frame was shot with,
        not a framing decision, and it was the only dropdown in a panel where
        every other discrete choice is a button row.

        Buttons over a combo box because there are five fixed ratios and the
        current one should be readable without opening anything -- the same
        reason the WB presets and crop aspect pills are pills.
        """
        from raw_adjustments import ANAMORPHIC_DESQUEEZE_PRESETS

        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(4)
        self._anamorphic_btns: list[QPushButton] = []
        for label, value in ANAMORPHIC_DESQUEEZE_PRESETS:
            # "Off (1.0x)" -> "1.0x": the row reads as a scale, and Off is
            # simply the ratio that changes nothing.
            text = "1.0x" if abs(value - 1.0) < 1e-6 else label
            btn = QPushButton(text)
            btn.setObjectName("adjust_db_btn")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(
                _msg(f"Desqueeze {text} — stretch width to restore natural proportions"
                if abs(value - 1.0) > 1e-6
                else "No desqueeze (native capture proportions)")
            )
            btn.setProperty("anamorphic_ratio", float(value))
            btn.clicked.connect(
                lambda _checked=False, v=float(value): self._on_anamorphic_selected(v)
            )
            row.addWidget(btn, 1)
            self._anamorphic_btns.append(btn)
        col.addLayout(row)

        hint = QLabel("Only for footage shot through an anamorphic adapter.")
        hint.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        hint.setWordWrap(True)
        col.addWidget(hint)

        sect.add_widget(wrap)
        self._sync_anamorphic_buttons(1.0)

    def _sync_anamorphic_buttons(self, ratio: float) -> None:
        """Check the button matching ``ratio`` (nearest within tolerance)."""
        buttons = getattr(self, "_anamorphic_btns", None)
        if not buttons:
            return
        for btn in buttons:
            value = float(btn.property("anamorphic_ratio") or 1.0)
            btn.setChecked(abs(value - float(ratio)) < 1e-3)

    def _on_anamorphic_selected(self, ratio: float) -> None:
        # Exclusive by construction: re-clicking the active ratio must not
        # untoggle it into a state where nothing is selected, so the sync
        # re-asserts checked state rather than trusting the click.
        self._sync_anamorphic_buttons(ratio)
        if self._block_emit:
            return
        self._anamorphic_ratio = float(ratio)
        self._emit_preview_and_save()

    def _build_looks_section(self, sect: CollapsibleSection) -> None:
        """Shared library for Creative LUTs and XMP presets (.xmp)."""
        tip = QLabel(
            "Drop .cube, .3dl, HaldCLUT .png or .xmp files here. Point at a look to preview it, click to apply, click again to clear. "
            "× removes it from the library."
        )
        tip.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 11px;")
        tip.setWordWrap(True)
        sect.add_widget(tip)

        drop = _FileDropFrame(LUT_IMPORT_SUFFIXES + (".xmp",))
        drop.setObjectName("looks_drop_frame")
        drop.setAcceptDrops(True)
        drop.setMinimumHeight(168)
        drop.setStyleSheet(
            f"""
            QFrame#looks_drop_frame {{
                background: {theme.SURFACE};
                border: 1px dashed {theme.LINE};
                border-radius: 6px;
            }}
            """
        )
        drop_layout = QVBoxLayout(drop)
        drop_layout.setContentsMargins(6, 6, 6, 6)
        drop_layout.setSpacing(4)

        self._xmp_applied_adj: dict | None = None
        self._look_hover = None
        self._look_hover_ignore = None
        self._look_hover_shown = False
        self._look_hover_timer = QTimer(self)
        self._look_hover_timer.setSingleShot(True)
        self._look_hover_timer.timeout.connect(self._start_look_hover)
        self._looks_list = QListWidget()
        self._lut_list = self._looks_list  # legacy alias used by LUT helpers
        self._looks_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._looks_list.setViewMode(QListWidget.ViewMode.IconMode)
        self._looks_list.setFlow(QListWidget.Flow.LeftToRight)
        self._looks_list.setWrapping(True)
        self._looks_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._looks_list.setMovement(QListWidget.Movement.Static)
        self._looks_list.setUniformItemSizes(True)
        self._looks_list.setSpacing(0)
        self._looks_list.setGridSize(
            QSize(_LOOKS_TILE_W + _LOOKS_GRID_GAP, _LOOKS_TILE_H + _LOOKS_CAPTION_H + _LOOKS_GRID_GAP)
        )
        self._looks_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._looks_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._looks_list.setStyleSheet(
            f"""
            QListWidget {{
                background: transparent;
                border: none;
                color: {theme.INK};
                font-size: 12px;
                outline: none;
            }}
            QListWidget::item {{
                padding: 0;
                margin: 0;
                border-radius: 4px;
            }}
            QListWidget::item:selected {{
                background: {theme.EMBER_DIM};
                color: {theme.INK};
            }}
            QListWidget::item:hover {{
                background: {theme.RAISED};
            }}
            /* Hover must not hide the applied look while the pointer is
               still on the preview that was just clicked. */
            QListWidget::item:selected:hover {{
                background: {theme.EMBER_DIM};
                color: {theme.INK};
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 8px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {theme.LINE};
                border-radius: 4px;
                min-height: 20px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
            """
        )
        self._looks_list.itemClicked.connect(self._on_looks_item_clicked)
        drop_layout.addWidget(self._looks_list)
        drop.files_dropped.connect(self._import_looks_paths)
        drop.unsupported_dropped.connect(self._on_looks_unsupported_dropped)
        sect.add_widget(drop)

        self._save_preset_btn = QPushButton("Save Edit as Preset…")
        self._save_preset_btn.setObjectName("adjust_nr_btn")
        self._save_preset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._save_preset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._save_preset_btn.setToolTip(
            "Save this photo's settings to the library above, to use on other photos"
        )
        self._save_preset_btn.clicked.connect(self._on_save_preset_clicked)
        sect.add_widget(self._save_preset_btn)
        self._preset_note = QLabel("")
        self._preset_note.setWordWrap(True)
        self._preset_note.setStyleSheet(f"color: {theme.EMBER}; font-size: 11px;")
        self._preset_note.setVisible(False)
        sect.add_widget(self._preset_note)

        amt_row = SliderRow()
        amt_row.setSpacing(6)
        self._lut_amount_name_lbl = QLabel("LUT Amount")
        self._lut_amount_name_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        self._lut_amount_name_lbl.setFixedWidth(_ROW_LABEL_W)
        amt_row.addWidget(self._lut_amount_name_lbl)
        self._lut_amount_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._lut_amount_slider.setRange(0, 100)
        self._lut_amount_slider.setValue(100)
        self._lut_amount_slider.setToolTip("Strength of the active .cube LUT (ignored for .xmp)")
        self._lut_amount_value = QLabel("100")
        self._lut_amount_value.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        self._lut_amount_value.setFixedWidth(48)
        self._lut_amount_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._lut_amount_slider.valueChanged.connect(self._on_lut_amount_changed)
        self._lut_amount_slider.sliderReleased.connect(self._emit_preview_and_save)
        _wire_reset(
            self._lut_amount_slider, self._lut_amount_name_lbl, self._reset_lut_amount
        )
        amt_row.addWidget(self._lut_amount_slider, 1)
        amt_row.addWidget(self._lut_amount_value)
        sect.add_layout(amt_row)

        space_row = QHBoxLayout()
        space_row.setSpacing(6)
        space_lbl = QLabel("LUT Space")
        space_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        space_lbl.setFixedWidth(_ROW_LABEL_W)
        space_row.addWidget(space_lbl)
        from raw_lut import LUT_SPACE_LINEAR, LUT_SPACE_REC709

        self._lut_space_combo = QComboBox()
        self._lut_space_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._lut_space_combo.addItem("Rec.709 (after gamma)", LUT_SPACE_REC709)
        self._lut_space_combo.addItem("Linear (scene)", LUT_SPACE_LINEAR)
        self._lut_space_combo.setToolTip(
            "Rec.709: apply .cube after BT.709 encode (typical creative LUTs). "
            "Linear: apply in display-linear before encode (scene-referred cubes)."
        )
        self._lut_space_combo.setStyleSheet(_adjust_combo_stylesheet())
        self._lut_space_combo.currentIndexChanged.connect(self._on_lut_space_changed)
        space_row.addWidget(self._lut_space_combo, 1)
        sect.add_layout(space_row)

        self._lut_active_name = ""
        self._xmp_highlight_name = ""
        self._looks_ignore_item_click = False
        self._lut_thumb_rows: dict[str, _LooksRowWidget] = {}
        self._lut_thumb_cache: OrderedDict = OrderedDict()
        self._lut_thumb_token = 0
        self._lut_thumb_path = ""
        self._lut_thumb_source_gen = 0
        self._lut_thumb_display_u8 = None
        self._lut_thumb_signals = _LutThumbSignals(self)
        self._lut_thumb_signals.finished.connect(self._on_lut_thumbs_ready)
        self._lut_thumb_timer = QTimer(self)
        self._lut_thumb_timer.setSingleShot(True)
        self._lut_thumb_timer.timeout.connect(self._start_lut_thumb_worker)
        self._refresh_looks_list(select_lut=None)
        self._sync_lut_amount_enabled()

    def _looks_item_kind(self, item) -> str:
        if item is None:
            return ""
        kind = item.data(Qt.ItemDataRole.UserRole)
        return str(kind or "")

    def _looks_item_name(self, item) -> str:
        if item is None:
            return ""
        name = item.data(_LOOKS_NAME_ROLE)
        if name:
            return str(name)
        return str(item.text() or "")

    def _refresh_looks_list(self, select_lut: str | None = None) -> None:
        from raw_lut import list_managed_luts, lut_file_stamp, luts_dir
        from raw_xmp_presets import list_managed_presets

        lw = getattr(self, "_looks_list", None)
        if lw is None:
            return
        self.end_look_hover()  # its row is about to be deleted
        self._lut_thumb_token += 1
        root = luts_dir()
        self._lut_thumb_stamps = {}
        wanted_lut = (
            select_lut
            if select_lut is not None
            else getattr(self, "_lut_active_name", "")
        )
        wanted_xmp = str(getattr(self, "_xmp_highlight_name", "") or "")
        lw.blockSignals(True)
        try:
            lw.clear()
            self._lut_thumb_rows = {}
            entries: list[tuple[str, str]] = []
            for name in list_managed_luts():
                self._lut_thumb_stamps[name] = lut_file_stamp(os.path.join(root, name))
                entries.append((name, "cube"))
            for name in list_managed_presets():
                entries.append((name, "xmp"))
            entries.sort(key=lambda t: t[0].lower())
            select_item = None

            tile_w, tile_h = self._looks_tile()
            lw.setGridSize(QSize(
                tile_w + _LOOKS_GRID_GAP, tile_h + _LOOKS_CAPTION_H + _LOOKS_GRID_GAP
            ))
            none_item = QListWidgetItem()
            none_item.setData(Qt.ItemDataRole.UserRole, _LOOKS_NONE_KIND)
            none_item.setData(_LOOKS_NAME_ROLE, "")
            none_item.setText("None")
            _set_tr_tip(none_item, "No Creative LUT — click to clear")
            none_row = _LooksRowWidget("None", _LOOKS_NONE_KIND, tile=(tile_w, tile_h))
            none_row.hover_changed.connect(
                lambda on: self._on_look_hover(_LOOKS_NONE_KIND, "", on)
            )
            none_item.setSizeHint(QSize(tile_w, tile_h + _LOOKS_CAPTION_H))
            lw.addItem(none_item)
            lw.setItemWidget(none_item, none_row)
            self._lut_thumb_rows[""] = none_row
            if not wanted_lut and not wanted_xmp:
                select_item = none_item

            for name, kind in entries:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, kind)
                item.setData(_LOOKS_NAME_ROLE, name)
                item.setText(name)  # for accessibility / findItems
                _set_tr_tip(
                    item,
                    "Creative LUT (.cube) — click to apply, click again to clear"
                    if kind == "cube"
                    else "XMP preset — click to paste onto this image; click again to deselect",
                )
                row = _LooksRowWidget(name, kind, tile=(tile_w, tile_h))
                row.hover_changed.connect(
                    lambda on, n=name, k=kind: self._on_look_hover(k, n, on)
                )
                row.remove_clicked.connect(
                    lambda checked=False, n=name, k=kind: self._remove_look(n, k)
                )
                row.rename_requested.connect(
                    lambda new, n=name, k=kind: self._rename_look(n, k, new)
                )
                item.setSizeHint(QSize(tile_w, tile_h + _LOOKS_CAPTION_H))
                lw.addItem(item)
                lw.setItemWidget(item, row)
                if kind == "cube":
                    self._lut_thumb_rows[name] = row
                # Prefer the just-applied .xmp highlight over an embedded .cube
                # so click-to-apply feedback stays on the preset row.
                if kind == "xmp" and wanted_xmp and name == wanted_xmp:
                    select_item = item
                elif (
                    kind == "cube"
                    and wanted_lut
                    and name == wanted_lut
                    and (select_item is None or self._looks_item_kind(select_item) == _LOOKS_NONE_KIND)
                ):
                    select_item = item
            if select_item is not None:
                lw.setCurrentItem(select_item)
            else:
                lw.setCurrentRow(-1)
                lw.clearSelection()
        finally:
            lw.blockSignals(False)
        self._fit_looks_grid_height()
        if not self._apply_cached_lut_thumbs() and getattr(self, "_lut_thumb_display_u8", None) is not None:
            self._schedule_lut_thumbs()

    def _looks_tile(self) -> tuple[int, int]:
        """Preview size: two across in either panel width."""
        return (118, 79) if self.is_rail() else (_LOOKS_TILE_W, _LOOKS_TILE_H)

    def _fit_looks_grid_height(self) -> None:
        """Size the grid to its rows; the panel's own scroll area scrolls it.

        A fixed-height list inside the scrolling panel meant two nested
        scrollers, and the inner one hid most of the library.
        """
        lw = getattr(self, "_looks_list", None)
        if lw is None:
            return
        tile_w, tile_h = self._looks_tile()
        cell_w = tile_w + _LOOKS_GRID_GAP
        cell_h = tile_h + _LOOKS_CAPTION_H + _LOOKS_GRID_GAP
        width = max(cell_w, lw.viewport().width() or lw.width() or cell_w * 2)
        per_row = max(1, width // cell_w)
        rows = max(1, -(-lw.count() // per_row))
        lw.setFixedHeight(rows * cell_h + 4)

    def _refresh_lut_list(self, select_name: str | None = None) -> None:
        """Back-compat for set_adjustments — refresh shared Looks list."""
        self._refresh_looks_list(select_lut=select_name)

    def _refresh_xmp_preset_list(self, select_name: str | None = None) -> None:
        """Back-compat — XMP highlight is ephemeral; just refresh the list."""
        if select_name:
            self._xmp_highlight_name = select_name
        self._refresh_looks_list()

    def _on_looks_unsupported_dropped(self, paths: list[str]) -> None:
        names = [os.path.basename(p) for p in paths if p]
        if not names:
            return
        sample = ", ".join(names[:3])
        extra = f" (+{len(names) - 3} more)" if len(names) > 3 else ""
        self.looks_drop_rejected.emit(
            f"Only .cube, .3dl, HaldCLUT .png and .xmp files can be added here — ignored: {sample}{extra}"
        )

    def _import_looks_paths(self, paths: list[str]) -> None:
        """Drop / import only adds to the library — click a row to apply."""
        from raw_lut import import_lut_file
        from raw_xmp_presets import import_xmp_preset

        failed: list[str] = []
        for p in paths:
            pl = p.lower()
            try:
                if pl.endswith(LUT_IMPORT_SUFFIXES):
                    import_lut_file(p)
                elif pl.endswith(".xmp"):
                    import_xmp_preset(p)
                else:
                    self._on_looks_unsupported_dropped([p])
            except Exception as exc:
                print(f"[LOOKS] import failed: {p}: {exc}")
                failed.append(f"{os.path.basename(p)}: {exc}")
        if failed:
            extra = f" (+{len(failed) - 1} more)" if len(failed) > 1 else ""
            self.looks_drop_rejected.emit(failed[0] + extra)
        self._refresh_looks_list(
            select_lut=getattr(self, "_lut_active_name", "") or None
        )

    def _rename_look(self, old_name: str, kind: str, new_name: str) -> None:
        """Rename a managed LUT or preset on disk.

        The row IS the filename -- neither format carries a title of its own
        -- so this renames the file. A collision is reported rather than
        overwriting somebody's other look, and the applied-look name follows
        the rename so the highlight does not jump off the row.
        """
        from raw_lut import rename_managed_lut
        from raw_xmp_presets import rename_managed_preset

        self._looks_ignore_item_click = True
        final = old_name
        error = ""
        try:
            if kind == "cube":
                final = rename_managed_lut(old_name, new_name)
                if getattr(self, "_lut_active_name", "") == old_name:
                    self._lut_active_name = final
            else:
                final = rename_managed_preset(old_name, new_name)
                if getattr(self, "_xmp_highlight_name", "") == old_name:
                    self._xmp_highlight_name = final
        except FileExistsError as exc:
            error = _msg(f"“{exc}” already exists")
        except (OSError, ValueError) as exc:
            error = str(exc)

        self._refresh_looks_list(
            select_lut=getattr(self, "_lut_active_name", "") or None
        )
        if error:
            self.looks_rename_failed.emit(error)

    def _remove_look(self, name: str, kind: str) -> None:
        from raw_lut import remove_managed_lut
        from raw_xmp_presets import remove_managed_preset

        self._looks_ignore_item_click = True
        try:
            if kind == "cube":
                remove_managed_lut(name)
                if getattr(self, "_lut_active_name", "") == name:
                    self._lut_active_name = ""
                    self._sync_lut_amount_enabled()
                    self._emit_preview_and_save()
            elif kind == "xmp":
                remove_managed_preset(name)
                if getattr(self, "_xmp_highlight_name", "") == name:
                    self._xmp_highlight_name = ""
        except Exception:
            pass
        self._refresh_looks_list(
            select_lut=getattr(self, "_lut_active_name", "") or None
        )

    def _remove_selected_look(self) -> None:
        """Back-compat helper — remove the current list selection."""
        lw = getattr(self, "_looks_list", None)
        if lw is None:
            return
        item = lw.currentItem()
        if item is None:
            return
        self._remove_look(self._looks_item_name(item), self._looks_item_kind(item))

    def _clear_active_lut(self) -> None:
        """Clear the active Creative LUT for this image (toggle-off / None)."""
        self._block_emit = True
        try:
            self._lut_active_name = ""
            self._xmp_highlight_name = ""
            lw = getattr(self, "_looks_list", None)
            if lw is not None:
                if lw.count() and self._looks_item_kind(lw.item(0)) == _LOOKS_NONE_KIND:
                    lw.setCurrentItem(lw.item(0))
                else:
                    lw.setCurrentRow(-1)
                    lw.clearSelection()
        finally:
            self._block_emit = False
        self._sync_lut_amount_enabled()
        self._emit_preview_and_save()

    # -- hover preview ----------------------------------------------------
    _LOOK_HOVER_DELAY_MS = 140  # passing over tiles must not start renders

    def _on_look_hover(self, kind: str, name: str, entered: bool) -> None:
        look = (kind, name)
        if not entered:
            if getattr(self, "_look_hover_ignore", None) == look:
                self._look_hover_ignore = None
            if getattr(self, "_look_hover", None) == look:
                self.end_look_hover()
            return
        if getattr(self, "_look_hover_ignore", None) not in (None, look):
            self._look_hover_ignore = None
        if self._look_hover_ignore == look or self._look_is_active(kind, name):
            self.end_look_hover()
            return
        self._look_hover = look
        self._look_hover_timer.start(self._LOOK_HOVER_DELAY_MS)

    def _look_is_active(self, kind: str, name: str) -> bool:
        if kind == _LOOKS_NONE_KIND:
            return not self._lut_active_name
        if kind == "cube":
            return self._lut_active_name == name
        # The highlight stays on a preset after its sliders are moved, so
        # whether it still matches is decided once it is worked out.
        return False

    def _look_adjustments(self, kind: str, name: str) -> tuple:
        """(settings as if this look were clicked, local masks still apply)."""
        adj = self.get_adjustments()
        if kind == "version":
            from raw_versions import version_adjustments

            # Its own masks come along, in place of the photo's current ones.
            return version_adjustments(self._versions.version(name), adj), False
        if kind == "xmp":
            from raw_xmp_presets import merge_preset

            return merge_preset(adj, name)
        from raw_lut import LUT_AMOUNT_KEY, LUT_NAME_KEY

        amount = float(self._lut_amount_slider.value()) or 100.0
        adj[LUT_NAME_KEY] = name if kind == "cube" else ""
        adj[LUT_AMOUNT_KEY] = amount if kind == "cube" else 0.0
        return adj, True

    def _preset_still_applied(self, name: str) -> bool:
        """The highlighted preset, with no slider moved since it was applied.

        Compared with what the panel read back then, not with the file: slider
        steps round a file's values, which would look like an edit forever.
        """
        return self._xmp_highlight_name == name and _same_settings(
            self._xmp_applied_adj or {}, self.get_adjustments()
        )

    def _start_look_hover(self) -> None:
        look = getattr(self, "_look_hover", None)
        if look is None or self._block_emit or self.is_crop_mode():
            return
        try:
            adj, masks = self._look_adjustments(*look)
        except Exception as exc:
            print(f"[LOOKS] preview failed: {look[1]}: {exc}")
            return
        if look[0] == "xmp" and self._preset_still_applied(look[1]):
            self.end_look_hover()
            return
        self._look_hover_shown = True
        self.look_hovered.emit(adj, masks)

    def _on_version_clicked(self, version_id: str) -> None:
        self.end_look_hover()
        # Just applied: the pointer still being on it is not a new preview.
        self._look_hover_ignore = ("version", version_id)
        self.version_apply_requested.emit(version_id)

    def versions(self) -> list:
        return self._versions.versions()

    def version(self, version_id: str) -> dict | None:
        return self._versions.version(version_id)

    def set_versions_enabled(self, on: bool) -> None:
        """Off when the stored versions cannot be read: saving would lose them."""
        self._versions.setEnabled(on)

    def set_versions(self, versions: list) -> None:
        self.end_look_hover()
        self._versions.set_versions(versions)

    def _build_dust_rows(self, col: QVBoxLayout) -> None:
        """Find dust spots, or show them so they can be healed by hand."""
        row = SliderRow()
        row.setSpacing(6)
        lbl = QLabel("Dust")
        lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        lbl.setFixedWidth(_ROW_LABEL_W)
        row.addWidget(lbl)
        self._dust_find_btn = QPushButton("Find Dust")
        self._dust_find_btn.setToolTip(
            "Find sensor dust on smooth areas such as sky and heal it.\n"
            "Check the marked spots; Erase Strokes (X) takes one back."
        )
        self._dust_find_btn.clicked.connect(
            lambda: self.dust_find_requested.emit(self.dust_sensitivity())
        )
        self._dust_show_btn = QPushButton("Show Spots")
        self._dust_show_btn.setCheckable(True)
        self._dust_show_btn.setToolTip(
            "Show anything that differs from its surroundings in white on black.\n"
            "Heal (H) works while this is on."
        )
        self._dust_show_btn.toggled.connect(lambda _on: self._sync_inspection())
        btns = QHBoxLayout()
        btns.setSpacing(6)
        for btn in (self._dust_find_btn, self._dust_show_btn):
            btn.setObjectName("adjust_db_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btns.addWidget(btn, 1)
        row.addLayout(btns, 1)
        col.addLayout(row)

        row = SliderRow()
        row.setSpacing(6)
        lbl = QLabel("Sensitivity")
        lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        lbl.setFixedWidth(_ROW_LABEL_W)
        row.addWidget(lbl)
        self._dust_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._dust_slider.setRange(0, 100)
        self._dust_slider.setValue(50)
        self._dust_slider.set_center_value(50.0)
        self._dust_slider.setToolTip("Higher shows and finds fainter spots")
        self._dust_slider.valueChanged.connect(lambda _v: self._sync_inspection(force=True))
        _wire_reset(self._dust_slider, lbl, lambda: self._dust_slider.setValue(50))
        row.addWidget(self._dust_slider, 1)
        row.addSpacing(54)
        col.addLayout(row)

    def dust_sensitivity(self) -> int:
        return int(self._dust_slider.value())

    def set_dust_busy(self, busy: bool) -> None:
        self._dust_find_btn.setEnabled(not busy)

    def hideEvent(self, event):
        self.end_look_hover()
        if hasattr(self, "_dust_show_btn"):
            self._dust_show_btn.setChecked(False)
        self.cancel_upright()
        super().hideEvent(event)

    def end_look_hover(self) -> None:
        """Stop previewing a look and show the photo's own edit again."""
        if not hasattr(self, "_look_hover_timer"):
            return  # still being built
        self._look_hover = None
        self._look_hover_timer.stop()
        if getattr(self, "_look_hover_shown", False):
            self._look_hover_shown = False
            self.look_hovered.emit(None, True)

    # -- save the current edit as a preset --------------------------------
    def _on_save_preset_clicked(self) -> None:
        from edit_settings import GEOMETRY_GROUP, modified_groups
        from rawviewer_ui.copy_settings_dialog import CopySettingsDialog

        adj = self.get_adjustments()
        modified = modified_groups(adj)
        dlg = CopySettingsDialog(
            self.window(),
            groups=[g for g in modified if g != GEOMETRY_GROUP],
            modified=modified,
            title="Save as Preset",
            ok_text="Save",
            ask_name=True,
        )
        if dlg.exec():
            self.save_preset_named(dlg.name_edit.text(), adj, dlg.selected_groups())

    def save_preset_named(self, name: str, adj: dict, groups) -> bool:
        from raw_xmp_presets import save_preset

        note = self._preset_note
        try:
            saved = save_preset(name, adj, groups)
        except FileExistsError:
            text = "A preset with that name already exists"
        except (ValueError, OSError) as exc:
            text = str(exc)
        else:
            self._xmp_highlight_name = saved
            self._xmp_applied_adj = self.get_adjustments()
            self._refresh_looks_list(select_lut=self._lut_active_name or None)
            note.setVisible(False)
            return True
        note.setText(_ui_tr(text))
        note.setVisible(True)
        return False

    def _on_looks_item_clicked(self, item) -> None:
        if item is None or self._block_emit:
            return
        # The Looks list is rebuilt (items deleted) by set_adjustments /
        # _refresh_looks_list; a click queued against the old list can arrive
        # holding a dead QListWidgetItem — touching it raises RuntimeError
        # (observed crash in _on_looks_item_clicked, 2026-07-17).
        try:
            from PyQt6 import sip as _sip

            if _sip.isdeleted(item):
                return
        except Exception:
            pass
        lw = getattr(self, "_looks_list", None)
        if lw is not None:
            row = lw.itemWidget(item)
            if row is not None and getattr(row, "_suppress_item_click", False):
                row._suppress_item_click = False
                return
        if getattr(self, "_looks_ignore_item_click", False):
            self._looks_ignore_item_click = False
            return
        kind = self._looks_item_kind(item)
        name = self._looks_item_name(item)
        # The click decides; hovering the same tile must not then preview the
        # look that was just cleared. Until the pointer leaves it.
        self._look_hover_ignore = (kind, name)
        self.end_look_hover()
        if kind == _LOOKS_NONE_KIND:
            self._clear_active_lut()
            return
        if not name:
            return
        if kind == "cube":
            if getattr(self, "_lut_active_name", "") == name:
                self._clear_active_lut()
                return
            self._xmp_highlight_name = ""
            self._lut_active_name = name
            # Thumbs always preview at 100%; the live Amount slider is
            # independent. Only bump from 0 so applying a LUT is visible.
            if self._lut_amount_slider.value() < 1:
                self._lut_amount_slider.setValue(100)
            self._sync_lut_amount_enabled()
            self._emit_preview_and_save()
        elif kind == "xmp":
            from raw_xmp_presets import preset_groups

            if getattr(self, "_xmp_highlight_name", "") == name and (
                self._preset_still_applied(name) or not preset_groups(name)
            ):
                # Second click: deselect (preset pixels already baked in).
                # Once its sliders have been moved, a click applies it again --
                # but never a whole look, which would also clear the masks.
                self._xmp_highlight_name = ""
                if lw is not None:
                    lw.setCurrentRow(-1)
                    lw.clearSelection()
                return
            # Apply rebuilds the Looks list via set_adjustments — never reuse
            # this QListWidgetItem afterward (it is deleted on refresh).
            self._apply_xmp_preset_named(name)

    def _on_lut_amount_changed(self, value: int) -> None:
        lbl = getattr(self, "_lut_amount_value", None)
        if lbl is not None:
            lbl.setText(str(int(value)))
        if self._block_emit:
            return
        # Amount only grades the live photo. Chooser thumbs stay at 100%.
        self._schedule_live_preview()

    def _sync_lut_amount_enabled(self) -> None:
        """Amount applies to the selected LUT on the main photo; unused for None."""
        has_lut = bool(str(getattr(self, "_lut_active_name", "") or "").strip())
        slider = getattr(self, "_lut_amount_slider", None)
        if slider is not None:
            slider.setEnabled(has_lut)
            _set_tr_tip(
                slider,
                "Strength of the active .cube LUT on this photo (list thumbs stay at 100%)"
                if has_lut
                else "Select a Creative LUT to adjust amount",
            )
        value_lbl = getattr(self, "_lut_amount_value", None)
        if value_lbl is not None:
            value_lbl.setEnabled(has_lut)
        name_lbl = getattr(self, "_lut_amount_name_lbl", None)
        if name_lbl is not None:
            name_lbl.setEnabled(has_lut)

    def _on_lut_space_changed(self, _index: int = 0) -> None:
        self._lut_thumb_token = getattr(self, "_lut_thumb_token", 0) + 1
        if self._block_emit:
            return
        self._apply_cached_lut_thumbs()
        self._schedule_lut_thumbs()
        self._emit_preview_and_save()

    def _lut_thumb_image_token(self) -> str:
        """Cache token for as-shot LUT thumbs. File-only — not Adjust preview gen."""
        path = str(getattr(self, "_lut_thumb_path", "") or "")
        return f"{path}#as_shot:{getattr(self, '_lut_thumb_source_stamp', None)}"

    def _lut_thumb_space(self) -> str:
        from raw_lut import LUT_SPACE_DEFAULT

        combo = getattr(self, "_lut_space_combo", None)
        if combo is None:
            return LUT_SPACE_DEFAULT
        data = combo.currentData()
        return str(data or LUT_SPACE_DEFAULT)

    def clear_lut_preview_source(self) -> None:
        """Names-only until an as-shot LUT base for this photo arrives."""
        self._lut_thumb_token = int(getattr(self, "_lut_thumb_token", 0)) + 1
        self._lut_thumb_display_u8 = None
        self._lut_thumb_path = ""
        self._lut_thumb_source_gen = 0
        timer = getattr(self, "_lut_thumb_timer", None)
        if timer is not None:
            timer.stop()
        for row in (getattr(self, "_lut_thumb_rows", {}) or {}).values():
            row.set_preview(None)

    def set_lut_preview_source(
        self,
        display_u8,
        path: str,
        generation: int = 0,
        **_unused,
    ) -> None:
        """Debounced LUT thumbs from a tiny as-shot display of this photo."""
        from raw_lut import lut_file_stamp

        # Invalidate before the debounce, including when the next photo is
        # already fully cached and won't need to start a replacement worker.
        self._lut_thumb_token = getattr(self, "_lut_thumb_token", 0) + 1
        self._lut_thumb_source_stamp = lut_file_stamp(path) if path else generation
        self._lut_thumb_display_u8 = display_u8
        self._lut_thumb_path = str(path or "")
        self._lut_thumb_source_gen = int(generation)
        self._apply_cached_lut_thumbs()
        self._schedule_lut_thumbs()

    def _schedule_lut_thumbs(self) -> None:
        timer = getattr(self, "_lut_thumb_timer", None)
        if timer is None:
            return
        if getattr(self, "_lut_thumb_display_u8", None) is None:
            return
        timer.start(_LUT_THUMB_DEBOUNCE_MS)

    def _apply_cached_lut_thumbs(self) -> bool:
        from raw_lut import LUT_PREVIEW_AMOUNT, lut_preview_cache_key

        cache = getattr(self, "_lut_thumb_cache", None)
        rows = getattr(self, "_lut_thumb_rows", None) or {}
        if cache is None or not rows:
            return False
        if getattr(self, "_lut_thumb_display_u8", None) is None:
            for row in rows.values():
                row.set_preview(None)
            return False
        token = self._lut_thumb_image_token()
        amount = LUT_PREVIEW_AMOUNT
        space = self._lut_thumb_space()
        all_hit = True
        for lut_id, row in rows.items():
            key = lut_preview_cache_key(token, lut_id, amount, space) + (
                getattr(self, "_lut_thumb_stamps", {}).get(lut_id),
            )
            pm = cache.get(key)
            if pm is None:
                all_hit = False
                row.set_preview(None)
                continue
            cache.move_to_end(key)
            row.set_preview(pm)
        return all_hit

    def _start_lut_thumb_worker(self) -> None:
        from raw_lut import LUT_PREVIEW_AMOUNT, lut_preview_cache_key

        display = getattr(self, "_lut_thumb_display_u8", None)
        if display is None:
            return
        if self._apply_cached_lut_thumbs():
            return
        self._lut_thumb_token = int(getattr(self, "_lut_thumb_token", 0)) + 1
        token = self._lut_thumb_token
        space = self._lut_thumb_space()
        source = self._lut_thumb_image_token()
        keys = {
            name: lut_preview_cache_key(source, name, LUT_PREVIEW_AMOUNT, space)
            + (self._lut_thumb_stamps.get(name),)
            for name in self._lut_thumb_rows
        }
        self._lut_thumb_request = (source, space, keys)
        active = getattr(self, "_lut_active_name", "")
        viewport = self._looks_list.viewport().rect()
        missing = [name for name, key in keys.items() if name and key not in self._lut_thumb_cache]
        missing.sort(key=lambda name: (
            name != active, not viewport.intersects(self._lut_thumb_rows[name].geometry())
        ))
        worker = _LutThumbWorker(
            token,
            display,
            missing,
            LUT_PREVIEW_AMOUNT,
            space,
            self._lut_thumb_signals,
            is_cancelled=lambda t=token: int(getattr(self, "_lut_thumb_token", 0)) != t,
        )
        QThreadPool.globalInstance().start(worker)

    def _on_lut_thumbs_ready(self, token: int, previews) -> None:
        if int(token) != int(getattr(self, "_lut_thumb_token", 0)):
            return
        request = getattr(self, "_lut_thumb_request", None)
        if not previews or request is None:
            return
        source, space, keys = request
        if source != self._lut_thumb_image_token() or space != self._lut_thumb_space():
            return
        cache = self._lut_thumb_cache
        rows = getattr(self, "_lut_thumb_rows", {}) or {}
        for lut_id, arr in previews.items():
            key = keys.get(lut_id)
            if key is None:
                continue
            pm = _u8_rgb_to_pixmap(arr)
            if pm is None:
                continue
            cache[key] = pm
            cache.move_to_end(key)
            row = rows.get(lut_id)
            if row is not None:
                row.set_preview(pm)
        while len(cache) > _LUT_THUMB_CACHE_MAX:
            cache.popitem(last=False)

    def _apply_xmp_preset_named(self, name: str) -> None:
        """One-shot: load managed XMP look onto this image and persist."""
        if not name:
            return
        try:
            from raw_xmp_presets import merge_preset

            merged, keeps_masks = merge_preset(self.get_adjustments(), name)
        except Exception as exc:
            print(f"[XMP_PRESET] apply failed: {name}: {exc}")
            return
        if not keeps_masks:
            self.xmp_preset_applied.emit()
        with self.gliding():
            self.set_adjustments(merged)
        self._xmp_applied_adj = self.get_adjustments()
        # set_adjustments clears the ephemeral xmp highlight; restore selection
        # on the *new* list items after the rebuild.
        self._xmp_highlight_name = name
        self._refresh_looks_list(
            select_lut=getattr(self, "_lut_active_name", "") or None
        )
        self.editing_finished.emit(self.get_adjustments())

    def _build_grade_regions(self, sect) -> None:
        """Region buttons; the slider loop fills one page of sliders each."""
        row = QHBoxLayout()
        row.setSpacing(0)
        self._grade_btns: Dict[str, QPushButton] = {}
        self._grade_pages: Dict[str, QWidget] = {}
        self._grade_layouts: Dict[str, QVBoxLayout] = {}
        for rid, label, *keys in GRADE_REGIONS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background: #272219; color: #96897A;"
                " border: 1px solid #404040; padding: 4px 2px; font-size: 11px; }"
                "QPushButton:checked { background: #404040; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _c=False, r=rid: self._show_grade_region(r))
            row.addWidget(btn, 1)
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            self._grade_btns[rid], self._grade_pages[rid] = btn, page
            for key in keys:
                self._grade_layouts[key] = lay
        sect.add_layout(row)
        for page in self._grade_pages.values():
            sect.add_widget(page)
        self._show_grade_region("shadow")

    def _show_grade_region(self, region: str) -> None:
        for rid, btn in self._grade_btns.items():
            btn.setChecked(rid == region)
            self._grade_pages[rid].setVisible(rid == region)

    def set_point_color_picker_active(self, active: bool) -> None:
        self._point_color.set_picker_active(active)

    def add_point_color_sample(self, sample: dict) -> bool:
        return self._point_color.add_sample(sample)

    def _build_hsl_section(self, layout: QVBoxLayout) -> None:
        color_row = QHBoxLayout()
        color_row.setSpacing(6)
        color_lbl = QLabel("Color")
        color_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        color_lbl.setFixedWidth(_ROW_LABEL_W)
        color_row.addWidget(color_lbl)
        self._hsl_color_combo = QComboBox()
        self._hsl_color_combo.setStyleSheet(_adjust_combo_stylesheet())
        self._hsl_color_combo.addItems(list(HSL_COLOR_NAMES))
        self._hsl_color_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hsl_color_combo.currentIndexChanged.connect(self._on_hsl_color_changed)
        color_row.addWidget(self._hsl_color_combo, 1)
        layout.addLayout(color_row)

        self._hsl_sliders: Dict[str, QSlider] = {}
        self._hsl_value_labels: Dict[str, QLabel] = {}
        for channel, label in (("Hue", "Hue"), ("Saturation", "Sat"), ("Luminance", "Lum")):
            row = SliderRow()
            row.setSpacing(6)
            name_lbl = QLabel(label)
            name_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
            name_lbl.setFixedWidth(_ROW_LABEL_W)
            row.addWidget(name_lbl)
            slider = AdjustSlider(Qt.Orientation.Horizontal)
            slider.setTracking(True)
            slider.setRange(-100, 100)
            slider.sliderMoved.connect(
                lambda _v, ch=channel: self._update_hsl_label(ch)
            )
            slider.valueChanged.connect(
                lambda _v, ch=channel: self._on_hsl_slider_changed(ch)
            )
            slider.sliderReleased.connect(self._on_slider_released)
            row.addWidget(slider, 1)
            val_lbl = AdjustValueLabel()
            val_lbl.setProperty("class", "adjust_slider_value")
            val_lbl.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
            val_lbl.setFixedWidth(52)
            val_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setToolTip("Click to reset")
            val_lbl.clicked.connect(lambda ch=channel: self._reset_hsl_channel(ch))
            _wire_reset(slider, name_lbl, lambda ch=channel: self._reset_hsl_channel(ch))
            row.addWidget(val_lbl)
            layout.addLayout(row)
            self._hsl_sliders[channel] = slider
            self._hsl_value_labels[channel] = val_lbl

    def _hsl_color_name(self) -> str:
        combo = getattr(self, "_hsl_color_combo", None)
        if combo is None:
            return HSL_COLOR_NAMES[0]
        return combo.currentText()

    def _hsl_key(self, channel: str, color: str | None = None) -> str:
        c = color or self._hsl_color_name()
        return f"{channel}Adjustment{c}"

    def _load_hsl_sliders_from_adj(self, adj: Dict[str, float], color: str | None = None) -> None:
        c = color or self._hsl_color_name()
        for channel in ("Hue", "Saturation", "Luminance"):
            slider = self._hsl_sliders.get(channel)
            val_lbl = self._hsl_value_labels.get(channel)
            if slider is None:
                continue
            val = float(adj.get(self._hsl_key(channel, c), 0.0))
            slider.setValue(int(round(val)))
            if val_lbl is not None:
                val_lbl.setText(f"{int(round(val)):+.0f}")

    def _flush_hsl_cache_from_sliders(self, color: str | None = None) -> None:
        if not hasattr(self, "_hsl_sliders"):
            return
        c = color or getattr(self, "_current_hsl_color", self._hsl_color_name())
        for channel in ("Hue", "Saturation", "Luminance"):
            slider = self._hsl_sliders.get(channel)
            if slider is None:
                continue
            self._hsl_cache[self._hsl_key(channel, c)] = float(slider.value())

    def _on_hsl_color_changed(self, _index: int) -> None:
        if self._block_emit:
            return
        prev_color = getattr(self, "_current_hsl_color", HSL_COLOR_NAMES[0])
        self._flush_hsl_cache_from_sliders(prev_color)
        
        new_color = self._hsl_color_name()
        self._current_hsl_color = new_color
        
        self._block_emit = True
        try:
            self._load_hsl_sliders_from_adj(self._hsl_cache, new_color)
        finally:
            self._block_emit = False

    def _update_hsl_label(self, channel: str) -> None:
        slider = self._hsl_sliders.get(channel)
        val_lbl = self._hsl_value_labels.get(channel)
        if slider is None or val_lbl is None:
            return
        val_lbl.setText(f"{slider.value():+.0f}")

    def _on_hsl_slider_changed(self, channel: str) -> None:
        if self._block_emit:
            return
        self._update_hsl_label(channel)
        self._schedule_live_preview()

    def _reset_hsl_channel(self, channel: str) -> None:
        slider = self._hsl_sliders.get(channel)
        val_lbl = self._hsl_value_labels.get(channel)
        if slider is not None:
            slider.setValue(0)
        if val_lbl is not None:
            val_lbl.setText("+0")
        self._emit_preview_and_save()

    def set_adjustments(self, adj: Dict[str, float]) -> None:
        self.end_look_hover()
        # Cancel any pending preview/settle timers from the previous photo so
        # they cannot fire editing_finished and dirty the newly opened photo.
        if hasattr(self, "_preview_timer") and self._preview_timer is not None:
            self._preview_timer.stop()
        settle = getattr(self, "_slider_settle_timer", None)
        if settle is not None:
            settle.stop()
        self._mask_user_hidden = False
        self.disarm_dodge_burn()
        from raw_dodge_burn import MASK_KEY as _db_mask_key

        self.set_dodge_burn_mask_present(bool(str((adj or {}).get(_db_mask_key, "") or "")))
        try:
            from raw_spot_heal import MASK_KEY as _heal_mask_key

            self.set_spot_heal_mask_present(
                bool(str((adj or {}).get(_heal_mask_key, "") or ""))
            )
        except Exception:
            pass
        self._block_emit = True
        try:
            merged = dict(DEFAULT_ADJUSTMENTS)
            merged.update(adj or {})
            self._as_shot_temperature = float(
                merged.get(AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS["Temperature"])
            )
            temp_slider = getattr(self, "_temperature_slider", None)
            if temp_slider is not None:
                temp_slider.set_center_value(self._as_shot_temperature)
            self._favorites.set_center("Temperature", self._as_shot_temperature)
            for spec in SLIDER_SPECS:
                slider = self._sliders.get(spec.key)
                val_lbl = self._value_labels.get(spec.key)
                if slider is None:
                    continue
                value = float(merged.get(spec.key, spec.default_value))
                slider.setValue(spec.value_to_slider(value))
                if val_lbl is not None:
                    val_lbl.setText(spec.format_value(value))
            self._set_lens_correction_checked(
                float(merged.get("LensCorrectionEnabled", 0.0)) > 0.5
            )
            self._set_camera_match_checked(float(merged.get("CameraMatch", 1.0)) > 0.5)
            if self._tone_curve_row is not None:
                for name, key in _CHANNEL_CURVE_KEYS_BY_NAME.items():
                    self._channel_curve_cache[name] = str(merged.get(key, "") or "")
                self._current_curve_channel = "RGB"
                for chan, btn in self._channel_btns.items():
                    btn.setChecked(chan == "RGB")
                self._tone_curve_row.load_serial(self._channel_curve_cache["RGB"])
            for key in self._hsl_cache:
                self._hsl_cache[key] = float(merged.get(key, 0.0))
            if hasattr(self, "_hsl_sliders"):
                self._current_hsl_color = self._hsl_color_name()
                self._load_hsl_sliders_from_adj(self._hsl_cache)
            self._point_color.load(merged)
            self.set_recovery_baseline(
                float(merged.get(RECOVERY_BASELINE_KEY, 0.0)) > 0.5
            )
            nr_amount = float(merged.get("ColorNoiseReduction", 0.0))
            if nr_amount > 0.0:
                method_idx = int(float(merged.get("DenoiseMethod", 0.0)))
                combo_idx = method_idx + 1
            else:
                combo_idx = 0
            if hasattr(self, "_denoise_method_combo"):
                self._denoise_method_combo.blockSignals(True)
                self._denoise_method_combo.setCurrentIndex(min(2, max(0, combo_idx)))
                self._denoise_method_combo.blockSignals(False)
            if hasattr(self, "_chroma_nr_amount_slider"):
                amt = int(round(nr_amount)) if nr_amount > 0.0 else int(CHROMA_NR_ON_VALUE)
                amt = max(1, min(100, amt))
                self._chroma_nr_amount_slider.blockSignals(True)
                self._chroma_nr_amount_slider.setValue(amt)
                self._chroma_nr_amount_slider.blockSignals(False)
                if hasattr(self, "_chroma_nr_amount_value"):
                    self._chroma_nr_amount_value.setText(str(amt))
                self._sync_chroma_nr_amount_row_visible()
            if hasattr(self, "_db_mask_strength_slider"):
                stops = float(merged.get(DB_STRENGTH_KEY, DB_DEFAULT_STRENGTH) or DB_DEFAULT_STRENGTH)
                stops = max(0.5, min(3.0, stops))
                self._db_mask_strength_slider.blockSignals(True)
                self._db_mask_strength_slider.setValue(int(round(stops * 20.0)))
                self._db_mask_strength_slider.blockSignals(False)
                if hasattr(self, "_db_mask_strength_value"):
                    self._db_mask_strength_value.setText(f"{stops:.2f}")
            ratio = float(merged.get("AnamorphicRatio", 1.0) or 1.0)
            self._anamorphic_ratio = ratio
            self._sync_anamorphic_buttons(ratio)
            self._set_film_negative(merged)
            self._sync_wb_preset_combo(float(merged.get("Temperature", self._as_shot_temperature)))
            # Refresh "As Shot" label with the file's Kelvin when known.
            combo = getattr(self, "_wb_preset_combo", None)
            if combo is not None:
                for i in range(combo.count()):
                    if combo.itemData(i) is None:
                        english = f"As Shot ({int(round(self._as_shot_temperature))}K)"
                        combo.setItemText(i, english)
                        en_items = combo.property("_i18n_en_combo_items")
                        if isinstance(en_items, list) and i < len(en_items):
                            en_items = list(en_items)
                            en_items[i] = english
                            combo.setProperty("_i18n_en_combo_items", en_items)
                        combo.setItemText(i, _ui_tr(english))
                        break
            self._crop_insets = (
                float(merged.get("CropLeft", 0.0) or 0.0),
                float(merged.get("CropRight", 0.0) or 0.0),
                float(merged.get("CropTop", 0.0) or 0.0),
                float(merged.get("CropBottom", 0.0) or 0.0),
            )
            from raw_lut import (
                LUT_AMOUNT_KEY,
                LUT_NAME_KEY,
                LUT_SPACE_KEY,
                LUT_SPACE_REC709,
                lut_working_space,
            )

            self._lut_active_name = str(merged.get(LUT_NAME_KEY, "") or "").strip()
            amt = int(round(float(merged.get(LUT_AMOUNT_KEY, 0.0) or 0.0)))
            if self._lut_active_name and amt < 1:
                amt = 100
            if hasattr(self, "_lut_amount_slider"):
                self._lut_amount_slider.setValue(max(0, min(100, amt)))
            self._sync_lut_amount_enabled()
            space = lut_working_space(merged)
            combo = getattr(self, "_lut_space_combo", None)
            if combo is not None:
                idx = combo.findData(space)
                if idx < 0:
                    idx = combo.findData(LUT_SPACE_REC709)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
            # Loading adjustments from an image is not an "active xmp preset"
            # click — drop the ephemeral highlight so a prior Looks selection
            # does not stick across files. (Apply path restores highlight after.)
            self._xmp_highlight_name = ""
            self._refresh_looks_list(select_lut=self._lut_active_name or None)
        finally:
            self._block_emit = False
        self.cancel_upright()

    def _set_nr_checked(self, on: bool) -> None:
        btn = getattr(self, "_nr_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        btn.setChecked(bool(on))
        _set_tr_text(btn, "On" if on else "Off")
        btn.blockSignals(False)

    def _set_lens_correction_checked(self, on: bool) -> None:
        btn = getattr(self, "_lens_correction_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        btn.setChecked(bool(on))
        _set_tr_text(btn, "On" if on else "Off")
        btn.blockSignals(False)
        
        lbl = getattr(self, "_lens_profile_lbl", None)
        if lbl is not None:
            name = lbl.text()
            for suffix in (" (Applied)", f" ({_ui_tr('Applied')})"):
                if name.endswith(suffix):
                    name = name[: -len(suffix)]
                    break
            name = name.strip()
            if name:
                if on:
                    _set_tr_text(lbl, f"{name} (Applied)")
                    lbl.setStyleSheet(f"color: {theme.EMBER}; font-size: 11px; font-weight: 500;")
                else:
                    lbl.setText(name)
                    lbl.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")

    def set_lens_correction_available(self, available: bool, profile_name: str = "") -> None:
        """Show/hide the toggle and display the matched lens profile name."""
        row = getattr(self, "_lens_correction_row_widget", None)
        if row is not None:
            row.setVisible(bool(available))
        lbl = getattr(self, "_lens_profile_lbl", None)
        if lbl is not None:
            lbl.setText(profile_name if available else "")
        if not available:
            self._set_lens_correction_checked(False)
        else:
            btn = getattr(self, "_lens_correction_btn", None)
            self._set_lens_correction_checked(btn is not None and btn.isChecked())

    def set_camera_profile_active(
        self, label: str = "", make: str = "", model: str = "", iso: int | None = None
    ) -> None:
        """Show which saved calibration profile is auto-applied to this image.

        Pass an empty ``label`` to hide the banner. ``make``/``model``/``iso``
        identify the registry entry the Remove button deletes.
        """
        self._camera_profile_key = (make, model, iso)
        row = getattr(self, "_camera_profile_row", None)
        lbl = getattr(self, "_camera_profile_lbl", None)
        if lbl is not None:
            lbl.setText(_msg(f"Camera profile applied — {label}" if label else ""))
        if row is not None:
            row.setVisible(bool(label))

    def _on_camera_profile_remove_clicked(self) -> None:
        make, model, iso = getattr(self, "_camera_profile_key", ("", "", None))
        if not (make or model):
            return
        from PyQt6.QtWidgets import QDialog

        try:
            from rawviewer_app.widgets import CustomConfirmDialog
        except ModuleNotFoundError:
            from widgets import CustomConfirmDialog

        iso_bit = f" (ISO {iso})" if iso else ""
        dlg = CustomConfirmDialog(
            self,
            title="Remove Camera Profile",
            message=f"Remove the saved calibration profile for {make} {model}{iso_bit}?",
            informative_text=(
                "Images from this camera will go back to the LibRaw baseline "
                "colour. Edits already saved to an XMP sidecar are not affected."
            ),
            confirm_label="Remove",
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        try:
            from color_calibration import delete_camera_profile

            # Drop the ISO-specific entry first; fall back to the general one
            # so a profile saved without an ISO is still removable from a shot
            # that happens to carry one.
            removed = delete_camera_profile(make, model, iso=iso)
            if not removed and iso is not None:
                removed = delete_camera_profile(make, model, iso=None)
        except Exception:
            removed = False

        if removed:
            self.set_camera_profile_active("")
            self.camera_profile_removed.emit()

    def _set_camera_match_checked(self, on: bool) -> None:
        btn = getattr(self, "_camera_match_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        btn.setChecked(bool(on))
        _set_tr_text(btn, "On" if on else "Off")
        btn.blockSignals(False)

    def _on_camera_match_toggled(self, checked: bool) -> None:
        self._set_camera_match_checked(checked)
        if self._block_emit:
            return
        self.editing_finished.emit(self.get_adjustments())

    def _on_lens_correction_toggled(self, checked: bool) -> None:
        if self._block_emit:
            return
        self._set_lens_correction_checked(checked)
        self.lens_correction_toggled.emit(bool(checked))
        self.editing_finished.emit(self.get_adjustments())

    # Indexed by page: 0 = Global, 1 = Masks. Both stay quiet: the line
    # only says how to close. The keys each page uses (P / X / I / M on
    # Masks) are in the hover tooltip and the shortcut sheet; spelled out in
    # the header they read as a second title on every visit.
    _HEADER_HINTS = (
        "E closes",
        "E closes",
    )

    _HEADER_HINT_TIPS = (
        "While Adjust is open:\n"
        "• E or Esc closes the editor (restores browse RAW/JPEG mode)",
        "While the Masks page is open:\n"
        "• E or Esc closes the editor (Esc first puts an armed brush away)\n"
        "• P arms Add on the selected mask (creates one if needed); press P "
        "again to put the brush away. Sweep or drag on the photo to paint\n"
        "• X arms Erase the same way — press again to put it away\n"
        "• Click Add / Erase to arm or disarm without a key\n"
        "• M shows or hides the coloured overlay of what is masked\n"
        "• Delete removes the selected mask\n"
        "• With a brush armed, two-finger scroll changes Brush Size "
        "(horizontal scroll changes Flow; Ctrl+scroll still zooms)\n"
        "• To start a SEPARATE mask rather than adding to this one, "
        "use Create new mask → Brush",
    )

    def _on_panel_tab_changed(self, index: int) -> None:
        """Show the selected top-level page.

        Indices: 0 = Global, 1 = Masks, 2 = Looks, 3 = Local (shown second).
        """
        masks = index == 1
        looks = index == 2
        local = index == 3
        prev = getattr(self, "_panel_tab_prev", 0)
        self._panel_tab_prev = index
        if prev == 3 and index in (0, 2) and self.dodge_burn_mode() is not None:
            # Leaving Local for sliders or looks puts the brush down, so a
            # click on the photo there is not a dodge stroke you cannot see
            # the controls for.
            self.disarm_dodge_burn()
        self.end_look_hover()
        self._tab_page_global.setVisible(index == 0)
        self._tab_page_masks.setVisible(masks)
        local_page = getattr(self, "_tab_page_local", None)
        if local_page is not None:
            local_page.setVisible(local)
        if local:
            self.sect_local.set_expanded(True)
        looks_page = getattr(self, "_tab_page_looks", None)
        if looks_page is not None:
            looks_page.setVisible(looks)
        if looks:
            self.sect_lut.set_expanded(True)
            # Column count follows the panel width, which is only known now.
            QTimer.singleShot(0, self._fit_looks_grid_height)

        # The histogram is pinned outside the pages, so page visibility does
        # not carry it. It reads the global render: shown where you judge the
        # whole photo (Global, Looks), not beside brushes (Local) or masks.
        sect_hist = getattr(self, "sect_histogram", None)
        if sect_hist is not None and self.histogram_widget is not None:
            sect_hist.setVisible(index in (0, 2))

        hint = getattr(self, "_header_hint", None)
        if hint is not None:
            page = 1 if masks else 0
            hint.setText(self._HEADER_HINTS[page])
            _set_tr_tip(hint, self._HEADER_HINT_TIPS[page])

        # Copy/Paste carry the GLOBAL edit and nothing else: they work off
        # get_adjustments(), which never contains masks (main.py injects the
        # live stack separately, and dodge/burn never passes through it at
        # all). On the Masks page they are two buttons that look like they
        # would copy the mask you are working on and silently do not.
        for name in ("_copy_btn", "_paste_btn"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setVisible(not masks)

        # Leaving a page puts its overlay away. The coloured tint answers
        # "where does this apply", which is a question you are only asking
        # while you are on the page that applies it -- carried onto the other
        # page it just sits over the photo obscuring the change you switched
        # over to judge. Turned off both ways, so Global's dodge/burn mask
        # does not follow you into Masks either.
        self._set_mask_overlay_visible(False)
        if not masks:
            mw = self.window()
            on_left = getattr(mw, "_on_masks_page_left", None)
            if callable(on_left):
                on_left()

        # One page, one brush system. Leaving Masks with Paint still armed
        # left the blank brush cursor and stroke routing on Global; arriving
        # with Dodge/Burn still armed does the same the other way.
        if masks:
            self.disarm_dodge_burn()
        else:
            self.disarm_mask_layer_tools()
            try:
                from raw_ai_masks import release_mask_runtime

                release_mask_runtime(sessions=True)
            except Exception:
                pass

        # Crop's edge handles sit on the photo boundary. Leaving Crop armed
        # while switching to Masks makes every edge drag look like the image
        # is resizing instead of painting a mask. The Crop controls are on
        # Global anyway, so put it away on arrival.
        if masks:
            crop_btn = getattr(self, "_crop_btn", None)
            if crop_btn is not None and crop_btn.isChecked():
                crop_btn.setChecked(False)  # emits crop_mode_changed(False)

        # The Masks page holds one section, so a user who had collapsed it
        # while it lived at the bottom of Global would land on a page that
        # looks broken. Opening it on arrival costs nothing -- there is
        # nothing else on the page to scroll past.
        if masks:
            self.sect_masks.set_expanded(True)

        # Each page has its own natural scroll extent; carrying the other
        # page's offset over lands mid-content for no reason.
        scroll = getattr(self, "_scroll_area", None)
        if scroll is not None:
            scroll.verticalScrollBar().setValue(0)

    def masks_page_has_selection(self) -> bool:
        """True when the Masks page is showing AND a mask row is selected.

        The host asks this to decide what Delete means. Both halves matter:
        on the Masks page with nothing selected there is no mask to delete,
        and a mask selected while some other page is forward is not what the
        user is looking at.
        """
        tabs = getattr(self, "_panel_tabs", None)
        if tabs is None or tabs.current() != 1:
            return False
        return self.active_mask_index() is not None

    def panel_tab(self) -> int:
        """Current page index: 0 Global, 1 Masks, 2 Looks, 3 Local."""
        tabs = getattr(self, "_panel_tabs", None)
        try:
            return int(tabs.current()) if tabs is not None else 0
        except Exception:
            return 0

    def show_local_tab(self) -> None:
        tabs = getattr(self, "_panel_tabs", None)
        if tabs is not None:
            tabs.set_current(3)

    def show_masks_tab(self) -> None:
        """Bring the Masks page forward (used when a mask action starts)."""
        tabs = getattr(self, "_panel_tabs", None)
        if tabs is not None:
            tabs.set_current(1)

    def _on_copy_settings_clicked(self) -> None:
        """Snapshot this image's edit settings into the session clipboard.

        Which settings: the groups chosen last in the Copy dialog, by default
        everything except crop and transform. Dodge/burn masks never pass
        through get_adjustments at all, so local paint stays per-image the
        way Lightroom's default paste does.
        """
        set_edit_settings_clipboard(self.get_adjustments())
        self._paste_btn.setEnabled(True)

    def choose_settings_to_copy(self) -> bool:
        """Pick the groups to copy (Shift+Ctrl/Cmd+C, or right-click Copy)."""
        from edit_settings import modified_groups
        from rawviewer_ui.copy_settings_dialog import CopySettingsDialog

        adj = self.get_adjustments()
        dlg = CopySettingsDialog(
            self.window(), groups=copy_groups(), modified=modified_groups(adj)
        )
        if not dlg.exec():
            return False
        set_edit_settings_clipboard(adj, dlg.selected_groups())
        self._paste_btn.setEnabled(True)
        return True

    def sync_paste_enabled(self) -> None:
        self._paste_btn.setEnabled(_edit_settings_clipboard() is not None)

    def _reset_chroma_nr_amount(self) -> None:
        default_val = int(CHROMA_NR_ON_VALUE)
        if hasattr(self, "_chroma_nr_amount_slider") and self._chroma_nr_amount_slider.value() != default_val:
            self._chroma_nr_amount_slider.setValue(default_val)
            self._emit_preview_and_save()

    def _reset_lut_amount(self) -> None:
        if self._lut_amount_slider.value() != 100:
            self._lut_amount_slider.setValue(100)
            self._emit_preview_and_save()

    def _reset_db_mask_strength(self) -> None:
        if hasattr(self, "_db_mask_strength_slider") and self._db_mask_strength_slider.isEnabled():
            default_val = int(round(DB_DEFAULT_STRENGTH * 20.0))
            if self._db_mask_strength_slider.value() != default_val:
                self._db_mask_strength_slider.setValue(default_val)
                self._emit_preview_and_save()

    def _on_paste_settings_clicked(self) -> None:
        """Apply the copied settings to the current image and persist them."""
        clip = _edit_settings_clipboard()
        if not clip:
            return
        cur = self.get_adjustments()
        prev_lens = float(cur.get("LensCorrectionEnabled", 0.0) or 0.0) > 0.5
        from edit_settings import merge_settings

        merged = merge_settings(cur, clip)
        with self.gliding():
            self.set_adjustments(merged)
        after = self.get_adjustments()
        new_lens = float(after.get("LensCorrectionEnabled", 0.0) or 0.0) > 0.5
        if new_lens != prev_lens:
            self.lens_correction_toggled.emit(new_lens)
        # Same path as a slider-release: full-quality preview + XMP write.
        self.editing_finished.emit(after)

    def get_adjustments(self) -> Dict[str, float]:
        out = dict(DEFAULT_ADJUSTMENTS)
        out[AS_SHOT_TEMP_KEY] = float(
            getattr(self, "_as_shot_temperature", DEFAULT_ADJUSTMENTS["Temperature"])
        )
        for spec in SLIDER_SPECS:
            slider = self._sliders.get(spec.key)
            if slider is None:
                continue
            out[spec.key] = spec.slider_to_value(slider.value())
        if hasattr(self, "_denoise_method_combo"):
            idx = self._denoise_method_combo.currentIndex()
            out["DenoiseMethod"] = float(max(0, idx - 1))
            if idx > 0:
                if hasattr(self, "_chroma_nr_amount_slider"):
                    out["ColorNoiseReduction"] = float(self._chroma_nr_amount_slider.value())
                else:
                    out["ColorNoiseReduction"] = CHROMA_NR_ON_VALUE
            else:
                out["ColorNoiseReduction"] = 0.0
        else:
            out["ColorNoiseReduction"] = 0.0
        if hasattr(self, "_db_mask_strength_slider"):
            # Heal mode forces the Effect Strength slider to max for display
            # only — persist the pre-Heal dodge/burn value so Heal strokes
            # do not rewrite DodgeBurnStrength.
            saved = getattr(self, "_db_mask_strength_saved_for_heal", None)
            if self.dodge_burn_mode() == "heal" and saved is not None:
                out[DB_STRENGTH_KEY] = float(saved) / 20.0
            else:
                out[DB_STRENGTH_KEY] = (
                    float(self._db_mask_strength_slider.value()) / 20.0
                )
        else:
            out[DB_STRENGTH_KEY] = float(DB_DEFAULT_STRENGTH)
        lens_btn = getattr(self, "_lens_correction_btn", None)
        out["LensCorrectionEnabled"] = (
            1.0 if lens_btn is not None and lens_btn.isChecked() else 0.0
        )
        cm_btn = getattr(self, "_camera_match_btn", None)
        out["CameraMatch"] = 1.0 if cm_btn is None or cm_btn.isChecked() else 0.0
        preview_ai = getattr(self, "_preview_ai_denoise", None)
        out["_preview_ai_denoise"] = (
            1.0 if preview_ai is not None and preview_ai.isChecked() else 0.0
        )
        out["AnamorphicRatio"] = float(getattr(self, "_anamorphic_ratio", 1.0) or 1.0)
        out.update(self._film_negative)
        if self._tone_curve_row is not None:
            self._channel_curve_cache[self._current_curve_channel] = (
                self._tone_curve_row.serialized_points()
            )
            for name, key in _CHANNEL_CURVE_KEYS_BY_NAME.items():
                serial = str(self._channel_curve_cache.get(name, "") or "").strip()
                # serialize_tone_curve_points already returns "" for identity;
                # still skip any leftover "0,0;255,255" so Reset clears XMP.
                if not serial:
                    continue
                from raw_adjustments import tone_curve_serial_is_active

                if tone_curve_serial_is_active(serial):
                    out[key] = serial
        if hasattr(self, "_hsl_sliders"):
            self._flush_hsl_cache_from_sliders()
            for key, val in self._hsl_cache.items():
                out[key] = float(val)
        out.update(self._point_color.values())
        if self._recovery_baseline:
            out[RECOVERY_BASELINE_KEY] = 1.0
        l, r, t, b = self.get_crop_insets()
        out["CropLeft"] = float(l)
        out["CropRight"] = float(r)
        out["CropTop"] = float(t)
        out["CropBottom"] = float(b)
        from raw_lut import LUT_AMOUNT_KEY, LUT_NAME_KEY, LUT_SPACE_KEY, LUT_SPACE_REC709

        name = str(getattr(self, "_lut_active_name", "") or "").strip()
        amt = float(getattr(self, "_lut_amount_slider", None).value()) if hasattr(self, "_lut_amount_slider") else 0.0
        combo = getattr(self, "_lut_space_combo", None)
        space = LUT_SPACE_REC709
        if combo is not None:
            data = combo.currentData()
            if data:
                space = str(data)
        if name and amt > 0:
            out[LUT_NAME_KEY] = name
            out[LUT_AMOUNT_KEY] = amt
            out[LUT_SPACE_KEY] = space
        else:
            # Explicit empty name so XMP merge drops CreativeLUTName and
            # the preview stage key invalidates (toggle-off / amount 0).
            out[LUT_NAME_KEY] = ""
            out[LUT_AMOUNT_KEY] = 0.0
            out[LUT_SPACE_KEY] = space
        return out

    def _on_dodge_burn_toggled(self, btn: QPushButton, checked: bool) -> None:
        if self._block_emit:
            return
        others = [
            b
            for b in (
                self._dodge_btn,
                self._burn_btn,
                self._erase_btn,
                getattr(self, "_heal_btn", None),
            )
            if b is not None and b is not btn
        ]
        if checked:
            self._block_emit = True
            try:
                for other in others:
                    if other.isChecked():
                        other.setChecked(False)
            finally:
                self._block_emit = False
            # Mask brushes share the same stroke pipeline -- only one armed.
            if getattr(self, "_mask_paint_btn", None) is not None and self.mask_layer_mode() is not None:
                self.disarm_mask_layer_tools()
        mode = self.dodge_burn_mode()
        self._sync_dodge_burn_mask_button_enabled(mode is not None, force_show=(mode == "erase"))
        self._sync_local_controls_for_mode(mode)
        self.dodge_burn_mode_changed.emit(mode)

    def _sync_dodge_burn_mask_button_enabled(self, armed: bool, force_show: bool = False) -> None:
        """Mask overlay is always togglable; arming merely turns it on for you.

        It used to be disabled unless a tool was armed or a painted mask
        already held data. That made the one control for "show me what is
        masked" unavailable exactly when someone wanted to find out whether
        anything was masked -- and now that releasing a hotkey disarms, it
        would grey out the instant a stroke finished. Viewing is not editing;
        it needs no armed tool.

        Arming still checks it by default so paint coverage shows immediately
        (which matters most for Heal), unless the user has hidden it. Arming
        Erase always shows the overlay (`force_show=True`) so you never erase
        blind.
        """
        btn = getattr(self, "_db_show_mask_btn", None)
        if btn is None:
            return
        btn.setEnabled(True)
        # setChecked below fires the button's own `toggled` signal, which
        # _on_mask_btn_toggled already forwards to dodgeBurnMaskToggled --
        # no need (and no longer any need) to emit it again here.
        if armed and not btn.isChecked() and (force_show or not self._mask_user_hidden):
            self._block_emit = True
            try:
                btn.setChecked(True)
            finally:
                self._block_emit = False

    def _sync_local_controls_for_mode(self, mode: str | None) -> None:
        """Heal only uses Size/Flow — Effect Strength is dodge/burn stops.

        While Heal is armed the Effect Strength row is grayed out and forced
        to maximum (visual cue that heal always runs full-strength). The
        previous dodge/burn stops value is restored when leaving Heal so
        only Dodge/Burn honor that slider.
        """
        heal = mode == "heal"
        row = getattr(self, "_db_mask_strength_row", None)
        slider = getattr(self, "_db_mask_strength_slider", None)
        val_lbl = getattr(self, "_db_mask_strength_value", None)
        if row is not None:
            row.setEnabled(not heal)
        if slider is not None:
            if heal:
                if getattr(self, "_db_mask_strength_saved_for_heal", None) is None:
                    self._db_mask_strength_saved_for_heal = int(slider.value())
                max_v = int(slider.maximum())
                if slider.value() != max_v:
                    slider.blockSignals(True)
                    slider.setValue(max_v)
                    slider.blockSignals(False)
                stops = float(max_v) / 20.0
                if val_lbl is not None:
                    val_lbl.setText(f"{stops:.2f}")
                tip = (
                    "Heal always inpaints at full strength — only Brush Size "
                    "and Brush Flow apply. Effect Strength is for Dodge/Burn."
                )
            else:
                saved = getattr(self, "_db_mask_strength_saved_for_heal", None)
                if saved is not None:
                    self._db_mask_strength_saved_for_heal = None
                    slider.blockSignals(True)
                    slider.setValue(int(saved))
                    slider.blockSignals(False)
                    stops = float(saved) / 20.0
                    if val_lbl is not None:
                        val_lbl.setText(f"{stops:.2f}")
                tip = (
                    "How many stops of exposure the painted dodge/burn mask "
                    "applies at full strength.\n"
                    "Not used by Heal (inpaint always runs at full strength)."
                )
            slider.setToolTip(tip)
        edge = getattr(self, "_db_edge_btn", None)
        if edge is not None:
            edge.setEnabled(not heal)

    def dodge_burn_mode(self) -> str | None:
        if self._dodge_btn.isChecked():
            return "dodge"
        if self._burn_btn.isChecked():
            return "burn"
        if getattr(self, "_erase_btn", None) is not None and self._erase_btn.isChecked():
            return "erase"
        if getattr(self, "_heal_btn", None) is not None and self._heal_btn.isChecked():
            return "heal"
        return None

    def set_dodge_burn_mode(self, mode: str | None, toggle: bool = True) -> None:
        """Arm Dodge/Burn/Eraser/Heal from a shortcut (D/B/X/H) or disarm.

        ``toggle=False`` force-selects ``mode`` without the "same key again
        turns it off" behaviour -- used by hold-to-paint, where a held key must
        always arm its own tool (releasing, not re-pressing, is what stops it).
        """
        want = (mode or "").strip().lower()
        if want in ("eraser", "erase"):
            want = "erase"
        if want not in ("dodge", "burn", "erase", "heal", ""):
            return
        dodge_on = want == "dodge"
        burn_on = want == "burn"
        erase_on = want == "erase"
        heal_on = want == "heal"
        erase_btn = getattr(self, "_erase_btn", None)
        heal_btn = getattr(self, "_heal_btn", None)
        cur_dodge = self._dodge_btn.isChecked()
        cur_burn = self._burn_btn.isChecked()
        cur_erase = bool(erase_btn is not None and erase_btn.isChecked())
        cur_heal = bool(heal_btn is not None and heal_btn.isChecked())
        if (
            cur_dodge == dodge_on
            and cur_burn == burn_on
            and cur_erase == erase_on
            and cur_heal == heal_on
        ):
            # Same mode again → toggle off (unless the caller force-selects).
            if want and toggle:
                dodge_on = burn_on = erase_on = heal_on = False
        self._block_emit = True
        try:
            self._dodge_btn.setChecked(dodge_on)
            self._burn_btn.setChecked(burn_on)
            if erase_btn is not None:
                erase_btn.setChecked(erase_on)
            if heal_btn is not None:
                heal_btn.setChecked(heal_on)
        finally:
            self._block_emit = False
        armed = dodge_on or burn_on or erase_on or heal_on
        if armed:
            # A brush picked up by key from Global or Looks: bring its size /
            # flow / strength controls forward. Masks keeps its own rules.
            # Before the overlay sync below -- changing page puts the old
            # page's overlay away, which would undo the one this brush shows.
            tabs = getattr(self, "_panel_tabs", None)
            if tabs is not None and tabs.current() in (0, 2):
                tabs.set_current(3)
        if armed and getattr(self, "_mask_paint_btn", None) is not None:
            # Only one brush system may hold the shared stroke pipeline --
            # this path (hotkeys D/B/X/H) bypasses _on_dodge_burn_toggled's
            # own disarm via _block_emit, so it must disarm mask tools here.
            if self.mask_layer_mode() is not None:
                self.disarm_mask_layer_tools()
        self._sync_dodge_burn_mask_button_enabled(armed, force_show=erase_on)
        if dodge_on:
            out = "dodge"
        elif burn_on:
            out = "burn"
        elif erase_on:
            out = "erase"
        elif heal_on:
            out = "heal"
        else:
            out = None
        self._sync_local_controls_for_mode(out)
        self.dodge_burn_mode_changed.emit(out)

    def disarm_dodge_burn(self) -> None:
        """Uncheck brush tool buttons (e.g. on file switch / crop)."""
        was_armed = self.dodge_burn_mode() is not None
        self._block_emit = True
        try:
            self._dodge_btn.setChecked(False)
            self._burn_btn.setChecked(False)
            erase_btn = getattr(self, "_erase_btn", None)
            if erase_btn is not None:
                erase_btn.setChecked(False)
            heal_btn = getattr(self, "_heal_btn", None)
            if heal_btn is not None:
                heal_btn.setChecked(False)
        finally:
            self._block_emit = False
        self._sync_dodge_burn_mask_button_enabled(False)
        self._sync_local_controls_for_mode(None)
        if was_armed:
            self.dodge_burn_mode_changed.emit(None)

    def dodge_burn_brush_radius(self) -> float:
        return float(self._db_size_slider.value())

    def nudge_dodge_burn_brush_size(self, wheel_delta: int) -> None:
        """Adjust Brush Size from a trackpad/wheel delta (positive = larger)."""
        slider = getattr(self, "_db_size_slider", None)
        if slider is None or not wheel_delta:
            return
        dy = int(wheel_delta)
        if abs(dy) >= 120:
            amount = (dy // 120) * 8
        else:
            # Trackpad pixel deltas: ~1 size unit per 4px of scroll.
            amount = int(round(dy / 4.0))
        if amount == 0:
            amount = 1 if dy > 0 else -1
        slider.setValue(
            max(slider.minimum(), min(slider.maximum(), slider.value() + amount))
        )

    def nudge_dodge_burn_brush_strength(self, wheel_delta: int) -> None:
        """Adjust Brush Flow/Strength from a trackpad/wheel delta (positive = stronger)."""
        slider = getattr(self, "_db_strength_slider", None)
        if slider is None or not wheel_delta:
            return
        dx = int(wheel_delta)
        if abs(dx) >= 120:
            amount = (dx // 120) * 5
        else:
            # Trackpad pixel deltas: ~1 strength unit per 4px of scroll.
            amount = int(round(dx / 4.0))
        if amount == 0:
            amount = 1 if dx > 0 else -1
        slider.setValue(
            max(slider.minimum(), min(slider.maximum(), slider.value() + amount))
        )

    def dodge_burn_brush_strength(self) -> float:
        """0..1: per-stamp delta at the brush center before pressure scaling."""
        return float(self._db_strength_slider.value()) / 100.0

    def dodge_burn_brush_feather(self) -> float:
        """0..1 edge softness for every brush (dodge/burn, heal, mask paint)."""
        slider = getattr(self, "_db_feather_slider", None)
        if slider is None:
            from raw_dodge_burn import DEFAULT_BRUSH_FEATHER

            return float(DEFAULT_BRUSH_FEATHER)
        return float(slider.value()) / 100.0

    def dodge_burn_edge_assist(self) -> bool:
        btn = getattr(self, "_db_edge_btn", None)
        return True if btn is None else bool(btn.isChecked())

    def set_dodge_burn_mask_present(self, present: bool) -> None:
        self._db_clear_btn.setEnabled(bool(present))
        self._db_mask_has_data = bool(present)
        self._sync_dodge_burn_mask_button_enabled(self.dodge_burn_mode() is not None)

    def set_spot_heal_mask_present(self, present: bool) -> None:
        btn = getattr(self, "_heal_clear_btn", None)
        if btn is not None:
            btn.setEnabled(bool(present))
        self._heal_mask_has_data = bool(present)
        self._sync_dodge_burn_mask_button_enabled(self.dodge_burn_mode() is not None)

    def _on_mask_btn_toggled(self, checked: bool) -> None:
        """Track explicit user clicks (not programmatic setChecked calls)
        so arming a brush tool doesn't force Mask back on after the user
        deliberately turned it off."""
        if not self._block_emit:
            self._mask_user_hidden = not checked
        mirror = getattr(self, "_mask_show_overlay_btn", None)
        if mirror is not None and mirror.isChecked() != bool(checked):
            old = mirror.blockSignals(True)
            mirror.setChecked(bool(checked))
            mirror.blockSignals(old)
        self.dodgeBurnMaskToggled.emit(bool(checked))

    def dodge_burn_show_mask(self) -> bool:
        return bool(self._db_show_mask_btn.isChecked())

    def request_mask_overlay_visible(self) -> None:
        """Switch the mask overlay on unless the user has turned it off."""
        btn = getattr(self, "_db_show_mask_btn", None)
        if btn is None or self._mask_user_hidden or btn.isChecked():
            return
        btn.setChecked(True)  # fires _on_mask_btn_toggled -> dodgeBurnMaskToggled

    def toggle_dodge_burn_show_mask(self) -> None:
        if not self._db_show_mask_btn.isEnabled():
            return
        self._db_show_mask_btn.toggle()

    # ---- Overlay visibility: one set of rules, in one place ---------------
    #
    # These grew one patch at a time and kept colliding, so they are stated
    # together here and every caller below defers to them:
    #
    #   1. At most ONE mask's overlay is drawn. Two coloured regions at once
    #      cannot be told apart, which is the opposite of what the overlay is
    #      for.
    #   2. Editing COVERAGE (Add / Erase, or a stroke) shows it. You are
    #      changing where the mask reaches, so you have to see where it
    #      reaches.
    #   3. Editing the mask's ADJUSTMENTS (Exposure, Sharpness, ...) hides it.
    #      You are judging the effect on the photo, and a tint over the region
    #      is the one thing stopping you.
    #
    # Exclusivity lives in overlay_hidden itself rather than in a separate
    # "solo" flag: one source of truth, and the eye, the tools and the
    # selection all express themselves the same way.

    def show_only_mask_overlay(self, index) -> None:
        """Rule 1: draw this mask's overlay and no other."""
        stack = self._mask_stack
        if stack is None:
            return
        for i, layer in enumerate(stack.layers):
            layer.overlay_hidden = i != index
        self._refresh_mask_row_eyes()

    def _refresh_mask_row_eyes(self) -> None:
        """Redraw every row's eye from the layer it belongs to."""
        lst = getattr(self, "_mask_list", None)
        stack = self._mask_stack
        if lst is None or stack is None:
            return
        self._mask_block = True
        try:
            selected = self.active_mask_index()
            for i in range(lst.topLevelItemCount()):
                item = lst.topLevelItem(i)
                if item is not None and i < len(stack.layers):
                    self._apply_mask_row_visibility(
                        item, stack.layers[i], selected=(i == selected)
                    )
        finally:
            self._mask_block = False

    def _mask_overlay_for_editing_coverage(self) -> None:
        """Rule 2: about to change where the mask reaches -- show it."""
        idx = self.active_mask_index()
        if idx is None:
            return
        self.show_only_mask_overlay(idx)
        self._set_mask_overlay_visible(True)
        self.mask_coverage_changed.emit()

    def _mask_overlay_for_editing_adjustments(self) -> None:
        """Rule 3: about to judge the effect -- get the tint out of the way."""
        if self.dodge_burn_show_mask():
            self._set_mask_overlay_visible(False)

    def force_mask_overlay_visible(self) -> None:
        """Show the overlay whatever the user last chose.

        For an actual stroke, not for arming a tool. Since the photo is no
        longer re-rendered per stamp, the overlay is the ONLY feedback a
        stroke has -- with it off, painting shows nothing at all until you
        release, which is worse than the lag the change removed.

        It stays on afterwards rather than snapping back: the tint is what
        you just painted, and hiding it the instant you let go would take
        away the thing you were looking for.
        """
        self._set_mask_overlay_visible(True)

    def _set_mask_overlay_visible(self, visible: bool) -> None:
        """Force the overlay on or off, without recording it as a user choice.

        _mask_user_hidden exists so arming a brush cannot override someone who
        deliberately switched the overlay off. These are not that: they are
        the app following the tool, so they leave that flag alone -- otherwise
        every tab switch would look like the user hiding it and Paint would
        stop turning it back on.
        """
        btn = getattr(self, "_db_show_mask_btn", None)
        if btn is None or btn.isChecked() == bool(visible):
            return
        # _block_emit suppresses only the _mask_user_hidden bookkeeping in
        # _on_mask_btn_toggled; it still emits dodgeBurnMaskToggled, which is
        # what the host needs, so this must not emit again.
        self._block_emit = True
        try:
            btn.setChecked(bool(visible))
        finally:
            self._block_emit = False

    # ------------------------------------------------------------------
    # Masks section (layered local adjustments — raw_mask_layers)
    # ------------------------------------------------------------------

    # (key, label, slider min, slider max, divisor). Temperature/Tint are
    # RELATIVE here (±100 → _apply_wb_tint's ≤1000 relative-scale branch),
    # unlike the global absolute-Kelvin Temperature slider.
    # Grouped the way the Global tab groups the same controls, and in the
    # same order, so "the exposure slider" is in the same place in both.
    # Names match Global exactly (Light / Color / Detail) -- a mask applies
    # the same adjustment to a region, so calling it something else here
    # would imply it does something else.
    #
    # This is every adjustment raw_mask_layers can actually apply: the list
    # is SUPPORTED_ADJUSTMENT_KEYS. Highlights/Shadows are the same
    # scene-linear regional gain as the global sliders; Whites/Blacks are
    # absent because they live in the global PV2012 tone LUT and have no
    # per-region implementation, and Tone Curve is excluded on cost (see
    # the raw_mask_layers docstring).
    _MASK_SLIDER_GROUPS = (
        (
            "Light",
            (
                ("Exposure2012", "Exposure", -300, 300, 100.0),
                ("Contrast2012", "Contrast", -100, 100, 1.0),
                ("Highlights2012", "Highlights", -100, 100, 1.0),
                ("Shadows2012", "Shadows", -100, 100, 1.0),
            ),
        ),
        (
            "Color",
            (
                ("Temperature", "Temp (rel)", -100, 100, 1.0),
                ("Tint", "Tint", -100, 100, 1.0),
                ("Saturation", "Saturation", -100, 100, 1.0),
                ("Vibrance", "Vibrance", -100, 100, 1.0),
                ("SkinEven", "Even color", 0, 100, 1.0),
            ),
        ),
        (
            "Detail",
            (
                ("Sharpness", "Sharpness", 0, 150, 1.0),
                ("Clarity2012", "Clarity", -100, 100, 1.0),
                ("Dehaze", "Dehaze", -100, 100, 1.0),
                ("Fog", "Fog", 0, 100, 1.0),
                # Already applied per layer by _apply_layer_adjustments and
                # already padded as a spatial op -- it only ever lacked a
                # slider. Fringing is a local defect, so a local fix for it
                # is arguably more use here than globally.
                ("Defringe", "Defringe", 0, 100, 1.0),
            ),
        ),
        (
            "Blur",
            (
                # Continuous depth of field on Depth masks; soft region blur
                # on every other mask (Blur background, or Invert + Amount).
                ("Blur", "Amount", 0, 100, 1.0),
                # 100 = sharp near / soft far (Depth alpha convention).
                ("BlurFocus", "Focus", 0, 100, 1.0),
            ),
        ),
    )

    _MASK_SLIDER_SPECS = tuple(
        spec for _title, specs in _MASK_SLIDER_GROUPS for spec in specs
    )

    @staticmethod
    def _mask_section_head(title: str, note: str = "") -> QWidget:
        """Small tracked heading, optionally with a right-aligned note.

        Groups the Masks tab by what a control acts on -- the stack, a new
        mask, the selected mask, the brush, the effect -- so a control's
        meaning comes from where it sits rather than from reading every label.
        """
        wrap = QWidget()
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        label = QLabel(_ui_tr(title).upper())
        label.setProperty("_i18n_en_text", title)
        label.setStyleSheet(
            f"color: {theme.INK}; font-size: 10px; font-weight: 700; "
            "letter-spacing: 1.4px;"
        )
        row.addWidget(label)
        row.addStretch(1)
        if note:
            hint = QLabel(_ui_tr(note))
            hint.setProperty("_i18n_en_text", note)
            hint.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 10px;")
            row.addWidget(hint)
            wrap._note_label = hint
        return wrap

    # Shown after a mask's name when it is inverted. An inverted mask covers
    # everything OUTSIDE what its thumbnail shows, so the row and the
    # thumbnail otherwise contradict each other with nothing to say which is
    # right -- and the overlay only settles it while it happens to be on.
    _INVERTED_SUFFIX = " (inverted)"

    @classmethod
    def _display_mask_name(cls, name: str) -> str:
        """Show a stored mask name in the UI language.

        Default tool names stay English in the file so a later rename, or a
        photo opened in another language, still matches the tool that made
        them. Only the row text is translated.
        """
        text = str(name or "").strip()
        if not text:
            return text
        if " + " in text:
            parts = [part.strip() for part in text.split(" + ")]
            if len(parts) > 1 and all(parts):
                return " + ".join(cls._display_mask_name(part) for part in parts)
        return _ui_tr(text)

    @classmethod
    def _canonical_mask_name(cls, edited: str, previous: str) -> str:
        """Keep the stored English name when the edit is only its translation."""
        text = str(edited or "").strip()
        previous = str(previous or "").strip()
        if not text:
            return previous
        if text == previous or text == cls._display_mask_name(previous):
            return previous
        return text

    @classmethod
    def _mask_row_label(cls, layer, index: int) -> str:
        base = cls._display_mask_name(layer.name or f"Mask {index + 1}")
        if getattr(layer, "invert", False):
            return base + " (" + _ui_tr("inverted") + ")"
        return base

    @classmethod
    def _strip_inverted_suffix(cls, text: str) -> str:
        """Renaming edits the row text, suffix and all -- do not store it."""
        out = str(text)
        suffixes = (
            cls._INVERTED_SUFFIX,
            " (" + _ui_tr("inverted") + ")",
        )
        changed = True
        while changed:
            changed = False
            for suffix in suffixes:
                if suffix and out.endswith(suffix):
                    out = out[: -len(suffix)]
                    changed = True
        return out.strip()

    @classmethod
    def _component_label(cls, comp) -> str:
        """Row text for a component: its name, and how it combines.

        The blend is the one thing a component has that a plain mask does
        not, and it decides whether the row adds, removes, or intersects
        coverage -- too important to leave to an icon.
        """
        base = cls._display_mask_name(comp.name or "Brush")
        blend = getattr(comp, "blend", "add")
        if blend == "subtract":
            return f"− {base}"
        if blend == "intersect":
            return f"∩ {base}"
        return f"+ {base}"


    @staticmethod
    def _mask_rule() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFixedHeight(1)
        line.setStyleSheet(f"background-color: {theme.LINE_SOFT}; border: none;")
        return line

    def _build_masks_section(self, sect: "CollapsibleSection") -> None:
        self._mask_stack = None  # live raw_mask_layers.MaskLayerStack (host-owned)
        self._mask_block = False
        self._mask_sliders: Dict[str, AdjustSlider] = {}
        self._mask_value_labels: Dict[str, QLabel] = {}
        self._mask_group_labels: list = []
        self._mask_group_sections: list = []

        container = QWidget()
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(6)
        self._mask_page_layout = col

        self._mask_list = MaskTreeWidget()
        self._mask_list.setMaximumHeight(160)
        self._mask_list.itemExpanded.connect(lambda *_: self._sync_mask_list_height())
        self._mask_list.itemCollapsed.connect(lambda *_: self._sync_mask_list_height())
        self._mask_list.setIconSize(QSize(self._MASK_ICON_BOX, self._MASK_ICON_BOX))
        self._mask_list.setStyleSheet(
            f"""
            QTreeWidget {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.LINE};
                border-radius: 6px;
                color: {theme.INK};
                font-size: 12px;
                show-decoration-selected: 1;
                outline: none;
            }}
            QTreeWidget::item {{
                padding: 4px 4px 4px 7px;
                border-left: 2px solid transparent;
            }}
            QTreeWidget::item:last {{
                border-left: none;
                padding-left: 2px;
            }}
            QTreeWidget::item:hover {{
                background-color: {theme.RAISED};
            }}
            QTreeWidget::item:selected {{
                background-color: {theme.RAISED};
                color: {theme.INK};
            }}
            QTreeWidget::item:selected:first {{
                border-left: 2px solid {theme.EMBER};
            }}
            QTreeWidget::item:selected:last {{
                border-left: none;
            }}
            """
        )
        self._mask_list.currentItemChanged.connect(
            lambda *_: self._on_mask_row_changed(self.active_mask_index() or -1)
        )
        self._mask_list.itemChanged.connect(self._on_mask_item_changed)
        self._mask_list.itemClicked.connect(self._on_mask_row_clicked)
        self._mask_list.itemPressed.connect(self._on_mask_row_pressed)
        self._mask_list.group_requested.connect(self.mask_group_requested.emit)
        self._mask_list.reorder_requested.connect(self.mask_reorder_requested.emit)
        self._mask_list.ungroup_requested.connect(self.mask_ungroup_requested.emit)
        self._mask_list.move_component_requested.connect(
            self.mask_component_move_requested.emit
        )
        self._mask_list.component_blend_toggled.connect(
            self.mask_component_blend_toggled.emit
        )
        self._mask_list.component_blend_set.connect(
            self.mask_component_blend_set.emit
        )
        self._mask_list.component_duplicate_requested.connect(
            self.mask_component_duplicate_requested.emit
        )
        self._mask_list.component_delete_requested.connect(
            self.mask_component_delete_requested.emit
        )
        self._mask_list.row_duplicate_requested.connect(
            self.mask_duplicate_requested.emit
        )
        self._mask_list.row_duplicate_invert_requested.connect(
            self.mask_duplicate_invert_requested.emit
        )
        self._mask_list.row_reset_requested.connect(
            self.mask_reset_requested.emit
        )
        self._mask_list.row_invert_requested.connect(self._on_mask_row_invert_requested)
        self._mask_list.invert_state_getter = self._mask_row_is_inverted
        self._mask_list.row_delete_requested.connect(self.mask_delete_requested.emit)
        self._mask_list.copy_masks_requested.connect(self.mask_copy_requested.emit)
        self._mask_list.paste_masks_requested.connect(self.mask_paste_requested.emit)
        self._mask_list.row_copy_settings_requested.connect(self._copy_mask_settings)
        self._mask_list.row_paste_settings_requested.connect(self._paste_mask_settings)
        self._mask_list.settings_clipboard_getter = lambda: bool(
            getattr(self, "_mask_settings_clipboard", None)
        )
        self._mask_list.row_hovered.connect(self.mask_row_hovered.emit)
        # Lightroom-style Masks header: "MASKS" on the left, compact "+ New Mask"
        # button on the right (replaces the 6-row Create grid once >=1 mask exists,
        # keeping the mask list and adjustment sliders visible together).
        self._mask_stack_head = QWidget()
        head_row = QHBoxLayout(self._mask_stack_head)
        head_row.setContentsMargins(0, 2, 0, 2)
        head_row.setSpacing(6)
        head_row.addWidget(self._mask_section_head("Masks"), 1)
        self._mask_new_menu_btn = QPushButton("New Mask ▾")
        self._mask_new_menu_btn.setObjectName("adjust_db_btn")
        self._mask_new_menu_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_new_menu_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_new_menu_btn.setToolTip(
            "Create a new mask (AI Subject, Sky, Face, Depth, Brush, Gradients, or Range)."
        )
        _apply_tool_icon(self._mask_new_menu_btn, "add", size=12)
        self._mask_new_menu_btn.clicked.connect(self._open_create_new_mask_menu)
        head_row.addWidget(self._mask_new_menu_btn)
        # Superseded by the always-visible create row above the list; kept as
        # an attribute (and its menu) for anything that still opens it.
        self._mask_new_menu_btn.setVisible(False)
        col.addWidget(self._mask_stack_head)

        # Shown only when the sidecar held more masks than the load cap.
        # Without this, the incomplete stack looks normal and a later save
        # silently refuses to write masks -- which reads as a broken save.
        self._mask_truncated_banner = QWidget()
        trunc_col = QVBoxLayout(self._mask_truncated_banner)
        trunc_col.setContentsMargins(0, 2, 0, 4)
        trunc_col.setSpacing(4)
        self._mask_truncated_lbl = QLabel("")
        self._mask_truncated_lbl.setWordWrap(True)
        self._mask_truncated_lbl.setStyleSheet(
            f"color: {theme.EMBER}; font-size: 11px; padding: 2px 0;"
        )
        trunc_col.addWidget(self._mask_truncated_lbl)
        trunc_btns = QHBoxLayout()
        trunc_btns.setSpacing(6)
        # "and", not "&": Qt reads & in a button label as a mnemonic marker, so
        # this rendered as "Keep loaded masks _allow saving" with the ampersand
        # eaten and the a underlined.
        self._mask_truncated_unlock_btn = QPushButton("Keep loaded masks and allow saving")
        self._mask_truncated_unlock_btn.setObjectName("adjust_db_btn")
        self._mask_truncated_unlock_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_truncated_unlock_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_truncated_unlock_btn.setToolTip(
            "Permanently drop the masks that did not load, then allow this "
            "photo's masks to be saved again.\n\n"
            "The full set is still on disk until you confirm."
        )
        self._mask_truncated_unlock_btn.clicked.connect(self._on_mask_truncated_unlock)
        trunc_btns.addWidget(self._mask_truncated_unlock_btn)
        trunc_btns.addStretch(1)
        trunc_col.addLayout(trunc_btns)
        self._mask_truncated_banner.setVisible(False)
        col.addWidget(self._mask_truncated_banner)

        col.addWidget(self._mask_list)

        self._mask_drag_hint = QLabel(
            "Drag a mask onto another to group them."
        )
        self._mask_drag_hint.setWordWrap(True)
        self._mask_drag_hint.setStyleSheet(
            f"color: {theme.INK_FAINT}; font-size: 11px; padding: 0 2px;"
        )
        _set_tr_text(
            self._mask_drag_hint,
            "Drag a mask onto another to group them.",
        )
        self._mask_drag_hint.setVisible(False)
        col.addWidget(self._mask_drag_hint)

        self._mask_group_notice = QWidget()
        notice_row = QHBoxLayout(self._mask_group_notice)
        notice_row.setContentsMargins(0, 0, 0, 0)
        notice_row.setSpacing(6)
        self._mask_group_notice_text = QLabel("")
        self._mask_group_notice_text.setWordWrap(True)
        self._mask_group_notice_text.setStyleSheet(
            f"color: {theme.INK}; font-size: 11px;"
        )
        self._mask_group_notice_undo = QPushButton("Undo")
        self._mask_group_notice_undo.setObjectName("adjust_db_btn")
        self._mask_group_notice_undo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_group_notice_undo.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        _set_tr_text(self._mask_group_notice_undo, "Undo")
        self._mask_group_notice_undo.clicked.connect(self.mask_group_undo_requested.emit)
        notice_row.addWidget(self._mask_group_notice_text, 1)
        notice_row.addWidget(self._mask_group_notice_undo)
        self._mask_group_notice.setVisible(False)
        col.addWidget(self._mask_group_notice)

        # ---- Lightroom Component Composition Row (+ Add / − Subtract / ∩ Intersect) ----
        self._mask_compose_wrap = QWidget()
        compose_row = QHBoxLayout(self._mask_compose_wrap)
        compose_row.setContentsMargins(0, 0, 0, 0)
        compose_row.setSpacing(5)
        self._mask_comp_add_btn = QPushButton("Add")
        self._mask_comp_sub_btn = QPushButton("Subtract")
        self._mask_comp_int_btn = QPushButton("Intersect")
        for btn, blend, icon_name, tip in (
            (
                self._mask_comp_add_btn,
                "add",
                "add",
                "Add a new component (Brush, Gradient, Range, or AI) to the selected mask.",
            ),
            (
                self._mask_comp_sub_btn,
                "subtract",
                "subtract",
                "Subtract — cut a NEW shape out of the selected mask (Brush, "
                "Gradient, Range or AI), kept as its own component you can "
                "edit or delete later.\n\nTo rub out coverage by hand, use the "
                "brush's Erase (X) instead.",
            ),
            (
                self._mask_comp_int_btn,
                "intersect",
                "intersect",
                "Intersect the selected mask with a new component — keeps only overlapping pixels.",
            ),
        ):
            btn.setObjectName("adjust_db_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            _apply_tool_icon(btn, icon_name, size=12)
            btn.clicked.connect(
                lambda _c=False, b=blend, w=btn: self._open_mask_component_menu(b, w)
            )
            compose_row.addWidget(btn, 1)
        col.addWidget(self._mask_compose_wrap)

        # ---- Lightroom Overlay Verification Bar (Overlay toggle + Mode + Color) ----
        self._mask_overlay_bar = QWidget()
        ov_row = QHBoxLayout(self._mask_overlay_bar)
        ov_row.setContentsMargins(0, 0, 0, 0)
        ov_row.setSpacing(5)
        self._mask_show_overlay_btn = QPushButton("Overlay (O)")
        self._mask_show_overlay_btn.setObjectName("adjust_db_show_mask_btn")
        self._mask_show_overlay_btn.setCheckable(True)
        self._mask_show_overlay_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_show_overlay_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_show_overlay_btn.setToolTip(
            "Show or hide the mask overlay on the photo (O or M).\n"
            "Right-click to choose the overlay colour."
        )
        _apply_tool_icon(self._mask_show_overlay_btn, "eye")
        self._mask_show_overlay_btn.toggled.connect(self._on_mask_overlay_mirror_toggled)
        self._mask_show_overlay_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._mask_show_overlay_btn.customContextMenuRequested.connect(
            self._open_mask_overlay_color_menu
        )
        # The button itself lives on the mask-state row (Overlay / Invert /
        # Effect); see below. The mode and colour combos stay as hidden state
        # holders: one overlay style (colour tint), colour chosen by
        # right-clicking Overlay.

        _combo_qss = f"""
            QComboBox {{
                background-color: {theme.SURFACE};
                color: {theme.INK};
                border: 1px solid {theme.LINE};
                border-radius: 5px;
                padding: 3px 20px 3px 8px;
                font-size: 11px;
                min-height: 22px;
            }}
            QComboBox:hover {{
                border-color: {theme.INK_FAINT};
                background-color: {theme.RAISED};
            }}
            QComboBox::drop-down {{
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 18px;
                border-left: none;
                background: transparent;
            }}
            QComboBox::down-arrow {{
                image: none;
                width: 0px;
                height: 0px;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid {theme.INK_MUTED};
                margin-right: 6px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {theme.SURFACE};
                color: {theme.INK};
                border: 1px solid {theme.LINE};
                selection-background-color: {theme.EMBER_DIM};
                selection-color: {theme.INK};
                outline: none;
            }}
        """

        self._mask_overlay_mode_combo = QComboBox()
        self._mask_overlay_mode_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_overlay_mode_combo.setStyleSheet(_combo_qss)
        self._mask_overlay_mode_combo.setToolTip(
            "Mask overlay uses a colour tint. Right-click Overlay to choose the colour."
        )
        for mode_id, mode_lbl in (
            ("color", "Color Overlay"),
            ("color_bw", "Color on B&W"),
            ("white_on_black", "White on Black"),
            ("image_on_black", "Image on Black"),
            ("image_on_white", "Image on White"),
        ):
            self._mask_overlay_mode_combo.addItem(mode_lbl, mode_id)
        self._mask_overlay_mode_combo.currentIndexChanged.connect(
            self._on_mask_overlay_mode_combo_changed
        )
        ov_row.addWidget(self._mask_overlay_mode_combo, 1)

        self._mask_overlay_color_combo = QComboBox()
        self._mask_overlay_color_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_overlay_color_combo.setMaximumWidth(84)
        self._mask_overlay_color_combo.setStyleSheet(_combo_qss)
        self._mask_overlay_color_combo.setToolTip("Overlay tint color (for Color Overlay modes).")
        for col_id, col_lbl in (
            ("ember", "Ember"),
            ("red", "Red"),
            ("green", "Green"),
            ("white", "White"),
            ("black", "Black"),
        ):
            self._mask_overlay_color_combo.addItem(col_lbl, col_id)
        self._mask_overlay_color_combo.currentIndexChanged.connect(
            self._on_mask_overlay_color_combo_changed
        )
        ov_row.addWidget(self._mask_overlay_color_combo)
        col.addWidget(self._mask_overlay_bar)
        self._mask_overlay_bar.setVisible(False)

        # Lightroom empty-state Create New Mask grid: shown in full when 0 masks
        # exist so first-mask creation is 1 click; collapses automatically once
        # >=1 mask exists (replaced by the compact "+ New Mask ▾" header button)
        # so the mask tree and adjustment sliders are visible without scrolling.
        self._mask_create_wrap = QWidget()
        create_wrap_col = QVBoxLayout(self._mask_create_wrap)
        create_wrap_col.setContentsMargins(0, 0, 0, 0)
        create_wrap_col.setSpacing(6)
        self._mask_create_head = self._mask_section_head("Create new mask")
        create_wrap_col.addWidget(self._mask_create_head)

        self._mask_create_buttons: dict = {}
        from raw_ai_masks import ai_masks_enabled as _ai_ok_now

        ai_available = _ai_ok_now()
        create_grid = QGridLayout()
        create_grid.setSpacing(5)
        self._mask_create_grid = create_grid
        self._mask_create_labels: dict = {}
        for kind, label, _hint, is_ai in self._MASK_CREATE_ITEMS:
            if is_ai and not ai_available:
                continue
            shown = "New brush mask" if kind == "brush" else label
            btn = self._make_mask_create_button(kind, shown)
            self._mask_create_buttons[kind] = btn
            self._mask_create_labels[kind] = shown
        self._mask_create_compact = None
        self._set_mask_create_compact(False)
        create_wrap_col.addLayout(create_grid)
        # At the top of the Masks tab, always: the labelled grid while the
        # photo has no masks, and the same tools with short labels once it
        # does. The labels stay so a later mask is still one named press.
        # It used to collapse to icons, and the names disappeared with them.
        col.insertWidget(col.indexOf(self._mask_stack_head), self._mask_create_wrap)

        # What the picked tool is waiting for. The armed button lights, but
        # "drag on the photo" is not something a lit button can say.
        self._mask_armed_hint = QLabel("")
        self._mask_armed_hint.setWordWrap(True)
        self._mask_armed_hint.setStyleSheet(
            f"color: {theme.EMBER}; font-size: 11px; padding: 1px 2px;"
        )
        self._mask_armed_hint.setVisible(False)
        # Right under the create buttons that armed it.
        col.insertWidget(col.indexOf(self._mask_create_wrap) + 1, self._mask_armed_hint)
        self._mask_luma_map_btn = QCheckBox("Show luminance map")
        self._mask_luma_map_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_luma_map_btn.setToolTip(
            "Show the photo by brightness alone while you pick a tone"
        )
        self._mask_luma_map_btn.setStyleSheet(
            f"QCheckBox {{ color: {theme.INK}; font-size: 12px; spacing: 6px; }}"
        )
        self._mask_luma_map_btn.setVisible(False)
        self._mask_luma_map_btn.toggled.connect(lambda _on: self._sync_inspection())
        col.insertWidget(col.indexOf(self._mask_armed_hint) + 1, self._mask_luma_map_btn)

        # Duplicate and Delete are created here but belong to "This mask"
        # below -- they act on the selected mask, not on the set of them.
        #
        # Duplicate was dropped once, on the grounds that copying coverage AND
        # adjustments together is rarely what is wanted. That is true of the
        # copy but not of the reason to make one: re-aiming a mask you already
        # have is much less work than painting a second one from nothing, and
        # both useful cases start from the copy either way.
        self._mask_dup_btn = QPushButton()
        self._mask_dup_btn.setObjectName("adjust_mask_delete_btn")  # same quiet chrome
        self._mask_dup_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_dup_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_dup_btn.setFixedWidth(34)
        self._mask_dup_btn.setToolTip(
            "Duplicate this mask — same coverage and the same adjustments,\n"
            "as a separate mask you can then re-aim or re-tune."
        )
        _apply_tool_icon(
            self._mask_dup_btn, _MASK_EDIT_ICONS["duplicate"], color=theme.INK_FAINT, size=13
        )
        self._mask_dup_btn.clicked.connect(self._on_mask_duplicate_clicked)
        # Its own copy of Delete's quiet chrome: the object name alone was not
        # enough, because Delete's stylesheet is set on Delete only, and
        # Duplicate fell back to the platform's filled grey button.
        self._mask_dup_btn.setStyleSheet(
            f"""
            QPushButton#adjust_mask_delete_btn {{
                background: transparent;
                border: 1px solid {theme.LINE};
                border-radius: 5px;
                color: {theme.INK_FAINT};
            }}
            QPushButton#adjust_mask_delete_btn:hover {{
                background: {theme.rgba(theme.INK_RGB, 24)};
                border-color: {theme.rgba(theme.INK_RGB, 60)};
            }}
            QPushButton#adjust_mask_delete_btn:disabled {{
                border-color: {theme.LINE_SOFT};
            }}
            """
        )

        self._mask_del_btn = QPushButton()
        self._mask_del_btn.setObjectName("adjust_mask_delete_btn")
        self._mask_del_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_del_btn.setFixedWidth(34)
        # Icon-only: the key goes in the tooltip — the only one of these
        # where the label has no room for "(Delete)".
        self._mask_del_btn.setToolTip("Delete this mask (Delete)")
        _apply_tool_icon(
            self._mask_del_btn, _MASK_EDIT_ICONS["delete"], color=theme.INK_FAINT, size=13
        )
        # Weight follows consequence: Erase and Invert are reversible and read
        # as ordinary buttons; deleting throws work away, so it stays neutral
        # until you reach for it and only then turns the palette's one red.
        self._mask_del_btn.setStyleSheet(
            f"""
            QPushButton#adjust_mask_delete_btn {{
                background: transparent;
                border: 1px solid {theme.LINE};
                border-radius: 5px;
                color: {theme.INK_FAINT};
                font-size: 14px;
            }}
            QPushButton#adjust_mask_delete_btn:hover {{
                color: {theme.HIST_R};
                border-color: {theme.HIST_R};
            }}
            QPushButton#adjust_mask_delete_btn:disabled {{
                color: {theme.INK_FAINT};
                border-color: {theme.LINE_SOFT};
            }}
            """
        )
        self._mask_del_btn.clicked.connect(self._on_mask_delete_clicked)

        tools_row = QHBoxLayout()   # "This mask": Erase, Invert, and delete
        tools_row.setSpacing(5)
        # Keys in the label, as the dodge/burn buttons do it ("Dodge (D)").
        # Invert has no key, so it carries no parenthetical rather than an
        # empty one.
        #
        # "Add", not "Paint": this brush's job on this page is to grow the
        # SELECTED mask, and it sits beside Erase, which shrinks it. Called
        # Paint it read as a way to start a mask -- which is what it used to
        # be, before Create new mask took that over.
        self._mask_paint_btn = QPushButton("Paint this mask (P)")
        _set_tr_text(self._mask_paint_btn, "Paint this mask (P)")
        self._mask_erase_btn = QPushButton("Erase (X)")
        self._mask_invert_btn = QPushButton("Invert (I)")
        for btn, tip in (
            (
                self._mask_paint_btn,
                "Paint this mask (P) — brush more coverage into the SELECTED mask.\n\n"
                "Press P or click this button to arm; press / click again to "
                "put the brush away. Click or drag on the photo to paint.\n"
                "Repeated strokes build toward full coverage.\n"
                "To start a separate mask instead, use New brush mask under\n"
                "Create new mask.\n"
                "Size, Flow, Feather and Edge Assist are under Brush while painting.",
            ),
            (
                self._mask_erase_btn,
                "Erase (X) — remove coverage from the selected mask under "
                "the brush.\n\n"
                "Press X or click this button to arm; press / click again to "
                "put it away.\n"
                "Use it to trim a mask back where it went too far.\n"
                "Ignores Edge Assist so you can erase across subject edges.",
            ),
            (
                self._mask_invert_btn,
                "Invert (I) — apply this mask's adjustments everywhere EXCEPT its "
                "covered area.\n\n"
                "Mask the subject, then invert to adjust the background instead.",
            ),
        ):
            btn.setObjectName("adjust_db_btn")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
        _apply_tool_icon(self._mask_paint_btn, _MASK_EDIT_ICONS["paint"])
        _apply_tool_icon(self._mask_erase_btn, _MASK_EDIT_ICONS["erase"])
        _apply_tool_icon(self._mask_invert_btn, _MASK_EDIT_ICONS["invert"])
        self._mask_paint_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_paint_btn, on)
        )
        self._mask_erase_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_erase_btn, on)
        )
        self._mask_paint_btn.toggled.connect(lambda _on: self._sync_mask_create_buttons())
        self._mask_erase_btn.toggled.connect(lambda _on: self._sync_mask_create_buttons())
        self._mask_invert_btn.toggled.connect(self._on_mask_invert_toggled)

        self._mask_effect_btn = QPushButton("Effect")
        self._mask_effect_btn.setObjectName("adjust_db_btn")
        self._mask_effect_btn.setCheckable(True)
        self._mask_effect_btn.setChecked(True)
        self._mask_effect_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_effect_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_effect_btn.setToolTip(
            "Effect — apply this mask's adjustments.\n\n"
            "Off disables the adjustment while keeping the mask in the list "
            "(unlike the eye, which only hides the coloured overlay)."
        )
        _apply_tool_icon(self._mask_effect_btn, "effect")
        self._mask_effect_btn.toggled.connect(self._on_mask_effect_toggled)
        # Assembled after the AI/gradient rows below so the sections read in
        # working order: what you have, how to make one, what to do to it.


        # AI selection row (raw_ai_masks). Subject/Sky are one-shot: they
        # generate a whole layer and hand it back. Click is a *mode* --
        # armed like Paint/Erase so it shares the same mutual-exclusion and
        # cursor handling, then each canvas click adds a SAM point prompt.
        ai_row = QHBoxLayout()
        ai_row.setSpacing(6)
        self._mask_ai_subject_btn = QPushButton("Subject")
        self._mask_ai_sky_btn = QPushButton("Sky")
        self._mask_ai_depth_btn = QPushButton("Depth")
        self._mask_ai_bokeh_btn = QPushButton("Blur background")
        self._mask_ai_click_btn = QPushButton("Smart Object")
        import sys as _sys

        _subject_tip = (
            "Subject — instant 1-click foreground subject separation (Apple Vision).\n\n"
            "Finds foreground subjects in ~25 ms with zero model download. "
            "It returns ONE mask — when multiple subjects are detected, a "
            "picker lets you mask all of them together or choose a single "
            "subject. Includes live Smart Refine (Edge Snap + Depth / Color / "
            "Luminance). To pick a specific object by clicking, use Smart Object."
            if _sys.platform == "darwin"
            else "Subject — one press, no aiming.\n\n"
            "Finds whatever stands out in the photo and returns ONE mask. "
            "Includes live Smart Refine (Edge Snap + Depth / Color / Luminance). "
            "To pick a specific object by clicking, use Smart Object."
        )
        for btn, tip in (
            (
                self._mask_ai_subject_btn,
                _subject_tip,
            ),
            (
                self._mask_ai_sky_btn,
                "Sky — one press.\n\n"
                "Masks the sky. If the photo has none, nothing is added and "
                "it says so.\n\n"
                "Makes its own mask, which you can then paint or erase.",
            ),
            (
                self._mask_ai_depth_btn,
                "Depth — one press.\n\n"
                "Masks by distance instead of by subject: full strength on "
                "the nearest\nthings, fading to nothing on the farthest. Use "
                "it to lift a background,\nadd haze to a distance, or cool "
                "the far half of a landscape.\n\n"
                "Raise Blur on this mask for continuous depth of field "
                "(Focus picks the sharp plane).\n\n"
                "This one is a fade, not a cutout — the whole photo is "
                "masked, by varying\namounts. Invert it to grade the "
                "background instead.",
            ),
            (
                self._mask_ai_bokeh_btn,
                "Blur background — one press.\n\n"
                "Keeps the focused subject sharp and blurs the rest. When "
                "the camera recorded an AF / focus point, that is the "
                "subject; otherwise whatever stands out.\n\n"
                "Writes Invert + Blur Amount on a new mask. Turn Amount down "
                "or Ctrl+Z to undo. Not a Depth map — the background is one "
                "blur, not a continuous falloff.",
            ),
            (
                self._mask_ai_click_btn,
                "Smart Object — click to pick any object with multi-cue refinement.\n\n"
                "Left-click an object to isolate it (AI Selection + Edge Snap on by "
                "default). Left-click more spots to add; Right-click or Alt+click "
                "to exclude areas.\n\n"
                "Refine live with opt-in Depth, Color, and Luminance matching in "
                "the Smart Refine section below.",
            ),
        ):
            btn.setObjectName("adjust_db_btn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            ai_row.addWidget(btn, 1)  # "it finds it" family
        self._mask_ai_click_btn.setCheckable(True)
        self._mask_ai_subject_btn.clicked.connect(
            lambda: self.mask_ai_requested.emit("subject")
        )
        self._mask_ai_sky_btn.clicked.connect(lambda: self.mask_ai_requested.emit("sky"))
        self._mask_ai_depth_btn.clicked.connect(
            lambda: self.mask_ai_requested.emit("depth")
        )
        self._mask_ai_bokeh_btn.clicked.connect(
            lambda: self.mask_ai_requested.emit("bokeh")
        )
        self._mask_ai_click_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_ai_click_btn, on)
        )
        # Hidden arming buttons for Gradients and Luminance / Color range (same
        # pattern as AI Selection): create-grid buttons mirror their checked state.
        self._mask_linear_btn = QPushButton("Linear Gradient")
        self._mask_radial_btn = QPushButton("Radial Gradient")
        self._mask_luma_btn = QPushButton("Luminance")
        self._mask_color_btn = QPushButton("Color")
        for _btn in (
            self._mask_linear_btn,
            self._mask_radial_btn,
            self._mask_luma_btn,
            self._mask_color_btn,
        ):
            _btn.setObjectName("adjust_db_btn")
            _btn.setCheckable(True)
            _btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            _btn.setVisible(False)
        self._mask_linear_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_linear_btn, on)
        )
        self._mask_radial_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_radial_btn, on)
        )
        self._mask_luma_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_luma_btn, on)
        )
        self._mask_color_btn.toggled.connect(
            lambda on: self._on_mask_tool_toggled(self._mask_color_btn, on)
        )
        # The creation tools are driven by the Create menu now, but the
        # buttons stay as the arming state machine behind it: mutual
        # exclusion, mask_layer_mode(), disarm_*, set_ai_tool_used and the
        # canvas cursor all key off their checked state. Rebuilding that as
        # menu state would be a second source of truth for no gain, so they
        # are simply never parented into the layout.
        #
        # The AI ones are additionally disabled in Standard: each downloads a
        # model on first press (214 MB for Smart Object), which is why the
        # create menu omits those entries there too.
        from raw_ai_masks import ai_masks_enabled

        for _lay in (ai_row,):
            while _lay.count():
                item = _lay.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(None)
                    w.setVisible(False)
        # Blur background is an editing effect, not a mask selection type — place
        # its 1-click shortcut in Global -> Effects (similar to Lightroom Lens Blur)
        # while keeping the Blur/Focus sliders available on every mask.
        if ai_masks_enabled() and hasattr(self, "sect_effects"):
            _apply_tool_icon(self._mask_ai_bokeh_btn, _MASK_CREATE_ICONS.get("bokeh", "bokeh"))
            self._mask_ai_bokeh_btn.setVisible(True)
            self.sect_effects.add_widget(self._mask_ai_bokeh_btn)
            self._build_depth_looks()
        if not ai_masks_enabled():
            for _btn in (
                self._mask_ai_subject_btn,
                self._mask_ai_sky_btn,
                self._mask_ai_depth_btn,
                self._mask_ai_bokeh_btn,
                self._mask_ai_click_btn,
            ):
                _btn.setEnabled(False)
        for _btn in (
            self._mask_ai_click_btn,
            self._mask_linear_btn,
            self._mask_radial_btn,
            self._mask_luma_btn,
            self._mask_color_btn,
        ):
            _btn.toggled.connect(lambda _on: self._sync_mask_armed_hint())
            _btn.toggled.connect(lambda _on: self._sync_mask_create_buttons())

        # ---- Compact single-row refine & mask action strip (shown only when >=1 mask exists) ----
        self._mask_this_wrap = QWidget()
        this_col = QVBoxLayout(self._mask_this_wrap)
        this_col.setContentsMargins(0, 0, 0, 0)
        this_col.setSpacing(5)
        self._mask_this_head = self._mask_section_head("Refine mask")
        self._mask_this_head.setVisible(False)  # kept as attribute for tests; strip is self-explanatory
        # Brush | Erase, joined: the brush and its eraser. Erase only ever
        # acts by hand under the brush; cutting a shape out of the mask is
        # Subtract, on the row above.
        tools_row.setSpacing(0)
        self._mask_paint_btn.setProperty("segment", "left")
        self._mask_erase_btn.setProperty("segment", "right")
        tools_row.addWidget(self._mask_paint_btn, 1)
        tools_row.addWidget(self._mask_erase_btn, 1)
        this_col.addLayout(tools_row)

        # Mask state: how it is shown (Overlay), where it applies (Invert),
        # whether it applies (Effect), then duplicate / delete.
        tools_row_2 = QHBoxLayout()
        tools_row_2.setSpacing(5)
        self._mask_state_row = tools_row_2
        tools_row_2.addWidget(self._mask_show_overlay_btn, 1)
        tools_row_2.addWidget(self._mask_invert_btn, 1)
        tools_row_2.addWidget(self._mask_effect_btn, 1)
        tools_row_2.addWidget(self._mask_dup_btn)
        tools_row_2.addWidget(self._mask_del_btn)
        this_col.addLayout(tools_row_2)
        col.addWidget(self._mask_this_wrap)

        # ---- Smart Refine (multi-cue fusion for Subject & Smart Object masks) ----
        self._mask_smart_refine_wrap = QWidget()
        self._mask_smart_refine_wrap.setVisible(False)
        sr_col = QVBoxLayout(self._mask_smart_refine_wrap)
        sr_col.setContentsMargins(0, 2, 0, 2)
        sr_col.setSpacing(4)
        sr_col.addWidget(self._mask_rule())
        sr_col.addWidget(self._mask_section_head("Smart Refine", "Edge · Depth · Color · Luma"))
        self._mask_sr_checks: dict = {}
        self._mask_sr_sliders: dict = {}
        self._mask_sr_labels: dict = {}
        _sr_chk_qss = (
            f"QCheckBox {{ color: {theme.INK_MUTED}; font-size: 10px; spacing: 5px; }}"
            f"QCheckBox:checked {{ color: {theme.INK}; }}"
            f"QCheckBox::indicator {{ width: 12px; height: 12px; border-radius: 3px; "
            f"border: 1px solid {theme.LINE}; background: {theme.RAISED}; }}"
            f"QCheckBox::indicator:checked {{ background: {theme.EMBER}; border-color: {theme.EMBER}; }}"
        )
        for _chk_key, _sl_key, _title, _lo, _hi, _default_on, _default_val, _tip in (
            (
                "edge_snap", "edge_strength", "Edge Snap", 0, 100, True, 60,
                "Guided-filter edge snap onto full-res luminance boundaries.",
            ),
            (
                "depth_enabled", "depth_tolerance", "Depth", 5, 100, False, 30,
                "Restrict mask to the clicked object's depth plane (uses the photo's depth map).",
            ),
            (
                "color_enabled", "color_tolerance", "Color", 5, 100, False, 30,
                "Restrict mask to similar hue/chroma in CIELAB around the object.",
            ),
            (
                "luma_enabled", "luma_tolerance", "Luminance", 5, 100, False, 30,
                "Restrict mask to similar brightness around the object.",
            ),
        ):
            r_row = QHBoxLayout()
            r_row.setSpacing(6)
            chk = QCheckBox(_title)
            chk.setChecked(_default_on)
            chk.setFixedWidth(78)
            chk.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            chk.setToolTip(_tip)
            chk.setStyleSheet(_sr_chk_qss)
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(_lo, _hi)
            sl.setValue(_default_val)
            sl.setEnabled(_default_on)
            sl.setToolTip(_tip)
            sl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            val_lbl = QLabel(f"{_default_val}%")
            val_lbl.setFixedWidth(32)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 10px;")
            chk.toggled.connect(
                lambda on, s=sl: (s.setEnabled(bool(on)), self._on_mask_smart_refine_ui_changed())
            )
            sl.valueChanged.connect(
                lambda v, lbl=val_lbl: (lbl.setText(f"{int(v)}%"), self._on_mask_smart_refine_ui_changed())
            )
            r_row.addWidget(chk)
            r_row.addWidget(sl, 1)
            r_row.addWidget(val_lbl)
            sr_col.addLayout(r_row)
            self._mask_sr_checks[_chk_key] = chk
            self._mask_sr_sliders[_sl_key] = sl
            self._mask_sr_labels[_sl_key] = val_lbl
        col.addWidget(self._mask_smart_refine_wrap)

        # Brush controls, mirrored from the Local section. Local lives on the
        # GLOBAL tab, so while masking they were on the other page: you had to
        # leave the masks, change Size, and come back. These are the same
        # values, kept in step both ways -- not a second set of settings.
        self._mask_brush_sliders: dict = {}
        brush_wrap = QWidget()
        brush_col = QVBoxLayout(brush_wrap)
        brush_col.setContentsMargins(0, 0, 0, 0)
        brush_col.setSpacing(4)
        brush_col.addWidget(self._mask_rule())
        brush_col.addWidget(self._mask_section_head("Brush", "while painting"))
        for label, source_attr in (
            ("Brush Size", "_db_size_slider"),
            ("Brush Flow", "_db_strength_slider"),
            ("Brush Feather", "_db_feather_slider"),
        ):
            source = getattr(self, source_attr, None)
            if source is None:
                continue
            row = SliderRow()
            row.setSpacing(6)
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
            lbl.setFixedWidth(_ROW_LABEL_W)
            row.addWidget(lbl)
            mirror = AdjustSlider(Qt.Orientation.Horizontal)
            mirror.setRange(source.minimum(), source.maximum())
            mirror.setValue(source.value())
            mirror.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            mirror.setToolTip(source.toolTip())
            # Two-way, guarded against the echo: each side blocks the other's
            # signals while writing, or a drag ping-pongs between them.
            mirror.valueChanged.connect(
                lambda v, src=source: self._mirror_brush_value(src, v)
            )
            source.valueChanged.connect(
                lambda v, dst=mirror: self._mirror_brush_value(dst, v)
            )
            _wire_reset(mirror, lbl, source.reset_requested.emit)
            row.addWidget(mirror, 1)
            # Value column of the mask sliders below, so the tracks line up.
            row.addSpacing(54)
            brush_col.addLayout(row)
            self._mask_brush_sliders[label] = mirror

        # Edge Assist is the fourth shared brush setting. Local's toggle lives
        # on Global, so without a mirror here it was unreachable while masking
        # even though mask stamps already honour dodge_burn_edge_assist().
        edge_source = getattr(self, "_db_edge_btn", None)
        self._mask_edge_btn = QPushButton("Edge Assist")
        self._mask_edge_btn.setObjectName("adjust_db_show_mask_btn")
        self._mask_edge_btn.setCheckable(True)
        self._mask_edge_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_edge_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        if edge_source is not None:
            self._mask_edge_btn.setChecked(edge_source.isChecked())
            self._mask_edge_btn.setToolTip(edge_source.toolTip())
            self._mask_edge_btn.toggled.connect(
                lambda on, src=edge_source: self._mirror_brush_checked(src, on)
            )
            edge_source.toggled.connect(
                lambda on, dst=self._mask_edge_btn: self._mirror_brush_checked(dst, on)
            )
        else:
            self._mask_edge_btn.setChecked(True)
            self._mask_edge_btn.setToolTip(
                "Keep brush paint on the subject under the cursor."
            )
        _apply_tool_icon(self._mask_edge_btn, "edge_assist")
        brush_col.addWidget(self._mask_edge_btn)

        col.addWidget(brush_wrap)
        self._mask_brush_wrap = brush_wrap
        # Tool state, not part of the mask: it appears when a brush is in your
        # hand and goes away again, so it never sits among the mask's own
        # controls claiming to be one of them.
        brush_wrap.setVisible(False)

        # Per-mask parameters, hidden wholesale until a mask exists. Showing a
        # dozen greyed-out sliders reads as broken rather than as "nothing
        # selected yet", and it buried the controls that could act under a
        # wall of ones that could not.
        self._mask_params_wrap = QWidget()
        params_col = QVBoxLayout(self._mask_params_wrap)
        params_col.setContentsMargins(0, 0, 0, 0)
        params_col.setSpacing(6)
        params_col.addWidget(self._mask_rule())
        self._build_mask_edge_rows(params_col)
        params_head_row = QHBoxLayout()
        params_head_row.setContentsMargins(0, 0, 0, 0)
        params_head_row.setSpacing(6)
        adjust_head = self._mask_section_head("Adjust", "inside the mask")
        self._mask_adjust_note = getattr(adjust_head, "_note_label", None)
        params_head_row.addWidget(adjust_head, 1)
        self._mask_reset_btn = QPushButton("Reset")
        self._mask_reset_btn.setObjectName("adjust_db_btn")
        self._mask_reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mask_reset_btn.setToolTip(
            "Reset all adjustment sliders on this mask to defaults (keeps mask coverage)."
        )
        self._mask_reset_btn.clicked.connect(self._on_mask_reset_clicked)
        params_head_row.addWidget(self._mask_reset_btn)
        params_col.addLayout(params_head_row)

        # Lightroom-style Master Amount slider (0–200%, default 100%).
        # Placed above the collapsible groups so _MASK_SLIDER_GROUPS stays
        # untouched ("Light", "Color", "Detail", "Blur") while giving every
        # mask a single global intensity multiplier.
        amt_row = QHBoxLayout()
        amt_row.setSpacing(6)
        amt_lbl = QLabel("Amount")
        amt_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        amt_lbl.setFixedWidth(_ROW_LABEL_W)
        amt_row.addWidget(amt_lbl)
        self._mask_amount_slider = AdjustSlider(Qt.Orientation.Horizontal)
        self._mask_amount_slider.setRange(0, 200)
        self._mask_amount_slider.setValue(100)
        self._mask_amount_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._mask_amount_slider.setToolTip(
            "Master Amount (0–200%, default 100%) — scales all adjustment sliders "
            "on this mask proportionally. Click the value readout to reset to 100%."
        )
        self._mask_amount_slider.valueChanged.connect(self._on_mask_amount_changed)
        self._mask_amount_slider.sliderReleased.connect(self._on_slider_released)
        amt_row.addWidget(self._mask_amount_slider, 1)
        self._mask_amount_value = AdjustValueLabel()
        self._mask_amount_value.setProperty("class", "adjust_slider_value")
        self._mask_amount_value.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        self._mask_amount_value.setFixedWidth(52)
        self._mask_amount_value.setText("100%")
        self._mask_amount_value.clicked.connect(self._reset_mask_amount)
        amt_row.addWidget(self._mask_amount_value)
        # Not shown: one strength per mask on top of its own sliders was a
        # second way to say the same thing. The control stays as hidden state
        # so masks saved with an Amount still load and render as before, and
        # the mask's Reset still returns it to 100%.
        self._mask_amount_wrap = QWidget()
        self._mask_amount_wrap.setLayout(amt_row)
        params_col.addWidget(self._mask_amount_wrap)
        self._mask_amount_wrap.setVisible(False)

        for group_i, (group_title, specs) in enumerate(self._MASK_SLIDER_GROUPS):
            # The same CollapsibleSection the Global page uses, not a styled
            # label: these groups carry the same names and the same controls,
            # so they should fold the same way. Ten sliders in a fixed column
            # also meant scrolling past Light and Color to reach Detail on
            # every visit.
            #
            # settings_key is namespaced per group and remembers its state for
            # the run, exactly like the Global sections -- "mask_light" cannot
            # collide with Global's "light".
            section = CollapsibleSection(
                group_title, settings_key=f"mask_{group_title.lower()}"
            )
            params_col.addWidget(section)
            self._mask_group_sections.append(section)
            group_col = section.content_layout
            self._mask_group_labels.append(section)

            for key, label, lo, hi, div in specs:
                row = SliderRow()
                row.setSpacing(6)
                lbl = QLabel(label)
                lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
                lbl.setFixedWidth(_ROW_LABEL_W)
                row.addWidget(lbl)
                slider = AdjustSlider(Qt.Orientation.Horizontal)
                slider.setRange(lo, hi)
                # Focus defaults to near-sharp (100); every other mask adj is 0.
                slider.setValue(100 if key == "BlurFocus" else 0)
                slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                if key == "Blur":
                    slider.setToolTip(
                        "Blur — softens the masked region.\n\n"
                        "On a Depth mask this is continuous depth of field: "
                        "blur grows with distance from Focus.\n"
                        "On other masks it softens coverage (Invert a Smart "
                        "Object to blur the background)."
                    )
                elif key == "SkinEven":
                    slider.setToolTip(
                        "Even color — pulls the colors inside the mask towards "
                        "their average and leaves light and shadow alone.\n\n"
                        "Made for Face Skin masks: evens out redness and blotches."
                    )
                elif key == "Fog":
                    slider.setToolTip(
                        "Fog — lays a pale veil over the masked area.\n\n"
                        "On an inverted Depth mask it thickens with distance."
                    )
                elif key == "BlurFocus":
                    slider.setToolTip(
                        "Focus — sharp plane for Depth blur.\n\n"
                        "100 = nearest sharp (default). Lower to pull focus "
                        "toward the background. Only affects Depth masks."
                    )
                slider.valueChanged.connect(
                    lambda _v, k=key: self._on_mask_slider_changed(k)
                )
                slider.sliderReleased.connect(self._on_slider_released)
                row.addWidget(slider, 1)
                val = AdjustValueLabel()
                val.setProperty("class", "adjust_slider_value")
                val.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
                val.setFixedWidth(52)
                val.setText("0")
                val.clicked.connect(lambda k=key: self._reset_mask_slider(k))
                _wire_reset(slider, lbl, lambda k=key: self._reset_mask_slider(k))
                row.addWidget(val)
                self._mask_sliders[key] = slider
                self._mask_value_labels[key] = val
                group_col.addLayout(row)

        hint = QLabel(
            "Each mask applies its own adjustments only where painted. "
            "Brush Size / Flow / Feather / Edge Assist are under Brush "
            "while Add or Erase is armed."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        params_col.addWidget(hint)
        col.addWidget(self._mask_params_wrap)

        self._mask_pick_hint = QLabel("Click a mask to adjust it.")
        self._mask_pick_hint.setWordWrap(True)
        self._mask_pick_hint.setStyleSheet(f"color: {theme.INK_FAINT}; font-size: 11px;")
        self._mask_pick_hint.setVisible(False)
        col.addWidget(self._mask_pick_hint)

        self._mask_empty_hint = QLabel(
            "No masks yet. Use Create new mask above and pick how you want to "
            "make it."
        )
        self._mask_empty_hint.setWordWrap(True)
        self._mask_empty_hint.setStyleSheet(
            f"color: {theme.INK_FAINT}; font-size: 11px;"
        )
        col.addWidget(self._mask_empty_hint)

        sect.add_widget(container)
        self._sync_mask_controls_enabled()

    # -- host API -------------------------------------------------------

    def show_mask_group_notice(self, text: str) -> None:
        """Show the grouping result in the panel, with Undo.

        The status bar's normal message area is covered by a permanent
        widget, so a grouping that discarded adjustments has to say so here.
        """
        notice = getattr(self, "_mask_group_notice", None)
        label = getattr(self, "_mask_group_notice_text", None)
        if notice is None or label is None:
            return
        label.setText(self._localized_group_notice(str(text or "")))
        notice.setVisible(bool(text))

    def hide_mask_group_notice(self) -> None:
        notice = getattr(self, "_mask_group_notice", None)
        if notice is not None:
            notice.setVisible(False)

    @staticmethod
    def _localized_group_notice(text: str) -> str:
        """Translate the three grouping sentences, keeping the mask name."""
        import re

        moved = re.fullmatch(
            r"Grouped “(.+)”. Its adjustments moved onto the group "
            r"because the other mask had none.",
            text,
        )
        discarded = re.fullmatch(
            r"Grouped “(.+)”. Its adjustments were discarded because "
            r"the group already had adjustments. Undo restores them.",
            text,
        )
        plain = re.fullmatch(r"Grouped “(.+)”.", text)
        if moved:
            name = ImageAdjustPanelWidget._display_mask_name(moved.group(1))
            return (
                _ui_tr("Grouped")
                + f" “{name}”. "
                + _ui_tr(
                    "Its adjustments moved onto the group because the other mask had none."
                )
            )
        if discarded:
            name = ImageAdjustPanelWidget._display_mask_name(discarded.group(1))
            return (
                _ui_tr("Grouped")
                + f" “{name}”. "
                + _ui_tr(
                    "Its adjustments were discarded because the group already had adjustments. Undo restores them."
                )
            )
        if plain:
            name = ImageAdjustPanelWidget._display_mask_name(plain.group(1))
            return _ui_tr("Grouped") + f" “{name}”."
        return _ui_tr(text)

    def _sync_mask_list_height(self) -> None:
        """Grow the list with its rows, and scroll only after eight rows."""
        lst = getattr(self, "_mask_list", None)
        if lst is None:
            return
        rows = 0
        for i in range(lst.topLevelItemCount()):
            rows += 1
            item = lst.topLevelItem(i)
            if item is not None and item.isExpanded():
                rows += item.childCount()
        rows = max(1, rows)
        row_h = lst.sizeHintForRow(0) if lst.topLevelItemCount() else 0
        current = lst.topLevelItem(self.active_mask_index() or 0)
        if self.is_rail() and current is not None:
            # Only the picked mask's rows are listed; each has its own height.
            items = [current, *(current.child(i) for i in range(current.childCount()))]
            lst.setFixedHeight(4 + sum(
                max(lst.visualItemRect(it).height(), self._MASK_ICON_BOX) for it in items[:9]
            ))
            return
        if row_h <= 0:
            row_h = self._MASK_ICON_BOX + 8
        shown = min(rows, 8)
        height = shown * row_h + 8
        lst.setMinimumHeight(height)
        lst.setMaximumHeight(height)

    def _sync_mask_adjust_note(self) -> None:
        """Say when the sliders edit the whole group, not the selected part."""
        note = getattr(self, "_mask_adjust_note", None)
        if note is None:
            return
        english = (
            "whole group"
            if self.active_component_index() is not None
            else "inside the mask"
        )
        note.setProperty("_i18n_en_text", english)
        note.setText(_ui_tr(english))

    def set_mask_layer_stack(self, stack) -> None:
        """Point the section at the host's live MaskLayerStack (or None)."""
        self._mask_stack = stack
        self.hide_mask_group_notice()
        # Unbinding is a file change or a reset -- put every tool away,
        # including AI Selection. Distinct from merely having no masks, which
        # is also what a click that found nothing leaves behind: that must NOT
        # disarm AI Selection, because trying again is the obvious next move
        # (see _sync_mask_controls_enabled).
        if stack is None:
            self.disarm_mask_layer_tools()
        self._rebuild_mask_list()
        # Rule 1 from the outset. overlay_hidden defaults to False, so a
        # freshly loaded stack would start with every mask marked visible --
        # the exact state the rule exists to prevent, and one that made the
        # first click on an eye read as "hide" when the user meant "show".
        if stack is not None and getattr(stack, "layers", None):
            idx = self.active_mask_index()
            self.show_only_mask_overlay(idx if idx is not None else 0)
        self._sync_mask_create_buttons()
        self._sync_mask_truncated_banner(stack)

    def _sync_mask_truncated_banner(self, stack=None) -> None:
        banner = getattr(self, "_mask_truncated_banner", None)
        lbl = getattr(self, "_mask_truncated_lbl", None)
        if banner is None or lbl is None:
            return
        if stack is None:
            stack = self._mask_stack
        truncated = bool(stack is not None and getattr(stack, "truncated", False))
        if not truncated:
            banner.setVisible(False)
            lbl.clear()
            return
        loaded = int(getattr(stack, "truncated_loaded", 0) or len(stack.layers))
        total = int(getattr(stack, "truncated_total", 0) or 0)
        cap = int(getattr(stack, "truncated_cap", 0) or 0)
        if total > loaded:
            count = f"Loaded {loaded} of {total} masks"
        else:
            count = f"Loaded {loaded} masks"
        limit = f" (limit {cap})" if cap else ""
        lbl.setText(
            _msg(f"{count}{limit}. The rest stay safe on disk — mask edits "
            f"will not be saved until you raise the limit or keep only "
            f"these. Set RAWVIEWER_MASK_LAYERS_MAX higher, then reopen.")
        )
        banner.setVisible(True)

    def _on_mask_truncated_unlock(self) -> None:
        """User accepts dropping unloaded masks so saving can resume."""
        stack = self._mask_stack
        if stack is None or not getattr(stack, "truncated", False):
            return
        from PyQt6.QtWidgets import QMessageBox

        loaded = int(getattr(stack, "truncated_loaded", 0) or len(stack.layers))
        total = int(getattr(stack, "truncated_total", 0) or 0)
        missing = max(0, total - loaded)
        detail = (
            f"Only the {loaded} masks shown will remain. "
            f"{missing} mask(s) that did not load will be removed from "
            f"this photo the next time you save."
            if missing
            else f"Only the {loaded} masks shown will remain on the next save."
        )
        reply = QMessageBox.warning(
            self,
            _msg("Keep loaded masks only?"),
            _msg(detail) + "\n\n" + _msg("This cannot be undone from inside RAWviewer."),
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Ok:
            return
        stack.truncated = False
        stack.truncated_loaded = 0
        stack.truncated_total = 0
        stack.truncated_cap = 0
        self._sync_mask_truncated_banner(stack)
        # And the badge, which is the only trace of this state visible from
        # the other tabs -- leaving it amber at "24/29" would keep warning
        # about blocked saves that are no longer blocked.
        self._sync_mask_tab_badge()
        # Force a save so the sidecar matches the unlocked (shorter) stack
        # immediately — otherwise the next accidental Esc could leave the
        # full serial on disk and the incomplete view in memory.
        self._emit_preview_and_save()

    def mask_layer_stack(self):
        return self._mask_stack

    def active_mask_index(self) -> int | None:
        """Index of the selected MASK.

        Selecting a component inside a group reports the group: the
        adjustment sliders always target the mask that owns them, so every
        existing caller keeps working when the selection moves inside a
        group. Use active_component_index() to know where the selection
        really is.
        """
        stack = self._mask_stack
        if stack is None or not stack.layers:
            return None
        item = self._mask_list.currentItem()
        if item is None:
            return None
        row = self._mask_list._top_index(item)
        if row < 0 or row >= len(stack.layers):
            return None
        return row

    def active_component_index(self) -> int | None:
        """Index of the selected component within its group, or None.

        None means the selection is a whole mask -- either a plain one or a
        group's own row.
        """
        item = self._mask_list.currentItem()
        if item is None or item.parent() is None:
            return None
        return item.parent().indexOfChild(item)

    def _mask_tool_buttons(self) -> tuple:
        """(button, mode) for every mutually-exclusive mask tool."""
        return (
            (self._mask_paint_btn, "paint"),
            (self._mask_erase_btn, "erase"),
            (self._mask_linear_btn, "linear"),
            (self._mask_radial_btn, "radial"),
            (self._mask_ai_click_btn, "ai_click"),
            (self._mask_luma_btn, "luma"),
            (self._mask_color_btn, "color"),
        )

    def mask_layer_mode(self) -> str | None:
        for btn, mode in self._mask_tool_buttons():
            if btn.isChecked():
                return mode
        return None

    def disarm_mask_layer_tools(self) -> None:
        self._mask_block = True
        try:
            for btn, _mode in self._mask_tool_buttons():
                btn.setChecked(False)
        finally:
            self._mask_block = False
        self.mask_layer_mode_changed.emit(None)

    def arm_mask_paint(self) -> None:
        """Arm the mask Paint brush (used right after a mask is created)."""
        self.set_mask_layer_mode("paint")

    def set_mask_layer_mode(self, mode: str | None) -> bool:
        """Arm a mask brush by name, or disarm with None.

        Force-selects when ``mode`` names a tool (hotkey arming). Pass
        ``None`` (or an unknown name) to disarm. Returns whether a tool
        ended up armed.
        """
        wanted = (mode or "").strip().lower()
        for btn, name in self._mask_tool_buttons():
            if name == wanted:
                if not btn.isChecked():
                    btn.setChecked(True)  # fires _on_mask_tool_toggled
                return self.mask_layer_mode() is not None
        self.disarm_mask_layer_tools()
        return False

    def toggle_mask_layer_mode(self, mode: str) -> bool:
        """Arm ``mode`` if it is not already armed; otherwise disarm.

        Used by the P / X hotkeys so a second press puts the brush away —
        the same contract as clicking Add / Erase again.
        """
        wanted = (mode or "").strip().lower()
        if wanted not in ("paint", "erase", "ai_click", "linear", "radial", "luma", "color"):
            return False
        if self.mask_layer_mode() == wanted:
            self.disarm_mask_layer_tools()
            return False
        return self.set_mask_layer_mode(wanted)

    def select_mask_index(self, index: int) -> None:
        if 0 <= index < self._mask_list.topLevelItemCount():
            self._mask_list.setCurrentItem(self._mask_list.topLevelItem(index))

    def select_mask_component(self, mask_index: int, comp_index: int) -> None:
        if 0 <= mask_index < self._mask_list.topLevelItemCount():
            parent = self._mask_list.topLevelItem(mask_index)
            if parent is not None and 0 <= comp_index < parent.childCount():
                parent.setExpanded(True)
                self._mask_list.setCurrentItem(parent.child(comp_index))

    def _open_create_new_mask_menu(self, pos=None) -> None:
        """Lightroom-style '+ New Mask' popover menu shown when >=1 mask already exists."""
        from raw_ai_masks import ai_masks_enabled

        anchor = getattr(self, "_mask_new_menu_btn", None)
        if anchor is None:
            return
        menu = QMenu(self)
        ai_ok = ai_masks_enabled()
        buttons = getattr(self, "_mask_create_buttons", {}) or {}

        def _add_item(kind: str, label: str) -> None:
            btn = buttons.get(kind)
            act = menu.addAction(_ui_tr(label))
            if btn is not None and not btn.isEnabled():
                act.setEnabled(False)
                saved_tip = btn.property("_i18n_en_tip")
                _set_tr_tip(act, str(saved_tip) if saved_tip else btn.toolTip())
            act.triggered.connect(lambda _c=False, k=kind: self._on_mask_create_clicked(k))

        if ai_ok:
            for kind, label in (
                ("subject", "Subject"),
                ("ai_click", "Smart Object"),
                ("sky", "Sky"),
                ("face", "Face / Portrait…"),
                ("depth", "Depth"),
            ):
                if kind in buttons:
                    _add_item(kind, label)
            menu.addSeparator()
        else:
            if "face" in buttons:
                _add_item("face", "Face / Portrait…")
                menu.addSeparator()

        for kind, label in (
            ("brush", "Brush"),
            ("linear", "Linear Gradient"),
            ("radial", "Radial Gradient"),
        ):
            if kind in buttons:
                _add_item(kind, label)
        menu.addSeparator()
        for kind, label in (
            ("luma", "Luminance Range"),
            ("color", "Color Range"),
        ):
            if kind in buttons:
                _add_item(kind, label)

        if not isinstance(pos, QPoint):
            pos = anchor.mapToGlobal(anchor.rect().bottomLeft())
        menu.exec(pos)

    def _open_mask_component_menu(self, blend: str, anchor: QPushButton) -> None:
        idx = self.active_mask_index()
        if idx is None:
            return
        from raw_ai_masks import ai_masks_enabled

        menu = QMenu(self)
        basic_tools = (
            ("brush", "Brush"),
            ("linear", "Linear Gradient"),
            ("radial", "Radial Gradient"),
            ("face", "Face / Portrait…"),
            ("luma", "Luminance Range"),
            ("color", "Color Range"),
        )
        for tool_kind, label in basic_tools:
            menu.addAction(
                _ui_tr(label),
                lambda _c=False, i=idx, b=blend, t=tool_kind: self.mask_component_add_requested.emit(i, b, t),
            )
        if ai_masks_enabled():
            menu.addSeparator()
            for tool_kind, label in (
                ("ai_click", "Smart Object"),
                ("subject", "Subject"),
                ("sky", "Sky"),
                ("depth", "Depth"),
            ):
                menu.addAction(
                    _ui_tr(label),
                    lambda _c=False, i=idx, b=blend, t=tool_kind: self.mask_component_add_requested.emit(i, b, t),
                )
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _on_mask_overlay_mirror_toggled(self, checked: bool) -> None:
        btn = getattr(self, "_db_show_mask_btn", None)
        if btn is not None and btn.isChecked() != bool(checked):
            btn.setChecked(bool(checked))

    def _on_mask_overlay_mode_combo_changed(self, _index: int) -> None:
        combo = getattr(self, "_mask_overlay_mode_combo", None)
        if combo is None:
            return
        mode = str(combo.currentData() or "color")
        col_combo = getattr(self, "_mask_overlay_color_combo", None)
        if col_combo is not None:
            col_combo.setEnabled(mode in ("color", "color_bw"))
        self.mask_overlay_mode_changed.emit(mode)

    def _on_mask_overlay_color_combo_changed(self, _index: int) -> None:
        combo = getattr(self, "_mask_overlay_color_combo", None)
        if combo is None:
            return
        color = str(combo.currentData() or "ember")
        self.mask_overlay_color_changed.emit(color)

    def set_mask_overlay_mode_ui(self, mode: str) -> None:
        """Sync the hidden Masks overlay-mode combo."""
        combo = getattr(self, "_mask_overlay_mode_combo", None)
        if combo is None:
            return
        idx = combo.findData(mode)
        if idx >= 0 and combo.currentIndex() != idx:
            old = combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(old)
        col_combo = getattr(self, "_mask_overlay_color_combo", None)
        if col_combo is not None:
            col_combo.setEnabled(mode in ("color", "color_bw"))

    _MASK_OVERLAY_COLORS = (
        ("ember", "Ember"),
        ("red", "Red"),
        ("green", "Green"),
        ("white", "White"),
        ("black", "Black"),
    )

    def _open_mask_overlay_color_menu(self, pos) -> None:
        """Right-click Overlay: pick the tint colour (the only overlay style)."""
        btn = getattr(self, "_mask_show_overlay_btn", None)
        combo = getattr(self, "_mask_overlay_color_combo", None)
        if btn is None:
            return
        current = str(combo.currentData() or "ember") if combo is not None else "ember"
        menu = QMenu(btn)
        menu.addSection(_msg("Overlay colour"))
        for col_id, col_lbl in self._MASK_OVERLAY_COLORS:
            act = menu.addAction(col_lbl)
            act.setCheckable(True)
            act.setChecked(col_id == current)
            act.triggered.connect(lambda _c=False, c=col_id: self._set_mask_overlay_color(c))
        menu.exec(btn.mapToGlobal(pos))

    def _set_mask_overlay_color(self, color: str) -> None:
        combo = getattr(self, "_mask_overlay_color_combo", None)
        if combo is not None:
            idx = combo.findData(color)
            if idx >= 0 and combo.currentIndex() != idx:
                combo.setCurrentIndex(idx)  # emits mask_overlay_color_changed
                return
        self.mask_overlay_color_changed.emit(color)

    def set_mask_overlay_color_ui(self, color: str) -> None:
        combo = getattr(self, "_mask_overlay_color_combo", None)
        if combo is None:
            return
        idx = combo.findData(color)
        if idx >= 0 and combo.currentIndex() != idx:
            old = combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(old)

    def mask_overlay_mode_ui(self) -> str:
        combo = getattr(self, "_mask_overlay_mode_combo", None)
        return str(combo.currentData() or "color") if combo is not None else "color"

    def mask_overlay_color_ui(self) -> str:
        combo = getattr(self, "_mask_overlay_color_combo", None)
        return str(combo.currentData() or "ember") if combo is not None else "ember"

    def _rebuild_mask_list(self) -> None:
        self._mask_block = True
        try:
            prev_row = self.active_mask_index() or 0
            self._mask_list.clear()
            stack = self._mask_stack
            layers = stack.layers if stack is not None else []
            for i, layer in enumerate(layers):
                item = QTreeWidgetItem([self._mask_row_label(layer, i)])
                icon = self._mask_row_icon(layer)
                if icon is not None:
                    item.setIcon(0, icon)
                # No check box: a click selects the row. The check state used
                # to double as an enable toggle, which made a single click
                # ambiguous -- "did I select this or turn it off?". Qt sets
                # the checkable flag by default, so it must be cleared.
                item.setFlags(
                    (item.flags() | Qt.ItemFlag.ItemIsEditable)
                    & ~Qt.ItemFlag.ItemIsUserCheckable
                    & ~Qt.ItemFlag.ItemIsDropEnabled
                    | Qt.ItemFlag.ItemIsDragEnabled
                )
                self._apply_mask_row_visibility(
                    item, layer, selected=(i == (self.active_mask_index() or 0))
                )
                if getattr(layer, "is_group", False):
                    # Drops land ON a mask to group with it, so a group must
                    # accept them; a component row must not, since two-level
                    # nesting is the whole model.
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsDropEnabled)
                    for comp in layer.components:
                        child = QTreeWidgetItem([self._component_label(comp)])
                        child_icon = self._mask_row_icon(comp)
                        if child_icon is not None:
                            child.setIcon(0, child_icon)
                        # Draggable so it can be pulled out of the group;
                        # never a drop target, since the model is two levels.
                        child.setFlags(
                            (child.flags() | Qt.ItemFlag.ItemIsEditable
                             | Qt.ItemFlag.ItemIsDragEnabled)
                            & ~Qt.ItemFlag.ItemIsUserCheckable
                            & ~Qt.ItemFlag.ItemIsDropEnabled
                        )
                        # No eye on a component: see _on_mask_row_clicked.
                        item.addChild(child)
                else:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsDropEnabled)
                self._mask_list.addTopLevelItem(item)
                item.setExpanded(True)
            if layers:
                row = min(max(0, prev_row), len(layers) - 1)
                self._mask_list.setCurrentItem(self._mask_list.topLevelItem(row))
            # A mask that was just made is the user's pick: show its sliders.
            seen = int(getattr(self, "_mask_count_seen", 0) or 0)
            if len(layers) > seen:
                self._mask_params_revealed = True
            self._mask_count_seen = len(layers)
            self._sync_mask_row_highlight()
        finally:
            self._mask_block = False
        self._refresh_mask_row_eyes()
        self._sync_mask_list_height()
        self._sync_mask_adjust_note()
        self._sync_mask_sliders_from_active()
        self._sync_mask_controls_enabled()
        self._sync_mask_tab_badge()
        self.mask_selection_changed.emit()

    def set_ai_tool_used(self, kind: str, used: bool) -> None:
        """Disable a one-shot AI tool whose mask this photo already has.

        Smart Object and Sky return the same result every time -- pressing
        either again cannot find "the next" object, it just repeats itself.
        Leaving the button live and explaining afterwards makes the user
        discover that by failing; the button says so up front instead.

        AI Selection is never disabled: every click genuinely adds something.

        Both the hidden arming button and the visible Create-section button
        have to move together. The arming buttons are the state machine; the
        Create buttons are what the user actually presses. Disabling only the
        hidden one left the Create button live with no explanation.
        """
        # Label lookup first, and it is what decides whether this kind is a
        # one-shot AI tool at all. Keying off the buttons instead would admit
        # any kind present in _mask_create_buttons -- brush and ai_click --
        # and then raise KeyError on the label.
        label = {
            "subject": "Subject",
            "sky": "Sky",
            "depth": "Depth",
            "bokeh": "Blur background",
        }.get(kind)
        if label is None:
            return
        arming = {
            "subject": getattr(self, "_mask_ai_subject_btn", None),
            "sky": getattr(self, "_mask_ai_sky_btn", None),
            "depth": getattr(self, "_mask_ai_depth_btn", None),
            "bokeh": getattr(self, "_mask_ai_bokeh_btn", None),
        }.get(kind)
        create = getattr(self, "_mask_create_buttons", {}).get(kind)
        if arming is None and create is None:
            return
        if not hasattr(self, "_ai_tool_tips"):
            self._ai_tool_tips = {}
        used_tip = (
            f"{label} — already masked in this photo.\n\n"
            f"It would return exactly the same selection again. Select the "
            f"existing\n{label} mask to adjust it, delete it to start over, "
            f"or use Smart Object\nto pick a specific object instead."
        )
        if arming is not None:
            saved_tip = arming.property("_i18n_en_tip")
            self._ai_tool_tips.setdefault(
                kind, str(saved_tip) if saved_tip else arming.toolTip()
            )
            arming.setEnabled(not used)
            _set_tr_tip(arming, used_tip if used else self._ai_tool_tips[kind])
        if create is not None:
            create.setEnabled(not used)
            _set_tr_tip(
                create,
                used_tip
                if used
                else self._MASK_CREATE_TIPS.get(kind, create.toolTip()),
            )

    def set_ai_mask_tools_enabled(self, enabled: bool) -> None:
        """Enable/disable every AI mask control for a busy wait.

        Covers both the hidden arming buttons and the visible Create
        buttons. Callers that re-enable must then re-apply ``set_ai_tool_used``
        for any one-shot tool whose mask already exists, or a cancelled wait
        would leave a used tool live again.
        """
        for name in (
            "_mask_ai_subject_btn",
            "_mask_ai_sky_btn",
            "_mask_ai_depth_btn",
            "_mask_ai_bokeh_btn",
            "_mask_ai_click_btn",
        ):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(enabled)
        for kind in ("subject", "sky", "depth", "bokeh", "ai_click"):
            btn = getattr(self, "_mask_create_buttons", {}).get(kind)
            if btn is not None:
                btn.setEnabled(enabled)

    def _mirror_brush_value(self, target, value: int) -> None:
        """Copy a brush value to its twin without triggering it back."""
        if target is None or target.value() == int(value):
            return
        target.blockSignals(True)
        try:
            target.setValue(int(value))
        finally:
            target.blockSignals(False)
        # blockSignals above suppresses the twin's valueChanged, and for these
        # three sliders valueChanged is the ONLY thing that emits
        # dodge_burn_brush_changed. So setting Brush Size from the Masks tab
        # moved the number everywhere and never told the cursor: the ring on
        # screen stayed exactly as it was, which reads as a dead control.
        #
        # This used to emit target.sliderReleased instead. Nothing connects
        # sliderReleased on _db_size/_db_strength/_db_feather, so it reached
        # nothing at all.
        self.dodge_burn_brush_changed.emit()

    def _mirror_brush_checked(self, target, checked: bool) -> None:
        """Copy a checkable brush toggle to its twin without echoing."""
        if target is None or bool(target.isChecked()) == bool(checked):
            return
        target.blockSignals(True)
        try:
            target.setChecked(bool(checked))
        finally:
            target.blockSignals(False)

    _MASK_ICON_BOX = 34

    @classmethod
    def _apply_mask_row_visibility(cls, item, layer, selected: bool = False) -> None:
        """Draw one row's overlay eye.

        The eye only shows or hides the coloured overlay. The adjustment
        still applies. Unselected rows keep a readable name and an open eye,
        because only the selected mask's overlay is drawn -- a slashed eye
        on every other row looked as if those masks were turned off.
        """
        overlay_on = selected and not bool(getattr(layer, "overlay_hidden", False))
        item.setIcon(1, _mask_eye_icon(overlay_on or not selected, cls._MASK_ICON_BOX))
        if selected and not overlay_on:
            tip = "Show this mask's overlay again — the adjustment still applies"
        elif selected:
            tip = "Hide this mask's overlay — the adjustment still applies"
        else:
            tip = "Overlay only — select this mask to show its overlay. The adjustment still applies"
        item.setToolTip(1, _ui_tr(tip))
        # Only the selected row greys out when its own overlay is hidden.
        # Other rows stay readable: their overlay is simply not the one on screen.
        name_on = (not selected) or overlay_on
        item.setForeground(0, QBrush(QColor(theme.INK if name_on else theme.INK_FAINT)))

    def _on_mask_row_clicked(self, item, column: int) -> None:
        """A click in the eye column toggles that row; column 0 selects."""
        if self._mask_block or column != 1 or item is None:
            return
        stack = self._mask_stack
        if stack is None:
            return
        row = self._mask_list._top_index(item)
        if not (0 <= row < len(stack.layers)):
            return
        if item.parent() is not None:
            # Component rows carry no eye: the overlay is built from the
            # top-level layers, and _combined_alpha_at folds a group's parts
            # together without consulting overlay_hidden, so a per-component
            # eye could never change anything on screen.
            return
        layer = stack.layers[row]
        # No touch(), no _emit_preview_and_save(): this shows or hides a tint
        # and changes nothing about the photo. Versioning the layer would
        # throw away a correct composite and re-render the frame to produce
        # identical pixels, and saving would write a sidecar for something
        # that is not an edit.
        if getattr(layer, "overlay_hidden", False):
            # Showing this one hides the rest (rule 1), and switches the
            # overlay on -- otherwise the click changes a flag nothing is
            # drawing and the control looks dead.
            self.show_only_mask_overlay(row)
            self._set_mask_overlay_visible(True)
        else:
            layer.overlay_hidden = True
            self._mask_block = True
            try:
                self._apply_mask_row_visibility(
                    item, layer, selected=(row == self.active_mask_index())
                )
            finally:
                self._mask_block = False
        self.mask_coverage_changed.emit()

    def _mask_row_icon(self, layer, box: int | None = None):
        """The mask's actual shape, white on black, for its row.

        A row that says "Mask 3" tells you nothing about which region it
        covers; the shape is recognisable at a glance, the way a layer
        thumbnail is in any editor. Rendered from the layer's own coverage
        (or generated, for a gradient) so it is the mask, not an illustration.

        That means the INVERTED coverage for an inverted layer. Drawing the
        raw alpha showed the painted region -- which is precisely the part an
        inverted mask does not cover -- so the thumbnail claimed the opposite
        of what the mask did, and the two rows of a mask and its inverted
        copy were indistinguishable.

        Aspect is preserved inside a square box: a portrait mask drawn as a
        square would misreport where its coverage sits.
        """
        from PyQt6.QtGui import QIcon, QImage, QPixmap

        try:
            import numpy as np

            box = box or self._MASK_ICON_BOX
            h, w = layer.alpha.shape[:2]
            if h < 1 or w < 1:
                return None
            scale = float(box) / float(max(h, w))
            th, tw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))

            cache = getattr(self, "_mask_icon_cache", None)
            if cache is None:
                cache = self._mask_icon_cache = {}
            key = (
                id(layer),
                int(getattr(layer, "version", 0)),
                bool(getattr(layer, "invert", False)),
                th,
                tw,
            )
            hit = cache.get(key)
            if hit is not None:
                return hit

            alpha = layer.effective_alpha_at(th, tw)
            grey = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
            buf = np.ascontiguousarray((grey * 255.0).astype(np.uint8))
            img = QImage(buf.data, tw, th, buf.strides[0], QImage.Format.Format_Grayscale8)
            icon = QIcon(QPixmap.fromImage(img.copy()))

            # Bounded: a long session editing many photos would otherwise keep
            # every mask thumbnail it has ever drawn.
            if len(cache) > 128:
                cache.clear()
            cache[key] = icon
            return icon
        except Exception:
            return None

    def _sync_mask_brush_visible(self) -> None:
        """Show the Brush sliders only while a mask brush is armed."""
        wrap = getattr(self, "_mask_brush_wrap", None)
        if wrap is None:
            return
        wrap.setVisible(self.mask_layer_mode() in ("paint", "erase"))

    def _sync_mask_tab_badge(self) -> None:
        """Show how many masks this photo has on the Masks tab itself.

        Without it, the only way to learn whether a photo carries masks is to
        leave the tab you are on and look -- and a mask you have forgotten
        about is exactly the one that makes an edit confusing.
        """
        tabs = getattr(self, "_panel_tabs", None)
        if tabs is None:
            return
        stack = getattr(self, "_mask_stack", None)
        count = len(getattr(stack, "layers", []) or []) if stack is not None else 0
        truncated = bool(stack is not None and getattr(stack, "truncated", False))
        if truncated:
            # "24/29", not "24". A bare count is a lie here -- it names what
            # loaded as though it were what the photo has, and the difference
            # between those two numbers is the whole problem.
            total = int(getattr(stack, "truncated_total", 0) or 0)
            loaded = int(getattr(stack, "truncated_loaded", 0) or count)
            # Same guard the banner and the status message use: the total is
            # not always known (cap hit exactly, or a total of 0), and without
            # it this read "Only 24 of this photo's 0 masks loaded."
            if total > loaded:
                text = f"{loaded}/{total}"
                headline = f"Only {loaded} of this photo's {total} masks loaded."
            else:
                text = str(loaded)
                headline = f"Only {loaded} masks loaded — the limit was reached."
            tip = (
                f"{headline}\n\n"
                "Mask edits are not being saved, so the ones that did not "
                "load stay safe on disk. Open the Masks tab to raise the "
                "limit or to keep just these."
            )
        else:
            text = str(count) if count else ""
            tip = ""
        tabs.set_badge(1, text, alert=truncated)
        tabs.set_tab_tooltip(1, tip)

    # -- internals ------------------------------------------------------

    def _active_mask_layer(self):
        idx = self.active_mask_index()
        if idx is None:
            return None
        return self._mask_stack.layers[idx]

    # How each creation tool behaves once picked, and what to tell the user
    # it is waiting for. "" means the tool acts immediately and there is
    # nothing to wait for.
    #
    # AI Selection leads the AI group deliberately. It is the cheapest of them
    # by an order of magnitude -- 0.8s to analyse the photo and ~0.2s per
    # click, against 13s for Smart Object -- and it needs no extra download,
    # since its 43 MB is already on disk for any of this to work while Smart
    # Object pulls 214 MB on first press. Reaching for it first is right far
    # more often than not, so it is the one placed under the reaching hand.
    #
    # Smart Object stays, and stays second rather than being dropped: it needs
    # no aiming, it returns ONE mask spanning objects that would each need
    # their own click, and it resolves fine structure that SAM rounds off.
    # Measured on a real frame the two agree on WHAT to select (IoU 0.976) --
    # the difference is edge quality, which is the whole product of a mask.
    _MASK_CREATE_ITEMS = (
        ("brush", "New brush mask", "New empty mask — then press P to paint.", False),
        ("linear", "Linear Gradient", "Drag across the photo to place a linear gradient.", False),
        ("radial", "Radial Gradient", "Drag from center outward to place a radial gradient.", False),
        ("face", "Face / Portrait", "", False),
        ("luma", "Luminance", "Click a tone to mask that brightness band.", False),
        ("color", "Color", "Click a colour to mask similar pixels.", False),
        ("ai_click", "Smart Object", "Click an object (AI + Edge · Depth · Color · Luma).", True),
        ("subject", "Subject", "", True),
        ("sky", "Sky", "", True),
        ("depth", "Depth", "", True),
    )

    # Longer form for the buttons, which have room for a tooltip.
    _MASK_CREATE_TIPS = {
        "brush": "New brush mask — start a NEW empty mask.\n\n"
                 "Does not arm the paint brush — press P (or Paint this mask) to "
                 "paint coverage into it.\n"
                 "To grow a mask you already have, select it and use Paint this mask.",
        "linear": "Linear Gradient — drag across the photo.\n\n"
                  "Full coverage on the start side, smoothly fading across the "
                  "dragged transition band to zero on the end side.\n"
                  "Great for graduated sky darkening or foreground lifts.",
        "radial": "Radial Gradient — drag from center outward.\n\n"
                  "Creates a soft elliptical mask centered where you press.\n"
                  "Use Invert (I) to turn it into a spotlight / vignette.",
        "face": "Face / Portrait — detect faces and create targeted masks.\n\n"
                "Choose All People or individual faces, then pick Face Skin, "
                "Eyes, Eyebrows, Lips, Teeth, or Full Face.\n"
                "Also reports Eyes Open / Blink status per face (0 MB on macOS Vision).",
        "luma": "Luminance — click a tone on the photo.\n\n"
                "Masks pixels of similar brightness (soft band around the "
                "sampled tone).\n"
                "Useful for skies, skin midtones, or lifting shadows without "
                "painting.\n"
                "Refine afterwards with Add / Erase.",
        "color": "Color — click a colour on the photo.\n\n"
                 "Masks pixels near that sample in RGB.\n"
                 "Good for a jacket, foliage, or a painted wall.\n"
                 "Refine afterwards with Add / Erase.",
        "subject": "Subject — one press, no aiming.\n\n"
                   "Finds whatever stands out and masks it. When the camera "
                   "recorded an AF / focus point, that point biases which "
                   "object is kept if several stand out.\n\n"
                   "It returns ONE mask: if two people stand together they "
                   "come back in the same one. Includes live Smart Refine "
                   "(Edge Snap + Depth / Color / Luminance). To mask just one "
                   "specific object, use Smart Object.",
        "sky": "Sky — one press.\n\nMasks the sky. If the photo has none, "
               "nothing is added and it says so.",
        "depth": "Depth — one press.\n\nMasks by distance, not by subject: "
                 "strongest on the nearest things,\nfading to nothing on the "
                 "farthest. A fade rather than a cutout.\n\n"
                 "Raise Blur on this mask for continuous depth of field "
                 "(Focus picks the sharp plane; default keeps the near "
                 "subject sharp).\n"
                 "Invert it to grade the background with other sliders "
                 "instead.",
        "bokeh": "Blur background — one press.\n\n"
                 "Keeps the focused subject sharp and blurs the rest. When "
                 "the camera recorded an AF / focus point, that is the "
                 "subject; otherwise whatever stands out.\n\n"
                 "Writes Invert + Blur Amount on a new mask. Turn Amount down "
                 "or Ctrl+Z to undo. Not a Depth map — one blur on the "
                 "background, not a continuous falloff.",
        "ai_click": "Smart Object — click to pick any object with multi-cue refinement.\n\n"
                    "Combines AI Selection + Edge Snap by default, with live opt-in "
                    "Depth, Color, and Luminance matching in Smart Refine.\n"
                    "Left-click to include, Right-click or Alt+click to exclude.",
    }

    # Creation tools that stay armed waiting for a click or drag on the photo.
    # Brush is NOT included: it only creates an empty mask; P / Add arms paint.
    _MASK_ARMED_KINDS = ("linear", "radial", "ai_click", "luma", "color")

    _MASK_CREATE_SHORT = {
        "brush": "New brush",
        "linear": "Linear",
        "radial": "Radial",
        "face": "Face",
        "luma": "Luminance",
        "color": "Color",
        "ai_click": "Smart",
        "subject": "Subject",
        "sky": "Sky",
        "depth": "Depth",
    }

    def _set_mask_create_compact(self, compact: bool) -> None:
        """Lay the create buttons out with full labels, or short ones.

        The same buttons either way, so enable state, the "already masked"
        tooltip and the lit armed tool carry across the switch. Short labels
        stay on the buttons after the first mask: an icon-only row hid which
        tool each button starts.
        """
        compact = bool(compact)
        if getattr(self, "_mask_create_compact", None) == compact:
            return
        grid = getattr(self, "_mask_create_grid", None)
        buttons = getattr(self, "_mask_create_buttons", {}) or {}
        if grid is None:
            return
        self._mask_create_compact = compact
        for btn in buttons.values():
            grid.removeWidget(btn)
        for c in range(max(2, len(buttons))):
            grid.setColumnStretch(c, 0)
        for slot, (kind, btn) in enumerate(buttons.items()):
            full = self._mask_create_labels.get(kind, "")
            label = self._MASK_CREATE_SHORT.get(kind, full) if compact else full
            _set_tr_text(btn, label)
            btn.setMinimumWidth(0)
            btn.setAccessibleName(full)
            # Two columns keep the names readable in the narrow mask panel.
            # One row of ten labelled buttons does not fit.
            grid.addWidget(btn, slot // 2, slot % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        head = getattr(self, "_mask_create_head", None)
        if head is not None:
            head.setVisible(True)

    def _make_mask_create_button(self, kind: str, label: str) -> QPushButton:
        """One creation tool as a button.

        The armed kinds are checkable so the button stays lit while the tool
        waits for a drag or a click -- the same feedback the tool buttons gave
        before they moved behind a menu. Clicking a lit one puts it away.
        """
        btn = QPushButton(label)
        _set_tr_text(btn, label)
        btn.setObjectName("adjust_db_btn")
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        _set_tr_tip(btn, self._MASK_CREATE_TIPS.get(kind, ""))
        icon_name = _MASK_CREATE_ICONS.get(kind)
        if icon_name:
            _apply_tool_icon(btn, icon_name)
        if kind in self._MASK_ARMED_KINDS:
            btn.setCheckable(True)
        btn.clicked.connect(lambda _c=False, k=kind: self._on_mask_create_clicked(k))
        return btn

    def _mask_create_kind_armed(self, kind: str) -> bool:
        btn = {
            "linear": getattr(self, "_mask_linear_btn", None),
            "radial": getattr(self, "_mask_radial_btn", None),
            "ai_click": getattr(self, "_mask_ai_click_btn", None),
            "luma": getattr(self, "_mask_luma_btn", None),
            "color": getattr(self, "_mask_color_btn", None),
        }.get(kind)
        return bool(btn is not None and btn.isChecked())

    def _on_mask_create_clicked(self, kind: str) -> None:
        """Arm the tool, or put it away if it was already armed."""
        if kind in self._MASK_ARMED_KINDS and self._mask_create_kind_armed(kind):
            self.disarm_mask_layer_tools()
        else:
            self._on_mask_create(kind)
        self._sync_mask_create_buttons()

    def _sync_mask_create_buttons(self) -> None:
        """Light the button whose tool is armed.

        Driven FROM the arming buttons, not the other way round: those are
        still the state machine (mutual exclusion, disarm_*, the canvas
        cursor), so a tool armed by a hotkey or disarmed on navigation lights
        and unlights these correctly without a second source of truth.
        """
        for kind in self._MASK_ARMED_KINDS:
            btn = getattr(self, "_mask_create_buttons", {}).get(kind)
            if btn is None:
                continue
            want = self._mask_create_kind_armed(kind)
            if btn.isChecked() != want:
                blocked = btn.blockSignals(True)
                btn.setChecked(want)
                btn.blockSignals(blocked)

    def _on_mask_create(self, kind: str) -> None:
        """Start a new mask with ``kind``.

        Only the brush needs a layer made for it here. Every other tool
        creates its own on completion, so arming it must not leave an
        empty mask behind if the user changes their mind.

        Brush creates an empty mask and leaves the paint brush disarmed —
        press P (or click Add) to paint. Auto-arming made the next P put
        the brush away instead of starting a stroke.
        """
        self.disarm_mask_layer_tools()
        if kind == "brush":
            self.mask_add_requested.emit()
        elif kind == "face":
            self.mask_face_requested.emit()
        elif kind == "linear":
            self._mask_linear_btn.setChecked(True)
        elif kind == "radial":
            self._mask_radial_btn.setChecked(True)
        elif kind == "ai_click":
            self._mask_ai_click_btn.setChecked(True)
        elif kind == "luma":
            self._mask_luma_btn.setChecked(True)
        elif kind == "color":
            self._mask_color_btn.setChecked(True)
        else:
            self.mask_ai_requested.emit(kind)
        self._sync_mask_armed_hint()

    def _sync_mask_armed_hint(self) -> None:
        """Say what the armed tool is waiting for, or nothing if none is."""
        label = getattr(self, "_mask_armed_hint", None)
        if label is None:
            return
        mode = self.mask_layer_mode()
        hint = ""
        if mode in ("ai_click", "linear", "radial", "luma", "color"):
            hint = next(
                (h for k, _l, h, _ai in self._MASK_CREATE_ITEMS if k == mode), ""
            )
        label.setText(hint)
        label.setVisible(bool(hint))
        self._mask_luma_map_btn.setVisible(mode == "luma")
        self._sync_inspection()

    def _sync_inspection(self, *_args, force: bool = False) -> None:
        want = ""
        if self._dust_show_btn.isChecked() and self.panel_tab() == 3:
            want = "spots"
        if self.mask_layer_mode() == "luma" and self._mask_luma_map_btn.isChecked():
            want = "luma"
        if want != getattr(self, "_inspection", "") or (force and want):
            self._inspection = want
            self.inspection_requested.emit(want)

    def reset_mask_pick(self, layer_count: int = 0) -> None:
        """A different photo: list its masks, but wait for a pick to show sliders.

        Called by the host when the file changes -- not from
        set_mask_layer_stack, because undo / redo / delete also hand over a
        new stack object and must not hide the sliders the user is using.
        Call it before set_mask_layer_stack so the photo's existing masks do
        not count as newly made ones.
        """
        self._mask_params_revealed = False
        self._mask_count_seen = max(0, int(layer_count or 0))
        self._sync_mask_row_highlight()
        self._sync_mask_controls_enabled()

    def _on_mask_row_pressed(self, item, column: int) -> None:
        """Clicking a mask's name picks it: its adjustment sliders appear."""
        if item is None or column == 1:  # column 1 is the overlay eye
            return
        self._reveal_mask_params()

    def _reveal_mask_params(self) -> None:
        if getattr(self, "_mask_params_revealed", False):
            return
        self._mask_params_revealed = True
        self._sync_mask_row_highlight()
        self._sync_mask_controls_enabled()
        # A pick is a selection as far as the host is concerned (gradient
        # handles appear for a picked gradient).
        self.mask_selection_changed.emit()

    def _copy_mask_settings(self, index: int) -> None:
        """Remember mask ``index``'s adjustment sliders (not its coverage).

        Kept on the panel, which outlives photo changes, so settings copied
        here paste onto a mask on the next photo too.
        """
        stack = self._mask_stack
        if stack is None or not (0 <= index < len(stack.layers)):
            return
        layer = stack.layers[index]
        self._mask_settings_clipboard = {
            "adjustments": dict(getattr(layer, "adjustments", None) or {}),
            "amount": float(getattr(layer, "amount", 1.0) or 1.0),
        }

    def _paste_mask_settings(self, index: int) -> None:
        clip = getattr(self, "_mask_settings_clipboard", None)
        stack = self._mask_stack
        if not clip or stack is None or not (0 <= index < len(stack.layers)):
            return
        self.mask_settings_paste_requested.emit(
            int(index),
            {"adjustments": dict(clip["adjustments"]), "amount": float(clip["amount"])},
        )

    def mask_is_picked(self) -> bool:
        """True once the user has picked a mask (its sliders are showing)."""
        return bool(getattr(self, "_mask_params_revealed", False))

    def _sync_mask_row_highlight(self) -> None:
        """Highlight the current row only once the user has picked a mask.

        The list always keeps a current row -- the brush, P and the mask
        actions need a target -- but until the user picks one, showing it
        selected would claim a choice they never made, next to sliders that
        are not shown.
        """
        lst = getattr(self, "_mask_list", None)
        if lst is None:
            return
        if getattr(self, "_mask_params_revealed", False):
            cur = lst.currentItem()
            if cur is not None and not cur.isSelected():
                cur.setSelected(True)
        else:
            lst.clearSelection()

    def _sync_mask_controls_enabled(self) -> None:
        has_layer = self.active_mask_index() is not None
        revealed = bool(getattr(self, "_mask_params_revealed", False))
        wrap = getattr(self, "_mask_params_wrap", None)
        if wrap is not None:
            # Sliders only for a mask the user has picked (row click, a new
            # mask, or picking up the brush on it).
            wrap.setVisible(has_layer and revealed)
        pick_hint = getattr(self, "_mask_pick_hint", None)
        if pick_hint is not None:
            pick_hint.setVisible(has_layer and not revealed)
        empty_hint = getattr(self, "_mask_empty_hint", None)
        if empty_hint is not None:
            empty_hint.setVisible(not has_layer)
        lst = getattr(self, "_mask_list", None)
        if lst is not None:
            # An empty list box is just a hole in the panel.
            lst.setVisible(has_layer)
        hint = getattr(self, "_mask_drag_hint", None)
        if hint is not None:
            count = lst.topLevelItemCount() if lst is not None else 0
            hint.setVisible(has_layer and count > 1)
        for attr in (
            "_mask_stack_head",
            "_mask_this_wrap",
            "_mask_compose_wrap",
        ):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.setVisible(has_layer)
        # Create stays at the top: full labels while there are no masks,
        # short labels once there are, so each tool is still named.
        create_wrap = getattr(self, "_mask_create_wrap", None)
        if create_wrap is not None:
            create_wrap.setVisible(True)
            self._set_mask_create_compact(has_layer)
        if not has_layer:
            self._sync_mask_brush_visible()
        self._sync_mask_smart_refine_visible()
        # Create stays available with no masks yet -- it is the only way to
        # get the first one, and the empty hint points at it.
        for btn in (
            self._mask_del_btn,
            self._mask_dup_btn,
            self._mask_paint_btn,
            self._mask_erase_btn,
            self._mask_invert_btn,
            self._mask_effect_btn,
            getattr(self, "_mask_comp_add_btn", None),
            getattr(self, "_mask_comp_sub_btn", None),
            getattr(self, "_mask_comp_int_btn", None),
            getattr(self, "_mask_reset_btn", None),
        ):
            if btn is not None:
                btn.setEnabled(has_layer)
        amt_sl = getattr(self, "_mask_amount_slider", None)
        if amt_sl is not None:
            amt_sl.setEnabled(has_layer)
        for slider in (*self._mask_sliders.values(), *self._mask_edge_sliders.values()):
            slider.setEnabled(has_layer)
        self._sync_mask_strip()
        # A paint or erase brush with no mask has nothing to act on. AI
        # Selection does: it creates its own mask from the click. Disarming it
        # here meant that a click which found nothing -- which adds no layer --
        # put the tool away, so the user had to re-arm it before every retry,
        # and retrying is exactly what "nothing there" calls for.
        if not has_layer and self.mask_layer_mode() in ("paint", "erase"):
            self.disarm_mask_layer_tools()

    def _sync_mask_sliders_from_active(self) -> None:
        layer = self._active_mask_layer()
        self._mask_block = True
        try:
            defaults = {"BlurFocus": 100.0}
            for key, _label, _lo, _hi, div in self._MASK_SLIDER_SPECS:
                slider = self._mask_sliders[key]
                if layer is None:
                    val = float(defaults.get(key, 0.0))
                else:
                    val = float(layer.adjustments.get(key, defaults.get(key, 0.0)))
                slider.setValue(int(round(val * div)))
                self._update_mask_value_label(key)
            amt_sl = getattr(self, "_mask_amount_slider", None)
            amt_lbl = getattr(self, "_mask_amount_value", None)
            if amt_sl is not None:
                pct = int(round(float(getattr(layer, "amount", 1.0)) * 100.0)) if layer is not None else 100
                pct = max(0, min(200, pct))
                amt_sl.setValue(pct)
                if amt_lbl is not None:
                    amt_lbl.setText(f"{pct}%")
            target = self._mask_edge_target()
            for field, slider in self._mask_edge_sliders.items():
                slider.setValue(int(round(getattr(target, field, 0.0))) if target else 0)
                self._on_mask_edge_changed(field, slider.value())  # label only: blocked
            self._mask_invert_btn.setChecked(bool(layer.invert) if layer is not None else False)
            effect = getattr(self, "_mask_effect_btn", None)
            if effect is not None:
                effect.setChecked(bool(layer.enabled) if layer is not None else True)
            self._sync_mask_smart_refine_from_layer(layer)
        finally:
            self._mask_block = False

    def _sync_mask_smart_refine_visible(self) -> None:
        wrap = getattr(self, "_mask_smart_refine_wrap", None)
        if wrap is None:
            return
        layer = self._active_mask_layer()
        has_sr = layer is not None and isinstance(getattr(layer, "smart_refine", None), dict)
        wrap.setVisible(bool(has_sr))

    def _sync_mask_smart_refine_from_layer(self, layer) -> None:
        wrap = getattr(self, "_mask_smart_refine_wrap", None)
        if wrap is None:
            return
        sr = getattr(layer, "smart_refine", None) if layer is not None else None
        if not isinstance(sr, dict):
            wrap.setVisible(False)
            return
        wrap.setVisible(True)
        for chk_key, sl_key, default_on, default_val in (
            ("edge_snap", "edge_strength", True, 60),
            ("depth_enabled", "depth_tolerance", False, 30),
            ("color_enabled", "color_tolerance", False, 30),
            ("luma_enabled", "luma_tolerance", False, 30),
        ):
            chk = self._mask_sr_checks.get(chk_key)
            sl = self._mask_sr_sliders.get(sl_key)
            lbl = self._mask_sr_labels.get(sl_key)
            on = bool(sr.get(chk_key, default_on))
            val = int(round(float(sr.get(sl_key, default_val))))
            if chk is not None:
                chk.setChecked(on)
            if sl is not None:
                sl.setValue(val)
                sl.setEnabled(on)
            if lbl is not None:
                lbl.setText(f"{val}%")

    def _on_mask_smart_refine_ui_changed(self) -> None:
        if self._mask_block:
            return
        idx = self.active_mask_index()
        layer = self._active_mask_layer()
        if idx is None or layer is None:
            return
        sr = getattr(layer, "smart_refine", None)
        if not isinstance(sr, dict):
            return
        updated = dict(sr)
        for chk_key, sl_key in (
            ("edge_snap", "edge_strength"),
            ("depth_enabled", "depth_tolerance"),
            ("color_enabled", "color_tolerance"),
            ("luma_enabled", "luma_tolerance"),
        ):
            chk = self._mask_sr_checks.get(chk_key)
            sl = self._mask_sr_sliders.get(sl_key)
            if chk is not None:
                updated[chk_key] = bool(chk.isChecked())
            if sl is not None:
                updated[sl_key] = int(sl.value())
        layer.smart_refine = updated
        self.mask_smart_refine_changed.emit(int(idx), dict(updated))

    def _update_mask_value_label(self, key: str) -> None:
        spec = next(s for s in self._MASK_SLIDER_SPECS if s[0] == key)
        div = spec[4]
        v = self._mask_sliders[key].value() / div
        lbl = self._mask_value_labels[key]
        if key in ("Blur", "BlurFocus", "Sharpness", "Defringe", "Fog", "SkinEven"):
            lbl.setText(f"{v:.0f}" if div == 1.0 else f"{v:.2f}")
        else:
            lbl.setText(f"{v:+.2f}" if div != 1.0 else f"{v:+.0f}")

    def _on_mask_row_changed(self, _row: int) -> None:
        if self._mask_block:
            return
        self._refresh_mask_row_eyes()
        self._sync_mask_adjust_note()
        self._sync_mask_sliders_from_active()
        self._sync_mask_controls_enabled()
        # Rule 1 again: with the overlay up, it follows the selection rather
        # than leaving a tint on the mask you just navigated away from.
        if self.dodge_burn_show_mask():
            idx = self.active_mask_index()
            if idx is not None:
                self.show_only_mask_overlay(idx)
                self.mask_coverage_changed.emit()
        self.mask_selection_changed.emit()

    def _on_mask_item_changed(self, item, column: int = 0) -> None:
        """Rename in place. Visibility lives in column 1, not a check box."""
        if self._mask_block or column != 0:
            return
        stack = self._mask_stack
        if stack is None or item is None:
            return
        row = self._mask_list._top_index(item)
        if not (0 <= row < len(stack.layers)):
            return
        layer = stack.layers[row]
        if item.parent() is None:
            edited = self._strip_inverted_suffix(item.text(0))
            layer.name = self._canonical_mask_name(edited, layer.name or "")
            # The editor may have been showing a translation. Put the row
            # back to the display form of the stored name.
            self._mask_block = True
            try:
                item.setText(0, self._mask_row_label(layer, row))
            finally:
                self._mask_block = False
            return
        # A component row: rename the component, not its group.
        idx = item.parent().indexOfChild(item)
        if 0 <= idx < len(layer.components):
            raw_txt = item.text(0)
            for pfx in ("+ ", "− ", "∩ "):
                if raw_txt.startswith(pfx):
                    raw_txt = raw_txt[len(pfx):]
                    break
            comp = layer.components[idx]
            comp.name = self._canonical_mask_name(raw_txt.strip(), comp.name or "") or "Brush"
            self._mask_block = True
            try:
                item.setText(0, self._component_label(comp))
            finally:
                self._mask_block = False

    def _on_mask_delete_clicked(self) -> None:
        idx = self.active_mask_index()
        if idx is None:
            return
        comp_idx = self.active_component_index()
        if comp_idx is not None:
            self.mask_component_delete_requested.emit(idx, comp_idx)
        else:
            self.mask_delete_requested.emit(idx)

    def _on_mask_duplicate_clicked(self) -> None:
        idx = self.active_mask_index()
        if idx is None:
            return
        comp_idx = self.active_component_index()
        if comp_idx is not None:
            self.mask_component_duplicate_requested.emit(idx, comp_idx)
        else:
            self.mask_duplicate_requested.emit(idx)

    def _on_mask_tool_toggled(self, btn: QPushButton, checked: bool) -> None:
        if self._mask_block:
            return
        if checked and btn is self._mask_paint_btn and self.active_mask_index() is None:
            # Reached when Paint is armed with nothing selected -- via the
            # P shortcut, say, rather than Create new mask. Without this it
            # is the one tool that silently does nothing.
            self.mask_add_requested.emit()
            if self.active_mask_index() is None:
                self._mask_block = True
                try:
                    btn.setChecked(False)
                finally:
                    self._mask_block = False
                return
        if checked:
            self._mask_block = True
            try:
                for other, _mode in self._mask_tool_buttons():
                    if other is not btn and other.isChecked():
                        other.setChecked(False)
            finally:
                self._mask_block = False
            # A mask brush and a dodge/burn brush share the same stroke
            # pipeline -- only one may be armed.
            if self.dodge_burn_mode() is not None:
                self.set_dodge_burn_mode(None)
            # Rule 2: a coverage tool shows the mask it will change, and
            # only that one. AI Selection is excluded -- it makes a NEW mask
            # from a click rather than editing the selected one's coverage.
            if self.mask_layer_mode() in ("paint", "erase"):
                self._mask_overlay_for_editing_coverage()
                # Picking up the brush on a mask picks that mask.
                self._reveal_mask_params()
        self._sync_mask_brush_visible()
        self.mask_layer_mode_changed.emit(self.mask_layer_mode())

    def refresh_mask_row_icon(self, index: int | None = None) -> None:
        """Rebuild the list thumbnail after coverage changed (brush / AI).

        Icons are only created in ``_rebuild_mask_list`` / Invert — painting
        left a solid black square forever because Add starts from empty alpha.
        """
        stack = self._mask_stack
        if stack is None or not getattr(stack, "layers", None):
            return
        idx = self.active_mask_index() if index is None else int(index)
        if idx is None or idx < 0 or idx >= len(stack.layers):
            return
        item = self._mask_list.topLevelItem(idx)
        if item is None:
            return
        layer = stack.layers[idx]
        icon = self._mask_row_icon(layer)
        if icon is None:
            return
        self._mask_block = True
        try:
            item.setIcon(0, icon)
        finally:
            self._mask_block = False
        self._sync_mask_strip()

    def _on_mask_invert_toggled(self, checked: bool) -> None:
        if self._mask_block:
            return
        layer = self._active_mask_layer()
        if layer is None:
            return
        layer.invert = bool(checked)
        layer.touch()
        # The row has to say so. The thumbnail still shows the painted region,
        # which is now the part NOT covered, so without this the list is
        # actively misleading about a mask whose whole behaviour just flipped.
        idx = self.active_mask_index()
        item = self._mask_list.topLevelItem(idx) if idx is not None else None
        if item is not None:
            self._mask_block = True
            try:
                item.setText(0, self._mask_row_label(layer, idx))
                # And the thumbnail, which now draws the effective coverage:
                # leaving it would show the old shape beside the new name.
                icon = self._mask_row_icon(layer)
                if icon is not None:
                    item.setIcon(0, icon)
            finally:
                self._mask_block = False
        self._sync_mask_strip()
        self._emit_preview_and_save()
        # Invert changes coverage, not just the render, so the overlay has to
        # be rebuilt too -- _emit_preview_and_save only re-renders the photo.
        self.mask_coverage_changed.emit()

    def _on_mask_effect_toggled(self, checked: bool) -> None:
        """Enable/disable the selected mask's *adjustment* (not the overlay)."""
        if self._mask_block:
            return
        layer = self._active_mask_layer()
        if layer is None:
            return
        layer.enabled = bool(checked)
        layer.touch()
        self._sync_mask_strip()
        self._emit_preview_and_save()

    def _mask_row_is_inverted(self, index: int) -> bool:
        stack = getattr(self, "_mask_stack", None)
        layers = getattr(stack, "layers", None) or []
        return 0 <= index < len(layers) and bool(getattr(layers[index], "invert", False))

    def _on_mask_row_invert_requested(self, index: int) -> None:
        """Right-click → Invert Mask: select that row, then flip it.

        Goes through the Invert button so the check state, the undo step and
        the re-render are exactly what pressing I or the button does.
        """
        self.select_mask_index(index)
        self.toggle_mask_invert()

    def toggle_mask_invert(self) -> bool:
        """Keyboard Invert (I): flip the selected mask. True if handled."""
        btn = getattr(self, "_mask_invert_btn", None)
        if btn is None or not btn.isEnabled():
            return False
        btn.toggle()
        return True

    def _on_mask_slider_changed(self, key: str) -> None:
        if self._mask_block:
            return
        layer = self._active_mask_layer()
        if layer is None:
            return
        spec = next(s for s in self._MASK_SLIDER_SPECS if s[0] == key)
        div = spec[4]
        layer.adjustments[key] = self._mask_sliders[key].value() / div
        layer.touch()
        self._update_mask_value_label(key)
        # Rule 3: you are judging the effect on the photo now, and the tint
        # over the region is the one thing stopping you.
        self._mask_overlay_for_editing_adjustments()
        self._schedule_live_preview()

    # (MaskLayer field, label, minimum, maximum, tooltip)
    _MASK_EDGE_SPECS = (
        ("feather", "Feather", 0, 100, "Soften the edge of this mask"),
        ("grow", "Grow / Shrink", -100, 100,
         "Move the edge of this mask outward (right) or inward (left)"),
    )

    def _build_mask_edge_rows(self, col: QVBoxLayout) -> None:
        """Feather and Grow / Shrink: where the mask reaches, not what it does."""
        self._mask_edge_sliders: Dict[str, QSlider] = {}
        self._mask_edge_labels: Dict[str, QLabel] = {}
        for field, label, lo, hi, tip in self._MASK_EDGE_SPECS:
            row = SliderRow()
            row.setSpacing(6)
            name = QLabel(label)
            name.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
            name.setFixedWidth(_ROW_LABEL_W)
            row.addWidget(name)
            slider = AdjustSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setToolTip(tip)
            slider.valueChanged.connect(lambda v, f=field: self._on_mask_edge_changed(f, v))
            slider.sliderReleased.connect(self._on_slider_released)
            row.addWidget(slider, 1)
            val = AdjustValueLabel()
            val.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
            val.setFixedWidth(52)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setToolTip("Click to reset")
            reset = lambda f=field: self._reset_mask_edge(f)  # noqa: E731
            val.clicked.connect(reset)
            _wire_reset(slider, name, reset)
            row.addWidget(val)
            col.addLayout(row)
            self._mask_edge_sliders[field], self._mask_edge_labels[field] = slider, val

    def _mask_edge_target(self):
        """The selected part of a combined mask, otherwise the whole mask."""
        layer = self._active_mask_layer()
        part = self.active_component_index() if layer is not None else None
        if part is not None and 0 <= part < len(layer.components):
            return layer.components[part]
        return layer

    def _on_mask_edge_changed(self, field: str, value: int) -> None:
        self._mask_edge_labels[field].setText(f"{value}" if field == "feather" else f"{value:+d}")
        target = self._mask_edge_target()
        if self._mask_block or target is None:
            return
        setattr(target, field, float(value))
        target.touch()
        layer = self._active_mask_layer()
        if layer is not target:
            layer.touch()
        # The edge itself is what is being judged, so show it.
        self.force_mask_overlay_visible()
        self.mask_edge_changed.emit()
        self._schedule_live_preview()

    def _reset_mask_edge(self, field: str) -> None:
        slider = self._mask_edge_sliders[field]
        if slider.value() != 0 and self._mask_edge_target() is not None:
            slider.setValue(0)
            self._emit_preview_and_save()

    def _on_mask_amount_changed(self, value: int) -> None:
        lbl = getattr(self, "_mask_amount_value", None)
        if lbl is not None:
            lbl.setText(f"{int(value)}%")
        if self._mask_block:
            return
        layer = self._active_mask_layer()
        if layer is None:
            return
        layer.amount = max(0.0, min(2.0, float(value) / 100.0))
        layer.touch()
        self._mask_overlay_for_editing_adjustments()
        self._schedule_live_preview()

    def _reset_mask_amount(self) -> None:
        sl = getattr(self, "_mask_amount_slider", None)
        if sl is None or sl.value() == 100:
            return
        sl.setValue(100)
        self._emit_preview_and_save()

    def _on_mask_reset_clicked(self) -> None:
        idx = self.active_mask_index()
        if idx is not None:
            self.mask_reset_requested.emit(idx)

    def _update_slider_label(self, key: str, fmt: Callable[[float], str]) -> None:
        slider = self._sliders.get(key)
        val_lbl = self._value_labels.get(key)
        if slider is None:
            return
        spec = next(s for s in SLIDER_SPECS if s.key == key)
        text = fmt(spec.slider_to_value(slider.value()))
        if val_lbl is not None:
            val_lbl.setText(text)
        if key == "Temperature":
            self._sync_wb_preset_combo(float(spec.slider_to_value(slider.value())))

    def _emit_live_preview(self) -> None:
        if self._block_emit:
            return
        self.preview_changed.emit(self.get_adjustments())

    def _schedule_live_preview(self) -> None:
        if self._block_emit:
            return
        if not self._preview_timer.isActive():
            self._preview_timer.start(self._PREVIEW_THROTTLE_MS)
        # Auto-settle fallback for non-drag edits (mouse wheel / keyboard arrows /
        # track click where sliderReleased may not fire): once no slider is held
        # down, settle to full quality so the canvas never stays on the fast tier.
        settle = getattr(self, "_slider_settle_timer", None)
        if settle is None:
            settle = QTimer(self)
            settle.setSingleShot(True)
            settle.timeout.connect(self._on_auto_slider_settle)
            self._slider_settle_timer = settle
        settle.start(320)

    def _on_auto_slider_settle(self) -> None:
        if self._block_emit:
            return
        # If the user is still actively dragging a slider thumb, defer settle
        # until sliderReleased fires.
        all_sliders = (
            list(getattr(self, "_sliders", {}).values())
            + list(getattr(self, "_mask_sliders", {}).values())
            + list(getattr(self, "_hsl_sliders", {}).values())
            + list(self._point_color.sliders.values())
            + list(self._mask_edge_sliders.values())
            + list(self._favorites.sliders().values())
        )
        for _attr in (
            "_mask_amount_slider",
            "_lut_amount_slider",
            "_chroma_nr_amount_slider",
            "_db_mask_strength_slider",
        ):
            _sl = getattr(self, _attr, None)
            if _sl is not None:
                all_sliders.append(_sl)
        for sl in all_sliders:
            try:
                if sl.isSliderDown():
                    return
            except Exception:
                pass
        self._preview_timer.stop()
        self.editing_finished.emit(self.get_adjustments())

    def _on_tone_curve_changed(self) -> None:
        if self._block_emit:
            return
        self._clear_recovery_baseline()
        self._schedule_live_preview()

    def _on_tone_curve_finished(self) -> None:
        if self._block_emit:
            return
        self._emit_preview_and_save()

    def _on_curve_channel_selected(self, name: str) -> None:
        if self._tone_curve_row is None:
            return
        if name == self._current_curve_channel:
            for chan, btn in self._channel_btns.items():
                btn.setChecked(chan == name)
            return
        self._channel_curve_cache[self._current_curve_channel] = (
            self._tone_curve_row.serialized_points()
        )
        self._current_curve_channel = name
        for chan, btn in self._channel_btns.items():
            btn.setChecked(chan == name)
        was_blocked = self._block_emit
        self._block_emit = True
        try:
            self._tone_curve_row.load_serial(self._channel_curve_cache.get(name, ""))
        finally:
            self._block_emit = was_blocked

    def _clear_recovery_baseline(self) -> None:
        if not self._recovery_baseline:
            return
        self._recovery_baseline = False
        self._sync_recovery_button()

    def _sync_recovery_button(self) -> None:
        btn = getattr(self, "_recovery_btn", None)
        if btn is None:
            return
        if self._recovery_baseline:
            _set_tr_text(btn, "Recovery look · on")
            btn.setStyleSheet(
                "color: #E8F4FF; background: rgba(48, 96, 144, 90);"
                " border: 1px solid rgba(120, 180, 255, 120); border-radius: 4px;"
            )
        else:
            _set_tr_text(btn, "Use recovery look")
            btn.setStyleSheet("")

    def _on_recovery_baseline_clicked(self) -> None:
        if self._recovery_baseline:
            self._clear_recovery_baseline()
            self._emit_preview_and_save()
            return
        self.recovery_baseline_requested.emit()

    def set_recovery_baseline(self, enabled: bool) -> None:
        self._recovery_baseline = bool(enabled)
        if enabled:
            self._apply_recovery_slider_hints()
        self._sync_recovery_button()

    def _apply_recovery_slider_hints(self) -> None:
        """Move Highlights/Shadows readouts to match recovery look (hint only while recovery on)."""
        hints = recovery_baseline_slider_hints()
        self._block_emit = True
        try:
            for key, value in hints.items():
                spec = next((s for s in SLIDER_SPECS if s.key == key), None)
                slider = self._sliders.get(key)
                val_lbl = self._value_labels.get(key)
                if spec is None or slider is None:
                    continue
                slider.setValue(spec.value_to_slider(value))
                if val_lbl is not None:
                    val_lbl.setText(spec.format_value(value))
        finally:
            self._block_emit = False

    def set_burst_group_members(self, member_paths: list[str] | None) -> None:
        """Update the burst group member paths for the active image and sync UI button."""
        paths = list(member_paths or [])
        self._burst_group_members = paths
        btn = getattr(self, "_burst_group_btn", None)
        if btn is not None:
            if len(paths) >= 2:
                btn.setText(_msg(f"Apply to Burst Group ({len(paths)} photos)"))
                btn.show()
            else:
                btn.hide()

    def _on_apply_burst_group_clicked(self) -> None:
        if not self._burst_group_members:
            return
        from raw_adjustments import fundamental_adjustments_for_burst

        full_adj = self.get_adjustments()
        fund_adj = fundamental_adjustments_for_burst(full_adj)
        self.apply_burst_group_requested.emit(fund_adj, list(self._burst_group_members))

    def _request_export(
        self, export_format: str, use_ai_denoise: bool = False, use_ai_upscale: bool = False
    ) -> None:
        self.export_requested.emit(
            export_format, self.get_adjustments(), bool(use_ai_denoise), bool(use_ai_upscale)
        )

    def _on_slider_value_changed(self, key: str, fmt: Callable[[float], str]) -> None:
        if self._block_emit:
            return
        if is_pv2012_tone_slider(key):
            self._clear_recovery_baseline()
        self._update_slider_label(key, fmt)
        self._schedule_live_preview()

    def _emit_preview_and_save(self) -> None:
        if self._block_emit:
            return
        self.end_look_hover()
        self._preview_timer.stop()
        settle = getattr(self, "_slider_settle_timer", None)
        if settle is not None:
            settle.stop()
        # Go straight to full-quality settle via editing_finished rather than
        # firing a redundant downsized fast-preview right before it (which
        # flashed a blurry low-res frame and delayed the sharp settle render).
        self.editing_finished.emit(self.get_adjustments())

    # Dragging in the histogram holds the matching slider: pressing it down
    # keeps the auto-settle save away until release, so one drag is one undo
    # step exactly as if the slider itself had been dragged.
    def _on_histogram_tone_started(self, key: str) -> None:
        slider = self._sliders.get(key)
        self._histogram_tone_start = None
        if slider is None or not slider.isEnabled():
            return
        self._histogram_tone_start = slider.value()
        slider.setSliderDown(True)

    def _on_histogram_tone_dragged(self, key: str, travel: float) -> None:
        slider = self._sliders.get(key)
        start = getattr(self, "_histogram_tone_start", None)
        if slider is None or start is None:
            return
        # Half the slider's range per card width: fine enough to place, and
        # the end is still reachable from the middle in one drag.
        span = slider.maximum() - slider.minimum()
        slider.setValue(int(round(start + travel * 0.5 * span)))

    def _on_histogram_tone_finished(self, key: str) -> None:
        slider = self._sliders.get(key)
        if slider is None or getattr(self, "_histogram_tone_start", None) is None:
            return
        self._histogram_tone_start = None
        slider.setSliderDown(False)  # emits sliderReleased -> full render + save

    def _on_slider_released(self) -> None:
        if self._block_emit:
            return
        self._emit_preview_and_save()

    def _on_preview_ai_denoise_toggled(self, _checked: bool) -> None:
        if self._block_emit:
            return
        self._emit_preview_and_save()

    def _on_denoise_method_changed(self, index: int) -> None:
        if self._block_emit:
            return
        self._sync_chroma_nr_amount_row_visible()
        # Turning on from Off: seed amount to the historical default (50) if
        # the slider was never touched for this file.
        if index > 0 and hasattr(self, "_chroma_nr_amount_slider"):
            if self._chroma_nr_amount_slider.value() < 1:
                self._chroma_nr_amount_slider.setValue(int(CHROMA_NR_ON_VALUE))
        self._emit_preview_and_save()

    def _sync_chroma_nr_amount_row_visible(self) -> None:
        row = getattr(self, "_chroma_nr_amount_row", None)
        combo = getattr(self, "_denoise_method_combo", None)
        if row is None or combo is None:
            return
        row.setVisible(combo.currentIndex() > 0)

    def _on_chroma_nr_amount_changed(self, value: int) -> None:
        if hasattr(self, "_chroma_nr_amount_value"):
            self._chroma_nr_amount_value.setText(str(int(value)))
        if self._block_emit:
            return
        self._schedule_live_preview()

    def _on_db_mask_strength_changed(self, value: int) -> None:
        stops = float(value) / 20.0
        if hasattr(self, "_db_mask_strength_value"):
            self._db_mask_strength_value.setText(f"{stops:.2f}")
        if self._block_emit:
            return
        self._schedule_live_preview()

    def _reset_mask_slider(self, key: str) -> None:
        """Click a mask slider's value readout to restore its default.

        Most mask adjustments are deltas whose default is 0. BlurFocus is an
        absolute plane (near=100) so reset lands there, not at zero.
        """
        slider = self._mask_sliders.get(key)
        if slider is None:
            return
        default = 100 if key == "BlurFocus" else 0
        if slider.value() == default:
            return
        slider.setValue(default)
        self._emit_preview_and_save()

    def _reset_slider(self, key: str) -> None:
        spec = next((s for s in SLIDER_SPECS if s.key == key), None)
        if spec is None:
            return
        self._block_emit = True
        try:
            slider = self._sliders.get(key)
            val_lbl = self._value_labels.get(key)
            if key == "Temperature":
                default = float(
                    getattr(self, "_as_shot_temperature", spec.default_value)
                )
            else:
                default = float(DEFAULT_ADJUSTMENTS.get(key, spec.default_value))
            if slider is not None:
                shown = slider.shown_value()
                slider.setValue(spec.value_to_slider(default))
                slider.glide_from(shown)
            if val_lbl is not None:
                val_lbl.setText(spec.format_value(default))
        finally:
            self._block_emit = False
        self._emit_preview_and_save()

    def _on_reset_clicked(self) -> None:
        reset = dict(DEFAULT_ADJUSTMENTS)
        reset[AS_SHOT_TEMP_KEY] = float(
            getattr(self, "_as_shot_temperature", DEFAULT_ADJUSTMENTS["Temperature"])
        )
        reset["Temperature"] = reset[AS_SHOT_TEMP_KEY]
        with self.gliding():
            self.set_adjustments(reset)
        self._hsl_cache = {
            k: float(v)
            for k, v in DEFAULT_ADJUSTMENTS.items()
            if k.startswith("HueAdjustment")
            or k.startswith("SaturationAdjustment")
            or k.startswith("LuminanceAdjustment")
        }
        self._current_hsl_color = HSL_COLOR_NAMES[0]
        if hasattr(self, "_hsl_color_combo"):
            self._hsl_color_combo.blockSignals(True)
            self._hsl_color_combo.setCurrentIndex(0)
            self._hsl_color_combo.blockSignals(False)
        if self._tone_curve_row is not None:
            for name in list(self._channel_curve_cache.keys()):
                self._channel_curve_cache[name] = ""
            self._tone_curve_row.reset_linear()
        self._lut_active_name = ""
        self._xmp_highlight_name = ""
        if hasattr(self, "_lut_amount_slider"):
            self._lut_amount_slider.blockSignals(True)
            self._lut_amount_slider.setValue(100)
            self._lut_amount_slider.blockSignals(False)
            if hasattr(self, "_lut_amount_value"):
                self._lut_amount_value.setText("100")
        self._sync_lut_amount_enabled()
        self._refresh_looks_list(select_lut=None)
        if hasattr(self, "_denoise_method_combo"):
            self._denoise_method_combo.blockSignals(True)
            self._denoise_method_combo.setCurrentIndex(0)
            self._denoise_method_combo.blockSignals(False)
        if hasattr(self, "_chroma_nr_amount_slider"):
            self._chroma_nr_amount_slider.blockSignals(True)
            self._chroma_nr_amount_slider.setValue(int(CHROMA_NR_ON_VALUE))
            self._chroma_nr_amount_slider.blockSignals(False)
            if hasattr(self, "_chroma_nr_amount_value"):
                self._chroma_nr_amount_value.setText(str(int(CHROMA_NR_ON_VALUE)))
            self._sync_chroma_nr_amount_row_visible()
        if hasattr(self, "_db_mask_strength_slider"):
            self._db_mask_strength_slider.blockSignals(True)
            self._db_mask_strength_slider.setValue(int(round(DB_DEFAULT_STRENGTH * 20.0)))
            self._db_mask_strength_slider.blockSignals(False)
            if hasattr(self, "_db_mask_strength_value"):
                self._db_mask_strength_value.setText(f"{DB_DEFAULT_STRENGTH:.2f}")
        self._clear_recovery_baseline()
        self.reset_requested.emit()
        self._emit_preview_and_save()

    def _on_export_clicked(self) -> None:
        self._request_export("tiff16")

    def set_export_enabled(self, enabled: bool) -> None:
        btn = getattr(self, "_export_btn", None)
        if btn is not None:
            btn.setEnabled(bool(enabled))
        header = getattr(self, "_header_export_btn", None)
        if header is not None:
            header.setEnabled(bool(enabled))

    def set_is_raw_file(self, is_raw: bool) -> None:
        """Update export options based on whether the active image is RAW or raster (JPEG/WebP)."""
        is_raw = bool(is_raw)
        if getattr(self, "_is_raw_file", True) == is_raw:
            return
        self._is_raw_file = is_raw
        self._rebuild_export_menu()

    def _rebuild_export_menu(self) -> None:
        export_btn = getattr(self, "_export_btn", None)
        if export_btn is None:
            return
        is_raw = getattr(self, "_is_raw_file", True)

        export_menu = QMenu(export_btn)
        export_menu.setStyleSheet(
            f"""
            QMenu {{
                background-color: {theme.SURFACE};
                border: 1px solid {theme.LINE};
                border-radius: 8px;
                padding: 4px;
                color: {theme.INK};
                font-size: 13px;
            }}
            QMenu::item {{
                padding: 6px 20px 6px 12px;
                border-radius: 5px;
                background-color: transparent;
            }}
            QMenu::item:selected {{
                background-color: {theme.EMBER_DIM};
                color: {theme.INK};
            }}
            QMenu::item:disabled {{
                color: {theme.INK_FAINT};
            }}
            QMenu::separator {{
                height: 1px;
                background-color: {theme.LINE};
                margin: 4px 8px;
            }}
            """
        )
        formats = [("JPEG (baked)", "jpeg"), ("WebP (baked)", "webp")]
        if is_raw:
            formats.insert(0, ("16-bit TIFF (baked)", "tiff16"))

        # Two conditions, and both are needed.
        #
        # Edition first: these are Plus features. Presence alone was the only
        # test, which is not an edition check -- it merely looked like one
        # because Standard cannot fetch the models. On any machine where the
        # files exist for another reason (previously ran Plus, dev checkout,
        # downgrade), Standard offered them, and the engines have no edition
        # check of their own, so they ran.
        #
        # Then presence: a menu entry that silently exports an ordinary file
        # is worse than no entry at all.
        try:
            from rawviewer_profile import ai_export_available

            ai_ready = ai_export_available()
        except Exception:
            ai_ready = False

        ai_variants = []
        if ai_ready:
            ai_variants.append((
                "AI Denoise (SCUNet)",
                True,
                False,
                "Uses AI (SCUNet) instead of the Chroma NR method above, for this export only.",
            ))
        if ai_ready:
            ai_variants.append((
                "AI Upscale 2× (Real-ESRGAN)",
                False,
                True,
                "Exports at double the width and height, for this export only.",
            ))
        if ai_ready:
            ai_variants.append((
                "AI Denoise + Upscale 2×",
                True,
                True,
                "Denoise first, then enlarge -- the order that avoids magnifying noise.",
            ))

        for menu_label, denoise, upscale, tip in ai_variants:
            ai_menu = QMenu(menu_label, export_menu)
            ai_menu.setStyleSheet(export_menu.styleSheet())
            for label, fmt in formats:
                act = ai_menu.addAction(
                    label,
                    lambda _checked=False, f=fmt, d=denoise, u=upscale: self._request_export(f, d, u),
                )
                act.setToolTip(tip)
            if denoise and not upscale and is_raw:
                # Lightroom-style Denoise: the denoised RAW data as a linear
                # DNG, edits not baked in, full RAW latitude kept.
                ai_menu.addSeparator()
                act = ai_menu.addAction(
                    _msg("Linear DNG (denoised RAW, unedited)"),
                    lambda _checked=False: self._request_export("dng_linear", True, False),
                )
                act.setToolTip(
                    "Writes the AI-denoised, still scene-linear RAW data as a DNG that opens "
                    "in Lightroom / ACR / RAWviewer with full white balance and exposure "
                    "latitude. Your edits are not baked in."
                )
            export_menu.addMenu(ai_menu)
        if ai_variants:
            export_menu.addSeparator()

        for label, fmt in formats:
            export_menu.addAction(
                label,
                lambda _checked=False, f=fmt: self._request_export(f, False, False),
            )
        export_btn.setMenu(export_menu)
        header_export = getattr(self, "_header_export_btn", None)
        if header_export is not None:
            # Open the shared menu on click instead of setMenu() so macOS
            # QMacStyle never reserves dropdown-caret space or draws a white
            # triangle that shifts the 13px icon off-center inside the 22x22 box.
            self._header_export_menu = export_menu
            header_export.setEnabled(export_btn.isEnabled())
            saved_export_tip = export_btn.property("_i18n_en_tip")
            _set_tr_tip(
                header_export,
                str(saved_export_tip) if saved_export_tip else export_btn.toolTip(),
            )
        if is_raw:
            _set_tr_tip(export_btn, "Export baked image (TIFF / JPEG / WebP)")
        else:
            _set_tr_tip(export_btn, "Export baked image (JPEG / WebP)")
        if header_export is not None:
            saved_export_tip = export_btn.property("_i18n_en_tip")
            _set_tr_tip(
                header_export,
                str(saved_export_tip) if saved_export_tip else export_btn.toolTip(),
            )



