"""Names for screen readers on controls that only show a picture.

A button without text, a slider or a field is read out as just "button" or
"slider". Most of ours already say what they are in their tooltip or in the
label beside them; ``apply_accessible_names`` hands that text on.

``name_when_shown`` does the same for each control as it first appears. It is
called from the main window's application-wide event filter instead of having a
filter of its own: that one is switched off while the gallery scrolls (see
event_filter_pause), and a second one would cost a Python call per event.
"""

from __future__ import annotations

import html
import re

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QBoxLayout,
    QComboBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QScrollBar,
    QWidget,
)

_FIELDS = (QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit)
_CONTROLS = (QAbstractButton, *_FIELDS)

# The name we gave, so that it can follow a tooltip or language change while
# one set by the program itself is never touched.
_OURS = "rvAutoAccessibleName"

_SHOW = QEvent.Type.Show
_TOOLTIP_CHANGE = QEvent.Type.ToolTipChange

_KEY = (
    r"(?:Ctrl|Control|Cmd|Command|Alt|Option|Shift|Meta|Win|Esc|Escape|Enter|Return|Space|Tab|Del|Delete"
    r"|Backspace|Home|End|Page ?Up|Page ?Down|Up|Down|Left|Right|F\d{1,2}|[⌘⌥⇧⌃⎋⏎⌫⌦←→↑↓]+\S?|\S)"
)
_SHORTCUT = re.compile(rf"\s*[(（]{_KEY}(?:\s*(?:\+|/|,|、|or|–|-)\s*{_KEY})*[)）]\s*$", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")


def _spoken(text: str) -> str:
    """The first line of a tooltip, without markup, shortcut and explanation."""
    if "<" in text and Qt.mightBeRichText(text):
        text = html.unescape(_TAG.sub("", re.sub(r"<br\s*/?>|</p>|</div>", "\n", text)))
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    line = _SHORTCUT.sub("", line.split(" — ")[0])
    return line.rstrip(" :：").strip()


def _has_words(text: str) -> bool:
    """False for no text and for a sign such as × or ▾."""
    return any(ch.isalnum() for ch in text)


def _label_in(item, last: bool = False) -> str:
    """The text of a layout item that is a label, or of the first or last one in it."""
    if item is None:
        return ""
    widget, layout = item.widget(), item.layout()
    if isinstance(widget, QLabel):
        text = widget.text().replace("&", "")
        return _spoken(text) if _has_words(text) else ""
    if layout is not None:
        order = range(layout.count())
        return next(filter(None, (_label_in(layout.itemAt(i)) for i in (reversed(order) if last else order))), "")
    return ""


def _places(layout, found: dict) -> dict:
    """Where each widget and row of a layout is: ``{it: (the layout around it, index)}``."""
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item.widget() is not None:
            found[item.widget()] = layout, i
        elif item.layout() is not None:
            found[item.layout()] = layout, i
            _places(item.layout(), found)
    return found


def _label_before(widget, layout, at: int) -> str:
    """The label left of ``widget`` in its row, or the first one of the row above it."""
    if isinstance(layout, QFormLayout):
        label = layout.labelForField(widget)
        return _spoken(label.text().replace("&", "")) if isinstance(label, QLabel) else ""
    if isinstance(layout, QGridLayout):
        row, column, _rows, _columns = layout.getItemPosition(at)
        return next(filter(None, (_label_in(layout.itemAtPosition(row, c)) for c in range(column - 1, -1, -1))), "")
    if isinstance(layout, QBoxLayout) and layout.direction() == QBoxLayout.Direction.LeftToRight:
        return next(filter(None, (_label_in(layout.itemAt(i), last=True) for i in range(at - 1, -1, -1))), "")
    return _label_in(layout.itemAt(at - 1)) if at else ""


class _Labels:
    """Finds the label of a control; made for one pass over one window."""

    def __init__(self, root: QWidget):
        labels = root.findChildren(QLabel)
        self._buddies = {label.buddy(): label for label in labels if label.buddy() is not None}
        self._places: dict = {}

    def text(self, widget: QWidget) -> str:
        buddy = self._buddies.get(widget)
        if buddy is not None:
            return _spoken(buddy.text().replace("&", ""))
        place = self._place(widget)
        name = _label_before(widget, *place) if place else ""
        # A row of a form may hold more than one control: a field and its button.
        outer = widget
        while place and not name:
            outer = place[0]
            place = self._place(outer)
            if place is None and outer.parentWidget() is not None:
                outer = outer.parentWidget()
                place = self._place(outer)
            if place and isinstance(place[0], QFormLayout):
                return _label_before(outer, *place)
        return name

    def _place(self, item):
        parent = item.parentWidget()
        if parent is None or parent.layout() is None:
            return None
        if parent not in self._places:
            self._places[parent] = _places(parent.layout(), {})
        return self._places[parent].get(item)


def _name_for(widget: QWidget, labels: _Labels) -> str:
    if isinstance(widget, QAbstractButton):
        # Qt reads the text of a button itself.
        return "" if _has_words(widget.text()) else _spoken(widget.toolTip())
    name = labels.text(widget) or _spoken(widget.toolTip())
    if not name and hasattr(widget, "placeholderText"):
        name = _spoken(widget.placeholderText())
    return name


def _wants_name(widget: QObject) -> bool:
    if not isinstance(widget, _CONTROLS) or isinstance(widget, QScrollBar):
        return False
    # The field inside a spin box or an editable list speaks for its owner.
    if isinstance(widget, QLineEdit) and isinstance(widget.parentWidget(), (QAbstractSpinBox, QComboBox)):
        return False
    given = widget.accessibleName()
    return not given or given == widget.property(_OURS)


def _give_name(widget: QWidget, name: str) -> bool:
    if name or widget.property(_OURS) is None:
        widget.setProperty(_OURS, name)
    if not name or name == widget.accessibleName():
        return False
    widget.setAccessibleName(name)
    return True


def apply_accessible_names(root_widget: QWidget) -> int:
    """Name every unnamed control in ``root_widget``; returns how many it named.

    For a window that has just been built, or after its language changed.
    """
    widgets = [root_widget] if _wants_name(root_widget) else []
    widgets += [w for kind in _CONTROLS for w in root_widget.findChildren(kind) if _wants_name(w)]
    labels = _Labels(root_widget)
    return sum([_give_name(w, _name_for(w, labels)) for w in widgets])


_new_windows: set = set()


def _name_new_windows() -> None:
    windows = list(_new_windows)
    _new_windows.clear()
    for window in windows:
        if not sip.isdeleted(window):
            apply_accessible_names(window)


def name_when_shown(obj: QObject, event_type) -> None:
    """Call for every event of the application: names controls as they appear.

    A control that is shown for the first time has its whole window looked
    through once the events at hand are done, so a new dialog costs one pass.
    """
    if event_type is _SHOW:
        if isinstance(obj, _CONTROLS) and obj.property(_OURS) is None and _wants_name(obj):
            if not _new_windows:
                QTimer.singleShot(0, _name_new_windows)
            _new_windows.add(obj.window())
    elif event_type is _TOOLTIP_CHANGE:
        # The labels of other controls do not follow their tooltip.
        if isinstance(obj, QAbstractButton) and obj.property(_OURS) is not None and _wants_name(obj):
            if not _has_words(obj.text()):
                _give_name(obj, _spoken(obj.toolTip()))
