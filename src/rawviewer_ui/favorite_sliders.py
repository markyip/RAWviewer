"""Favorites: chosen edit sliders repeated together at the top of the panel.

Each row drives the panel's own slider for that setting and follows it. The
row is never the setting itself, so the panel keeps one slider per key.
"""

from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

import theme
from rawviewer_ui.adjust_rail import SliderRow


class FavoriteSliders(QWidget):
    menu_requested = pyqtSignal(str)

    def __init__(self, make_slider: Callable, wire_reset: Callable, label_w: int, parent=None):
        super().__init__(parent)
        self._make_slider = make_slider
        self._wire_reset = wire_reset
        self._label_w = label_w
        self._rows: dict = {}  # key -> (row widget, mirror, value label, spec, original)
        self._col = QVBoxLayout(self)
        self._col.setContentsMargins(0, 0, 0, 0)
        self._col.setSpacing(10)
        self._hint = QLabel("Right-click the name of any slider to keep it here.")
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 11px;")
        self._col.addWidget(self._hint)

    def keys(self) -> list:
        return list(self._rows)

    def sliders(self) -> dict:
        return {k: r[1] for k, r in self._rows.items()}

    def add(self, spec, original) -> None:
        if spec.key in self._rows:
            return
        holder = QWidget()
        row = SliderRow(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        name = QLabel(spec.label)
        name.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
        name.setFixedWidth(self._label_w)
        name.setToolTip(original.toolTip())
        name.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        name.customContextMenuRequested.connect(
            lambda _p, k=spec.key: self.menu_requested.emit(k)
        )
        row.addWidget(name)
        mirror = self._make_slider(spec)
        mirror.setToolTip(original.toolTip())
        row.addWidget(mirror, 1)
        value = QLabel()
        value.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        value.setFixedWidth(52)
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(value)
        self._rows[spec.key] = (holder, mirror, value, spec, original)
        self._col.addWidget(holder)
        self._hint.hide()

        # Through the original, so a drag here is a drag there: the same live
        # preview, alignment grid and single save on release.
        mirror.valueChanged.connect(original.setValue)
        mirror.sliderPressed.connect(original.sliderPressed)
        mirror.sliderReleased.connect(original.sliderReleased)
        self._wire_reset(mirror, name, original.reset_requested.emit)
        original.valueChanged.connect(self._follow)
        self.sync(spec.key)

    def remove(self, key: str) -> None:
        row = self._rows.pop(key, None)
        if row is None:
            return
        holder, mirror, _value, _spec, original = row
        mirror.valueChanged.disconnect(original.setValue)
        original.valueChanged.disconnect(self._follow)
        self._col.removeWidget(holder)
        holder.hide()
        holder.deleteLater()
        self._hint.setVisible(not self._rows)

    def _follow(self, _value: int) -> None:
        original = self.sender()
        for key, row in self._rows.items():
            if row[4] is original:
                self.sync(key)
                return

    def sync(self, key: str) -> None:
        _holder, mirror, value, spec, original = self._rows[key]
        mirror.blockSignals(True)
        mirror.setValue(original.value())
        mirror.blockSignals(False)
        mirror.update()
        value.setText(spec.format_value(spec.slider_to_value(original.value())))

    def set_center(self, key: str, center: float) -> None:
        if key in self._rows:
            self._rows[key][1].set_center_value(center)
