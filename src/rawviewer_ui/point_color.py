"""Point Color controls: pick a colour in the photo, then shift only that colour."""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from raw_color_grade import (
    POINT_COLOR_SLOTS,
    POINT_DEFAULTS,
    POINT_RANGE_DEFAULT,
    point_key,
    slot_swatch_rgb,
)
import theme
from i18n import translate_text
from rawviewer_ui.adjust_rail import SliderRow

_ROWS = (
    ("HueShift", "Hue", -100, 100, 0),
    ("SatShift", "Saturation", -100, 100, 0),
    ("LumShift", "Luminance", -100, 100, 0),
    ("Range", "Range", 1, 100, int(POINT_RANGE_DEFAULT)),
)


class PointColorWidget(QWidget):
    changed = pyqtSignal()  # live, while dragging
    finished = pyqtSignal()  # settled: render in full and save
    picker_toggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        from rawviewer_ui.adjust_panel import (
            _ROW_LABEL_W,
            AdjustSlider,
            AdjustValueLabel,
            _qta_icon_safe,
            _wire_reset,
        )

        self._values = dict(POINT_DEFAULTS)
        self._slot = 0
        self._loading = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.pick_btn = QPushButton("Pick Color")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pick_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pick_btn.setIcon(_qta_icon_safe("fa5s.eye-dropper", color=theme.INK_MUTED))
        self.pick_btn.setIconSize(QSize(12, 12))
        self.pick_btn.setToolTip("Click, then click a color in the photo. Esc cancels.")
        self.pick_btn.setStyleSheet(
            f"QPushButton {{ color: {theme.INK}; background: transparent; font-size: 12px;"
            f" border: 1px solid {theme.LINE}; border-radius: 4px; padding: 4px 8px; }}"
            f"QPushButton:checked {{ border-color: {theme.EMBER}; color: {theme.EMBER}; }}"
            f"QPushButton:disabled {{ color: {theme.INK_FAINT}; }}"
        )
        self.pick_btn.toggled.connect(self.picker_toggled.emit)
        row.addWidget(self.pick_btn)
        row.addStretch(1)
        self.swatches = []
        for i in range(POINT_COLOR_SLOTS):
            b = QPushButton()
            b.setFixedSize(22, 22)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setAccessibleName(f"{translate_text('Color')} {i + 1}")
            b.clicked.connect(lambda _c=False, n=i: self.select(n))
            row.addWidget(b)
            self.swatches.append(b)
        self.remove_btn = QPushButton()
        self.remove_btn.setFixedSize(22, 22)
        self.remove_btn.setFlat(True)
        self.remove_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.remove_btn.setIcon(_qta_icon_safe("fa5s.trash-alt", color=theme.INK_MUTED))
        self.remove_btn.setIconSize(QSize(12, 12))
        self.remove_btn.setToolTip("Remove this color")
        self.remove_btn.clicked.connect(self.remove_selected)
        row.addWidget(self.remove_btn)
        lay.addLayout(row)

        self.sliders, self._labels = {}, {}
        self._rows = QWidget()
        rows = QVBoxLayout(self._rows)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(6)
        for field, label, lo, hi, default in _ROWS:
            line = SliderRow()
            line.setSpacing(6)
            name = QLabel(label)
            name.setStyleSheet(f"color: {theme.INK}; font-size: 12px;")
            name.setFixedWidth(_ROW_LABEL_W)
            line.addWidget(name)
            slider = AdjustSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.valueChanged.connect(lambda v, f=field: self._on_value(f, v))
            slider.sliderReleased.connect(self.finished.emit)
            line.addWidget(slider, 1)
            val = AdjustValueLabel()
            val.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
            val.setFixedWidth(52)
            val.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val.setToolTip("Click to reset")
            reset = lambda f=field, d=default: self._reset(f, d)  # noqa: E731
            val.clicked.connect(reset)
            _wire_reset(slider, name, reset)
            line.addWidget(val)
            rows.addLayout(line)
            self.sliders[field], self._labels[field] = slider, val
        lay.addWidget(self._rows)
        self._sync()

    # -- state -------------------------------------------------------------
    def _get(self, field: str, slot: int | None = None) -> float:
        return float(self._values[point_key(self._slot if slot is None else slot, field)])

    def filled(self, slot: int) -> bool:
        return self._get("Range", slot) > 0.0

    def values(self) -> dict:
        return dict(self._values)

    def load(self, adj: dict) -> None:
        self._values = {k: float(adj.get(k, 0.0) or 0.0) for k in POINT_DEFAULTS}
        if not self.filled(self._slot):
            self._slot = next((i for i in range(POINT_COLOR_SLOTS) if self.filled(i)), 0)
        self._sync()

    def select(self, slot: int) -> None:
        if self.filled(slot):
            self._slot = slot
            self._sync()

    def add_sample(self, sample: dict) -> bool:
        """Put a picked colour in the first free slot. False when all are used."""
        free = next((i for i in range(POINT_COLOR_SLOTS) if not self.filled(i)), None)
        if free is None:
            return False
        self._slot = free
        for field, _label, _lo, _hi, default in _ROWS:
            self._values[point_key(free, field)] = float(default)
        for field in ("Hue", "Sat", "Val"):
            self._values[point_key(free, field)] = float(sample[field])
        self._sync()
        self.finished.emit()
        return True

    def remove_selected(self) -> None:
        if not self.filled(self._slot):
            return
        for key in POINT_DEFAULTS:
            if key.startswith(f"PointColor{self._slot + 1}"):
                self._values[key] = 0.0
        self._slot = next((i for i in range(POINT_COLOR_SLOTS) if self.filled(i)), 0)
        self._sync()
        self.finished.emit()

    def set_picker_active(self, on: bool) -> None:
        self.pick_btn.blockSignals(True)
        self.pick_btn.setChecked(bool(on))
        self.pick_btn.blockSignals(False)

    # -- internals ---------------------------------------------------------
    def _on_value(self, field: str, value: int) -> None:
        self._labels[field].setText(str(value) if field == "Range" else f"{value:+d}")
        if self._loading or not self.filled(self._slot):
            return
        self._values[point_key(self._slot, field)] = float(value)
        self.changed.emit()

    def _reset(self, field: str, default: int) -> None:
        if not self.filled(self._slot):
            return
        self._loading = True
        self.sliders[field].setValue(default)
        self._loading = False
        self._values[point_key(self._slot, field)] = float(default)
        self.finished.emit()

    def _sync(self) -> None:
        self._loading = True
        try:
            any_filled = self.filled(self._slot)
            for field, _label, _lo, _hi, default in _ROWS:
                v = int(round(self._get(field))) if any_filled else default
                self.sliders[field].setValue(v)
                self._on_value(field, self.sliders[field].value())
            for i, b in enumerate(self.swatches):
                on = self.filled(i)
                b.setVisible(on)
                r, g, bl = slot_swatch_rgb(self._values, i)
                edge = theme.INK if i == self._slot else theme.LINE
                width = 2 if i == self._slot else 1
                b.setStyleSheet(
                    f"QPushButton {{ background: rgb({r},{g},{bl});"
                    f" border: {width}px solid {edge}; border-radius: 4px; }}"
                )
            self._rows.setVisible(any_filled)
            self.remove_btn.setVisible(any_filled)
            self.pick_btn.setEnabled(not all(self.filled(i) for i in range(POINT_COLOR_SLOTS)))
        finally:
            self._loading = False
