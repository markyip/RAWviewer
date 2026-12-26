"""Edit title, caption, creator, copyright and capture time of one or more photos."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Sequence

from PyQt6.QtCore import QDate, QDateTime, Qt, QTime, QTimeZone
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDateTimeEdit,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import theme
from i18n import translate_message as _msg
from photo_info import InfoChanges, PhotoInfo, changed_time, common_text
from rawviewer_ui.export_options_dialog import _form_row_buttons

_LABELS = {"title": "Title", "caption": "Caption", "creator": "Creator", "copyright": "Copyright"}


def form_number_stylesheet() -> str:
    """Number and date fields, which theme.form_dialog_stylesheet() leaves out."""
    return f"""
        QSpinBox, QDateTimeEdit {{
            background-color: {theme.SURFACE}; color: {theme.INK};
            border: 1px solid {theme.LINE}; border-radius: 6px;
            padding: 4px 6px; font-size: 13px; min-height: 22px;
        }}
        QSpinBox:focus, QDateTimeEdit:focus {{ border: 1px solid {theme.EMBER}; }}
        QSpinBox:disabled, QDateTimeEdit:disabled, QComboBox:disabled {{ color: {theme.INK_FAINT}; }}
        QRadioButton:focus, QCheckBox:focus {{ color: {theme.EMBER}; }}
    """


def _shown_time(when) -> str:
    return when.shown() if when is not None else "—"


class PhotoInfoDialog(QDialog):
    """``infos`` holds one entry per selected photo: for a RAW with a JPEG, the RAW's."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(self, parent=None, *, infos: Sequence[PhotoInfo]):
        super().__init__(parent)
        self._infos = list(infos)
        count = len(self._infos)
        self.setWindowTitle(_msg("Photo information"))
        self.setModal(True)
        self.setMinimumWidth(520)
        self.setStyleSheet(theme.form_dialog_stylesheet() + form_number_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)
        heading = QLabel(_msg("Photo information"))
        heading.setStyleSheet(f"color: {theme.INK}; font-size: 17px; font-weight: 500;")
        layout.addWidget(heading)
        hint = QLabel(
            _msg(f"For {count} photos. Only the fields you change are saved." if count > 1
                 else "Saved in the XMP sidecar. The photo file is not changed.")
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        form = QFormLayout()
        form.setSpacing(8)
        layout.addLayout(form)
        self.fields: dict = {}
        self._before: dict = {}
        for name, label in _LABELS.items():
            edit = QPlainTextEdit() if name == "caption" else QLineEdit()
            edit.setAccessibleName(_msg(label))
            before = self._before[name] = common_text(self._infos, name)
            if name == "caption":
                edit.setTabChangesFocus(True)
                edit.setFixedHeight(76)
                edit.setPlainText(before or "")
                edit.document().setModified(False)
            else:
                edit.setText(before or "")
                edit.setCursorPosition(0)
            self.fields[name] = edit
            if before is None:
                edit.textChanged.connect(lambda *_a, n=name: self._sync_placeholder(n))
                self._sync_placeholder(name)
            caption = QLabel(_msg(label))
            caption.setBuddy(edit)
            form.addRow(caption, edit)
        self.fields["creator"].setToolTip(_msg("Separate several names with a semicolon."))

        self._build_time(layout)
        layout.addLayout(_form_row_buttons(self, ok_text="Save"))
        self.save_button = next(b for b in self.findChildren(QPushButton) if b.isDefault())
        self._refresh_time()
        self.fields["title"].setFocus()

    # --- texts ---

    def _edited(self, name: str) -> bool:
        edit = self.fields[name]
        return edit.document().isModified() if name == "caption" else edit.isModified()

    def _text(self, name: str) -> str:
        edit = self.fields[name]
        return edit.toPlainText() if name == "caption" else edit.text()

    def _sync_placeholder(self, name: str) -> None:
        """Different values stay unless edited; an emptied field says what it will do."""
        self.fields[name].setPlaceholderText(
            _msg("(will be removed from all photos)" if self._edited(name) else "(different values)")
        )

    def _changed_texts(self) -> dict:
        out = {}
        for name in self.fields:
            if self._edited(name) and self._text(name) != self._before[name]:
                out[name] = self._text(name)
        return out

    # --- capture time ---

    def _build_time(self, layout: QVBoxLayout) -> None:
        title = QLabel(_msg("Capture time"))
        title.setStyleSheet(f"color: {theme.INK}; font-size: 13px; font-weight: 500; margin-top: 6px;")
        layout.addWidget(title)
        self.keep = QRadioButton(_msg("Do not change"))
        self.keep.setChecked(True)
        layout.addWidget(self.keep)

        self.shift = QRadioButton(_msg("Shift by"))
        self.shift.setToolTip(_msg("For photos taken while the camera's clock was wrong."))
        self.direction = QComboBox()
        self.direction.addItem(_msg("Later"), 1)
        self.direction.addItem(_msg("Earlier"), -1)
        self.direction.setAccessibleName(_msg("Direction"))
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.shift)
        row.addWidget(self.direction)
        self.amounts = {}
        for unit, label, most in (("days", "days", 36500), ("hours", "hours", 23), ("minutes", "minutes", 59)):
            spin = QSpinBox()
            spin.setRange(0, most)
            spin.setAccessibleName(_msg(label))
            spin.valueChanged.connect(lambda _v: self._pick(self.shift))
            self.amounts[unit] = spin
            row.addWidget(spin)
            row.addWidget(QLabel(_msg(label)))
        row.addStretch(1)
        self.direction.activated.connect(lambda _i: self._pick(self.shift))
        layout.addLayout(row)

        self.set_to = QRadioButton(_msg("Set to"))
        self.moment = QDateTimeEdit()
        self.moment.setAccessibleName(_msg("Capture time"))
        self.moment.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        self.moment.setCalendarPopup(True)
        start = self._infos[0].capture_time if self._infos else None
        begin = start.moment if start else datetime.now().replace(microsecond=0)
        # In UTC: local time has no 02:30 on the night the clocks go forward.
        self.moment.setTimeZone(QTimeZone.utc())
        self.moment.setDateTime(
            QDateTime(
                QDate(begin.year, begin.month, begin.day),
                QTime(begin.hour, begin.minute, begin.second),
                QTimeZone.utc(),
            )
        )
        self.moment.dateTimeChanged.connect(lambda _d: self._pick(self.set_to))
        self._set_row = QWidget()
        row = QHBoxLayout(self._set_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.set_to)
        row.addWidget(self.moment)
        row.addStretch(1)
        layout.addWidget(self._set_row)
        self._set_row.setVisible(len(self._infos) == 1)  # many photos at one second make no sense

        self.original = QRadioButton(_msg("Back to the time in the photo file"))
        layout.addWidget(self.original)
        self.original.setVisible(any(i.time_corrected and i.file_time for i in self._infos))

        self.example = QLabel("")
        self.example.setTextFormat(Qt.TextFormat.PlainText)
        self.example.setWordWrap(True)
        self.example.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(self.example)
        # The rows have different parents, so Qt would not switch them as one group.
        self._modes = QButtonGroup(self)
        for button in (self.keep, self.shift, self.set_to, self.original):
            self._modes.addButton(button)
            button.toggled.connect(self._refresh_time)

    def _pick(self, button: QRadioButton) -> None:
        button.setChecked(True)
        self._refresh_time()

    def _time_changes(self) -> InfoChanges:
        out = InfoChanges()
        if self.shift.isChecked():
            out.shift = int(self.direction.currentData()) * timedelta(
                **{unit: spin.value() for unit, spin in self.amounts.items()}
            )
        elif self.set_to.isChecked():
            d, t = self.moment.date(), self.moment.time()
            out.set_to = datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second())
        elif self.original.isChecked():
            out.use_file_time = True
        return out

    def _refresh_time(self, *_args) -> None:
        changes = self._time_changes()
        info = next((i for i in self._infos if i.capture_time), self._infos[0] if self._infos else None)
        text, fine = "", True
        if info is not None:
            name, now = os.path.basename(info.path), _shown_time(info.capture_time)
            if not changes:
                text = f"{name}: {now}"
            elif changes.shift and info.capture_time is None:
                text = _msg("No capture time to shift")
                fine = False
            else:
                then = changed_time(info, changes)
                text = f"{name}: {now} → {_shown_time(then)}"
                # Every photo has to end up with a real date.
                fine = all(changed_time(i, changes) for i in self._infos if i.capture_time)
        self.example.setText(text)
        self.save_button.setEnabled(fine)

    def changes(self) -> InfoChanges:
        """What to save; false when nothing was changed."""
        out = self._time_changes()
        out.texts = self._changed_texts()
        return out
