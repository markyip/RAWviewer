"""Rename the selected photos from a template, with the new names shown live."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

import theme
from i18n import translate_message as _msg
from photo_rename import DEFAULT_RENAME_TEMPLATE, RenamePlan, RenameSources, plan_batch
from rawviewer_ui.export_options_dialog import _form_row_buttons
from rawviewer_ui.photo_info_dialog import form_number_stylesheet

_PIECES = (
    ("Date", "{yyyy}-{mm}-{dd}"),
    ("Time", "{hh}{min}{ss}"),
    ("Original name", "{name}"),
    ("Camera", "{camera}"),
    ("Number", "{seq}"),
)
_SHOWN = 5


class RenameDialog(QDialog):
    """``prefs`` and ``values()`` hold template, start and digits, to remember them."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(self, parent=None, *, sources: RenameSources, prefs: dict | None = None):
        super().__init__(parent)
        self._sources = sources
        self._plan = RenamePlan()
        prefs = prefs or {}
        count = len(sources.groups)
        self.setWindowTitle(_msg("Rename photos"))
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setStyleSheet(theme.form_dialog_stylesheet() + form_number_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)
        heading = QLabel(_msg("Rename photos"))
        heading.setStyleSheet(f"color: {theme.INK}; font-size: 17px; font-weight: 500;")
        layout.addWidget(heading)
        hint = QLabel(
            _msg(f"Renames {count} photo{'s' if count != 1 else ''}. "
                 "A RAW, its JPEG and their sidecars get the same name.")
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        form = QFormLayout()
        form.setSpacing(8)
        layout.addLayout(form)
        self.template = QLineEdit(str(prefs.get("template") or DEFAULT_RENAME_TEMPLATE))
        self.template.setAccessibleName(_msg("New name"))
        label = QLabel(_msg("New name"))
        label.setBuddy(self.template)
        form.addRow(label, self.template)

        pieces = QHBoxLayout()
        pieces.setSpacing(6)
        self.piece_buttons = []
        for text, piece in _PIECES:
            button = QPushButton(_msg(text))
            button.setAutoDefault(False)  # Enter renames, it does not insert
            button.setMinimumHeight(30)
            button.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            button.setStyleSheet(theme.form_secondary_button_stylesheet())
            button.setToolTip(_msg(f"Insert {piece}"))
            button.setAccessibleName(_msg(text))
            button.clicked.connect(lambda _c=False, p=piece: self._insert(p))
            pieces.addWidget(button)
            self.piece_buttons.append(button)
        pieces.addStretch(1)
        form.addRow("", pieces)

        numbers = QHBoxLayout()
        numbers.setSpacing(8)
        self.start = QSpinBox()
        self.start.setRange(0, 9999999)
        self.start.setAccessibleName(_msg("First number"))
        self.digits = QSpinBox()
        self.digits.setRange(1, 8)
        self.digits.setAccessibleName(_msg("Digits"))
        for spin, key, default in ((self.start, "start", 1), (self.digits, "digits", 3)):
            try:
                spin.setValue(int(prefs.get(key, default)))
            except (TypeError, ValueError):
                spin.setValue(default)
        numbers.addWidget(self.start)
        digits_label = QLabel(_msg("Digits"))
        digits_label.setBuddy(self.digits)
        numbers.addWidget(digits_label)
        numbers.addWidget(self.digits)
        numbers.addStretch(1)
        start_label = QLabel(_msg("First number"))
        start_label.setBuddy(self.start)
        form.addRow(start_label, numbers)

        self.preview = QLabel("")
        self.preview.setAccessibleName(_msg("Preview"))
        # Names are shown as they are, not as formatted text.
        self.preview.setTextFormat(Qt.TextFormat.PlainText)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.preview.setMinimumHeight(self.preview.fontMetrics().lineSpacing() * (_SHOWN + 1))
        layout.addWidget(self.preview)
        self.problem = QLabel("")
        self.problem.setTextFormat(Qt.TextFormat.PlainText)
        self.problem.setWordWrap(True)
        self.problem.setStyleSheet(f"color: {theme.EMBER}; font-size: 12px;")
        layout.addWidget(self.problem)

        layout.addLayout(_form_row_buttons(self, ok_text="Rename"))
        self.rename_button = next(b for b in self.findChildren(QPushButton) if b.isDefault())
        self.template.textChanged.connect(self._refresh)
        self.start.valueChanged.connect(self._refresh)
        self.digits.valueChanged.connect(self._refresh)
        self._refresh()
        self.template.setFocus()
        self.template.selectAll()

    def _insert(self, piece: str) -> None:
        self.template.insert(piece)
        self.template.setFocus()

    def _refresh(self, *_args) -> None:
        self._plan = plan_batch(
            self._sources, self.template.text(), start=self.start.value(), digits=self.digits.value()
        )
        lines = [f"{old}  →  {new}" for old, new in self._plan.names[:_SHOWN]]
        more = len(self._plan.names) - _SHOWN
        if more > 0:
            lines.append(f"… +{more}")
        self.preview.setText("\n".join(lines))
        problems = self._plan.problems
        text = _msg(problems[0]) if problems else ""
        if not problems and not self._plan.moves:
            text = _msg("These are the names the photos have now.")
        if len(problems) > 1:
            text += f"  (+{len(problems) - 1})"
        self.problem.setText(text)
        self.rename_button.setEnabled(self._plan.ok)

    def plan(self) -> RenamePlan:
        """For ``rename_photos``."""
        return self._plan

    def values(self) -> dict:
        return {
            "template": self.template.text().strip(),
            "start": self.start.value(),
            "digits": self.digits.value(),
        }
