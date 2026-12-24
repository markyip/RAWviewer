"""Themed keywords prompt (replaces stock QInputDialog)."""

from __future__ import annotations

from PyQt6.QtWidgets import QDialog, QLabel, QLineEdit, QVBoxLayout

import theme
from rawviewer_ui.export_options_dialog import _form_row_buttons
from i18n import translate_message as _msg


class KeywordsDialog(QDialog):
    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(self, parent=None, *, text: str = "", count: int = 1):
        super().__init__(parent)
        self.setWindowTitle(_msg("Keywords"))
        self.setModal(True)
        self.setMinimumWidth(460)
        self.setStyleSheet(theme.form_dialog_stylesheet())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)

        title = QLabel(_msg("Keywords"))
        title.setStyleSheet(
            f"color: {theme.INK}; font-size: 17px; font-weight: 500;"
        )
        layout.addWidget(title)

        hint = QLabel(
            _msg(
                f"Comma-separated keywords, saved to XMP dc:subject on {count} photos."
                if count > 1
                else "Comma-separated keywords, saved to XMP dc:subject"
            )
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        self.edit = QLineEdit()
        self.edit.setText(text)
        self.edit.setPlaceholderText(_msg("wedding, outdoor, 85mm"))
        layout.addWidget(self.edit)

        layout.addLayout(_form_row_buttons(self, ok_text="Save"))

    def text(self) -> str:
        return self.edit.text()
