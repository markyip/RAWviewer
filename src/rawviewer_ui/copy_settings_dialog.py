"""Choose which edit settings to copy (Shift+Ctrl/Cmd+C)."""

from __future__ import annotations

from typing import Iterable, Tuple

from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

import theme
from edit_settings import ALL_GROUPS, DEFAULT_GROUPS, SETTING_GROUPS
from i18n import translate_message as _msg


class CopySettingsDialog(QDialog):
    def __init__(
        self,
        parent=None,
        *,
        groups: Iterable[str] = DEFAULT_GROUPS,
        modified: Iterable[str] = (),
        title: str = "Copy Edit Settings",
        ok_text: str = "Copy",
        ask_name: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(360)
        self.setStyleSheet(theme.form_dialog_stylesheet())
        self._modified = tuple(modified)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)

        self.name_edit = None
        if ask_name:
            self.name_edit = QLineEdit()
            self.name_edit.setPlaceholderText(_msg("Preset name"))
            self.name_edit.textChanged.connect(lambda _t: self._sync_ok())
            layout.addWidget(self.name_edit)

        quick = QHBoxLayout()
        quick.setSpacing(6)
        self.quick_buttons = {}
        for label, wanted in (
            ("All", ALL_GROUPS),
            ("Modified", self._modified),
            ("Default", DEFAULT_GROUPS),
            ("None", ()),
        ):
            btn = QPushButton(label)
            btn.setStyleSheet(theme.form_secondary_button_stylesheet())
            btn.setAutoDefault(False)
            btn.clicked.connect(lambda _c=False, g=wanted: self.set_groups(g))
            quick.addWidget(btn)
            self.quick_buttons[label] = btn
        self.quick_buttons["Modified"].setEnabled(bool(self._modified))
        layout.addLayout(quick)

        self.checks = {}
        for gid, label, _keys in SETTING_GROUPS:
            box = QCheckBox(label)
            box.toggled.connect(self._sync_ok)
            layout.addWidget(box)
            self.checks[gid] = box

        note = QLabel(_msg("Masks, healing and dodge/burn always stay on their own photo."))
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setText(ok_text)
        self.ok_button.setStyleSheet(theme.form_primary_button_stylesheet())
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setStyleSheet(
            theme.form_secondary_button_stylesheet()
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.set_groups(groups)
        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
        except Exception:
            pass
        # Last, on the translated text: a lone & would become a shortcut mark.
        for box in self.checks.values():
            box.setText(box.text().replace("&", "&&"))

    def _sync_ok(self, *_a) -> None:
        named = self.name_edit is None or bool(self.name_edit.text().strip())
        self.ok_button.setEnabled(named and bool(self.selected_groups()))

    def set_groups(self, groups: Iterable[str]) -> None:
        wanted = set(groups)
        for gid, box in self.checks.items():
            box.setChecked(gid in wanted)
        self._sync_ok()

    def selected_groups(self) -> Tuple[str, ...]:
        return tuple(gid for gid, box in self.checks.items() if box.isChecked())
