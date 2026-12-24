"""Share-to-AI dialog: per-photo or group description, optional sidecar save."""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

import theme
from rawviewer_share_agent import (
    AGENT_COPY,
    BATCH_ABOVE,
    DESCRIPTION_MAX,
    MODE_GENERATE,
    MODE_MCP_EDIT,
    SETTINGS_AGENT_KEY,
    available_agents,
    clamp_description,
    description_template_from_store,
    member_description_lines,
    suggest_share_description,
)
from rawviewer_ui.export_options_dialog import _form_row_buttons
from i18n import translate_message as _msg


class DescriptionTemplateDialog(QDialog):
    """Optional starter text. Not applied to every share automatically."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(self, parent=None, *, template: str = "", style_brief: str = ""):
        super().__init__(parent)
        self.setWindowTitle(_msg("AI description template"))
        self.setModal(True)
        self.setMinimumWidth(480)
        self.setStyleSheet(theme.form_dialog_stylesheet())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)

        hint = QLabel(
            _msg("Optional starter text you can insert when sharing. "
            "Each photo or selection has its own description — this is not "
            "applied automatically.")
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        self.brief_edit = QPlainTextEdit()
        self.brief_edit.setPlaceholderText(
            _msg("e.g. keep skin natural, never crush blacks")
        )
        self.brief_edit.setPlainText(clamp_description(template or style_brief))
        self.brief_edit.setMinimumHeight(140)
        layout.addWidget(self.brief_edit)

        layout.addLayout(_form_row_buttons(self, ok_text="Save"))

    def template_text(self) -> str:
        return clamp_description(self.brief_edit.toPlainText())[:DESCRIPTION_MAX]

    def style_brief(self) -> str:
        return self.template_text()


StyleBriefDialog = DescriptionTemplateDialog


class ShareToAgentDialog(QDialog):
    """Per-photo or group description for this share."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(
        self,
        parent=None,
        *,
        paths: list[str] | None = None,
        photo_name: str = "",
        template: str = "",
        style_brief: str = "",
        extra_count: int = 0,
        settings_store=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(_msg("Share to AI agent"))
        self.setModal(True)
        self.setMinimumWidth(520)
        self.setStyleSheet(theme.form_dialog_stylesheet())
        self._paths = [p for p in (paths or []) if p]
        self._n = len(self._paths) or (1 if photo_name else 0)
        self._batch = self._n > BATCH_ABOVE
        self._template = clamp_description(
            template or style_brief
        ) or description_template_from_store(settings_store)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(8)

        if self._n <= 1:
            name = photo_name or (
                os.path.basename(self._paths[0]) if self._paths else "Current photo"
            )
            if extra_count > 0:
                name = f"{name}  ·  plus {extra_count} more"
            summary = name
            field_label = "Description for this photo"
            save_label = "Save on this photo"
            placeholder = (
                _msg("e.g. keep the neon signs  ·  wedding — don’t oversharpen")
            )
        else:
            summary = f"{self._n} photos to edit" if self._batch else f"{self._n} photos selected"
            field_label = "Description for this group"
            save_label = "Save on these photos"
            placeholder = (
                _msg("e.g. this wedding set: stay warm, don’t oversharpen")
            )
        title = QLabel(_msg(summary))
        title.setWordWrap(True)
        title.setStyleSheet(
            f"color: {theme.INK}; font-size: 17px; font-weight: 500;"
        )
        layout.addWidget(title)

        if self._batch:
            about = (
                "The assistant sees thumbnails of all these photos and larger previews of some, "
                "without location data, plus file names, paths, dates and camera settings. It edits one photo of each scene and "
                "copies the look to similar ones. Changes go to the XMP files, never the photos. "
                "To go back, use Tools → Undo AI edits. Large sets use more of your AI plan."
            )
        else:
            about = (
                "The assistant gets a small preview without location data, plus the file path. "
                "It edits through RAWviewer: changes go to the XMP file, never the RAW."
            )
        hint = QLabel(_msg(about))
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        layout.addWidget(hint)

        mode_lbl = QLabel(_msg("What should the agent do?"))
        mode_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px; font-weight: 500;")
        layout.addWidget(mode_lbl)
        self.mcp_radio = QRadioButton(_msg("Adjust in RAWviewer (MCP)"))
        self.mcp_radio.setToolTip(
            _msg("Headless XMP edits: get_preview / set_adjustments / export_jpeg")
        )
        self.gen_radio = QRadioButton(_msg("Generate a new image"))
        self.gen_radio.setToolTip(
            _msg("The agent may use its own image generation. "
            "Saves a new JPEG next to the source — never overwrites the RAW.")
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.mcp_radio)
        self._mode_group.addButton(self.gen_radio)
        self.mcp_radio.setChecked(True)
        layout.addWidget(self.mcp_radio)
        layout.addWidget(self.gen_radio)
        for widget in (mode_lbl, self.mcp_radio, self.gen_radio):
            widget.setVisible(not self._batch)  # Many photos can only be adjusted.

        agent_lbl = QLabel(_msg("Open with"))
        agent_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px; font-weight: 500;")
        layout.addWidget(agent_lbl)
        self._settings = settings_store
        self.agent_combo = QComboBox()
        self.agent_combo.setMinimumHeight(32)
        for agent, name in available_agents():
            # Product names stay as they are.
            self.agent_combo.addItem(_msg(name) if agent == AGENT_COPY else name, agent)
        if settings_store is not None:
            saved = self.agent_combo.findData(settings_store.value(SETTINGS_AGENT_KEY, ""))
            if saved >= 0:
                self.agent_combo.setCurrentIndex(saved)
        layout.addWidget(self.agent_combo)

        desc_lbl = QLabel(_msg(field_label))
        desc_lbl.setStyleSheet(f"color: {theme.INK}; font-size: 12px; font-weight: 500;")
        layout.addWidget(desc_lbl)
        self.desc_edit = QPlainTextEdit()
        self.desc_edit.setPlaceholderText(placeholder)
        self.desc_edit.setMinimumHeight(120)
        prefill = "" if self._batch else suggest_share_description(self._paths)
        self.desc_edit.setPlainText(prefill)
        layout.addWidget(self.desc_edit)

        insert_row = QHBoxLayout()
        insert_row.setContentsMargins(0, 0, 0, 0)
        insert_row.addStretch(1)
        insert_btn = QPushButton(_msg("Insert template"))
        insert_btn.setMinimumHeight(32)
        insert_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        insert_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        insert_btn.setEnabled(bool(self._template))
        insert_btn.setToolTip(
            _msg("Paste the optional saved template into this description"
            if self._template
            else "No template saved — File → AI description template…")
        )
        insert_btn.clicked.connect(self._insert_template)
        insert_row.addWidget(insert_btn)
        layout.addLayout(insert_row)

        if self._n > 1 and not self._batch:
            existing = member_description_lines(self._paths)
            if existing:
                members = QLabel(
                    _msg("Already saved on some photos:\n") + "\n".join(existing)
                )
                members.setWordWrap(True)
                members.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
                layout.addWidget(members)

        self.save_radio = QRadioButton(_msg(save_label))
        self.share_only_radio = QRadioButton(_msg("Use for this share only"))
        self._persist_group = QButtonGroup(self)
        self._persist_group.addButton(self.share_only_radio)
        self._persist_group.addButton(self.save_radio)
        if self._n <= 1:
            self.save_radio.setChecked(True)
        else:
            self.share_only_radio.setChecked(True)
        layout.addWidget(self.share_only_radio)
        layout.addWidget(self.save_radio)
        for radio in (self.share_only_radio, self.save_radio):
            radio.setVisible(not self._batch)  # Saving would put a file next to every photo.

        layout.addLayout(_form_row_buttons(self, ok_text="Share"))

    def _insert_template(self) -> None:
        if not self._template:
            return
        current = self.desc_edit.toPlainText().strip()
        if not current:
            self.desc_edit.setPlainText(self._template)
            return
        self.desc_edit.setPlainText(current + "\n" + self._template)

    def description(self) -> str:
        return clamp_description(self.desc_edit.toPlainText())[:DESCRIPTION_MAX]

    def save_on_photos(self) -> bool:
        return bool(self.save_radio.isChecked())

    def mode(self) -> str:
        if self.gen_radio.isChecked():
            return MODE_GENERATE
        return MODE_MCP_EDIT

    def agent(self) -> str:
        """The chosen assistant, remembered for the next share."""
        agent = str(self.agent_combo.currentData() or AGENT_COPY)
        if self._settings is not None:
            self._settings.setValue(SETTINGS_AGENT_KEY, agent)
        return agent

    def note(self) -> str:
        return self.description()

    def style_brief(self) -> str:
        return ""
