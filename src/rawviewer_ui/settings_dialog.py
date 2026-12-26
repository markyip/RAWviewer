"""In-app Settings / Preferences dialog (Cmd+, / Ctrl+,).

Covers non-editing application settings across five focused tabs:
  1. General
  2. Gallery & Workflow
  3. Memory & Storage
  4. AI & Models
  5. Camera

Per-photo editing controls remain strictly in the Adjust panel and Export Options.
Camera ColorChecker calibration lives here because a saved profile belongs to
the camera body, not to one photo.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app_settings import (
    ADJUST_LAYOUTS,
    ADJUST_TOOL_ORDER,
    COMPOSITION_GRIDS,
    DEFAULT_APP_SETTINGS,
    GPU_DECODE_MODES,
    MAP_STYLES,
    MEMORY_MODES,
    clear_map_tile_cache,
    clear_thumbnail_disk_cache,
    collect_memory_and_storage_stats,
    delete_ai_model,
    format_bytes,
    free_ram_now,
    inspect_ai_models,
    normalize_adjust_tool_order,
    reset_people_database,
)
import theme
from i18n import translate_message as _msg


def _tr(text: str) -> str:
    """Translate a Settings English string into the active UI language."""
    try:
        from i18n import translate_text

        return translate_text(text)
    except Exception:
        return text


def _retranslate(widget) -> None:
    try:
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(widget)
    except Exception:
        pass


def _table_cell_buttons(table, *labels):
    """Buttons for a QTableWidget cell: compact, vertically centred.

    The dialog-size secondary style (14 px text, 16 px side padding) needs
    86 px for "Remove" and sat at the top of a 30-32 px row; cells get a
    12 px / 10 px variant at 24 px, centred in a wrapper.
    """
    wrap = QWidget(table)
    lay = QHBoxLayout(wrap)
    lay.setContentsMargins(4, 0, 4, 0)
    lay.setSpacing(4)
    style = theme.form_secondary_button_stylesheet().replace(
        "font-size: 14px;", "font-size: 12px;"
    ).replace("padding: 0px 16px;", "padding: 0px 10px;")
    buttons = []
    for text in labels:
        b = QPushButton(text, wrap)
        b.setFixedHeight(24)
        b.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        b.setStyleSheet(style)
        lay.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)
        buttons.append(b)
    return wrap, buttons


class ToolOrderDialog(QDialog):
    """Put the Adjust panel's icons in your own order: drag, or Move up / Move down."""

    def __init__(self, order, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_msg("Adjust tool order"))
        self.setModal(True)
        self.setMinimumWidth(360)
        self.setStyleSheet(
            theme.form_dialog_stylesheet()
            + f"""
            QListWidget {{
                background-color: {theme.VOID};
                border: 1px solid {theme.LINE};
                border-radius: 6px;
                color: {theme.INK};
                padding: 4px;
                outline: none;
            }}
            QListWidget::item {{ height: 28px; border-radius: 5px; padding-left: 4px; }}
            QListWidget::item:selected {{
                background-color: {theme.RAISED_HI};
                color: {theme.INK};
            }}
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        hint = QLabel(_msg("Drag a tool, or select it and use the buttons."), self)
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
        root.addWidget(hint)

        self.list = QListWidget(self)
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.list.setFixedHeight(28 * len(ADJUST_TOOL_ORDER) + 12)
        root.addWidget(self.list)

        def button(text, slot, style=theme.form_secondary_button_stylesheet):
            btn = QPushButton(_msg(text), self)
            btn.setMinimumHeight(32)
            btn.setAutoDefault(False)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setStyleSheet(style())
            btn.clicked.connect(lambda _c=False: slot())
            return btn

        move = QHBoxLayout()
        self.up_btn = button("Move up", lambda: self._move(-1))
        self.down_btn = button("Move down", lambda: self._move(1))
        self.reset_btn = button("Reset", lambda: self._fill(ADJUST_TOOL_ORDER))
        move.addWidget(self.up_btn)
        move.addWidget(self.down_btn)
        move.addStretch(1)
        move.addWidget(self.reset_btn)
        root.addLayout(move)

        done = QHBoxLayout()
        done.addStretch(1)
        done.addWidget(button("Cancel", self.reject))
        self.ok_btn = button("OK", self.accept, theme.form_primary_button_stylesheet)
        self.ok_btn.setDefault(True)
        done.addWidget(self.ok_btn)
        root.addLayout(done)

        self.list.currentRowChanged.connect(self._sync_buttons)
        self.list.model().rowsMoved.connect(self._sync_buttons)
        self._fill(order)

    def order(self) -> tuple:
        return tuple(
            self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())
        )

    def _fill(self, order) -> None:
        from rawviewer_ui.adjust_rail import TOOLS
        from rawviewer_ui.minimal_icons import minimal_icon

        names = {t[0]: t[1] for t in TOOLS}
        self.list.clear()
        for key in normalize_adjust_tool_order(order):
            icon = minimal_icon(f"tool_{key}", size=16, color=theme.INK_MUTED)
            item = QListWidgetItem(icon, _msg(names[key]))
            item.setData(Qt.ItemDataRole.UserRole, key)
            # Not a drop target itself: a drop goes between tools, never onto one.
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            self.list.addItem(item)
        self.list.setCurrentRow(0)

    def _move(self, step: int) -> None:
        row = self.list.currentRow()
        if row < 0 or not 0 <= row + step < self.list.count():
            return
        self.list.insertItem(row + step, self.list.takeItem(row))
        self.list.setCurrentRow(row + step)

    def _sync_buttons(self, *_args) -> None:
        row = self.list.currentRow()
        self.up_btn.setEnabled(row > 0)
        self.down_btn.setEnabled(0 <= row < self.list.count() - 1)


class CustomModelEditorDialog(QDialog):
    """Add or configure a custom ONNX classification model (SkySpotter-compatible)."""

    def showEvent(self, event):  # noqa: N802 (Qt naming)
        from i18n import retranslate_widget_tree

        retranslate_widget_tree(self)
        super().showEvent(event)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        existing_spec: Any = None,
    ) -> None:
        super().__init__(parent)
        self._existing = existing_spec
        self._result_spec = None
        is_edit = existing_spec is not None

        self.setWindowTitle(_msg("Edit Custom Model" if is_edit else "Add Custom Classification Model"))
        self.setModal(True)
        self.setMinimumSize(520, 420)
        self.setStyleSheet(theme.form_dialog_stylesheet())

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        if not is_edit:
            src_row = QHBoxLayout()
            src_row.setSpacing(6)
            self.source_edit = QLineEdit(self)
            self.source_edit.setPlaceholderText(
                _msg("Select .onnx file, SkySpotter model folder, or .zip archive…")
            )
            self._inspected_path = ""
            self.source_edit.editingFinished.connect(self._inspect_typed_source)
            src_row.addWidget(self.source_edit, 1)

            btn_file = QPushButton(_msg("File / Zip…"), self)
            btn_file.setFixedHeight(26)
            btn_file.setStyleSheet(theme.form_secondary_button_stylesheet())
            btn_file.clicked.connect(self._browse_file)
            src_row.addWidget(btn_file)

            btn_dir = QPushButton(_msg("Folder…"), self)
            btn_dir.setFixedHeight(26)
            btn_dir.setStyleSheet(theme.form_secondary_button_stylesheet())
            btn_dir.clicked.connect(self._browse_folder)
            src_row.addWidget(btn_dir)

            src_wrap = QWidget(self)
            src_wrap.setLayout(src_row)
            form.addRow("Model source", src_wrap)

            lbl_row = QHBoxLayout()
            lbl_row.setSpacing(6)
            self.labels_file_edit = QLineEdit(self)
            self.labels_file_edit.setPlaceholderText(
                _msg("Optional — auto-detected from sibling labels.txt or config.json")
            )
            lbl_row.addWidget(self.labels_file_edit, 1)
            btn_lbl = QPushButton(_msg("Browse…"), self)
            btn_lbl.setFixedHeight(26)
            btn_lbl.setStyleSheet(theme.form_secondary_button_stylesheet())
            btn_lbl.clicked.connect(self._browse_labels)
            lbl_row.addWidget(btn_lbl)
            lbl_wrap = QWidget(self)
            lbl_wrap.setLayout(lbl_row)
            form.addRow("Labels file", lbl_wrap)

            self.inspect_lbl = QLabel(_msg("Pick a model file, folder, or zip to inspect."), self)
            self.inspect_lbl.setWordWrap(True)
            self.inspect_lbl.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 11px;")
            form.addRow("", self.inspect_lbl)
        else:
            self.source_edit = None
            self.labels_file_edit = None
            self.inspect_lbl = QLabel(
                _msg(f"{len(existing_spec.labels)} classes · {existing_spec.onnx_file}"), self
            )
            self.inspect_lbl.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 11px;")
            form.addRow("Model info", self.inspect_lbl)

        self.name_edit = QLineEdit(self)
        self.name_edit.setPlaceholderText(_msg("e.g. SkySpotter Military Aircraft"))
        form.addRow("Display name", self.name_edit)

        self.input_size_spin = QSpinBox(self)
        self.input_size_spin.setRange(64, 1024)
        self.input_size_spin.setSingleStep(32)
        self.input_size_spin.setValue(384)
        self.input_size_spin.setSuffix(" px")
        form.addRow("Input size", self.input_size_spin)

        from custom_models import NORM_CHOICES, RESIZE_CHOICES

        self.norm_combo = QComboBox(self)
        for code, lbl in NORM_CHOICES:
            self.norm_combo.addItem(lbl, code)
        form.addRow("Normalization", self.norm_combo)

        self.resize_combo = QComboBox(self)
        for code, lbl in RESIZE_CHOICES:
            self.resize_combo.addItem(lbl, code)
        form.addRow("Resize mode", self.resize_combo)

        self.conf_spin = QDoubleSpinBox(self)
        self.conf_spin.setRange(0.05, 0.99)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(0.40)
        form.addRow("Min confidence", self.conf_spin)

        self.enabled_cb = QCheckBox(_msg("Enabled"), self)
        self.enabled_cb.setChecked(True)
        form.addRow("Status", self.enabled_cb)

        self.crop_subject_cb = QCheckBox(
            _msg("Isolate && crop subject (AF focus biased — recommended for single subjects)"), self
        )
        self.crop_subject_cb.setChecked(True)
        form.addRow("Preprocess", self.crop_subject_cb)

        self.min_subject_spin = QSpinBox(self)
        self.min_subject_spin.setRange(0, 90)
        self.min_subject_spin.setSingleStep(5)
        self.min_subject_spin.setSuffix(_msg(" % of photo"))
        self.min_subject_spin.setSpecialValueText(_msg("Off"))
        self.min_subject_spin.setToolTip(
            _msg("Give no label when the isolated subject is narrower and shorter than this "
            "share of the photo.")
        )
        self.crop_subject_cb.toggled.connect(self.min_subject_spin.setEnabled)
        form.addRow("Min subject size", self.min_subject_spin)

        self.auto_run_cb = QCheckBox(
            _msg("Auto-run during folder indexing (off = manual Tools trigger only)"), self
        )
        self.auto_run_cb.setChecked(False)
        form.addRow("Trigger", self.auto_run_cb)

        self.write_xmp_cb = QCheckBox(
            _msg("Also write detected label to XMP keywords (dc:subject)"), self
        )
        self.write_xmp_cb.setChecked(False)
        form.addRow("Sidecars", self.write_xmp_cb)

        root.addLayout(form)
        root.addStretch(1)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton(_msg("Cancel"), self)
        cancel_btn.setFixedHeight(30)
        cancel_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        cancel_btn.clicked.connect(self.reject)
        btns.addWidget(cancel_btn)

        save_btn = QPushButton(_msg("Save Changes" if is_edit else "Import Model"), self)
        save_btn.setFixedHeight(30)
        save_btn.setDefault(True)
        save_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        save_btn.clicked.connect(self._on_submit)
        btns.addWidget(save_btn)
        root.addLayout(btns)

        if is_edit:
            self.name_edit.setText(existing_spec.name)
            self.input_size_spin.setValue(int(existing_spec.input_size))
            idx = self.norm_combo.findData(existing_spec.norm_mode)
            self.norm_combo.setCurrentIndex(idx if idx >= 0 else 0)
            idx = self.resize_combo.findData(existing_spec.resize_mode)
            self.resize_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.conf_spin.setValue(float(existing_spec.confidence_threshold))
            self.enabled_cb.setChecked(bool(existing_spec.enabled))
            self.crop_subject_cb.setChecked(bool(existing_spec.crop_subject))
            self.min_subject_spin.setValue(round(existing_spec.min_subject_fraction * 100))
            self.auto_run_cb.setChecked(bool(existing_spec.auto_run_on_index))
            self.write_xmp_cb.setChecked(bool(existing_spec.write_xmp_keywords))

    def result_spec(self):
        return self._result_spec

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select ONNX Model or Zip Archive",
            "",
            "ONNX / Model Archive (*.onnx *.zip);;All Files (*)",
        )
        if path and self.source_edit is not None:
            self.source_edit.setText(path)
            self._inspect_source(path)

    def _browse_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Custom Model Folder")
        if path and self.source_edit is not None:
            self.source_edit.setText(path)
            self._inspect_source(path)

    def _browse_labels(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Labels File",
            "",
            "Labels (*.txt *.json);;All Files (*)",
        )
        if path and self.labels_file_edit is not None:
            self.labels_file_edit.setText(path)

    def _inspect_typed_source(self) -> None:
        """Pasted or typed paths get the same detection as browsed ones, once."""
        path = self.source_edit.text().strip()
        if path and path != self._inspected_path:
            self._inspect_source(path)

    def _inspect_source(self, path: str) -> None:
        from custom_models import CustomModelImportError, inspect_model_source

        self._inspected_path = path
        try:
            info = inspect_model_source(path)
        except CustomModelImportError as exc:
            self.inspect_lbl.setText(f"⚠ {exc}")
            return
        if not self.name_edit.text().strip():
            self.name_edit.setText(str(info.get("suggested_name") or ""))
        self.input_size_spin.setValue(int(info.get("input_size") or 384))
        # Follow the model's own config; without one, back to the defaults.
        mode = info.get("resize_mode")
        self.resize_combo.setCurrentIndex(max(0, self.resize_combo.findData(mode)))
        crop = info.get("crop_subject")
        self.crop_subject_cb.setChecked(True if crop is None else bool(crop))
        self.min_subject_spin.setValue(round((info.get("min_subject_fraction") or 0.0) * 100))
        resize_note = (
            "Resize mode set from the model's config."
            if mode
            else "The model doesn't say how its training images were resized. "
            "Pick the matching Resize mode, or accuracy may suffer."
        )
        n_cls = int(info.get("num_classes") or len(info.get("labels") or []))
        if info.get("onnx_found"):
            lbl_note = f"{len(info.get('labels') or [])} labels detected" if info.get("labels") else "no labels.txt/config.json found — pick a Labels file above"
            self.inspect_lbl.setText(
                _msg(f"✓ ONNX ready · input {info.get('input_size')} px · {n_cls} classes ({lbl_note})\n{resize_note}")
            )
        elif info.get("has_safetensors"):
            self.inspect_lbl.setText(
                _msg("PyTorch checkpoint detected (model.safetensors). Will auto-export if PyTorch is installed, otherwise export to .onnx first.")
            )

    def _on_submit(self) -> None:
        from custom_models import CustomModelImportError, import_custom_model, update_custom_model

        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, _msg("Missing Name"), _msg("Please enter a display name for the model."))
            return

        if self._existing is not None:
            self._result_spec = update_custom_model(
                self._existing.id,
                name=name,
                input_size=int(self.input_size_spin.value()),
                norm_mode=str(self.norm_combo.currentData() or "auto"),
                resize_mode=str(self.resize_combo.currentData() or "letterbox"),
                crop_subject=bool(self.crop_subject_cb.isChecked()),
                min_subject_fraction=self.min_subject_spin.value() / 100.0,
                confidence_threshold=round(float(self.conf_spin.value()), 2),
                enabled=bool(self.enabled_cb.isChecked()),
                auto_run_on_index=bool(self.auto_run_cb.isChecked()),
                write_xmp_keywords=bool(self.write_xmp_cb.isChecked()),
            )
            self.accept()
            return

        src_path = self.source_edit.text().strip() if self.source_edit is not None else ""
        if not src_path:
            QMessageBox.warning(
                self, _msg("Missing Model"), _msg("Please select an .onnx file, model folder, or .zip archive.")
            )
            return
        lbl_path = (
            self.labels_file_edit.text().strip() if self.labels_file_edit is not None else ""
        )
        try:
            self._result_spec = import_custom_model(
                src_path,
                name=name,
                labels_file=lbl_path or None,
                input_size=int(self.input_size_spin.value()),
                norm_mode=str(self.norm_combo.currentData() or "auto"),
                resize_mode=str(self.resize_combo.currentData() or "letterbox"),
                crop_subject=bool(self.crop_subject_cb.isChecked()),
                min_subject_fraction=self.min_subject_spin.value() / 100.0,
                confidence_threshold=round(float(self.conf_spin.value()), 2),
                enabled=bool(self.enabled_cb.isChecked()),
                auto_run_on_index=bool(self.auto_run_cb.isChecked()),
                write_xmp_keywords=bool(self.write_xmp_cb.isChecked()),
            )
        except CustomModelImportError as exc:
            QMessageBox.warning(self, _msg("Could Not Import Model"), str(exc))
            return
        except Exception as exc:
            QMessageBox.warning(self, _msg("Import Failed"), str(exc))
            return
        self.accept()


class SettingsDialog(QDialog):
    """Tabbed in-app Settings dialog for non-editing preferences and memory/cache controls."""

    settings_applied = pyqtSignal(dict)
    custom_models_changed = pyqtSignal()
    run_custom_models_requested = pyqtSignal()
    custom_model_labels_outdated = pyqtSignal(str)  # model id
    camera_profiles_changed = pyqtSignal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        prefs: Optional[Dict[str, Any]] = None,
        viewer: Any = None,
        on_open_ai_template: Optional[Callable[[], None]] = None,
        on_custom_model_removed: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._viewer = viewer
        self._on_open_ai_template = on_open_ai_template
        self._on_custom_model_removed = on_custom_model_removed
        self._initial_prefs = dict(DEFAULT_APP_SETTINGS)
        if prefs:
            self._initial_prefs.update(prefs)

        self.setWindowTitle(_msg("Settings"))
        self.setModal(True)
        self.setMinimumSize(760, 620)
        self.resize(780, 700)
        self.setStyleSheet(
            theme.form_dialog_stylesheet()
            + f"""
            QTabWidget::pane {{
                border: 1px solid {theme.LINE};
                border-radius: 8px;
                background-color: {theme.SURFACE};
                top: -1px;
            }}
            QTabBar::tab {{
                background-color: transparent;
                color: {theme.INK_MUTED};
                padding: 8px 10px;
                margin-right: 2px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-weight: 500;
            }}
            QTabBar::tab:selected {{
                background-color: {theme.SURFACE};
                color: {theme.INK};
                border: 1px solid {theme.LINE};
                border-bottom: 2px solid {theme.EMBER};
            }}
            QTabBar::tab:hover:!selected {{
                color: {theme.INK};
            }}
            QFrame#settings_card {{
                background-color: {theme.VOID};
                border: 1px solid {theme.LINE};
                border-radius: 8px;
            }}
            QTableWidget {{
                background-color: {theme.VOID};
                border: 1px solid {theme.LINE};
                border-radius: 6px;
                color: {theme.INK};
                gridline-color: {theme.LINE};
            }}
            QHeaderView::section {{
                background-color: {theme.RAISED};
                color: {theme.INK_MUTED};
                border: none;
                border-bottom: 1px solid {theme.LINE};
                padding: 6px 8px;
                font-weight: 600;
            }}
            """
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_general_tab(), _msg("General"))
        self.tabs.addTab(self._build_gallery_tab(), _msg("Gallery && Workflow"))
        self.tabs.addTab(self._build_memory_tab(), _msg("Memory && Storage"))
        self.tabs.addTab(self._build_ai_tab(), _msg("AI && Models"))
        self.tabs.addTab(self._build_camera_tab(), _msg("Camera"))
        from rawviewer_ui.shortcut_cheatsheet import build_shortcuts_reference

        self.tabs.addTab(build_shortcuts_reference(self), _msg("Shortcuts"))
        root.addWidget(self.tabs, 1)

        # Bottom action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_btn = QPushButton(_msg("Reset Defaults"), self)
        self.reset_btn.setMinimumHeight(34)
        self.reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.reset_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.reset_btn.clicked.connect(self._on_reset_defaults)
        btn_row.addWidget(self.reset_btn)

        btn_row.addStretch(1)

        self.cancel_btn = QPushButton(_msg("Cancel"), self)
        self.cancel_btn.setMinimumHeight(34)
        self.cancel_btn.setMinimumWidth(88)
        self.cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.cancel_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.apply_btn = QPushButton(_msg("Apply"), self)
        self.apply_btn.setMinimumHeight(34)
        self.apply_btn.setMinimumWidth(88)
        self.apply_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.apply_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.apply_btn.clicked.connect(self._on_apply)
        btn_row.addWidget(self.apply_btn)

        self.ok_btn = QPushButton("OK", self)
        self.ok_btn.setMinimumHeight(34)
        self.ok_btn.setMinimumWidth(88)
        self.ok_btn.setDefault(True)
        self.ok_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.ok_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        self.ok_btn.clicked.connect(self._on_ok)
        btn_row.addWidget(self.ok_btn)

        root.addLayout(btn_row)

        self.set_values(self._initial_prefs)
        self._applied_prefs = self.values()
        self._connect_dirty_tracking()
        self._sync_action_buttons()
        self.refresh_memory_stats()
        self.refresh_ai_models()
        self.refresh_camera_profiles()

        self.refresh_after_language_change()

    # ----------------------------------------------------------------- tabs

    def _build_general_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.language_combo = QComboBox(page)
        try:
            from i18n import SUPPORTED_LANGUAGES

            for code, label in SUPPORTED_LANGUAGES:
                self.language_combo.addItem(label, code)
        except Exception:
            self.language_combo.addItem(_msg("System Default"), "system")
            self.language_combo.addItem(_msg("English"), "en")
        form.addRow("UI Language", self.language_combo)

        self.workflow_combo = QComboBox(page)
        self.workflow_combo.addItem(_msg("Embedded JPEG (Fast Browse)"), True)
        self.workflow_combo.addItem(_msg("RAW (High Quality Decode)"), False)
        form.addRow("Default Single-View Mode", self.workflow_combo)

        self.grid_combo = QComboBox(page)
        for code, label in COMPOSITION_GRIDS:
            self.grid_combo.addItem(label, code)
        form.addRow("Composition Grid", self.grid_combo)

        self.restore_session_cb = QCheckBox(_msg("Restore last opened folder and view mode on launch"), page)
        form.addRow("Session", self.restore_session_cb)

        self.max_brightness_cb = QCheckBox(
            _msg("Boost display brightness while Adjust editor is open"), page
        )
        form.addRow("Display", self.max_brightness_cb)

        self.adjust_layout_combo = QComboBox(page)
        for code, label in ADJUST_LAYOUTS:
            self.adjust_layout_combo.addItem(label, code)
        form.addRow("Adjust panel", self.adjust_layout_combo)

        self._tool_order = ADJUST_TOOL_ORDER
        self.tool_order_btn = QPushButton(_msg("Change order…"), page)
        self.tool_order_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.tool_order_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.tool_order_btn.setMinimumHeight(28)
        self.tool_order_btn.setToolTip(_msg("The order of the icons in the Adjust panel"))
        self.tool_order_btn.clicked.connect(self._edit_tool_order)
        self.adjust_layout_combo.currentIndexChanged.connect(
            # The classic list is arranged by dragging its section headers.
            lambda _i: self.tool_order_btn.setEnabled(
                self.adjust_layout_combo.currentData() != "classic"
            )
        )
        form.addRow("Adjust tools", self.tool_order_btn)

        self.auto_updates_cb = QCheckBox(_msg("Automatically check for new releases on launch"), page)
        form.addRow("Updates", self.auto_updates_cb)

        if sys.platform == "win32":
            form.addRow("Explorer", self._build_open_with_row(page))

        lay.addLayout(form)
        lay.addStretch(1)
        return page

    def _edit_tool_order(self) -> None:
        dlg = ToolOrderDialog(self._tool_order, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._tool_order = dlg.order()
            self._sync_action_buttons()

    def _build_camera_tab(self) -> QWidget:
        """Camera-body ColorChecker profiles. Not a per-photo Adjust control."""
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        intro = QLabel(
            _msg("Calibrate a camera from a ColorChecker chart. The saved profile "
            "applies to later photos from that body until the photo has its own XMP edits."),
            page,
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {theme.INK_MUTED};")
        lay.addWidget(intro)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.calibrate_camera_btn = QPushButton(_msg("Calibrate Camera from Color Checker…"), page)
        self.calibrate_camera_btn.setObjectName("settings_calibrate_camera_btn")
        self.calibrate_camera_btn.setMinimumHeight(34)
        self.calibrate_camera_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.calibrate_camera_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        self.calibrate_camera_btn.clicked.connect(self._on_calibrate_camera)
        btn_row.addWidget(self.calibrate_camera_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        hdr = QLabel(_msg("Saved camera profiles"), page)
        hdr.setStyleSheet(f"font-weight: 600; color: {theme.INK};")
        lay.addWidget(hdr)

        self.camera_profiles_empty_lbl = QLabel(_msg("No saved camera profiles yet."), page)
        self.camera_profiles_empty_lbl.setStyleSheet(f"color: {theme.INK_MUTED};")
        # Takes the spare height while the table is hidden; otherwise the
        # page spread its four items over the whole tab.
        lay.addWidget(self.camera_profiles_empty_lbl, 1, Qt.AlignmentFlag.AlignTop)

        self.camera_profiles_table = QTableWidget(0, 3, page)
        self.camera_profiles_table.setObjectName("settings_camera_profiles_table")
        self.camera_profiles_table.setHorizontalHeaderLabels(["Camera", "ISO", "Action"])
        self.camera_profiles_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.camera_profiles_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.camera_profiles_table.verticalHeader().setVisible(False)
        cam_hdr = self.camera_profiles_table.horizontalHeader()
        cam_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        cam_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        cam_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.camera_profiles_table.setColumnWidth(2, 92)
        lay.addWidget(self.camera_profiles_table, 1)
        return page

    def refresh_camera_profiles(self) -> None:
        table = getattr(self, "camera_profiles_table", None)
        empty = getattr(self, "camera_profiles_empty_lbl", None)
        if table is None:
            return
        try:
            from color_calibration import list_camera_profiles

            rows = list_camera_profiles()
        except Exception:
            rows = []
        table.setRowCount(0)
        for row in rows:
            idx = table.rowCount()
            table.insertRow(idx)
            table.setItem(idx, 0, QTableWidgetItem(str(row.get("label") or "Camera")))
            iso = row.get("iso")
            table.setItem(idx, 1, QTableWidgetItem(str(iso) if iso else "Any"))
            rem_wrap, (rem_btn,) = _table_cell_buttons(table, "Remove")
            rem_btn.clicked.connect(
                lambda _c=False, make=row.get("make") or "", model=row.get("model") or "", iso=row.get("iso"):
                self._on_remove_camera_profile(make, model, iso)
            )
            table.setCellWidget(idx, 2, rem_wrap)
            table.setRowHeight(idx, 32)
        has_rows = table.rowCount() > 0
        table.setVisible(has_rows)
        if empty is not None:
            empty.setVisible(not has_rows)

    def _camera_profile_keys(self) -> tuple:
        try:
            from color_calibration import list_camera_profiles

            return tuple(row.get("key") for row in list_camera_profiles())
        except Exception:
            return ()

    def _on_calibrate_camera(self) -> None:
        before = self._camera_profile_keys()
        viewer = self._viewer
        if viewer is not None and hasattr(viewer, "_on_calibrate_camera_requested"):
            viewer._on_calibrate_camera_requested(parent=self)
        else:
            try:
                from rawviewer_ui.color_calibration_dialog import ColorCalibrationDialog
            except ModuleNotFoundError:
                from color_calibration_dialog import ColorCalibrationDialog
            dlg = ColorCalibrationDialog(None, "", "", parent=self)
            dlg.exec()
        self.refresh_camera_profiles()
        if self._camera_profile_keys() != before:
            self.camera_profiles_changed.emit()

    def _on_remove_camera_profile(self, make: str, model: str, iso) -> None:
        iso_bit = f" (ISO {iso})" if iso else ""
        name = f"{make} {model}".strip() or "this camera"
        ans = QMessageBox.question(
            self,
            _msg("Remove Camera Profile"),
            _msg(f"Remove the saved calibration profile for {name}{iso_bit}?\n\n"
            "Images from this camera will go back to the LibRaw baseline colour. "
            "Edits already saved to an XMP sidecar are not affected."),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        try:
            from color_calibration import delete_camera_profile

            removed = delete_camera_profile(make, model, iso=iso)
            if not removed and iso is not None:
                removed = delete_camera_profile(make, model, iso=None)
        except Exception:
            removed = False
        self.refresh_camera_profiles()
        if removed:
            self.camera_profiles_changed.emit()

    def _build_open_with_row(self, page: QWidget) -> QWidget:
        """Windows: repair / remove RAWviewer in Explorer's "Open with" (the
        installer's keys). Acts at once on click (registry, current user
        only); it is not part of Apply/OK and never sets a default app."""
        import windows_file_assoc as wfa

        row = QWidget(page)
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton(row)
        status = QLabel(row)
        status.setWordWrap(True)

        def _sync(note: str = ""):
            on = wfa.is_registered()
            btn.setText(_msg("Remove from \"Open with\"" if on else "Repair \"Open with\""))
            status.setText(
                (_msg(note) + " " if note else "")
                + _msg(
                    "Listed in Open with. To make it the default, use Windows Settings > Apps > Default apps."
                    if on
                    else "Not listed in Open with (the installer adds it). Your default app is not changed."
                )
            )

        def _toggle():
            note = ""
            try:
                if wfa.is_registered():
                    wfa.unregister()
                    note = "Removed."
                else:
                    n = wfa.register()
                    note = f"Repaired for {n} file types."
            except Exception as exc:
                QMessageBox.warning(self, _msg("Open with"), _msg(f"Could not update Explorer's \"Open with\":\n{exc}"))
            _sync(note)

        btn.clicked.connect(_toggle)
        h.addWidget(btn)
        h.addWidget(status, 1)
        _sync()
        return row

    def _build_gallery_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.burst_gap_spin = QDoubleSpinBox(page)
        self.burst_gap_spin.setRange(0.1, 15.0)
        self.burst_gap_spin.setSingleStep(0.5)
        self.burst_gap_spin.setDecimals(1)
        self.burst_gap_spin.setSuffix(" s")
        self.burst_gap_spin.setToolTip(
            _msg("Maximum time gap between consecutive frames to group them into a burst stack.")
        )
        form.addRow("Burst grouping gap", self.burst_gap_spin)

        self.slideshow_spin = QDoubleSpinBox(page)
        self.slideshow_spin.setRange(0.5, 30.0)
        self.slideshow_spin.setSingleStep(0.5)
        self.slideshow_spin.setDecimals(1)
        self.slideshow_spin.setSuffix(" s")
        form.addRow("Slideshow interval", self.slideshow_spin)

        self.map_style_combo = QComboBox(page)
        for code, label in MAP_STYLES:
            self.map_style_combo.addItem(label, code)
        form.addRow("Default map style", self.map_style_combo)

        self.cold_tiles_cb = QCheckBox(
            _msg("Regenerate edited gallery tiles in background for cold folders"), page
        )
        self.cold_tiles_cb.setToolTip(
            _msg("Automatically bakes thumbnails reflecting existing XMP edits when opening a folder.")
        )
        form.addRow("Thumbnails", self.cold_tiles_cb)

        self.mcp_reload_cb = QCheckBox(
            _msg("Live-reload external XMP sidecar edits (MCP / external tools)"), page
        )
        self.mcp_reload_cb.setToolTip(
            _msg("Watches the active folder for external .xmp updates and refreshes Adjust & gallery tiles live.")
        )
        form.addRow("External Edits", self.mcp_reload_cb)

        self.down_discards_cb = QCheckBox(
            _msg("↓ moves the photo to Discard (single view)"), page
        )
        self.down_discards_cb.setToolTip(
            _msg("Off: ↑ adds a star and ↓ takes one away. Shift + ↓ still moves the photo to Discard.")
        )
        form.addRow("Arrow keys", self.down_discards_cb)

        lay.addLayout(form)
        lay.addStretch(1)
        return page

    def _build_memory_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        # Live telemetry card
        card = QFrame(page)
        card.setObjectName("settings_card")
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(12, 10, 12, 10)
        card_lay.setSpacing(6)

        hdr_row = QHBoxLayout()
        hdr_lbl = QLabel(_msg("Live Memory & Engine Status"), card)
        hdr_lbl.setStyleSheet(f"font-weight: 600; color: {theme.INK}; border: none;")
        hdr_row.addWidget(hdr_lbl)
        hdr_row.addStretch(1)

        self.refresh_mem_btn = QPushButton(_msg("Refresh"), card)
        self.refresh_mem_btn.setFixedHeight(26)
        self.refresh_mem_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.refresh_mem_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.refresh_mem_btn.clicked.connect(self.refresh_memory_stats)
        hdr_row.addWidget(self.refresh_mem_btn)
        card_lay.addLayout(hdr_row)

        self.mem_summary_lbl = QLabel(_msg("Checking memory…"), card)
        self.mem_summary_lbl.setWordWrap(True)
        self.mem_summary_lbl.setStyleSheet(
            f"color: {theme.INK_MUTED}; font-size: 12px; border: none;"
        )
        card_lay.addWidget(self.mem_summary_lbl)
        lay.addWidget(card)

        # Memory mode & acceleration controls
        form = QFormLayout()
        form.setSpacing(9)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.memory_mode_combo = QComboBox(page)
        for code, label in MEMORY_MODES:
            self.memory_mode_combo.addItem(label, code)
        self.memory_mode_combo.setToolTip(
            _msg("Automatic adapts caches to installed RAM and OS memory pressure. "
            "Conservative reduces RAM footprint when running heavy apps alongside RAWviewer.")
        )
        form.addRow("Memory profile", self.memory_mode_combo)

        disk_row = QHBoxLayout()
        disk_row.setContentsMargins(0, 0, 0, 0)
        disk_row.setSpacing(8)
        self.disk_cache_slider = QSlider(Qt.Orientation.Horizontal, page)
        self.disk_cache_slider.setRange(500, 10240)
        self.disk_cache_slider.setSingleStep(256)
        self.disk_cache_slider.setPageStep(512)
        self.disk_cache_lbl = QLabel("2.0 GB", page)
        self.disk_cache_lbl.setFixedWidth(56)
        self.disk_cache_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.disk_cache_slider.valueChanged.connect(self._sync_disk_slider_label)
        disk_row.addWidget(self.disk_cache_slider, 1)
        disk_row.addWidget(self.disk_cache_lbl)
        disk_wrap = QWidget(page)
        disk_wrap.setLayout(disk_row)
        form.addRow("Disk cache limit", disk_wrap)

        self.rust_core_cb = QCheckBox(_msg("Use Rust native compute core when available"), page)
        form.addRow("Compute", self.rust_core_cb)

        self.gpu_decode_combo = QComboBox(page)
        for code, label in GPU_DECODE_MODES:
            self.gpu_decode_combo.addItem(label, code)
        form.addRow("RAW GPU decode", self.gpu_decode_combo)
        lay.addLayout(form)

        # One-click maintenance & storage breakdown
        maint_card = QFrame(page)
        maint_card.setObjectName("settings_card")
        m_lay = QVBoxLayout(maint_card)
        m_lay.setContentsMargins(12, 10, 12, 10)
        m_lay.setSpacing(8)

        m_hdr = QLabel(_msg("Storage & Maintenance"), maint_card)
        m_hdr.setStyleSheet(f"font-weight: 600; color: {theme.INK}; border: none;")
        m_lay.addWidget(m_hdr)

        def _maint_row(title: str, btn_text: str, handler):
            row = QHBoxLayout()
            lbl = QLabel(title, maint_card)
            lbl.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px; border: none;")
            btn = QPushButton(btn_text, maint_card)
            btn.setFixedHeight(28)
            btn.setMinimumWidth(116)
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setStyleSheet(theme.form_secondary_button_stylesheet())
            btn.clicked.connect(handler)
            row.addWidget(lbl, 1)
            row.addWidget(btn)
            m_lay.addLayout(row)
            return lbl, btn

        self.ram_action_lbl, self.free_ram_btn = _maint_row(
            "Decoded RAM buffers & idle AI sessions", "Free RAM Now", self._on_free_ram
        )
        self.thumb_size_lbl, self.clear_thumb_btn = _maint_row(
            "Thumbnail & Preview Disk Cache: …", "Clear Cache", self._on_clear_thumb_cache
        )
        self.map_size_lbl, self.clear_map_btn = _maint_row(
            "Map Tile Cache: …", "Clear Tiles", self._on_clear_map_cache
        )
        self.people_size_lbl, self.reset_people_btn = _maint_row(
            "People & Face Database: …", "Reset People DB", self._on_reset_people_db
        )

        lay.addWidget(maint_card)
        lay.addStretch(1)
        return page

    def _build_ai_tab(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(10)

        # ---- Built-in AI Feature Toggles (Unified RAWviewer — toggle off any unwanted AI) ----
        feat_card = QFrame(page)
        feat_card.setObjectName("settings_card")
        fc_lay = QVBoxLayout(feat_card)
        fc_lay.setContentsMargins(12, 9, 12, 9)
        fc_lay.setSpacing(6)

        fc_hdr = QLabel(_msg("Built-in AI Features (toggle off any you don't need)"), feat_card)
        fc_hdr.setStyleSheet(f"font-weight: 600; color: {theme.INK}; border: none;")
        fc_lay.addWidget(fc_hdr)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.ai_semantic_cb = QCheckBox(_msg("Semantic Search"), feat_card)
        self.ai_face_cb = QCheckBox(_msg("Face Detection && People"), feat_card)
        self.ai_masks_cb = QCheckBox(_msg("AI Masks (Object / Sky / Depth / SAM)"), feat_card)
        self.ai_export_cb = QCheckBox(_msg("AI Export Enhance (Denoise && Upscale)"), feat_card)
        self.edge_snap_cb = QCheckBox(_msg("Guided Filter edge-snap on AI masks (0 MB)"), feat_card)
        self.apple_vision_cb = QCheckBox(
            _msg("Prefer Apple Vision for Smart Object (0 MB)"), feat_card
        )
        self.apple_vision_cb.setVisible(sys.platform == "darwin")
        grid.addWidget(self.ai_semantic_cb, 0, 0)
        grid.addWidget(self.ai_face_cb, 0, 1)
        grid.addWidget(self.ai_masks_cb, 1, 0)
        grid.addWidget(self.ai_export_cb, 1, 1)
        grid.addWidget(self.edge_snap_cb, 2, 0)
        grid.addWidget(self.apple_vision_cb, 2, 1)
        fc_lay.addLayout(grid)

        sm_row = QHBoxLayout()
        sm_lbl = QLabel(_msg("Search model:"), feat_card)
        sm_lbl.setStyleSheet("border: none;")
        self.search_model_combo = QComboBox(feat_card)
        from app_settings import SEARCH_MODELS

        for key, label in SEARCH_MODELS:
            self.search_model_combo.addItem(label, key)
        self.search_model_combo.setToolTip(
            _msg("SigLIP 2 understands queries in Chinese, Japanese, Korean, Spanish, "
            "French and many more languages. Switching downloads the model once "
            "and re-indexes your folders in the background.")
        )
        sm_row.addWidget(sm_lbl)
        sm_row.addWidget(self.search_model_combo, 1)
        fc_lay.addLayout(sm_row)
        import ai_runtime

        if ai_runtime.cuda_pack_dir():
            if ai_runtime.cuda_problem():
                cuda_text = _msg("NVIDIA CUDA: not working, see the log")
            elif ai_runtime.cuda_active():
                cuda_text = _msg("NVIDIA CUDA: on")
            else:
                cuda_text = _msg("NVIDIA CUDA: checking…")
            self.ai_cuda_lbl = QLabel(cuda_text, feat_card)
            self.ai_cuda_lbl.setToolTip(ai_runtime.cuda_problem())
            self.ai_cuda_lbl.setStyleSheet("border: none;")
            fc_lay.addWidget(self.ai_cuda_lbl)
        lay.addWidget(feat_card)

        # ---- Built-in Local AI Models ----
        hdr_row = QHBoxLayout()
        self.models_hdr_lbl = QLabel(_msg("Built-in AI Models"), page)
        self.models_hdr_lbl.setStyleSheet(f"font-weight: 600; color: {theme.INK};")
        hdr_row.addWidget(self.models_hdr_lbl)
        hdr_row.addStretch(1)

        if callable(self._on_open_ai_template):
            tmpl_btn = QPushButton(_msg("AI Description Template…"), page)
            tmpl_btn.setFixedHeight(26)
            tmpl_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            tmpl_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
            tmpl_btn.clicked.connect(self._on_open_ai_template)
            hdr_row.addWidget(tmpl_btn)

        refresh_btn = QPushButton(_msg("Refresh"), page)
        refresh_btn.setFixedHeight(26)
        refresh_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        refresh_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        refresh_btn.clicked.connect(self.refresh_ai_models)
        hdr_row.addWidget(refresh_btn)
        lay.addLayout(hdr_row)

        self.models_table = QTableWidget(0, 4, page)
        self.models_table.setHorizontalHeaderLabels(["Model", "Status", "Size", "Action"])
        self.models_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.models_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.models_table.verticalHeader().setVisible(False)
        self.models_table.setMaximumHeight(165)
        hdr = self.models_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.models_table.setColumnWidth(3, 84)
        lay.addWidget(self.models_table, 1)

        # ---- Custom Classification Models (SkySpotter / User ONNX) ----
        c_hdr = QHBoxLayout()
        self.custom_models_hdr_lbl = QLabel(_msg("Custom Classification Models (SkySpotter / ONNX)"), page)
        self.custom_models_hdr_lbl.setStyleSheet(f"font-weight: 600; color: {theme.INK};")
        self.custom_models_hdr_lbl.setWordWrap(True)
        c_hdr.addWidget(self.custom_models_hdr_lbl, 1)

        self.run_custom_btn = QPushButton(_msg("Run on Folder"), page)
        self.run_custom_btn.setFixedHeight(26)
        self.run_custom_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.run_custom_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.run_custom_btn.setToolTip(_msg("Run enabled custom classifiers on the active folder now."))
        self.run_custom_btn.clicked.connect(self._on_run_custom_models)
        c_hdr.addWidget(self.run_custom_btn)

        self.add_custom_model_btn = QPushButton(_msg("+ Add Model…"), page)
        self.add_custom_model_btn.setFixedHeight(26)
        self.add_custom_model_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.add_custom_model_btn.setStyleSheet(theme.form_primary_button_stylesheet())
        self.add_custom_model_btn.clicked.connect(self._on_add_custom_model)
        c_hdr.addWidget(self.add_custom_model_btn)
        lay.addLayout(c_hdr)

        self.custom_models_table = QTableWidget(0, 5, page)
        self.custom_models_table.setHorizontalHeaderLabels(
            ["On", "Model", "Classes & Trigger", "Size", "Actions"]
        )
        self.custom_models_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.custom_models_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.custom_models_table.verticalHeader().setVisible(False)
        chdr = self.custom_models_table.horizontalHeader()
        chdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        chdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        chdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        chdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        chdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.custom_models_table.setColumnWidth(0, 38)
        self.custom_models_table.setColumnWidth(4, 134)
        lay.addWidget(self.custom_models_table, 1)

        return page

    # -------------------------------------------------------- value binding

    def _sync_disk_slider_label(self, mb: int) -> None:
        if mb >= 1024:
            self.disk_cache_lbl.setText(f"{mb / 1024.0:.1f} GB")
        else:
            self.disk_cache_lbl.setText(f"{int(mb)} MB")

    def _set_combo_data(self, combo: QComboBox, value: Any) -> None:
        idx = combo.findData(value)
        combo.setCurrentIndex(idx if idx >= 0 else 0)

    def set_values(self, prefs: Dict[str, Any]) -> None:
        p = dict(DEFAULT_APP_SETTINGS)
        p.update(prefs or {})

        self._set_combo_data(self.language_combo, str(p["ui_language"]))
        self._set_combo_data(self.workflow_combo, bool(p["use_embedded_jpeg_workflow"]))
        self._set_combo_data(self.adjust_layout_combo, str(p["adjust_layout"]))
        self._tool_order = normalize_adjust_tool_order(p["adjust_tool_order"])
        self._set_combo_data(self.grid_combo, str(p["composition_grid_mode"]))
        self.restore_session_cb.setChecked(bool(p["restore_session"]))
        self.max_brightness_cb.setChecked(bool(p["adjust_maximize_brightness"]))
        self.auto_updates_cb.setChecked(bool(p["auto_check_updates"]))

        self.burst_gap_spin.setValue(float(p["burst_gap_seconds"]))
        self.slideshow_spin.setValue(float(p["slideshow_interval_sec"]))
        self._set_combo_data(self.map_style_combo, str(p["default_map_style"]))
        self.cold_tiles_cb.setChecked(bool(p["cold_edited_tiles"]))
        self.mcp_reload_cb.setChecked(bool(p["mcp_live_reload"]))
        self.down_discards_cb.setChecked(bool(p["down_key_discards"]))

        self._set_combo_data(self.memory_mode_combo, str(p["memory_mode"]))
        disk_mb = max(500, min(10240, int(p["disk_cache_max_mb"])))
        self.disk_cache_slider.setValue(disk_mb)
        self._sync_disk_slider_label(disk_mb)
        self.rust_core_cb.setChecked(bool(p["use_rust_core"]))
        self._set_combo_data(self.gpu_decode_combo, str(p["gpu_decode_mode"]))

        self.ai_semantic_cb.setChecked(bool(p["ai_semantic_search_enabled"]))
        self.ai_face_cb.setChecked(bool(p["ai_face_scan_enabled"]))
        self.ai_masks_cb.setChecked(bool(p["ai_masks_enabled"]))
        self.ai_export_cb.setChecked(bool(p["ai_export_enabled"]))
        self.edge_snap_cb.setChecked(bool(p["ai_mask_edge_snap"]))
        self.apple_vision_cb.setChecked(bool(p["prefer_apple_vision"]))
        self._set_combo_data(self.search_model_combo, str(p.get("search_model", "mobileclip")))

    def values(self) -> Dict[str, Any]:
        return {
            "ui_language": str(self.language_combo.currentData() or "system"),
            "restore_session": bool(self.restore_session_cb.isChecked()),
            "use_embedded_jpeg_workflow": bool(self.workflow_combo.currentData()),
            "adjust_maximize_brightness": bool(self.max_brightness_cb.isChecked()),
            "adjust_layout": str(self.adjust_layout_combo.currentData()),
            "adjust_tool_order": self._tool_order,
            "composition_grid_mode": str(self.grid_combo.currentData() or "off"),
            "auto_check_updates": bool(self.auto_updates_cb.isChecked()),
            "burst_gap_seconds": round(float(self.burst_gap_spin.value()), 2),
            "slideshow_interval_sec": round(float(self.slideshow_spin.value()), 2),
            "cold_edited_tiles": bool(self.cold_tiles_cb.isChecked()),
            "mcp_live_reload": bool(self.mcp_reload_cb.isChecked()),
            "down_key_discards": bool(self.down_discards_cb.isChecked()),
            "default_map_style": str(self.map_style_combo.currentData() or "osm"),
            "memory_mode": str(self.memory_mode_combo.currentData() or "auto"),
            "disk_cache_max_mb": int(self.disk_cache_slider.value()),
            "use_rust_core": bool(self.rust_core_cb.isChecked()),
            "gpu_decode_mode": str(self.gpu_decode_combo.currentData() or "auto"),
            "ai_semantic_search_enabled": bool(self.ai_semantic_cb.isChecked()),
            "ai_face_scan_enabled": bool(self.ai_face_cb.isChecked()),
            "ai_masks_enabled": bool(self.ai_masks_cb.isChecked()),
            "ai_export_enabled": bool(self.ai_export_cb.isChecked()),
            "ai_mask_edge_snap": bool(self.edge_snap_cb.isChecked()),
            "prefer_apple_vision": bool(self.apple_vision_cb.isChecked()),
            "search_model": str(self.search_model_combo.currentData() or "mobileclip"),
        }

    def _connect_dirty_tracking(self) -> None:
        """Enable Apply/Cancel only after a preference actually changes."""
        for combo in (
            self.language_combo,
            self.workflow_combo,
            self.grid_combo,
            self.adjust_layout_combo,
            self.map_style_combo,
            self.memory_mode_combo,
            self.gpu_decode_combo,
            self.search_model_combo,
        ):
            combo.currentIndexChanged.connect(self._sync_action_buttons)
        for box in (
            self.restore_session_cb,
            self.max_brightness_cb,
            self.auto_updates_cb,
            self.cold_tiles_cb,
            self.mcp_reload_cb,
            self.down_discards_cb,
            self.rust_core_cb,
            self.ai_semantic_cb,
            self.ai_face_cb,
            self.ai_masks_cb,
            self.ai_export_cb,
            self.edge_snap_cb,
            self.apple_vision_cb,
        ):
            box.toggled.connect(self._sync_action_buttons)
        self.burst_gap_spin.valueChanged.connect(self._sync_action_buttons)
        self.slideshow_spin.valueChanged.connect(self._sync_action_buttons)
        self.disk_cache_slider.valueChanged.connect(self._sync_action_buttons)

    def _is_dirty(self) -> bool:
        return self.values() != getattr(self, "_applied_prefs", self.values())

    def _sync_action_buttons(self, *_args) -> None:
        dirty = self._is_dirty()
        cursor = QCursor(
            Qt.CursorShape.PointingHandCursor if dirty else Qt.CursorShape.ArrowCursor
        )
        for btn in (self.apply_btn, self.cancel_btn):
            btn.setEnabled(dirty)
            btn.setCursor(cursor)

    # ------------------------------------------------ live telemetry & ops

    def refresh_memory_stats(self) -> None:
        st = collect_memory_and_storage_stats()
        total_gb = st.get("total_ram_gb")
        avail_gb = st.get("available_ram_gb")
        tier = str(st.get("memory_tier") or "unknown").capitalize()
        pressure = str(st.get("pressure_level") or "normal").capitalize()
        rust_txt = "Active (native)" if st.get("rust_core_active") else "Python/OpenCV fallback"

        ram_str = (
            f"{total_gb:.1f} GB {_tr('total')}"
            + (f" ({avail_gb:.1f} GB {_tr('available')})" if avail_gb is not None else "")
            if total_gb is not None
            else _tr("Unknown RAM")
        )
        cs = st.get("cache_stats") or {}
        mem_items = []
        for label, key in (("Full", "full_images"), ("Previews", "previews"), ("Thumbs", "thumbnails")):
            v = cs.get(key)
            if v is not None:
                mem_items.append(f"{_tr(label)}: {v}")
        cache_line = f"  ·  {_tr('RAM Cache')} ({', '.join(mem_items)})" if mem_items else ""

        self.mem_summary_lbl.setText(
            f"{_tr('System RAM')}: {ram_str}  ·  {_tr('Tier')}: {_tr(tier)}  ·  {_tr('Pressure')}: {_tr(pressure)}\n"
            f"{_tr('Rust Core')}: {_tr(rust_txt)}{cache_line}"
        )
        self.thumb_size_lbl.setText(
            f"{_tr('Thumbnail & Preview Disk Cache')}: {format_bytes(st.get('thumb_cache_bytes', 0))}"
        )
        self.map_size_lbl.setText(
            f"{_tr('Map Tile Cache')}: {format_bytes(st.get('map_cache_bytes', 0))}"
        )
        self.people_size_lbl.setText(
            f"{_tr('People & Face Database')}: {format_bytes(st.get('people_db_bytes', 0))}"
        )
        _retranslate(self)

    def refresh_after_language_change(self) -> None:
        """Rebuild dynamic Settings labels in the active UI language."""
        try:
            self.refresh_memory_stats()
            self.refresh_ai_models()
            self.refresh_camera_profiles()
        except Exception:
            pass
        _retranslate(self)

    def refresh_ai_models(self) -> None:
        models = inspect_ai_models()
        self.models_table.setRowCount(len(models))
        status_map = {
            "native": "Apple Vision (Built-in)",
            "installed": "Installed",
            "lfs_pointer": "Not downloaded (LFS)",
            "missing": "Not downloaded",
        }
        total_bytes = sum(m.size_bytes for m in models if m.status == "installed")
        self.models_hdr_lbl.setText(
            f"{_tr('Local AI Models')} ({format_bytes(total_bytes)} {_tr('on disk')})"
        )
        for row, m in enumerate(models):
            self.models_table.setItem(row, 0, QTableWidgetItem(m.label))
            self.models_table.setItem(
                row, 1, QTableWidgetItem(_tr(status_map.get(m.status, m.status)))
            )
            size_txt = "0 MB" if m.status == "native" else (format_bytes(m.size_bytes) if m.status == "installed" else "—")
            self.models_table.setItem(row, 2, QTableWidgetItem(size_txt))
            if m.can_delete:
                wrap, (btn,) = _table_cell_buttons(self.models_table, "Remove")
                btn.clicked.connect(
                    lambda _c=False, p=m.path, lbl=m.label: self._on_delete_model(p, lbl)
                )
                self.models_table.setCellWidget(row, 3, wrap)
            else:
                self.models_table.setItem(row, 3, QTableWidgetItem("—"))
            self.models_table.setRowHeight(row, 30)
        self.refresh_custom_models()
        _retranslate(self)

    def refresh_custom_models(self) -> None:
        from custom_models import list_custom_models, model_disk_size_bytes

        specs = list_custom_models()
        self.custom_models_table.setRowCount(len(specs))
        total_bytes = sum(model_disk_size_bytes(s.id) for s in specs)
        if specs:
            self.custom_models_hdr_lbl.setText(
                f"{_tr('Custom Classification Models')} ({len(specs)} · {format_bytes(total_bytes)})"
            )
        else:
            self.custom_models_hdr_lbl.setText(
                _tr("Custom Classification Models (SkySpotter / ONNX — none installed)")
            )
        has_enabled = any(s.enabled for s in specs)
        self.run_custom_btn.setEnabled(has_enabled)

        for row, spec in enumerate(specs):
            cb_wrap = QWidget(self.custom_models_table)
            cb_lay = QHBoxLayout(cb_wrap)
            cb_lay.setContentsMargins(0, 0, 0, 0)
            cb_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cb = QCheckBox(cb_wrap)
            cb.setChecked(bool(spec.enabled))
            cb.toggled.connect(
                lambda on, mid=spec.id: self._on_toggle_custom_model(mid, on)
            )
            cb_lay.addWidget(cb)
            self.custom_models_table.setCellWidget(row, 0, cb_wrap)

            self.custom_models_table.setItem(row, 1, QTableWidgetItem(spec.name))
            trig = _tr("Auto") if spec.auto_run_on_index else _tr("Manual")
            crop = _tr("Crop") if spec.crop_subject else _tr("Full")
            meta = f"{len(spec.labels)} cls · {crop} · {trig} (≥{spec.confidence_threshold:.2f})"
            self.custom_models_table.setItem(row, 2, QTableWidgetItem(meta))
            self.custom_models_table.setItem(
                row, 3, QTableWidgetItem(format_bytes(model_disk_size_bytes(spec.id)))
            )

            act_wrap, (edit_btn, rem_btn) = _table_cell_buttons(
                self.custom_models_table, "Edit", "Remove"
            )
            edit_btn.clicked.connect(lambda _c=False, s=spec: self._on_edit_custom_model(s))
            rem_btn.clicked.connect(
                lambda _c=False, mid=spec.id, nm=spec.name: self._on_remove_custom_model(mid, nm)
            )
            self.custom_models_table.setCellWidget(row, 4, act_wrap)
            self.custom_models_table.setRowHeight(row, 32)
        _retranslate(self)

    def _on_toggle_custom_model(self, model_id: str, enabled: bool) -> None:
        from custom_models import update_custom_model

        update_custom_model(model_id, enabled=bool(enabled))
        self.refresh_custom_models()
        self.custom_models_changed.emit()

    def _on_add_custom_model(self) -> None:
        dlg = CustomModelEditorDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_spec() is not None:
            self.refresh_custom_models()
            self.custom_models_changed.emit()

    def _on_edit_custom_model(self, spec) -> None:
        from custom_models import labels_may_differ

        dlg = CustomModelEditorDialog(self, existing_spec=spec)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.refresh_custom_models()
            self.custom_models_changed.emit()
            updated = dlg.result_spec()
            if updated is not None and labels_may_differ(spec, updated):
                self.custom_model_labels_outdated.emit(updated.id)

    def _on_remove_custom_model(self, model_id: str, name: str) -> None:
        ans = QMessageBox.question(
            self,
            _tr("Remove Custom Model"),
            _tr("Remove custom model “{name}”, delete its local ONNX weights, and clear its saved predictions?").replace("{name}", name),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        from custom_models import remove_custom_model

        remove_custom_model(model_id, delete_files=True)
        if callable(self._on_custom_model_removed):
            try:
                self._on_custom_model_removed(model_id)
            except Exception:
                pass
        self.refresh_custom_models()
        self.refresh_memory_stats()
        self.custom_models_changed.emit()

    def _on_run_custom_models(self) -> None:
        self.run_custom_models_requested.emit()

    def _on_free_ram(self) -> None:
        msg = free_ram_now(self._viewer)
        self.refresh_memory_stats()
        self.ram_action_lbl.setText(_tr(msg))

    def _on_clear_thumb_cache(self) -> None:
        ans = QMessageBox.question(
            self,
            _tr("Clear Thumbnail Cache"),
            _tr("Clear all cached thumbnails and previews?")
            + "\n\n"
            + _tr("Your photos and XMP edits are never touched; thumbnails will rebuild automatically."),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        freed = clear_thumbnail_disk_cache()
        self.refresh_memory_stats()
        QMessageBox.information(
            self,
            _tr("Cache Cleared"),
            _tr("Thumbnail & preview cache cleared ({size} freed).").replace(
                "{size}", format_bytes(freed)
            ),
        )

    def _on_clear_map_cache(self) -> None:
        # Same confirm-first pattern as the other destructive buttons here:
        # downloaded tiles are what make the Map view work offline.
        ans = QMessageBox.question(
            self,
            _tr("Clear Map Tiles"),
            _tr("Delete all downloaded map tiles?")
            + "\n\n"
            + _tr(
                "Maps will need an internet connection to load again until the "
                "tiles are re-downloaded."
            ),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        freed = clear_map_tile_cache()
        self.refresh_memory_stats()
        QMessageBox.information(
            self,
            _tr("Map Tiles Cleared"),
            _tr("Map tile cache cleared ({size} freed).").replace("{size}", format_bytes(freed)),
        )

    def _on_reset_people_db(self) -> None:
        ans = QMessageBox.question(
            self,
            _tr("Reset People Database"),
            _tr("Delete all saved face clusters and person names?")
            + "\n\n"
            + _tr("You can re-scan folders anytime via Tools → People…"),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        reset_people_database()
        self.refresh_memory_stats()

    def _on_delete_model(self, path: str, label: str) -> None:
        ans = QMessageBox.question(
            self,
            _tr("Delete AI Model"),
            _tr("Remove local model weights for “{name}”?").replace("{name}", label)
            + "\n\n"
            + _tr("It can be downloaded again on demand when next used."),
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        delete_ai_model(path)
        self.refresh_ai_models()
        self.refresh_memory_stats()

    def _on_reset_defaults(self) -> None:
        self.set_values(DEFAULT_APP_SETTINGS)
        self._sync_action_buttons()

    def _on_apply(self) -> None:
        prefs = self.values()
        self.settings_applied.emit(prefs)
        self._applied_prefs = dict(prefs)
        self.refresh_memory_stats()
        self._sync_action_buttons()

    def _on_ok(self) -> None:
        self.settings_applied.emit(self.values())
        self.accept()
