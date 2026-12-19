"""In-app Settings / Preferences dialog (Cmd+, / Ctrl+,).

Covers non-editing application settings across four focused tabs:
  1. General
  2. Gallery & Workflow
  3. Memory & Storage
  4. AI & Models

Per-photo editing controls remain strictly in the Adjust panel and Export Options.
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
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app_settings import (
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
    reset_people_database,
)
import theme


class SettingsDialog(QDialog):
    """Tabbed in-app Settings dialog for non-editing preferences and memory/cache controls."""

    settings_applied = pyqtSignal(dict)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        prefs: Optional[Dict[str, Any]] = None,
        viewer: Any = None,
        on_open_ai_template: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._viewer = viewer
        self._on_open_ai_template = on_open_ai_template
        self._initial_prefs = dict(DEFAULT_APP_SETTINGS)
        if prefs:
            self._initial_prefs.update(prefs)

        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setMinimumSize(640, 540)
        self.resize(680, 580)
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
                padding: 8px 16px;
                margin-right: 4px;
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
        self.tabs.addTab(self._build_general_tab(), "General")
        self.tabs.addTab(self._build_gallery_tab(), "Gallery && Workflow")
        self.tabs.addTab(self._build_memory_tab(), "Memory && Storage")
        self.tabs.addTab(self._build_ai_tab(), "AI && Models")
        root.addWidget(self.tabs, 1)

        # Bottom action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.reset_btn = QPushButton("Reset Defaults", self)
        self.reset_btn.setMinimumHeight(34)
        self.reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.reset_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.reset_btn.clicked.connect(self._on_reset_defaults)
        btn_row.addWidget(self.reset_btn)

        btn_row.addStretch(1)

        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.setMinimumHeight(34)
        self.cancel_btn.setMinimumWidth(88)
        self.cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.cancel_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.apply_btn = QPushButton("Apply", self)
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
        self.refresh_memory_stats()
        self.refresh_ai_models()

        try:
            from i18n import get_language, retranslate_widget_tree

            if get_language() != "en":
                retranslate_widget_tree(self)
        except Exception:
            pass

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
            self.language_combo.addItem("System Default", "system")
            self.language_combo.addItem("English", "en")
        form.addRow("UI Language", self.language_combo)

        self.workflow_combo = QComboBox(page)
        self.workflow_combo.addItem("Embedded JPEG (Fast Browse)", True)
        self.workflow_combo.addItem("RAW (High Quality Decode)", False)
        form.addRow("Default Single-View Mode", self.workflow_combo)

        self.grid_combo = QComboBox(page)
        for code, label in COMPOSITION_GRIDS:
            self.grid_combo.addItem(label, code)
        form.addRow("Composition Grid", self.grid_combo)

        self.restore_session_cb = QCheckBox("Restore last opened folder and view mode on launch", page)
        form.addRow("Session", self.restore_session_cb)

        self.max_brightness_cb = QCheckBox(
            "Boost display brightness while Adjust editor is open", page
        )
        form.addRow("Display", self.max_brightness_cb)

        self.auto_updates_cb = QCheckBox("Automatically check for new releases on launch", page)
        form.addRow("Updates", self.auto_updates_cb)

        lay.addLayout(form)
        lay.addStretch(1)
        return page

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
            "Maximum time gap between consecutive frames to group them into a burst stack."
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
            "Regenerate edited gallery tiles in background for cold folders", page
        )
        self.cold_tiles_cb.setToolTip(
            "Automatically bakes thumbnails reflecting existing XMP edits when opening a folder."
        )
        form.addRow("Thumbnails", self.cold_tiles_cb)

        self.mcp_reload_cb = QCheckBox(
            "Live-reload external XMP sidecar edits (MCP / external tools)", page
        )
        self.mcp_reload_cb.setToolTip(
            "Watches the active folder for external .xmp updates and refreshes Adjust & gallery tiles live."
        )
        form.addRow("External Edits", self.mcp_reload_cb)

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
        hdr_lbl = QLabel("Live Memory & Engine Status", card)
        hdr_lbl.setStyleSheet(f"font-weight: 600; color: {theme.INK}; border: none;")
        hdr_row.addWidget(hdr_lbl)
        hdr_row.addStretch(1)

        self.refresh_mem_btn = QPushButton("Refresh", card)
        self.refresh_mem_btn.setFixedHeight(26)
        self.refresh_mem_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.refresh_mem_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
        self.refresh_mem_btn.clicked.connect(self.refresh_memory_stats)
        hdr_row.addWidget(self.refresh_mem_btn)
        card_lay.addLayout(hdr_row)

        self.mem_summary_lbl = QLabel("Checking memory…", card)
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
            "Automatic adapts caches to installed RAM and OS memory pressure. "
            "Conservative reduces RAM footprint when running heavy apps alongside RAWviewer."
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

        self.rust_core_cb = QCheckBox("Use Rust native compute core when available", page)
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

        m_hdr = QLabel("Storage & Maintenance", maint_card)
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
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        try:
            from rawviewer_profile import is_plus_build

            plus = bool(is_plus_build())
        except Exception:
            plus = True

        if not plus:
            note = QLabel(
                "You are running Standard edition (no bundled ML models). "
                "Upgrade to Plus for AI Masks, AI Denoise, and AI Upscale 2×.",
                page,
            )
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {theme.INK_MUTED}; font-size: 12px;")
            lay.addWidget(note)

        self.edge_snap_cb = QCheckBox(
            "Guided Filter edge-snap post-pass on AI masks (sharper hair/horizon edges, 0 MB)",
            page,
        )
        lay.addWidget(self.edge_snap_cb)

        self.apple_vision_cb = QCheckBox(
            "Prefer macOS Apple Vision for Smart Object (~25 ms, 0 MB download)", page
        )
        self.apple_vision_cb.setVisible(sys.platform == "darwin")
        lay.addWidget(self.apple_vision_cb)

        hdr_row = QHBoxLayout()
        self.models_hdr_lbl = QLabel("Local AI Models", page)
        self.models_hdr_lbl.setStyleSheet(f"font-weight: 600; color: {theme.INK};")
        hdr_row.addWidget(self.models_hdr_lbl)
        hdr_row.addStretch(1)

        if callable(self._on_open_ai_template):
            tmpl_btn = QPushButton("AI Description Template…", page)
            tmpl_btn.setFixedHeight(26)
            tmpl_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            tmpl_btn.setStyleSheet(theme.form_secondary_button_stylesheet())
            tmpl_btn.clicked.connect(self._on_open_ai_template)
            hdr_row.addWidget(tmpl_btn)

        refresh_btn = QPushButton("Refresh", page)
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
        hdr = self.models_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.models_table.setColumnWidth(3, 84)
        lay.addWidget(self.models_table, 1)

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
        self._set_combo_data(self.grid_combo, str(p["composition_grid_mode"]))
        self.restore_session_cb.setChecked(bool(p["restore_session"]))
        self.max_brightness_cb.setChecked(bool(p["adjust_maximize_brightness"]))
        self.auto_updates_cb.setChecked(bool(p["auto_check_updates"]))

        self.burst_gap_spin.setValue(float(p["burst_gap_seconds"]))
        self.slideshow_spin.setValue(float(p["slideshow_interval_sec"]))
        self._set_combo_data(self.map_style_combo, str(p["default_map_style"]))
        self.cold_tiles_cb.setChecked(bool(p["cold_edited_tiles"]))
        self.mcp_reload_cb.setChecked(bool(p["mcp_live_reload"]))

        self._set_combo_data(self.memory_mode_combo, str(p["memory_mode"]))
        disk_mb = max(500, min(10240, int(p["disk_cache_max_mb"])))
        self.disk_cache_slider.setValue(disk_mb)
        self._sync_disk_slider_label(disk_mb)
        self.rust_core_cb.setChecked(bool(p["use_rust_core"]))
        self._set_combo_data(self.gpu_decode_combo, str(p["gpu_decode_mode"]))

        self.edge_snap_cb.setChecked(bool(p["ai_mask_edge_snap"]))
        self.apple_vision_cb.setChecked(bool(p["prefer_apple_vision"]))

    def values(self) -> Dict[str, Any]:
        return {
            "ui_language": str(self.language_combo.currentData() or "system"),
            "restore_session": bool(self.restore_session_cb.isChecked()),
            "use_embedded_jpeg_workflow": bool(self.workflow_combo.currentData()),
            "adjust_maximize_brightness": bool(self.max_brightness_cb.isChecked()),
            "composition_grid_mode": str(self.grid_combo.currentData() or "off"),
            "auto_check_updates": bool(self.auto_updates_cb.isChecked()),
            "burst_gap_seconds": round(float(self.burst_gap_spin.value()), 2),
            "slideshow_interval_sec": round(float(self.slideshow_spin.value()), 2),
            "cold_edited_tiles": bool(self.cold_tiles_cb.isChecked()),
            "mcp_live_reload": bool(self.mcp_reload_cb.isChecked()),
            "default_map_style": str(self.map_style_combo.currentData() or "osm"),
            "memory_mode": str(self.memory_mode_combo.currentData() or "auto"),
            "disk_cache_max_mb": int(self.disk_cache_slider.value()),
            "use_rust_core": bool(self.rust_core_cb.isChecked()),
            "gpu_decode_mode": str(self.gpu_decode_combo.currentData() or "auto"),
            "ai_mask_edge_snap": bool(self.edge_snap_cb.isChecked()),
            "prefer_apple_vision": bool(self.apple_vision_cb.isChecked()),
        }

    # ------------------------------------------------ live telemetry & ops

    def refresh_memory_stats(self) -> None:
        st = collect_memory_and_storage_stats()
        total_gb = st.get("total_ram_gb")
        avail_gb = st.get("available_ram_gb")
        tier = str(st.get("memory_tier") or "unknown").capitalize()
        pressure = str(st.get("pressure_level") or "normal").capitalize()
        rust_txt = "Active (native)" if st.get("rust_core_active") else "Python/OpenCV fallback"

        ram_str = (
            f"{total_gb:.1f} GB total"
            + (f" ({avail_gb:.1f} GB available)" if avail_gb is not None else "")
            if total_gb is not None
            else "Unknown RAM"
        )
        cs = st.get("cache_stats") or {}
        mem_items = []
        for label, key in (("Full", "full_images"), ("Previews", "previews"), ("Thumbs", "thumbnails")):
            v = cs.get(key)
            if v is not None:
                mem_items.append(f"{label}: {v}")
        cache_line = f"  ·  RAM Cache ({', '.join(mem_items)})" if mem_items else ""

        self.mem_summary_lbl.setText(
            f"System RAM: {ram_str}  ·  Tier: {tier}  ·  Pressure: {pressure}\n"
            f"Rust Core: {rust_txt}{cache_line}"
        )
        self.thumb_size_lbl.setText(
            f"Thumbnail & Preview Disk Cache: {format_bytes(st.get('thumb_cache_bytes', 0))}"
        )
        self.map_size_lbl.setText(
            f"Map Tile Cache: {format_bytes(st.get('map_cache_bytes', 0))}"
        )
        self.people_size_lbl.setText(
            f"People & Face Database: {format_bytes(st.get('people_db_bytes', 0))}"
        )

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
        self.models_hdr_lbl.setText(f"Local AI Models ({format_bytes(total_bytes)} on disk)")
        for row, m in enumerate(models):
            self.models_table.setItem(row, 0, QTableWidgetItem(m.label))
            self.models_table.setItem(row, 1, QTableWidgetItem(status_map.get(m.status, m.status)))
            size_txt = "0 MB" if m.status == "native" else (format_bytes(m.size_bytes) if m.status == "installed" else "—")
            self.models_table.setItem(row, 2, QTableWidgetItem(size_txt))
            if m.can_delete:
                btn = QPushButton("Delete", self.models_table)
                btn.setFixedHeight(24)
                btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
                btn.setStyleSheet(theme.form_secondary_button_stylesheet())
                btn.clicked.connect(
                    lambda _c=False, p=m.path, lbl=m.label: self._on_delete_model(p, lbl)
                )
                self.models_table.setCellWidget(row, 3, btn)
            else:
                self.models_table.setItem(row, 3, QTableWidgetItem("—"))
            self.models_table.setRowHeight(row, 32)

    def _on_free_ram(self) -> None:
        msg = free_ram_now(self._viewer)
        self.refresh_memory_stats()
        self.ram_action_lbl.setText(msg)

    def _on_clear_thumb_cache(self) -> None:
        ans = QMessageBox.question(
            self,
            "Clear Thumbnail Cache",
            "Clear all cached thumbnails and previews?\n\n"
            "Your photos and XMP edits are never touched; thumbnails will rebuild automatically.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        freed = clear_thumbnail_disk_cache()
        self.refresh_memory_stats()
        QMessageBox.information(
            self,
            "Cache Cleared",
            f"Thumbnail & preview cache cleared ({format_bytes(freed)} freed).",
        )

    def _on_clear_map_cache(self) -> None:
        freed = clear_map_tile_cache()
        self.refresh_memory_stats()
        QMessageBox.information(
            self,
            "Map Tiles Cleared",
            f"Map tile cache cleared ({format_bytes(freed)} freed).",
        )

    def _on_reset_people_db(self) -> None:
        ans = QMessageBox.question(
            self,
            "Reset People Database",
            "Delete all saved face clusters and person names?\n\n"
            "You can re-scan folders anytime via Tools → People…",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        reset_people_database()
        self.refresh_memory_stats()

    def _on_delete_model(self, path: str, label: str) -> None:
        ans = QMessageBox.question(
            self,
            "Delete AI Model",
            f"Remove local model weights for “{label}”?\n\n"
            "It can be downloaded again on demand when next used.",
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        delete_ai_model(path)
        self.refresh_ai_models()
        self.refresh_memory_stats()

    def _on_reset_defaults(self) -> None:
        self.set_values(DEFAULT_APP_SETTINGS)

    def _on_apply(self) -> None:
        self.settings_applied.emit(self.values())
        self.refresh_memory_stats()

    def _on_ok(self) -> None:
        self.settings_applied.emit(self.values())
        self.accept()
