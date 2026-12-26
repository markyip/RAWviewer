"""Tests for in-app Settings backend (app_settings.py), SettingsDialog UI, and menu wiring."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication(sys.argv)


def test_settings_persistence_and_runtime_apply() -> None:
    from app_settings import (
        DEFAULT_APP_SETTINGS,
        apply_app_settings_to_runtime,
        load_app_settings,
        save_app_settings,
    )

    with tempfile.TemporaryDirectory() as td:
        ini = os.path.join(td, "test_settings.ini")
        qs = QSettings(ini, QSettings.Format.IniFormat)

        # Defaults
        d = load_app_settings(qs)
        assert d["memory_mode"] == "auto"
        assert d["disk_cache_max_mb"] == DEFAULT_APP_SETTINGS["disk_cache_max_mb"]
        assert d["mcp_live_reload"] is True
        assert d["restore_session"] is True

        # Save customized prefs
        custom = dict(d)
        custom.update(
            {
                "ui_language": "zh_TW",
                "restore_session": False,
                "use_embedded_jpeg_workflow": False,
                "adjust_maximize_brightness": False,
                "composition_grid_mode": "thirds",
                "auto_check_updates": False,
                "burst_gap_seconds": 3.5,
                "slideshow_interval_sec": 7.5,
                "cold_edited_tiles": False,
                "mcp_live_reload": False,
                "default_map_style": "topo",
                "memory_mode": "conservative",
                "disk_cache_max_mb": 1024,
                "use_rust_core": False,
                "gpu_decode_mode": "cpu",
                "ai_mask_edge_snap": False,
                "prefer_apple_vision": False,
            }
        )
        save_app_settings(qs, custom)
        reloaded = load_app_settings(qs)
        for k, v in custom.items():
            assert reloaded[k] == v, f"Mismatch on {k}: {reloaded[k]!r} != {v!r}"

        # Runtime application sets env vars cleanly
        saved_env = dict(os.environ)
        try:
            apply_app_settings_to_runtime(reloaded, respect_user_env=False)
            assert os.environ["RAWVIEWER_DISABLE_SESSION_RESTORE"] == "1"
            assert os.environ["RAWVIEWER_SKIP_UPDATE_CHECK"] == "1"
            assert os.environ["RAWVIEWER_SLIDESHOW_INTERVAL_MS"] == "7500"
            assert os.environ["RAWVIEWER_COLD_EDITED_TILES"] == "0"
            assert os.environ["RAWVIEWER_DISK_CACHE_MAX_MB"] == "1024"
            assert os.environ["RAWVIEWER_RUST_CORE"] == "0"
            assert os.environ["RAWVIEWER_PREFER_GPU_DECODE"] == "0"
            assert os.environ["RAWVIEWER_AI_MASK_EDGE_SNAP"] == "0"
            assert os.environ["RAWVIEWER_DISABLE_APPLE_VISION"] == "1"
        finally:
            os.environ.clear()
            os.environ.update(saved_env)

    print("  PASS  app_settings persistence & runtime env application")


def test_telemetry_cleanup_and_model_inspection() -> None:
    from app_settings import (
        collect_memory_and_storage_stats,
        free_ram_now,
        inspect_ai_models,
    )

    stats = collect_memory_and_storage_stats()
    assert "memory_tier" in stats and "pressure_level" in stats
    assert isinstance(stats["thumb_cache_bytes"], int)
    assert isinstance(stats["map_cache_bytes"], int)

    msg = free_ram_now(None)
    assert "RAM" in msg

    models = inspect_ai_models()
    assert len(models) >= 5, f"Expected AI models list, got {len(models)}"
    keys = {m.key for m in models}
    assert {"subject", "sky", "depth", "ai_denoise", "ai_upscale"}.issubset(keys)
    print(f"  PASS  telemetry, free_ram_now, and inspect_ai_models ({len(models)} models)")


def test_settings_dialog_ui_and_i18n() -> None:
    import i18n
    from rawviewer_ui.settings_dialog import SettingsDialog

    i18n.set_language("en")
    dlg = SettingsDialog(
        prefs={
            "memory_mode": "performance",
            "disk_cache_max_mb": 4096,
            "burst_gap_seconds": 2.5,
            "slideshow_interval_sec": 6.0,
            "mcp_live_reload": False,
        }
    )
    assert dlg.tabs.count() == 6  # + Shortcuts
    assert dlg.tabs.tabText(4) == "Camera"
    assert dlg.tabs.tabText(5) == "Shortcuts"
    dlg.resize(dlg.minimumWidth(), dlg.minimumHeight())
    dlg.show()
    _APP.processEvents()
    bar = dlg.tabs.tabBar()
    assert bar.sizeHint().width() <= bar.width(), (
        f"Settings tabs overflow at minimum width: hint {bar.sizeHint().width()} > {bar.width()}"
    )
    assert dlg.calibrate_camera_btn.text() == "Calibrate Camera from Color Checker…"
    vals = dlg.values()
    assert vals["memory_mode"] == "performance"
    assert vals["disk_cache_max_mb"] == 4096
    assert vals["burst_gap_seconds"] == 2.5
    assert vals["slideshow_interval_sec"] == 6.0
    assert vals["mcp_live_reload"] is False
    assert not dlg.apply_btn.isEnabled()
    assert not dlg.cancel_btn.isEnabled()

    # Apply stays inert until a preference changes, then emits current values
    emitted = []
    dlg.settings_applied.connect(emitted.append)
    dlg.apply_btn.click()
    assert emitted == []
    dlg.memory_mode_combo.setCurrentIndex(dlg.memory_mode_combo.findData("auto"))
    assert dlg.apply_btn.isEnabled()
    assert dlg.cancel_btn.isEnabled()
    dlg.apply_btn.click()
    assert len(emitted) == 1 and emitted[0]["memory_mode"] == "auto"
    assert not dlg.apply_btn.isEnabled()
    assert not dlg.cancel_btn.isEnabled()

    # Reset Defaults restores defaults cleanly
    dlg.reset_btn.click()
    assert dlg.values()["memory_mode"] == "auto"
    assert dlg.values()["disk_cache_max_mb"] == 2048
    assert dlg.apply_btn.isEnabled()
    assert dlg.cancel_btn.isEnabled()

    # Auto-retranslate on zh_TW
    i18n.set_language("zh_TW")
    try:
        dlg_zh = SettingsDialog()
        assert dlg_zh.windowTitle() == "設定", f"Expected translated title, got {dlg_zh.windowTitle()!r}"
        zh_tabs = [dlg_zh.tabs.tabText(i) for i in range(dlg_zh.tabs.count())]
        assert zh_tabs[0] == "一般", zh_tabs
        assert zh_tabs[4] == "相機", zh_tabs
        assert zh_tabs[5] == "快捷鍵", zh_tabs
        from PyQt6.QtWidgets import QLabel
        zh_labels = {lab.text() for lab in dlg_zh.findChildren(QLabel)}
        assert "介面語言" in zh_labels, zh_labels
        assert "預設單張檢視模式" in zh_labels, zh_labels
        assert dlg_zh.ok_btn.text() == "確定", dlg_zh.ok_btn.text()
        assert dlg_zh.workflow_combo.itemText(0) == "內嵌 JPEG（快速瀏覽）", dlg_zh.workflow_combo.itemText(0)
        assert "記憶體與儲存空間" in zh_tabs, zh_tabs
        zh_headers = [
            dlg_zh.models_table.horizontalHeaderItem(i).text()
            for i in range(dlg_zh.models_table.columnCount())
        ]
        assert zh_headers[0] == "模型", zh_headers
        shortcut_labels = {lab.text() for lab in dlg_zh.findChildren(QLabel)}
        assert "按 ? 可查看目前操作的快捷鍵。" in shortcut_labels, shortcut_labels
        assert "雙指捲動" in shortcut_labels, shortcut_labels
        assert "拖曳漸層控制點" in shortcut_labels, shortcut_labels
        burst_tip = dlg_zh.burst_gap_spin.toolTip()
        assert burst_tip != (
            "Maximum time gap between consecutive frames to group them into a burst stack."
        ), burst_tip
        assert "連拍" in burst_tip or "間隔" in burst_tip, burst_tip
        i18n.set_language("en", root_widget=dlg_zh)
        en_tabs = [dlg_zh.tabs.tabText(i) for i in range(dlg_zh.tabs.count())]
        assert en_tabs[0] == "General", en_tabs
        assert en_tabs[5] == "Shortcuts", en_tabs
        assert dlg_zh.windowTitle() == "Settings", dlg_zh.windowTitle()
        i18n.set_language("zh_TW", root_widget=dlg_zh)
        zh_tabs_again = [dlg_zh.tabs.tabText(i) for i in range(dlg_zh.tabs.count())]
        assert zh_tabs_again[0] == "一般", zh_tabs_again
    finally:
        i18n.set_language("en")

    print("  PASS  SettingsDialog 6 tabs, Apply/Reset signals, and live i18n")


def test_every_composition_grid_survives_a_restart() -> None:
    from app_settings import COMPOSITION_GRIDS, load_app_settings, save_app_settings

    with tempfile.TemporaryDirectory() as tmp:
        ini = os.path.join(tmp, "grids.ini")
        for grid, _label in COMPOSITION_GRIDS:
            save_app_settings(QSettings(ini, QSettings.Format.IniFormat), {"composition_grid_mode": grid})
            got = load_app_settings(QSettings(ini, QSettings.Format.IniFormat))["composition_grid_mode"]
            assert got == grid, f"{grid} is read back as {got}"
    print("  PASS  every composition grid survives a restart")


def test_main_wiring_present() -> None:
    src = (ROOT / "src" / "main.py").read_text(encoding="utf-8")
    assert 'menubar.addMenu(tr("Tools"))' in src, "Tools menu missing"
    assert 'QAction(tr("Settings…"), self)' in src, "Settings menu action missing"
    assert 'QAction(tr("Camera Color Calibration…"), self)' in src, "Camera calibration menu action missing"
    assert "calibrate_requested.connect" not in src, "Adjust panel should no longer launch calibration"
    assert "self.settings_bottom_button = QPushButton()" in src, "Bottom bar Settings gear button missing"
    assert "shortcuts_hint_button" not in src, "Bottom-bar shortcut hint button should be removed"
    assert "def _keyboard_shortcuts_tooltip" not in src, "Shortcut hover tooltip helper should be removed"
    assert "def _set_shortcuts_hint_hovered" not in src, "Shortcut hint hover helper should be removed"
    assert "def _place_macos_panel_on_screen" in src, "macOS app chooser must be kept on screen"
    assert "setTreatsFilePackagesAsDirectories_(False)" in src, "App chooser must select .app bundles as packages"
    assert "def _rebuild_menu_bar_for_language" in src, "macOS language switch must rebuild native menus"
    assert "def _open_settings_dialog(self" in src, "_open_settings_dialog missing"
    assert "def _apply_user_settings(self, prefs: dict)" in src, "_apply_user_settings missing"
    print("  PASS  main.py File/Tools menu cleanup, Settings action, and gear button wired")


def main() -> int:
    test_settings_persistence_and_runtime_apply()
    test_telemetry_cleanup_and_model_inspection()
    test_settings_dialog_ui_and_i18n()
    test_every_composition_grid_survives_a_restart()
    test_main_wiring_present()
    print("\nALL 5 APP SETTINGS CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
