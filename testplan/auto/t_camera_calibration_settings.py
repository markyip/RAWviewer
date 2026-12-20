#!/usr/bin/env python3
"""ColorChecker calibration lives in Settings, not the Adjust panel."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QPushButton

_APP = QApplication.instance() or QApplication(sys.argv)


def test_adjust_panel_has_no_calibrate_button() -> None:
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    panel = ImageAdjustPanelWidget()
    assert not hasattr(panel, "_calibrate_btn")
    assert not hasattr(panel, "calibrate_requested")
    hits = [
        btn.text()
        for btn in panel.findChildren(QPushButton)
        if "Color Checker" in btn.text() or "Calibrate Camera" in btn.text()
    ]
    assert hits == [], f"Adjust panel still exposes calibration: {hits}"
    assert hasattr(panel, "_camera_profile_row")
    print("  PASS  Adjust panel keeps the profile banner and drops the calibrate button")


def test_settings_camera_tab_lists_and_removes_profiles() -> None:
    from color_calibration import (
        calibrate_camera_curves_and_hsl,
        delete_camera_profile,
        save_camera_profile,
        COLORCHECKER_24_REF,
    )
    from rawviewer_ui.settings_dialog import SettingsDialog

    make, model, iso = "RAWviewerTest", "SettingsCam", 400
    patches = [tuple(p) for p in COLORCHECKER_24_REF]
    prof = calibrate_camera_curves_and_hsl(patches)
    dlg = None
    try:
        assert save_camera_profile(make, model, prof, iso=iso)
        dlg = SettingsDialog()
        dlg.tabs.setCurrentIndex(4)
        dlg.refresh_camera_profiles()
        labels = [
            dlg.camera_profiles_table.item(row, 0).text()
            for row in range(dlg.camera_profiles_table.rowCount())
            if dlg.camera_profiles_table.item(row, 0) is not None
        ]
        assert any("SettingsCam" in text for text in labels), labels
        assert dlg.camera_profiles_table.rowCount() > 0

        # Direct delete path used by the Remove button after confirmation.
        assert delete_camera_profile(make, model, iso=iso)
        dlg.refresh_camera_profiles()
        labels = [
            dlg.camera_profiles_table.item(row, 0).text()
            for row in range(dlg.camera_profiles_table.rowCount())
            if dlg.camera_profiles_table.item(row, 0) is not None
        ]
        assert not any("SettingsCam" in text for text in labels), labels
    finally:
        delete_camera_profile(make, model, iso=iso)
        if dlg is not None:
            dlg.close()
    print("  PASS  Settings Camera tab lists and refreshes saved profiles")


def main() -> int:
    test_adjust_panel_has_no_calibrate_button()
    test_settings_camera_tab_lists_and_removes_profiles()
    print("PASS t_camera_calibration_settings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
