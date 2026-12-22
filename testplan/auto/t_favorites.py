#!/usr/bin/env python3
"""Favorites: a second handle on a slider, never a second setting."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok and str(detail) else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from raw_adjustments import AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS
    from rawviewer_ui import adjust_panel as ap

    # Never the user's own settings.
    ini = os.path.join(tempfile.mkdtemp(prefix="rv_fav_"), "s.ini")
    ap.ImageAdjustPanelWidget._settings = lambda _s: QSettings(ini, QSettings.Format.IniFormat)

    p = ap.ImageAdjustPanelWidget()
    p.set_adjustments(DEFAULT_ADJUSTMENTS)
    before = dict(p._sliders)
    check("starts empty, with a hint", p._favorites.keys() == [] and not p._favorites._hint.isHidden())
    for key in ("Clarity2012", "Temperature", "CropAngle"):
        p.set_favorite(key, True)
    p.set_favorite("Clarity2012", True)
    check("listed once each, in the order added",
          p._favorites.keys() == ["Clarity2012", "Temperature", "CropAngle"])
    check("the panel's own sliders are the same ones", p._sliders == before)

    saves, live, grid = [], [], []
    p.editing_finished.connect(saves.append)
    p.preview_changed.connect(live.append)
    p.transform_interaction.connect(grid.append)
    mirror = p._favorites.sliders()["Clarity2012"]
    mirror.sliderPressed.emit()
    mirror.setValue(40)
    check("dragging it moves the setting", p.get_adjustments()["Clarity2012"] == 40.0)
    p._emit_live_preview()
    check("with a live preview", live and live[-1]["Clarity2012"] == 40.0)
    mirror.sliderReleased.emit()
    check("and one save on release", len(saves) == 1 and saves[0]["Clarity2012"] == 40.0, len(saves))
    p._sliders["Clarity2012"].setValue(-15)
    check("it follows the original", mirror.value() == -15
          and p._favorites._rows["Clarity2012"][2].text() == p._value_labels["Clarity2012"].text())
    turn = p._favorites.sliders()["CropAngle"]
    turn.sliderPressed.emit()
    turn.sliderReleased.emit()
    check("Straighten shows its grid from here too", grid == [True, False], grid)
    mirror.reset_requested.emit()
    check("double-click resets", p.get_adjustments()["Clarity2012"] == 0.0 and mirror.value() == 0)

    saves.clear()
    p.set_adjustments({**DEFAULT_ADJUSTMENTS, AS_SHOT_TEMP_KEY: 4800.0, "Temperature": 6100.0, "Clarity2012": 22.0})
    temp = p._favorites.sliders()["Temperature"]
    check("a new photo updates it without saving",
          mirror.value() == 22 and temp.value() == p._sliders["Temperature"].value() and not saves)
    check("as-shot stays the neutral point", temp._center_value == 4800.0, temp._center_value)

    q = ap.ImageAdjustPanelWidget()
    check("kept for next time", q._favorites.keys() == ["Clarity2012", "Temperature", "CropAngle"])
    q.set_favorite("Temperature", False)
    q._sliders["Temperature"].setValue(5000)
    app.processEvents()
    check("removed", q._favorites.keys() == ["Clarity2012", "CropAngle"])
    layout = q._global_layout
    q._reset_section_order()
    first = min(layout.indexOf(s) for s in q._global_sections.values())
    check("it stays above the arrangeable sections", layout.indexOf(q.sect_favorites) < first)
    q._settings().setValue(ap._FAVORITE_SLIDERS_SETTING, '["Gone", "Texture", 5]')
    check("unknown names are skipped", ap.ImageAdjustPanelWidget()._favorites.keys() == ["Texture"])

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
