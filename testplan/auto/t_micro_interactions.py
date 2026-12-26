#!/usr/bin/env python3
"""Micro-interactions only change what is painted, and always settle."""
from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import raw_adjustments as ra
    import raw_lut
    import raw_xmp_presets as rxp
    from rawviewer_ui import motion
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    motion._reduced = False  # whatever this machine is set to
    tmp = tempfile.mkdtemp()
    pdir, ldir = os.path.join(tmp, "p"), os.path.join(tmp, "l")
    os.makedirs(pdir), os.makedirs(ldir)
    rxp.presets_dir = lambda: pdir
    raw_lut.luts_dir = lambda: ldir

    def spin(ms):
        t = time.time()
        while time.time() - t < ms / 1000:
            app.processEvents()
            time.sleep(0.002)

    def until(done, limit=5.0):
        """Wait for something that takes longer on a busy machine."""
        t = time.time()
        while not done() and time.time() - t < limit:
            app.processEvents()
            time.sleep(0.002)

    def tweens():
        return [t for t in panel.findChildren(motion.Tween) if t.running()]

    panel = ImageAdjustPanelWidget()
    panel.resize(500, 900)
    panel.show()
    spin(50)
    s = panel._sliders["Exposure2012"]
    base = {**ra.DEFAULT_ADJUSTMENTS, "Exposure2012": 2.0}
    panel.set_adjustments(base)
    check("loading a photo does not glide", s.shown_value() == s.value() == 200)

    saves = []
    panel.editing_finished.connect(lambda a: saves.append(a["Exposure2012"]))
    s.reset_requested.emit()
    check("a reset changes the value at once", panel.get_adjustments()["Exposure2012"] == 0.0)
    check("and saves it at once", saves[-1:] == [0.0])
    check("while the thumb is drawn on its way", s.shown_value() > 100, s.shown_value())
    seen = set()
    t0 = time.time()
    while s._glide_off.running() and time.time() - t0 < 5:
        app.processEvents()
        seen.add(s.shown_value())
    check("it is moving", any(0 < v < 200 for v in seen), seen)
    until(lambda: not tweens())
    check("it arrives", s.shown_value() == 0.0 and not tweens())

    panel.set_adjustments(base)
    s.reset_requested.emit()
    s.setValue(50)
    check("moving the slider ends the glide", s.shown_value() == 50)
    with panel.gliding():
        s.setValue(300)
    s.setSliderDown(True)
    s.glide_from(0)
    check("a dragged thumb stays on the pointer", s.shown_value() >= 0 and s.value() == 300)
    s.setSliderDown(False)
    spin(260)

    sect = panel.sect_transform
    sect.set_expanded(False)
    check("folding by code is immediate", not sect.content.isVisibleTo(sect))
    sect.set_expanded(True)
    check("so is unfolding", sect.content.maximumHeight() > 10000)
    sect.set_expanded(False)
    QTest.mouseClick(sect.header, Qt.MouseButton.LeftButton)
    check("a click opens it at once", sect._expanded and sect.content.isVisibleTo(sect))
    check("growing from nothing", sect.content.maximumHeight() < 60, sect.content.maximumHeight())
    QTest.mouseClick(sect.header, Qt.MouseButton.LeftButton)
    check("clicking again mid-way closes it", not sect._expanded and not sect.content.isVisibleTo(sect))
    check("without leaving it squashed", sect.content.maximumHeight() > 10000)
    QTest.mouseClick(sect.header, Qt.MouseButton.LeftButton)
    until(lambda: not tweens())
    check("fully open afterwards", sect.content.maximumHeight() > 10000
          and sect.content.height() >= sect.content.minimumSizeHint().height())

    panel.flash_saved()
    check("Saved shows", panel._saved_lbl.isVisible() and panel._saved_lbl.text() == "Saved")
    panel._clear_saved_flash()
    until(lambda: not panel._saved_lbl.isVisible())
    check("and goes away", not panel._saved_lbl.isVisible() and not panel._saved_lbl.text())

    # -- a real pointer over the looks ---------------------------------------
    src = {**ra.DEFAULT_ADJUSTMENTS, "Exposure2012": 1.0}
    panel.set_adjustments(src)
    panel.save_preset_named("one", src, ["light"])
    panel._panel_tabs.set_current(3 if panel._panel_tabs._labels[-1] == "LOOKS" else 2)
    for i, label in enumerate(panel._panel_tabs._labels):
        if label == "LOOKS":
            panel._panel_tabs.set_current(i)
    spin(80)
    hovers = []
    panel.look_hovered.connect(lambda a, k: hovers.append(a))

    def tile(name="one.xmp"):
        lw = panel._looks_list
        for i in range(lw.count()):
            if panel._looks_item_name(lw.item(i)) == name:
                return lw.itemWidget(lw.item(i)), lw.item(i)

    win = panel.windowHandle()

    def point(widget, pos=None):
        QTest.mouseMove(win, widget.mapTo(panel, pos or widget.rect().center()))
        spin(20)

    row, _ = tile()
    check("the tile is on screen", panel.rect().contains(row.mapTo(panel, row.rect().center())))
    point(row._preview)
    spin(250)
    check("a preset that matches the photo is not previewed", not hovers)
    point(panel._save_preset_btn)
    s.setValue(0)  # moved after saving; the tile still carries its highlight
    check("the preset is still highlighted", panel._xmp_highlight_name == "one.xmp")
    row, _ = tile()
    point(row._preview)
    check("the tile answers the pointer", row._ring.value > 0)
    until(lambda: hovers)
    check("once the photo differs, it is previewed", len(hovers) == 1 and hovers[0]["Exposure2012"] == 1.0, len(hovers))
    from PyQt6.QtWidgets import QPushButton
    point(row._title)
    point(row.findChild(QPushButton))
    spin(200)
    check("moving within the tile keeps one preview", len(hovers) == 1, len(hovers))
    point(row._preview)
    panel._on_looks_item_clicked(tile()[1])
    check("a click applies it", abs(panel.get_adjustments()["Exposure2012"] - 1.0) < 1e-6)
    n = len(hovers)
    row, _ = tile()
    point(row._preview, QPoint(30, 30))
    spin(300)
    check("the rebuilt tile under the pointer stays quiet", len(hovers) == n, len(hovers) - n)
    point(panel._save_preset_btn)
    until(lambda: not tweens())
    check("everything has settled", not tweens())

    motion._reduced = True
    panel.set_adjustments(base)
    s.reset_requested.emit()
    check("Reduce Motion: straight there", s.shown_value() == 0 and not tweens())

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
