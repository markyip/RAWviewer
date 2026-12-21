#!/usr/bin/env python3
"""Adjusting without the slider: drag in the histogram, double-click to reset."""
import os
import sys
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
    from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent, QPixmap
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from image_histogram import ImageHistogramWidget
    from rawviewer_ui.adjust_panel import AdjustSlider, ImageAdjustPanelWidget

    hist = ImageHistogramWidget()
    panel = ImageAdjustPanelWidget(histogram_widget=hist)
    panel.resize(380, 900)
    panel.show()
    app.processEvents()
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.gray)
    hist.set_pixmap(pm)
    hist.resize(330, 198)
    live, saved = [], []
    panel.preview_changed.connect(live.append)
    panel.editing_finished.connect(saved.append)

    def mouse(kind, x, down=True):
        p = QPointF(x, 60)
        app.sendEvent(hist, QMouseEvent(
            kind, p, QPointF(hist.mapToGlobal(p.toPoint())), Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton if down else Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier))

    T = QEvent.Type
    chart = hist._chart_rect()
    at = lambda f: chart.left() + f * chart.width()
    for f, key in ((0.0, "Blacks2012"), (0.2, "Shadows2012"), (0.5, "Exposure2012"),
                   (0.8, "Highlights2012"), (1.0, "Whites2012")):
        check(f"{int(f * 100)}% across is {key}", hist.tone_key_at(at(f)) == key)

    pos = hist.pos()
    mouse(T.MouseButtonPress, at(0.2))
    mouse(T.MouseButtonRelease, at(0.2), down=False)
    check("a plain click changes nothing", not live and not saved)

    mouse(T.MouseButtonPress, at(0.2))
    mouse(T.MouseMove, at(0.4))
    got = panel.get_adjustments()
    check("dragging from the shadows raises Shadows", got["Shadows2012"] == 20.0, got["Shadows2012"])
    check("and nothing else", got["Exposure2012"] == 0.0 and got["Highlights2012"] == 0.0)
    t = time.time()
    while time.time() - t < 0.6:  # longer than the auto-settle delay
        app.processEvents()
        time.sleep(0.01)
    check("the photo previews while dragging", len(live) >= 1)
    check("pausing mid-drag does not save", not saved)
    mouse(T.MouseMove, at(0.1))
    mouse(T.MouseButtonRelease, at(0.1), down=False)
    check("release saves once", len(saved) == 1, len(saved))
    check("with the final value", saved and saved[0]["Shadows2012"] == -10.0,
          saved and saved[0]["Shadows2012"])
    check("the docked card did not move", hist.pos() == pos)
    check("the slider is let go", not panel._sliders["Shadows2012"].isSliderDown())

    mouse(T.MouseButtonPress, at(0.5))
    mouse(T.MouseMove, at(0.6))
    hist.hide()
    check("hiding the panel mid-drag ends it", not panel._sliders["Exposure2012"].isSliderDown()
          and len(saved) == 2)
    hist.show()
    hist.set_view_mode("vectorscope")
    n = len(live)
    mouse(T.MouseButtonPress, at(0.5))
    mouse(T.MouseMove, at(0.9))
    mouse(T.MouseButtonRelease, at(0.9), down=False)
    app.processEvents()
    check("the vectorscope is not draggable", len(saved) == 2 and hist.pos() == pos)
    hist.set_view_mode("histogram")

    free = ImageHistogramWidget()
    check("the floating card keeps moving when dragged", free._tone_enabled is False)

    # -- double-click ---------------------------------------------------------
    unwired = [s for s in panel.findChildren(AdjustSlider)
               if s.receivers(s.reset_requested) == 0 and s is not panel._mask_amount_slider]
    check("every slider resets on double-click", not unwired,
          [s.toolTip()[:40] for s in unwired])
    s = panel._sliders["Contrast2012"]
    s.setValue(40)
    saved.clear()
    QTest.mouseDClick(s, Qt.MouseButton.LeftButton, pos=QPoint(s.width() - 4, s.height() // 2))
    app.processEvents()
    check("double-click resets, even far from the handle", s.value() == 0, s.value())
    check("and saves", saved and saved[-1]["Contrast2012"] == 0.0)
    panel.set_adjustments({"AsShotTemperature": 4100.0, "Temperature": 8000.0})
    panel._sliders["Temperature"].reset_requested.emit()
    check("Temperature resets to as-shot, not 5500",
          abs(panel.get_adjustments()["Temperature"] - 4100) < 60,
          panel.get_adjustments()["Temperature"])
    s.setValue(25)
    label = next(w for w in panel.findChildren(type(panel._header_hint))
                 if w.text() == "Contrast" and w.parent() is s.parent())
    QTest.mouseDClick(label, Qt.MouseButton.LeftButton)
    check("double-clicking the name resets too", s.value() == 0, s.value())
    panel._mask_brush_sliders["Size"].setValue(200) if "Size" in panel._mask_brush_sliders else None
    m = next(iter(panel._mask_brush_sliders.values()))
    m.setValue(m.maximum())
    m.reset_requested.emit()
    check("the mask page's brush sliders reset both copies",
          m.value() == 80 == panel._db_size_slider.value(), (m.value(), panel._db_size_slider.value()))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
