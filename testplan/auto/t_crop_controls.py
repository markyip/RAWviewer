#!/usr/bin/env python3
"""Crop controls end to end: ratio buttons, Swap / X, and holding Space to pan."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import types

    from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt
    from PyQt6.QtGui import QKeyEvent, QMouseEvent, QPixmap
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import main as mainmod
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget
    from rawviewer_ui.gpu_image_view import GpuImageView

    R = mainmod.RAWImageViewer
    gv = GpuImageView()
    gv.resize(600, 400)
    pm = QPixmap(3000, 2000)
    pm.fill(Qt.GlobalColor.gray)
    gv.set_pixmap(pm)
    gv.show()
    app.processEvents()
    panel = ImageAdjustPanelWidget()

    class Host(QObject):
        def __getattr__(self, name):
            return lambda *a, **k: None

    h = Host()
    h.view_mode = "single"
    h._adjust_overlay_visible = True
    h.gpu_view = gv
    h.single_image_adjust_panel = panel
    h.current_file_path = "/x/a.CR3"
    h.is_animated_image = lambda p: False
    h.focusWidget = lambda: None
    zooms = []

    def toggle_zoom():
        zooms.append(1)
        gv.zoom_to_actual() if gv._fit_mode else gv.fit_to_window()

    h.toggle_zoom = toggle_zoom
    h._drop = None
    for n in ("_handle_app_shortcut", "_on_crop_aspect_changed", "_on_crop_swap_requested"):
        setattr(h, n, types.MethodType(getattr(R, n), h))
    panel.crop_aspect_changed.connect(h._on_crop_aspect_changed)
    panel.crop_swap_requested.connect(h._on_crop_swap_requested)
    panel.crop_mode_changed.connect(lambda on: gv.set_crop_mode(on, insets=(0, 0, 0, 0)))

    def ratio():
        r = gv._crop_item.crop_rect()
        return r.width() / r.height()

    def key(k):
        return h._handle_app_shortcut(
            QKeyEvent(QEvent.Type.KeyPress, k, Qt.KeyboardModifier.NoModifier))

    check("X without crop is still the eraser's key", panel._crop_active is False)
    panel._crop_btn.click()
    for label, want in (("5:4", 1.25), ("7:5", 1.4), ("16:9", 16 / 9), ("65:24", 65 / 24)):
        panel._crop_ratio_btns[label].click()
        check(f"{label} gives {want:.2f}", abs(ratio() - want) < 0.01, ratio())
    panel._crop_ratio_btns["3:2"].click()
    panel._crop_swap_btn.click()
    check("Swap gives 2:3", abs(ratio() - 2 / 3) < 0.01, ratio())
    check("the host follows", h._crop_working_insets == gv.crop_insets())
    panel._crop_ratio_btns["4:3"].click()
    check("a ratio picked on an upright crop stays upright", abs(ratio() - 3 / 4) < 0.01, ratio())
    check("X is handled while cropping", key(Qt.Key.Key_X) is True)
    check("X turns it back", abs(ratio() - 4 / 3) < 0.01, ratio())

    # -- Space --------------------------------------------------------------
    vp = gv.viewport()

    def mouse(kind, pos, buttons):
        ev = QMouseEvent(kind, QPointF(pos), QPointF(vp.mapToGlobal(pos)),
                         Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
        app.sendEvent(vp, ev)

    check("fitted: Space zooms in at once", key(Qt.Key.Key_Space) is True and len(zooms) == 1)
    check("and its release does not zoom back out", gv.end_space_pan() is False)
    app.processEvents()
    check("photo is zoomed", not gv._fit_mode)
    insets = gv.crop_insets()
    x0 = gv.horizontalScrollBar().value()
    key(Qt.Key.Key_Space)
    check("zoomed: Space waits for a drag", len(zooms) == 1)
    mouse(QEvent.Type.MouseButtonPress, QPoint(300, 200), Qt.MouseButton.LeftButton)
    mouse(QEvent.Type.MouseMove, QPoint(200, 200), Qt.MouseButton.LeftButton)
    mouse(QEvent.Type.MouseButtonRelease, QPoint(200, 200), Qt.MouseButton.NoButton)
    check("Space + drag pans", gv.horizontalScrollBar().value() == x0 + 100,
          (x0, gv.horizontalScrollBar().value()))
    check("and leaves the crop alone", gv.crop_insets() == insets)
    check("release after a drag is not a tap", gv.end_space_pan() is False)
    key(Qt.Key.Key_Space)
    check("release after a tap is", gv.end_space_pan() is True)
    mouse(QEvent.Type.MouseButtonPress, QPoint(300, 200), Qt.MouseButton.LeftButton)
    mouse(QEvent.Type.MouseMove, QPoint(280, 200), Qt.MouseButton.LeftButton)
    mouse(QEvent.Type.MouseButtonRelease, QPoint(280, 200), Qt.MouseButton.NoButton)
    check("without Space the drag moves the crop again", gv.crop_insets() != insets)

    gv.set_crop_mode(False)
    n = len(zooms)
    key(Qt.Key.Key_Space)
    check("no tool: Space toggles zoom as before", len(zooms) == n + 1 and not gv._space_pan_held)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
