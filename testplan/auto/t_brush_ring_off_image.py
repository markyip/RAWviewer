"""The brush ring is drawn only over the photo.

Off the photo -- the dark surround, or out of the view into the Adjust panel
-- the ring used to stay clamped to the photo's edge with the OS cursor still
hidden, so the pointer looked stuck on the image. Mid-stroke it still follows
along the edge.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QImage, QMouseEvent, QPixmap
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv[:1])


def _view():
    from rawviewer_ui.gpu_image_view import GpuImageView

    v = GpuImageView()
    v.resize(600, 400)
    rgb = np.full((100, 200, 3), 128, np.uint8)
    qimg = QImage(rgb.data, 200, 100, 600, QImage.Format.Format_RGB888).copy()
    v.set_pixmap(QPixmap.fromImage(qimg))
    v.show()
    app.processEvents()
    return v


def _move(v, pos: QPoint, buttons=Qt.MouseButton.NoButton):
    ev = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(pos),
        QPointF(v.viewport().mapToGlobal(pos)),
        Qt.MouseButton.NoButton,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    v.mouseMoveEvent(ev)


def _photo_and_surround(v):
    """A viewport point on the photo and one in the letterbox around it."""
    on = v.mapFromScene(QPointF(100, 50))
    off = None
    for y in (2, v.viewport().height() - 3):
        for x in (2, v.viewport().width() - 3):
            p = QPoint(x, y)
            if not v._view_pos_on_image(p):
                off = p
                break
        if off is not None:
            break
    assert v._view_pos_on_image(on), "test setup: centre point is not on the photo"
    assert off is not None, "test setup: no letterbox to move into"
    return on, off


def test_ring_hides_off_the_photo():
    v = _view()
    v.set_dodge_burn_mode(True)
    on, off = _photo_and_surround(v)
    _move(v, on)
    assert v._brush_cursor_item.isVisible(), "no ring over the photo"
    assert v.viewport().cursor().shape() == Qt.CursorShape.BlankCursor
    _move(v, off)
    assert not v._brush_cursor_item.isVisible(), "ring still drawn off the photo"
    assert v.viewport().cursor().shape() != Qt.CursorShape.BlankCursor, (
        "pointer invisible off the photo"
    )
    _move(v, on)
    assert v._brush_cursor_item.isVisible(), "ring did not come back on the photo"
    print("  OK   ring over the photo only; normal pointer elsewhere")


def test_leaving_the_view_hides_the_ring():
    v = _view()
    v.set_dodge_burn_mode(True)
    on, _off = _photo_and_surround(v)
    _move(v, on)
    v.leaveEvent(QEvent(QEvent.Type.Leave))
    assert not v._brush_cursor_item.isVisible(), "ring left behind when the pointer left the view"
    print("  OK   leaving the view takes the ring with it")


def test_mid_stroke_ring_follows_the_edge():
    v = _view()
    v.set_dodge_burn_mode(True)
    on, off = _photo_and_surround(v)
    _move(v, on)
    v._dodge_burn_painting = True  # left button down, stroke in progress
    _move(v, off, Qt.MouseButton.LeftButton)
    assert v._brush_cursor_item.isVisible(), "ring vanished mid-stroke"
    v._dodge_burn_painting = False
    print("  OK   mid-stroke the ring still tracks along the edge")


def test_arming_with_pointer_off_the_photo_shows_no_ring():
    v = _view()
    v._pointer_view_pos = lambda: None  # pointer is over the panel
    v.set_dodge_burn_mode(True)
    assert not v._brush_cursor_item.isVisible(), "ring parked on the photo while arming from the panel"
    print("  OK   arming from the panel draws no ring until the pointer arrives")


def main() -> int:
    test_ring_hides_off_the_photo()
    test_leaving_the_view_hides_the_ring()
    test_mid_stroke_ring_follows_the_edge()
    test_arming_with_pointer_off_the_photo_shows_no_ring()
    print("ALL BRUSH RING TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
