"""An armed photo tool owns the photo up to the window edge.

The photo can fill the frameless window, so its outer 10px doubled as the
window's resize band: dragging a Linear Gradient in from the left edge
resized the window instead (it looked like the photo zooming out).
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

app = QApplication.instance() or QApplication(sys.argv[:1])

import main as M  # noqa: E402
from rawviewer_ui.gpu_image_view import GpuImageView  # noqa: E402


class _Host(QWidget):
    """Just enough of the main window: a frame with the photo view filling it."""

    _canvas_tool_blocks_resize_at = M.RAWImageViewer._canvas_tool_blocks_resize_at

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.gpu_view = GpuImageView()
        lay.addWidget(self.gpu_view)
        img = QImage(200, 100, QImage.Format.Format_RGB888)
        img.fill(0x808080)
        self.gpu_view.set_pixmap(QPixmap.fromImage(img))
        self.resize(600, 400)
        self.show()
        app.processEvents()


def test_left_edge_is_the_tools_while_armed():
    h = _Host()
    edge = QPoint(3, 200)  # inside the 10px resize band, over the photo view
    assert not h._canvas_tool_blocks_resize_at(edge), "blocked with no tool armed"
    for arm, disarm, name in (
        (lambda: h.gpu_view.set_gradient_tool_mode("linear"),
         lambda: h.gpu_view.set_gradient_tool_mode(None), "linear gradient"),
        (lambda: h.gpu_view.set_gradient_tool_mode("radial"),
         lambda: h.gpu_view.set_gradient_tool_mode(None), "radial gradient"),
        (lambda: h.gpu_view.set_dodge_burn_mode(True),
         lambda: h.gpu_view.set_dodge_burn_mode(False), "brush"),
    ):
        arm()
        assert h._canvas_tool_blocks_resize_at(edge), f"{name}: edge drag would resize the window"
        disarm()
        assert not h._canvas_tool_blocks_resize_at(edge), f"{name}: still blocked after disarm"
    print("  OK   gradient / brush own the photo edge; resize returns when disarmed")


def test_outside_the_photo_view_is_untouched():
    h = _Host()
    h.gpu_view.set_gradient_tool_mode("linear")
    assert not h._canvas_tool_blocks_resize_at(QPoint(-5, 200)), "blocked outside the view"
    h.gpu_view.hide()
    app.processEvents()
    assert not h._canvas_tool_blocks_resize_at(QPoint(3, 200)), "blocked with the view hidden"
    print("  OK   only the photo view is affected")


def main() -> int:
    test_left_edge_is_the_tools_while_armed()
    test_outside_the_photo_view_is_untouched()
    print("ALL TOOL / WINDOW RESIZE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
