"""Which viewport the single-image view uses, and what the raster one must do.

A QOpenGLWidget anywhere in the window, even hidden, slows gallery scrolling on
macOS, so the view defaults to the raster viewport there.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("RAWVIEWER_GPU_VIEW_NO_GL", None)
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
)

from PyQt6.QtGui import QColor, QPixmap  # noqa: E402
from PyQt6.QtWidgets import QApplication, QGraphicsView  # noqa: E402

app = QApplication.instance() or QApplication([])

from rawviewer_ui import gpu_image_view as giv  # noqa: E402

real_platform = sys.platform
try:
    for platform, env, expected in (
        ("darwin", None, False),
        ("darwin", "", False),
        ("darwin", "0", True),
        ("darwin", "1", False),
        ("win32", None, True),
        ("win32", "1", False),
        ("linux", None, True),
    ):
        sys.platform = platform
        if env is None:
            os.environ.pop("RAWVIEWER_GPU_VIEW_NO_GL", None)
        else:
            os.environ["RAWVIEWER_GPU_VIEW_NO_GL"] = env
        got = giv.opengl_viewport_enabled()
        assert got is expected, (platform, env, got)
finally:
    sys.platform = real_platform
print("PASS: default backend per platform, override works both ways")

os.environ["RAWVIEWER_GPU_VIEW_NO_GL"] = "1"
view = giv.GpuImageView()
view.resize(400, 300)
view.show()
assert not view.is_opengl_viewport()
assert (
    view.viewportUpdateMode() == QGraphicsView.ViewportUpdateMode.FullViewportUpdate
)
print("PASS: raster viewport repaints in full")

pm = QPixmap(800, 600)
pm.fill(QColor(10, 200, 30))
view.set_pixmap(pm)
app.processEvents()
view.viewport().devicePixelRatioF = lambda: 2.0
real_viewport = view.viewport()
view.viewport = lambda: real_viewport
snap = view.capture_viewport_pixmap()
assert snap is not None and snap.devicePixelRatio() == 2.0
assert snap.width() == 2 * real_viewport.width(), snap.width()
assert snap.height() == 2 * real_viewport.height(), snap.height()
img = snap.toImage()
for fx, fy in ((0.5, 0.5), (0.25, 0.5), (0.75, 0.5), (0.5, 0.75)):
    c = img.pixelColor(int(img.width() * fx), int(img.height() * fy))
    assert (c.red(), c.green(), c.blue()) == (10, 200, 30), (fx, fy, c.getRgb())
print("PASS: crossfade snapshot is full resolution and fills the view")

# Qt reads a little past the last pixel of a 16-bit image it scales smoothly;
# without memory of ours there, painting crashed whenever the next page was unmapped.
import numpy as np

item = view._rgb_item
frame = np.full((600, 800, 3), 40000, np.uint16)
frame[-1] = 7
item.set_rgb_uint8(frame)
owner = item._arr.base
spare = owner.ctypes.data + owner.nbytes - (item._arr.ctypes.data + item._arr.nbytes)
assert item._arr.shape == (600, 800, 4) and spare >= 800 * 8, spare
assert (item._arr[..., :3] == frame).all() and (owner[-1] == owner[-2]).all()
print("PASS: 16-bit photo keeps a spare row after its last one")
