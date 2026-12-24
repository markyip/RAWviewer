#!/usr/bin/env python3
"""Coming back from the gallery must show a fitted photo fitted, without a freeze.

The single view is painted before it has a size. Its scale stayed 1.0, which was
taken for a zoom to 100%: the photo came back zoomed in, and with the full-size
picture already cached the app painted it about 100 times in a row.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)
import main as mainmod
from common_image_loader import image_covers_sensor_resolution
from rawviewer_ui.gpu_image_view import GpuImageView

FAILURES = []


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILURES.append(name)


def picture(w, h):
    p = QPixmap(w, h)
    p.fill()
    return p


mainmod.image_covers_sensor_resolution = image_covers_sensor_resolution  # Loaded at startup.

view = GpuImageView()
view.resize(1, 1)
view.show()
view.set_pixmap(picture(1536, 1024))
view._sync_fit_mode_flag()
check("no size yet: still fitted", view.is_fit_mode())
view.resize(900, 700)
app.processEvents()
check("fitted once it has a size", view.is_fit_mode() and view.is_at_fit_scale() and view.current_scale() < 0.7)
view.zoom_to_actual()
view._sync_fit_mode_flag()
check("a real 100% zoom still counts", not view.is_fit_mode() and view.current_scale() == 1.0)

# Painting the full-size photo reports a zoom change before it is recorded.
paints = []


class Viewer:
    current_file_path = "/tmp/a.CR3"
    current_pixmap = picture(1500, 1000)
    gpu_view = None
    image_cache = type("C", (), {
        "get_full_image": lambda self, p: np.zeros((4000, 6000, 3), np.uint8),
        "get_exif": lambda self, p: {"original_width": 6000, "original_height": 4000},
    })()
    _raw_recovery_preview_active = lambda self: False
    _needs_full_resolution_upgrade = lambda self: self.current_pixmap.width() < 6000
    _try_sync_full_before_zoom = mainmod.RAWImageViewer._try_sync_full_before_zoom

    def display_numpy_image(self, rgb):
        paints.append(1)
        if len(paints) < 50:
            self._try_sync_full_before_zoom()
        self.current_pixmap = picture(6000, 4000)


v = Viewer()
check("full size painted", v._try_sync_full_before_zoom() and v.current_pixmap.width() == 6000)
check("painted once", len(paints) == 1)
v.current_pixmap = picture(1500, 1000)
v._try_sync_full_before_zoom()
check("and again for the next photo", len(paints) == 2)

sys.stdout.flush()
os._exit(1 if FAILURES else 0)
