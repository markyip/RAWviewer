"""Showing a RAW picture must not make "fit to window" show it again.

Placing a buffer fits it, and fit asks for a better picture when the recorded
one is below sensor resolution. That was asked before the new buffer had been
recorded, so in the RAW workflow the same picture was shown over and over until
Python ran out of stack (about 30 seconds of a frozen window).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_ENABLE_EDITING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

import main  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool) -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    if not ok:
        FAILURES.append(name)


Viewer = next(
    c for c in vars(main).values()
    if isinstance(c, type) and "_try_display_rgb_via_gl_tex" in vars(c)
)


class View:
    """Fits every buffer it is given, like GpuImageView."""

    def __init__(self, viewer):
        self.viewer = viewer

    def set_file_path(self, path):
        pass

    def pixmap(self):
        return None

    def set_rgb_numpy(self, arr, preserve_view=None):
        self.viewer.placed += 1
        if self.viewer.placed > 20:
            raise RuntimeError("shown again and again")
        self.viewer._upgrade_display_quality_on_fit_if_needed()
        return True

    set_device_rgb = set_rgb_numpy


class Stub:
    """Only what the display path needs; the methods under test are the app's."""

    current_file_path = "/x/a.ARW"
    view_mode = "single"

    for name in (
        "_try_display_rgb_via_gl_tex", "_place_rgb_buffer", "_finish_rgb_buffer",
        "_upgrade_display_quality_on_fit_if_needed",
    ):
        locals()[name] = vars(Viewer)[name]
    del name

    def __init__(self, cached):
        self.placed, self.queued, self.cached = 0, 0, cached
        self.shown = None
        self.gpu_view = View(self)
        self.image_cache = self

    def get_full_image(self, path):
        return self.cached

    def get_exif(self, path):
        return {"original_width": 600, "original_height": 400}

    def _raw_recovery_preview_active(self):
        return False

    def _single_view_is_fit_mode(self):
        return True

    def _needs_full_resolution_upgrade(self):
        return True  # what is recorded is a small preview, or its proxy

    def _queue_sensor_full_decode(self, path, **kw):
        self.queued += 1

    def _sync_single_image_histogram(self):
        pass

    _on_single_view_content_displayed = _sync_gpu_single_view_visibility = _sync_single_image_histogram

    def display_numpy_image(self, rgb):
        h, w = rgb.shape[:2]
        self.shown = (w, h)
        return self._try_display_rgb_via_gl_tex(
            rgb, width=w, height=h, channels=3, is_half_size=w < 600
        )


def main_test() -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    full = np.zeros((400, 600, 3), np.uint16)
    half = np.zeros((200, 300, 3), np.uint16)

    main.image_covers_sensor_resolution = lambda w, h, exif: w >= 600
    v = Stub(full)
    check("full picture is shown", v.display_numpy_image(full) is True)
    check("and only once", v.placed == 1 and v.queued == 0)

    v = Stub(None)
    v.display_numpy_image(half)
    check("a small picture still asks for the full one", v.placed == 1 and v.queued == 1)

    v = Stub(full)
    v.display_numpy_image(half)
    check("or shows it when it is already in memory", v.placed == 2 and v.shown == (600, 400))

    v = Stub(None)
    v._upgrade_display_quality_on_fit_if_needed()
    check("fitting by hand still asks for the full one", v.queued == 1)
    del app
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main_test())
