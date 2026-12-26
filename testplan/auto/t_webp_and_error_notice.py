"""Animated WebP in sRGB with its transparency; the note about an error report."""

import os
import sys
import tempfile
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PIL import Image
from PyQt6.QtGui import QColorSpace
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])
import main as m  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name, detail if not ok else "")
    if not ok:
        FAILS.append(name)


def test_webp(d):
    frames = [Image.new("RGBA", (40, 30), c) for c in ((200, 60, 40, 255), (40, 160, 60, 128))]
    got = {}
    for name, extra in (("plain", {}), ("p3", {"icc_profile": bytes(
            QColorSpace(QColorSpace.NamedColorSpace.DisplayP3).iccProfile())})):
        path = os.path.join(d, name + ".webp")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=[70, 130], lossless=True, **extra)
        images, times = m.read_webp_animation(path)
        got[name] = [im.pixelColor(20, 15).getRgb() for im in images]
        check(f"{name}: two frames", len(images) == 2 and images[0].width() == 40, (len(images), times))
    check("sRGB frames are left alone", got["plain"] == [(200, 60, 40, 255), (40, 160, 60, 128)], got["plain"])
    red, green = got["p3"]
    check("P3 frames are converted, all of them", red[0] > 210 and red[1] < 55 and green[1] > 160 and green[0] < 30, got["p3"])
    check("transparency stays", red[3] == 255 and green[3] == 128, got["p3"])


def test_notice(d):
    said = []

    class Host:
        def _show_action_result(self, text, ms=0):
            said.append(text)

    h = Host()
    notice = m._ErrorNotice()
    notice.saved.connect(lambda p: m.RAWImageViewer._on_error_report_saved(h, p))
    m._error_notice = notice
    m._runtime_log_dir = lambda: d
    m.sys.__excepthook__ = lambda *a: None

    def fail():
        try:
            raise ValueError("test")
        except ValueError:
            m.global_exception_handler(*sys.exc_info())

    t = threading.Thread(target=fail)
    t.start()
    t.join()
    fail()
    end = time.time() + 3
    while time.time() < end and not said:
        app.processEvents()
    app.processEvents()
    check("said once, with the place of the report", len(said) == 1 and "crash_report_" in said[0], said)
    m._error_notice = None
    fail()
    check("no window yet: only written", len(said) == 1)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        test_webp(d)
        test_notice(d)
    print("FAILED:" if FAILS else "All passed.", FAILS or "")
    sys.exit(1 if FAILS else 0)
