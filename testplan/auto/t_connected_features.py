"""The main window's side of export size, photo information in exports, the note
about damaged photos and the names screen readers use."""

import inspect
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PIL import Image
from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QApplication, QStatusBar

app = QApplication.instance() or QApplication([])
import main as m  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name, detail if not ok else "")
    if not ok:
        FAILS.append(name)


def photo(path, size=(800, 600)):
    Image.effect_noise(size, 40).convert("RGB").save(path, quality=90)
    return path


def test_export(d):
    from export_options import _capture_datetime, load_export_prefs, size_kwargs_from_prefs
    from raw_edit_pipeline import export_adjusted_image

    src = photo(os.path.join(d, "a.jpg"))
    with open(src + ".xmp", "w", encoding="utf-8") as fh:
        fh.write(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:rights><rdf:Alt>'
            '<rdf:li xml:lang="x-default">(c) Test</rdf:li></rdf:Alt></dc:rights></rdf:Description></rdf:RDF></x:xmpmeta>'
        )
    prefs = {"resize_mode": "long", "resize_edge": 200, "jpeg_quality": 80, "webp_quality": 80}
    import numpy as np

    base = np.full((600, 800, 3), 0.2, np.float32)
    for fmt, ext in (("jpeg", "jpg"), ("webp", "webp"), ("tiff16", "tif")):
        for keep in (True, False):
            out = os.path.join(d, f"out_{keep}.{ext}")
            export_adjusted_image(
                fmt, output_path=out, rgb_linear=base, adj={}, source_path=src, copy_metadata=keep,
                **size_kwargs_from_prefs(prefs, fmt),
            )
            with Image.open(out) as im:
                check(f"{fmt}: exported at the chosen size", max(im.size) == 200, im.size)
                got = im.getexif().get(33432)
            check(f"{fmt}: copyright {'written' if keep else 'left out'}", (got == "(c) Test") == keep, got)
    when = _capture_datetime({"capture_time": "17:51:32 2024-08-15"})
    check("a cached capture time is understood", (when.year, when.hour) == (2024, 17), when)

    code = inspect.getsource(m)
    check("both exports pass the size on", code.count("size_options=size_kwargs_from_prefs(") == 2)
    check("the options window is told the size", "photo_size=self._export_photo_size(path, adj)" in code)


class Host(QObject):
    """Only what the damage check needs of the window."""

    _damage_note_ready = m.pyqtSignal(str, str)
    _schedule_damage_check = m.RAWImageViewer._schedule_damage_check
    _start_damage_check = m.RAWImageViewer._start_damage_check
    _show_damage_note = m.RAWImageViewer._show_damage_note

    def __init__(self):
        super().__init__()
        self.status_bar = QStatusBar()

    def _ui_tr(self, text):
        return text

    def open(self, path, seconds=1.4):
        self.current_file_path = path
        self._schedule_damage_check(path)
        end = time.time() + seconds
        while time.time() < end:
            app.processEvents()
            time.sleep(0.01)
        return self.status_bar.currentMessage()


def test_damage_note(d):
    good = photo(os.path.join(d, "good.jpg"))
    data = open(good, "rb").read()
    cut = os.path.join(d, "cut.jpg")
    with open(cut, "wb") as fh:
        fh.write(data[: len(data) // 2])
    host = Host()
    check("nothing is said about a good photo", host.open(good) == "", host.status_bar.currentMessage())
    said = host.open(cut)
    check("a cut photo is named", said.startswith("cut.jpg: This file is damaged"), said)
    check("the note stays when the same photo loads again", host.open(cut, 0.1) == said)
    check("and goes with the next photo", host.open(good, 0.1) == "", host.status_bar.currentMessage())
    said = host.open(cut, 0.2)
    host.open(good, 1.2)
    check("no note while browsing past", host.status_bar.currentMessage() == "", host.status_bar.currentMessage())
    m._get_bg_thread_pool().waitForDone(3000)


def test_names():
    from rawviewer_app.widgets import CustomTitleBar

    code = inspect.getsource(CustomTitleBar.__init__)
    check("window buttons have names", all(f'"{n}"' in code for n in ("Minimize", "Maximize", "Close")))
    check("every control is named when it appears",
          "name_when_shown(obj, et)" in inspect.getsource(m.RAWImageViewer.eventFilter))


with tempfile.TemporaryDirectory() as tmp:
    test_export(tmp)
    test_damage_note(tmp)
test_names()
print("FAILED: " + ", ".join(FAILS) if FAILS else "all passed")
sys.stdout.flush()
os._exit(1 if FAILS else 0)
