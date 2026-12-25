"""The open photo's own filmstrip tile fills even when its thumbnail came before the strip asked.

The queue behind the strip leaves the open photo out, trusting the single view to
pass its thumbnail on. Shown a moment later, the strip kept "..." there for good.
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILED = False


def check(name, ok):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name)


from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)
import main as mainmod  # noqa: E402

View = mainmod.RAWImageViewer


class Bar:
    def __init__(self):
        self.tiles = {}

    def wants_thumbnail(self, path):
        return path not in self.tiles

    def apply_thumbnail(self, path, thumbnail):
        self.tiles[path] = thumbnail


class Manager:
    def __init__(self):
        self.asked = []

    def load_image(self, **k):
        self.asked.append(k)


class Window:
    view_mode = "single"
    current_file_path = "/p/a.nef"
    _single_view_first_render_logged = True
    on_screen = True

    def __init__(self):
        self.bar, self.image_manager, self.queued = Bar(), Manager(), []
        self._filmstrip_own_tile_requests = set()

    def _filmstrip_bar(self):
        return self.bar

    def _filmstrip_cached_thumbnail(self, path):
        return None

    def _single_view_pixels_on_screen(self, path=None):
        return self.on_screen

    def _enqueue_filmstrip_thumbnails_chunked(self, paths):
        self.queued += paths

    def _adjust_panel_blocks_display_refresh(self):
        return False

    def _note_filmstrip_thumbnail_warmed(self, path):
        pass

    _load_filmstrip_tile_of_open_photo = View._load_filmstrip_tile_of_open_photo
    ask = View._on_filmstrip_thumbnails_needed
    ready = View.on_manager_thumbnail_ready


w = Window()
w.ask(["/p/a.nef", "/p/b.nef"])
check("the open photo's tile is asked for", [k["file_path"] for k in w.image_manager.asked] == ["/p/a.nef"])
check("as a gallery thumbnail, behind everything else",
      w.image_manager.asked[0]["gallery_thumbnail"] and w.image_manager.asked[0]["stages"] == {"thumbnail"})
check("the others go through the usual queue", w.queued == ["/p/b.nef"])
w.ask(["/p/a.nef"])
check("asking twice loads once", len(w.image_manager.asked) == 1)
w.ready("/p/a.nef", "thumb")  # would fail on this bare window if it went on to the main view
check("the tile fills and the photo on screen is left alone", w.bar.tiles == {"/p/a.nef": "thumb"})
check("nothing is left waiting", not w._filmstrip_own_tile_requests)

w = Window()
w.on_screen = False
w.ask(["/p/a.nef"])
check("a photo still loading is not loaded twice", not w.image_manager.asked and not w.queued)

w = Window()
w.ask(["/p/a.nef"])
w.current_file_path = "/p/b.nef"
w.ask(["/p/a.nef"])
w.current_file_path = "/p/a.nef"
w.ask(["/p/a.nef"])
check("leaving and coming back asks again", len(w.image_manager.asked) == 2)
sys.exit(FAILED)
