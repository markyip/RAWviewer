"""Delete and Discard take a RAW and its JPEG together, Undo brings discarded
photos back, and files that could not be removed are named.

In single view only the RAW went and its JPEG stayed behind as a photo of its
own; Discard moved without asking and could not be undone; and when every file
of a gallery selection failed, nothing was said.
"""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_PERSISTENT_CACHE", "0")

from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import main as M  # noqa: E402
import photo_files  # noqa: E402
from rawviewer_app.env import _norm_path as key  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail != '' else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def put(path, data=b"x"):
    with open(path, "wb") as fh:
        fh.write(data)


def get(path):
    with open(path, "rb") as fh:
        return fh.read()


def files_in(d):
    return sorted(os.path.join(r, f)[len(d) + 1:].replace("\\", "/") for r, _s, fs in os.walk(d) for f in fs)


class Bar:
    def __init__(self):
        self.said = []

    def showMessage(self, text, timeout=0):  # noqa: N802
        self.said.append(text)


class Host:
    """The viewer's own methods, without its window."""

    def __init__(self, d, names, on=None, mode="single"):
        self.current_folder = d
        self.image_files = [os.path.join(d, n) for n in names]
        self.current_file_index = names.index(on) if on else 0
        self.current_file_path = self.image_files[self.current_file_index]
        self.view_mode = mode
        self.status_bar = Bar()
        self.errors, self.loaded, self.picked = [], [], []
        self.newest = False
        self._last_semantic_query = ""
        self.stored = {}
        self._semantic_search_corpus_files = list(self.image_files)
        self._semantic_search_backup_files = None
        self._gallery_bookmarked_paths = set()
        self._burst_rejected_paths = set()
        self._visual_rotation_degrees = {}
        self._defer_post_deletion_load_generation = 0
        self.fit_to_window = True

    def __getattr__(self, name):
        for cls in M.RAWImageViewer.__mro__:
            if name in cls.__dict__ and not name.startswith("__"):
                return cls.__dict__[name].__get__(self)
        raise AttributeError(name)

    def _raw_jpeg_members_for_path(self, path):
        stem = os.path.splitext(key(path))[0]
        found = [f for f in self.image_files if os.path.splitext(key(f))[0] == stem]
        return found if len(found) > 1 else None

    def _catalog_paths_for_action(self, path):
        return self._raw_jpeg_members_for_path(path) or [path]

    def _gallery_selected_canonical_paths(self):
        return list(self.picked)

    def _confirm_bulk_deletion(self, n, discard=False):
        return True

    def _is_raw_jpeg_pairing_enabled(self):
        return True

    def get_sort_preference(self):
        return self.newest

    def show_error(self, title, text):
        self.errors.append((title, text))

    def load_raw_image(self, path):
        self.loaded.append(path)
        self.current_file_path = path

    def names(self):
        return [os.path.basename(f) for f in self.image_files]


for _name in ("_cancel_load_and_preload_for_path", "_save_persisted_visual_rotations", "_stop_slideshow",
              "_save_burst_rejected_paths", "_save_persisted_gallery_bookmarks", "schedule_save_session_state",
              "_rebuild_burst_groups", "_after_gallery_bulk_file_removal", "_sync_gallery_to_folder_files",
              "handle_post_deletion_navigation"):
    setattr(Host, _name, lambda self, *a, **k: None)
Host._shortcut_blocked_by_text_input = lambda self: False
Host._undo_gallery_paste = lambda self: False
Host._surviving_anchor_after_removal = lambda self, paths: None

LIST = ["a.CR3", "b.CR3", "c.CR3", "a.JPG", "b.JPG", "c.JPG"]


def fill(d):
    for n in LIST + ["a.xmp", "b.xmp", "b.JPG.xmp", "c.xmp"]:
        put(os.path.join(d, n), n.encode())


def test_files(d):
    fill(d)
    before = {n: get(os.path.join(d, n)) for n in files_in(d)}
    moves = photo_files.discard_photos([d + "/b.CR3", d + "/b.JPG"])
    check("a pair goes with both sidecars", [f for f in files_in(d) if f.startswith("Discard/")]
          == ["Discard/b.CR3", "Discard/b.JPG", "Discard/b.JPG.xmp", "Discard/b.xmp"], files_in(d))
    check("photos come first in the record", [os.path.basename(a) for a, _b in moves[:2]] == ["b.CR3", "b.JPG"])
    photo_files.restore_photos(moves)
    check("and comes back exactly", {n: get(os.path.join(d, n)) for n in files_in(d)} == before, files_in(d))

    os.makedirs(d + "/Discard", exist_ok=True)
    put(d + "/Discard/b.JPG", b"older")
    moves = photo_files.discard_photos([d + "/b.CR3", d + "/b.JPG"])
    check("one name taken: the pair keeps one name", get(d + "/Discard/b.JPG") == b"older"
          and {"Discard/b_discarded_1.CR3", "Discard/b_discarded_1.JPG", "Discard/b_discarded_1.xmp",
               "Discard/b_discarded_1.JPG.xmp"} <= set(files_in(d)), files_in(d))
    put(d + "/b.JPG", b"new")
    try:
        photo_files.restore_photos(moves)
        check("a name taken again: refused", False)
    except FileExistsError:
        check("a name taken again: refused, nothing moved",
              get(d + "/b.JPG") == b"new" and not os.path.exists(d + "/b.CR3"))
    os.remove(d + "/b.JPG")
    os.remove(d + "/Discard/b_discarded_1.xmp")
    photo_files.restore_photos(moves)
    check("a sidecar gone meanwhile does not stop it", os.path.exists(d + "/b.CR3") and os.path.exists(d + "/b.JPG"))
    try:
        photo_files.restore_photos(moves)
        check("a photo no longer there: refused", False)
    except (FileNotFoundError, FileExistsError):
        check("a photo no longer there: refused", True)

    real, calls = os.rename, []

    def second_fails(a, b):
        calls.append(a)
        if len(calls) == 2:
            raise PermissionError(13, "in use")
        real(a, b)

    now = files_in(d)
    os.rename = second_fails
    try:
        photo_files.discard_photos([d + "/c.CR3", d + "/c.JPG"])
        check("half a pair fails: raised", False)
    except PermissionError:
        check("half a pair fails: neither goes", files_in(d) == now, files_in(d))
    finally:
        os.rename = real


def test_single_view(d):
    fill(d)
    h = Host(d, LIST, on="b.CR3")
    b = [key(d + "/b.CR3"), key(d + "/b.JPG")]
    h._gallery_bookmarked_paths = {b[0]}
    h._visual_rotation_degrees = {b[0]: 90}
    h.move_current_image_to_discard()
    check("Discard takes the JPEG along", not os.path.exists(d + "/b.CR3") and not os.path.exists(d + "/b.JPG")
          and h.names() == ["a.CR3", "c.CR3", "a.JPG", "c.JPG"], h.names())
    check("the next photo follows", h.names()[h.current_file_index] == "c.CR3")
    check("the message offers Undo", "b.CR3 + b.JPG" in h.status_bar.said[-1] and "Z to undo" in h.status_bar.said[-1],
          h.status_bar.said[-1])
    h._gallery_bookmarked_paths.clear()
    h.current_file_path = h.image_files[h.current_file_index]
    h._shortcut_activate_undo()
    check("Undo brings both back, in their places", h.names() == LIST
          and [os.path.basename(f) for f in h._semantic_search_corpus_files] == LIST
          and files_in(d) == sorted(LIST + ["a.xmp", "b.xmp", "b.JPG.xmp", "c.xmp"]), h.names())
    check("with bookmark and rotation", h._gallery_bookmarked_paths == {b[0]}
          and h._visual_rotation_degrees == {b[0]: 90}, h._visual_rotation_degrees)
    check("and shows it", h.loaded[-1:] == [os.path.join(d, "b.CR3")], h.loaded)
    h._shortcut_activate_undo()
    check("then there is nothing left to undo", h.status_bar.said[-1].startswith("Nothing to undo"))

    # The JPEG listed before the RAW: the index still lands on the next photo.
    h = Host(d, ["a.JPG", "a.CR3", "b.JPG", "b.CR3", "c.JPG", "c.CR3"], on="b.CR3")
    h.move_current_image_to_discard()
    check("index right with the JPEG listed first", h.names()[h.current_file_index] == "c.JPG", h.current_file_index)
    h._undo_last_discard()

    for shown, want in ((["a.CR3", "a.JPG"], 1), (["a.CR3", "a.JPG", "b.CR3", "b.JPG"], 2)):
        h = Host(d, LIST)
        h._burst_group_view_active = True
        h._burst_group_view_members = [os.path.join(d, n) for n in shown]
        n = len(h._removal_paths(d + "/a.CR3"))
        check(f"opened group of {len(shown)}: {want} file(s) go", n == want, n)
    h = Host(d, LIST, mode="compare")
    h._comparison_session = type("S", (), {"members": [d + "/a.CR3", d + "/a.JPG"]})()
    check("comparing RAW with its JPEG: only the chosen one", h._removal_paths(d + "/a.JPG") == [d + "/a.JPG"])
    h._comparison_session.members = [d + "/a.CR3", d + "/b.CR3"]
    check("comparing two photos: the pair", len(h._removal_paths(d + "/a.CR3")) == 2)


def test_delete(d):
    fill(d)
    binned = []
    real = photo_files.trash_photo
    photo_files.trash_photo = lambda p: (binned.append(os.path.basename(p)), os.remove(p))
    asked = []

    class Dialog:
        result_value = True

        def __init__(self, parent=None, title="", message="", informative_text=""):
            asked.append(message + " " + informative_text)

        def exec(self):
            return 1

    real_dialog, M.CustomConfirmDialog = M.CustomConfirmDialog, Dialog
    try:
        h = Host(d, LIST, on="a.CR3")
        h.confirm_deletion()
        check("Delete asks about both files", "2 files" in asked[-1] and "a.CR3, a.JPG" in asked[-1], asked[-1])
        h.perform_deletion()
        check("Delete takes both", binned == ["a.CR3", "a.JPG"] and h.names() == ["b.CR3", "c.CR3", "b.JPG", "c.JPG"],
              (binned, h.names()))

        def refuse(p):
            raise PermissionError(13, "The file is in use")

        photo_files.trash_photo = refuse
        h = Host(d, ["b.CR3", "c.CR3", "b.JPG", "c.JPG"], mode="gallery")
        h.picked = list(h.image_files)
        h.delete_gallery_selection()
        check("every delete fails: said, with names", len(h.errors) == 1 and "4 of 4" in h.errors[0][1]
              and "b.CR3" in h.errors[0][1] and "in use" in h.errors[0][1], h.errors)
        check("and nothing leaves the list", len(h.image_files) == 4)

        photo_files.trash_photo = lambda p: refuse(p) if p.endswith("c.JPG") else os.remove(p)
        h.errors.clear()
        h.delete_gallery_selection()
        check("one of four fails: said too", len(h.errors) == 1 and "1 of 4" in h.errors[0][1]
              and h.names() == ["c.JPG"] and "Deleted 3" in h.status_bar.said[-1], (h.errors, h.names()))
    finally:
        photo_files.trash_photo = real
        M.CustomConfirmDialog = real_dialog


def test_gallery_discard(d):
    fill(d)
    h = Host(d, LIST, mode="gallery")
    h.picked = [os.path.join(d, n) for n in ("a.CR3", "a.JPG", "c.CR3")]  # c's JPEG was not chosen
    h.discard_gallery_selection()
    check("gallery Discard moves what was chosen", h.names() == ["b.CR3", "b.JPG", "c.JPG"], h.names())
    h._shortcut_activate_undo()
    check("one Undo brings the whole selection back", h.names() == LIST, h.names())

    real = photo_files.discard_photos

    def refuse(paths):
        raise PermissionError(13, "The file is in use")

    photo_files.discard_photos = refuse
    try:
        h.discard_gallery_selection()
    finally:
        photo_files.discard_photos = real
    check("every Discard fails: said", len(h.errors) == 1 and "3 of 3" in h.errors[0][1], h.errors)
    check("a failed Discard is not offered for undo", not h._discard_undo)


def test_search_results(d):
    """Search lists the JPEG of a pair and leaves its RAW out."""
    fill(d)

    def searching(hits, query="cat"):
        h = Host(d, LIST)
        h._semantic_search_corpus_files = list(h.image_files)
        h._semantic_search_backup_files = list(h.image_files)
        h._last_semantic_query = query
        h.image_files = [os.path.join(d, n) for n in hits]
        h.current_file_path = h.image_files[0]
        return h

    names = lambda lst: [os.path.basename(f) for f in lst]  # noqa: E731
    h = searching(["b.JPG", "c.JPG"])
    h.move_current_image_to_discard()
    check("Discard in search results takes the hidden RAW", not os.path.exists(d + "/b.CR3")
          and h.names() == ["c.JPG"], files_in(d))
    check("clearing the search shows no ghost", names(h._semantic_search_backup_files)
          == ["a.CR3", "c.CR3", "a.JPG", "c.JPG"], names(h._semantic_search_backup_files))
    h._undo_last_discard()
    check("Undo: back in the results, without the RAW", h.names() == ["b.JPG", "c.JPG"], h.names())
    check("and in the whole folder", names(h._semantic_search_backup_files) == LIST
          and names(h._semantic_search_corpus_files) == LIST, names(h._semantic_search_backup_files))

    h = searching(["b.JPG", "c.JPG"])
    h.move_current_image_to_discard()
    h._last_semantic_query, h.image_files = "dog", [d + "/a.JPG"]
    h._undo_last_discard()
    check("another search since: its results stay as they are", h.names() == ["a.JPG"]
          and names(h._semantic_search_backup_files) == LIST, h.names())

    h = searching(["b.JPG"])
    h.view_mode, h.picked = "gallery", [d + "/b.JPG"]
    counted = []
    h._confirm_bulk_deletion = lambda n, discard=False: counted.append(n) or True
    h.discard_gallery_selection()
    check("gallery Discard counts and takes the RAW too", counted == [2] and not os.path.exists(d + "/b.CR3"), counted)
    h._undo_last_discard()

    # Filtered only after the discard, then cleared.
    h = Host(d, LIST, on="b.CR3")
    h._semantic_search_corpus_files = []
    h.move_current_image_to_discard()
    h._semantic_search_backup_files = list(h.image_files)
    h._last_semantic_query, h.image_files = "person:x", [d + "/a.CR3"]
    h._undo_last_discard()
    check("a filter set since: known again when it is cleared",
          names(h._semantic_search_backup_files) == LIST, names(h._semantic_search_backup_files))


def test_shared_sidecar(d):
    for n in ("i.CR3", "i.DNG", "i.JPG", "i.xmp"):
        put(os.path.join(d, n))
    photo_files.discard_photos([d + "/i.CR3", d + "/i.DNG", d + "/i.JPG"])
    check("two RAWs of one name that go together take their sidecar", files_in(d)
          == ["Discard/i.CR3", "Discard/i.DNG", "Discard/i.JPG", "Discard/i.xmp"], files_in(d))
    for n in ("j.CR3", "j.DNG", "j.xmp"):
        put(os.path.join(d, n))
    photo_files.discard_photos([d + "/j.CR3"])
    check("one that goes alone leaves it to the other", os.path.exists(d + "/j.xmp"))


def test_failures(d):
    fill(d)
    h = Host(d, LIST, on="a.CR3")
    h.move_current_image_to_discard()
    put(d + "/a.JPG", b"new")
    h._undo_last_discard()
    check("undo refused: said", len(h.errors) == 1 and get(d + "/a.JPG") == b"new", h.errors)
    os.remove(d + "/a.JPG")
    h._undo_last_discard()
    check("cause gone: the same Undo works", h.names() == LIST, h.names())

    h.current_file_path, h.current_file_index = h.image_files[0], 0
    h.move_current_image_to_discard()
    h.current_file_path = h.image_files[h.current_file_index]
    h.move_current_image_to_discard()
    put(d + "/b.CR3", b"new")
    h._undo_last_discard()
    h._undo_last_discard()
    h._undo_last_discard()
    check("one that keeps failing does not block older ones", os.path.exists(d + "/a.CR3"), files_in(d))

    d2 = os.path.join(d, "two")
    os.mkdir(d2)
    fill(d2)
    real = photo_files.trash_photo

    def jpeg_locked(p):
        if p.endswith(".JPG"):
            raise PermissionError(13, "in use")
        os.remove(p)

    photo_files.trash_photo = jpeg_locked
    try:
        h = Host(d2, LIST, on="a.JPG")
        h.perform_deletion()
        check("half a pair deleted: what went is named", "a.JPG" in h.errors[0][1] and "Already in the Recycle Bin: a.CR3"
              in h.errors[0][1], h.errors)
        check("and the index stays on the JPEG shown", h.names()[h.current_file_index] == "a.JPG", h.current_file_index)
    finally:
        photo_files.trash_photo = real


def test_other_folders(d):
    sub = os.path.join(d, "Discard")
    fill(d)
    h = Host(d, LIST, on="a.CR3")
    kept = {}
    h._store_gallery_bookmarks = lambda folder, keys: kept.__setitem__(key(folder), set(keys))
    h._load_persisted_gallery_bookmarks = lambda folder: set(kept.get(key(folder), ()))
    h._gallery_bookmarked_paths = {key(d + "/a.CR3")}
    h.move_current_image_to_discard()
    h._gallery_bookmarked_paths = set()
    h.current_folder = sub
    h._semantic_search_corpus_files = []
    h.image_files = [sub + "/a.CR3", sub + "/a.JPG", sub + "/z.JPG"]
    h.current_file_index = 0
    h._undo_last_discard()
    check("Undo while the Discard folder is open: they leave its list", h.names() == ["z.JPG"]
          and h.current_file_index == 0 and os.path.exists(d + "/a.CR3"), h.names())
    check("the bookmark goes back to its folder", kept.get(key(d)) == {key(d + "/a.CR3")}, kept)

    h = Host(d, LIST, on="b.CR3")
    os.utime(d + "/b.CR3", (1, 1))
    for i, n in enumerate(LIST):
        if n != "b.CR3":
            os.utime(os.path.join(d, n), (1000 + i, 1000 + i))
    h._raw_jpeg_members_for_path = lambda p: None
    h.move_current_image_to_discard()
    h.newest = True
    h.image_files.reverse()
    h._semantic_search_corpus_files.reverse()
    h._undo_last_discard()
    check("sorted the other way since: placed by the new order", h.names()[-1] == "b.CR3", h.names())


def test_order_with_edits(d):
    fill(d)
    h = Host(d, LIST, on="a.CR3")
    h.move_current_image_to_discard()
    path = h.current_file_path = h.image_files[h.current_file_index]
    h._record_undo_step(path, {"Exposure2012": 1.0})
    check("an edit made since comes first", not h._discard_is_latest_action(path))
    check("on another photo the discard does", h._discard_is_latest_action(h.image_files[-1]))
    other = h.image_files[-1]
    h.current_file_path = other
    h.current_file_index = len(h.image_files) - 1
    h._record_undo_step(other, {"Contrast2012": 1.0})
    h._discard_undo[-1]["when"] = h._tick_undo_clock()  # discarded between two edits
    h._record_undo_step(other, {"Contrast2012": 2.0})
    first = not h._discard_is_latest_action(other)
    h._undo_stack[other].pop()
    check("edit, discard, edit: newest first", first and h._discard_is_latest_action(other), h._undo_step_times)
    h._undo_stack[other].append({"Contrast2012": 3.0})
    h._note_undo_step_time(other, 2)
    check("a redo counts as the latest", not h._discard_is_latest_action(other))
    h._adjust_overlay_visible = True
    h._undo_stack = {}
    h._shortcut_activate_undo()
    check("the editor's Undo leaves Discard alone", len(h._discard_undo) == 1)
    h._adjust_overlay_visible = False
    h.view_mode = "gallery"
    h._last_gallery_paste = {"x": 1}
    h._last_gallery_paste_when = h._tick_undo_clock()
    check("in the gallery a later paste comes first", not h._discard_is_latest_action(None))
    h.view_mode = "single"

    h.current_folder = d + "/elsewhere"
    h.image_files, h._semantic_search_corpus_files = [d + "/elsewhere/z.CR3"], []
    h._undo_last_discard()
    check("another folder open: back on disk, list untouched",
          os.path.exists(d + "/a.CR3") and h.names() == ["z.CR3"] and "Brought back" in h.status_bar.said[-1])

    # A search was cleared meanwhile: places come from the folder's own list.
    h = Host(d, ["b.CR3"])
    h._semantic_search_corpus_files = [os.path.join(d, n) for n in LIST]
    h._semantic_search_backup_files = list(h._semantic_search_corpus_files)
    h.move_current_image_to_discard()
    h._semantic_search_backup_files = None
    h.image_files = list(h._semantic_search_corpus_files)
    h._undo_last_discard()
    check("a search cleared since: back in the folder's order", h.names() == LIST, h.names())


def test_messages():
    import i18n

    old = i18n._CURRENT_LOCALE
    try:
        for locale in ("zh_TW", "ja"):
            i18n.set_language(locale)
            for text in ("Moved to Discard: b.CR3 + b.JPG · Ctrl+Z to undo", "Moved 4 images to Discard · Ctrl+Z to undo",
                         "Moved 4 images to Discard (2 failed) · ⌘Z to undo", "Deleted 3 images (1 failed)",
                         "Brought back from Discard: b.CR3", "Brought back 4 photos from Discard",
                         "Could not delete 2 of 4 files:\nb.CR3: in use", "Could not move 2 of 4 files to Discard:\nb: x",
                         "Could not bring back from Discard:\nb: x",
                         "Files: a.CR3, a.JPG\n\nThis will move the files to the Recycle Bin."):
                shown = i18n.translate_message(text)
                left = [w for w in ("Moved", "to undo", "failed", "Deleted", "Brought", "Could not", "This will", "Files:")
                        if w in shown]
                check(f"{locale}: {text[:44]!r}", not left, shown.replace("\n", " / ") if left else "")
    finally:
        i18n.set_language(old)


def main():
    for t in (test_files, test_single_view, test_delete, test_gallery_discard, test_search_results,
              test_shared_sidecar, test_failures, test_other_folders, test_order_with_edits):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            print(t.__name__, flush=True)
            try:
                t(os.path.realpath(d))
            except Exception as exc:
                import traceback

                traceback.print_exc()
                check(t.__name__, False, repr(exc))
    test_messages()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
