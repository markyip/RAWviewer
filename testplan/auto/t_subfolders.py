"""File > Include Subfolders: what is found, and what is kept per folder."""

import json
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from burst_grouping import burst_groups_for_folder
from folder_scan import (
    SUBFOLDERS_KEY,
    is_inside,
    photo_files,
    photo_files_for_browse,
    subfolders_from_settings,
)
from raw_jpeg_pairing import pairs_for_folder

FAILS = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name, detail if not ok else "")
    if not ok:
        FAILS.append(name)


def put(root, name, data=b"x"):
    path = os.path.join(root, *name.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_scan(root):
    names = ["a.jpg", "one/b.jpg", "one/two/c.CR3", "Discard/d.jpg", "one/discard/e.jpg",
             ".hidden/f.jpg", "one/notes.txt", "é 照片/g.jpg"]
    for n in names:
        put(root, n)
    put(root, "one/empty.jpg", b"")
    found = lambda **k: sorted(  # noqa: E731
        os.path.relpath(p, root).replace("\\", "/") for p, _s in photo_files(root, {".jpg", ".cr3"}, **k))
    check("off: only the folder itself", found() == ["a.jpg"], found())
    want = sorted(["a.jpg", "one/b.jpg", "one/two/c.CR3", "é 照片/g.jpg"])
    check("on: all below, without Discard and hidden ones", found(subfolders=True) == want, found(subfolders=True))
    for n in names:
        if n.endswith(".txt"):
            continue
        p = os.path.join(root, *n.split("/"))
        inside = is_inside(root, p, subfolders=True)
        check(f"is_inside agrees with the scan: {n}", inside == (n in want), inside)
    check("a folder with a longer name is another one",
          not is_inside(os.path.join(root, "one"), os.path.join(root, "one more", "x.jpg"), subfolders=True))
    link = os.path.join(root, "one", "loop")
    if sys.platform == "win32":
        made = subprocess.run(["cmd", "/c", "mklink", "/J", link, root], capture_output=True).returncode == 0
    else:
        os.symlink(root, link)
        made = True
    if made:
        check("a link back up is not followed", found(subfolders=True) == want, found(subfolders=True))
        os.rmdir(link) if sys.platform == "win32" else os.unlink(link)


def test_empty_folder_fallback(root):
    names = ["100MSDCF/a.jpg", "101MSDCF/b.CR3", "101MSDCF/deep/c.jpg",
             "Discard/d.jpg", ".hidden/e.jpg"]
    for n in names:
        put(root, n)
    found, used = photo_files_for_browse(root, {".jpg", ".cr3"})
    rel = sorted(os.path.relpath(p, root).replace("\\", "/") for p, _s in found)
    check("empty folder uses one-level fallback", used and rel == ["100MSDCF/a.jpg", "101MSDCF/b.CR3"], rel)
    check("fallback is one level, not recursive", "101MSDCF/deep/c.jpg" not in rel, rel)
    check("fallback skips Discard and hidden", "Discard/d.jpg" not in rel and ".hidden/e.jpg" not in rel, rel)
    check(
        "one-level is_inside keeps immediate children",
        is_inside(root, os.path.join(root, "100MSDCF", "a.jpg"), subfolders=False, one_level=True),
    )
    check(
        "one-level is_inside rejects grandchildren",
        not is_inside(root, os.path.join(root, "101MSDCF", "deep", "c.jpg"), subfolders=False, one_level=True),
    )

    put(root, "top.jpg")
    found, used = photo_files_for_browse(root, {".jpg", ".cr3"})
    rel = sorted(os.path.relpath(p, root).replace("\\", "/") for p, _s in found)
    check("a folder with its own photos does not fall back", (not used) and rel == ["top.jpg"], rel)

    os.remove(os.path.join(root, "top.jpg"))
    os.environ["RAWVIEWER_NO_SUBFOLDER_FALLBACK"] = "1"
    try:
        found, used = photo_files_for_browse(root, {".jpg", ".cr3"})
        check("fallback can be turned off", (not used) and found == [], found)
    finally:
        os.environ.pop("RAWVIEWER_NO_SUBFOLDER_FALLBACK", None)

    found, used = photo_files_for_browse(root, {".jpg", ".cr3"}, subfolders=True)
    rel = sorted(os.path.relpath(p, root).replace("\\", "/") for p, _s in found)
    check("Include Subfolders stays recursive and is not the fallback", (not used) and "101MSDCF/deep/c.jpg" in rel, rel)


def test_groups(root):
    files = [os.path.join(root, d, n) for d in ("a", "b") for n in ("1.CR3", "1.JPG")]
    pairs, covers = pairs_for_folder(files)
    check("one name in two folders: two pairs", len(covers) == 2 and all(len(m) == 2 for m in pairs.values()), covers)
    files = [os.path.join(root, d, "1.CR3") for d in ("a", "b", "c", "d")]
    norm = lambda p: os.path.normcase(os.path.normpath(os.path.abspath(p)))  # noqa: E731
    times = {norm(p): "2026:01:01 10:00:00" for p in files}
    check("copies in several folders are no burst", burst_groups_for_folder(files, times)[0] == [])


class Settings:
    def __init__(self):
        self.d, self.g = {}, ""

    def value(self, k, default=None):
        return self.d.get(k, default)

    def setValue(self, k, v):
        self.d[k] = v

    def remove(self, k):
        self.d.pop(k, None)

    def beginGroup(self, g):
        self.g = g + "/"

    def endGroup(self):
        self.g = ""

    def allKeys(self):
        return [k[len(self.g):] for k in self.d if k.startswith(self.g)]


def test_kept_lists(root):
    import main as m

    class Host:
        def __init__(self, s):
            self.s, self.current_folder = s, root

        def get_settings(self):
            return self.s

    for n in ("_includes_subfolders", "_stored_photo_lists", "_photo_list_key", "_store_photo_list",
              "_load_persisted_gallery_bookmarks", "_store_gallery_bookmarks", "_save_persisted_gallery_bookmarks",
              "_gallery_bookmarks_settings_key", "_burst_rejected_settings_key", "_load_burst_rejected_paths",
              "_save_burst_rejected_paths", "_belongs_to_open_folder"):
        setattr(Host, n, m.RAWImageViewer.__dict__[n])
    s = Settings()
    h = Host(s)
    a, b, c = (m._norm_path(os.path.join(root, *n.split("/"))) for n in ("a.jpg", "one/b.jpg", "one/two/c.cr3"))
    far = m._norm_path(os.path.join(os.path.dirname(root), "far", "z.jpg"))
    h._store_gallery_bookmarks(root, {a})
    h._store_gallery_bookmarks(os.path.join(root, "one"), {b})
    h._store_gallery_bookmarks(os.path.dirname(far), {far})
    check("off: a folder's own bookmarks", h._load_persisted_gallery_bookmarks(root) == {a})
    s.setValue(SUBFOLDERS_KEY, "true")
    check("the setting survives as text", subfolders_from_settings(s))
    check("on: those of the folders below too", h._load_persisted_gallery_bookmarks(root) == {a, b})
    h._gallery_bookmarked_paths = {a, c}  # b taken off, c added
    h._save_persisted_gallery_bookmarks()
    s.setValue(SUBFOLDERS_KEY, False)
    got = [h._load_persisted_gallery_bookmarks(os.path.dirname(p)) for p in (a, b, c, far)]
    check("each photo's bookmark is kept with its own folder", got == [{a}, set(), {c}, {far}], got)
    s.setValue(SUBFOLDERS_KEY, True)
    h._burst_rejected_paths = {b, c}
    h._save_burst_rejected_paths()
    h._load_burst_rejected_paths(root)
    check("rejected photos likewise", h._burst_rejected_paths == {b, c}, h._burst_rejected_paths)
    s.d["gallery_bookmarks/broken"] = "{not json"
    check("a damaged entry harms nothing", h._load_persisted_gallery_bookmarks(root) == {a, c})
    check("stored as plain lists", all(isinstance(json.loads(v), list) for k, v in s.d.items()
          if "/" in k and k not in (SUBFOLDERS_KEY, "gallery_bookmarks/broken")))


if __name__ == "__main__":
    for t in (test_scan, test_empty_folder_fallback, test_groups, test_kept_lists):
        with tempfile.TemporaryDirectory() as d:
            t(os.path.join(os.path.realpath(d), "photos"))
    print("FAILED:" if FAILS else "All passed.", FAILS or "")
    sys.exit(1 if FAILS else 0)
