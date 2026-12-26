"""Photos and edits must survive: name clashes on import, cancelled exports,
damaged or split sidecars, and Delete / Discard."""

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(("  OK   " if ok else "  FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        FAILURES.append(name)


def put(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    os.utime(path, (1.7e9, 1.7e9))
    return path


def get(path):
    with open(path, "rb") as f:
        return f.read()


def test_import(d):
    from card_ingest import ingest_card_folder

    for verify in (True, False):
        lib = f"{d}/lib{verify}"

        def go(card):
            return ingest_card_folder(card, lib, subfolder_template="", verify_sha256=verify)

        a, b = f"{d}/A", f"{d}/B"
        put(a + "/IMG_1.CR3", b"raw A" * 90)
        put(a + "/IMG_1.JPG", b"jpg A" * 90)
        put(b + "/IMG_1.CR3", b"raw B" * 90)  # same size, other photo
        put(b + "/IMG_1.JPG", b"jpg B" * 90)
        put(b + "/IMG_1.xmp", b"edits of B")
        put(b + "/IMG_1.JPG.xmp", b"stars of B")
        first, second = go(a), go(b)
        t = f"(verify={verify})"
        check(f"first card keeps its names {t}", (first.copied, first.renamed) == (2, 0), first)
        check(f"second card is renamed {t}", (second.copied, second.renamed) == (2, 2), second)
        check(f"no photo is replaced {t}",
              get(lib + "/IMG_1.CR3") == b"raw A" * 90 and get(lib + "/IMG_1_1.CR3") == b"raw B" * 90)
        check(f"sidecars follow the new name {t}",
              get(lib + "/IMG_1_1.xmp") == b"edits of B" and get(lib + "/IMG_1_1.JPG.xmp") == b"stars of B"
              and not os.path.exists(lib + "/IMG_1.xmp"))
        again = go(b)
        check(f"importing it again copies nothing {t}",
              (again.copied, again.skipped_existing) == (0, 2), again)

    # Only the RAW clashes: its JPEG must still go with it.
    put(f"{d}/lib3/IMG_2.CR3", b"other")
    put(f"{d}/C/IMG_2.CR3", b"mine")
    put(f"{d}/C/IMG_2.JPG", b"mine too")
    ingest_card_folder(f"{d}/C", f"{d}/lib3", subfolder_template="")
    check("a RAW + JPEG pair stays together",
          sorted(os.listdir(f"{d}/lib3")) == ["IMG_2.CR3", "IMG_2_1.CR3", "IMG_2_1.JPG"],
          os.listdir(f"{d}/lib3"))
    # One card whose counter wrapped: two folders, one name.
    put(f"{d}/D/100/IMG_3.JPG", b"one")
    put(f"{d}/D/101/IMG_3.JPG", b"two")
    ingest_card_folder(f"{d}/D", f"{d}/lib4", subfolder_template="")
    check("two folders of one card", len(os.listdir(f"{d}/lib4")) == 2)


def test_export(d):
    import numpy as np
    from PIL import Image
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841
    import main as M
    import raw_edit_pipeline as rp
    from raw_adjustments import DEFAULT_ADJUSTMENTS

    os.makedirs(d, exist_ok=True)
    src = d + "/photo.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (80, 120, 3), np.uint8)).save(src)
    out = put(d + "/finished.jpg", b"previous export")
    errs = []

    class Sig:
        class finished:
            emit = staticmethod(lambda *r: errs.append(r[3]))

        class progress:
            emit = staticmethod(lambda *r: None)

    def run(target, cancel=False):
        w = M._AdjustExportWorker(src, target, dict(DEFAULT_ADJUSTMENTS), "jpeg", Sig())
        if cancel:
            w.cancel_event.set()
        w.run()
        return errs[-1]

    original = get(src)
    check("a cancel reports itself", type(run(out, True)).__name__ == "ExportCancelled")
    check("a cancel keeps the older export", os.path.isfile(out) and get(out) == b"previous export")
    run(src, True)
    check("a cancel keeps the photo itself", os.path.isfile(src) and get(src) == original)

    real = rp.export_adjusted_image

    def half_then(action):
        def fake(_fmt, *, output_path, **_k):
            with open(output_path, "wb") as f:
                f.write(b"half")
            action()
        return fake

    def boom():
        raise OSError("disk full")

    rp.export_adjusted_image = half_then(boom)
    try:
        check("a failure reports itself", isinstance(run(out), OSError))
    finally:
        rp.export_adjusted_image = real
    check("a failure keeps the older export", get(out) == b"previous export")
    check("a normal export replaces it", run(out) is None and Image.open(out).size == (120, 80), errs[-1])
    check("nothing half-written stays", not [n for n in os.listdir(d) if n.startswith(".rawviewer")])


TWO_BLOCKS = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""
 xmlns:xmp="http://ns.adobe.com/xap/1.0/" %s/><rdf:Description rdf:about=""
 xmlns:xmp="http://ns.adobe.com/xap/1.0/"
 xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" %s/></rdf:RDF></x:xmpmeta>"""


def test_sidecars(d):
    import raw_adjustments as ra

    edit = dict(ra.DEFAULT_ADJUSTMENTS, Exposure2012=1.5)
    writers = {
        "stars": lambda p: ra.write_rating_for_file(p, 3),
        "a label": lambda p: ra.write_label_for_file(p, "Red"),
        "keywords": lambda p: ra.write_keywords_for_file(p, ["sky"]),
        "an edit": lambda p: ra.write_xmp_adjustments_for_file(p, dict(edit, Contrast2012=5.0)),
        "a reset": lambda p: ra.write_xmp_adjustments_for_file(p, dict(ra.DEFAULT_ADJUSTMENTS)),
    }
    for i, (name, write) in enumerate(writers.items()):
        photo = put(f"{d}/p{i}.CR3")
        ra.write_xmp_adjustments_for_file(photo, edit)
        xmp = ra.resolve_xmp_path(photo)
        damaged = get(xmp)[:-12]
        put(xmp, damaged)
        write(photo)
        kept = xmp + ".damaged"
        check(f"{name}: the damaged sidecar is kept", os.path.isfile(kept) and get(kept) == damaged)
        put(xmp, damaged)
        write(photo)
        check(f"{name}: the same damage is kept once", not os.path.exists(kept + "1"))
        put(xmp, damaged[:-5])
        write(photo)
        check(f"{name}: other damage gets its own copy",
              get(kept) == damaged and get(kept + "1") == damaged[:-5])

    photo = put(d + "/empty.CR3")
    xmp = put(photo + ".xmp", b"")
    ra.write_rating_for_file(photo, 2)
    check("an empty sidecar is just written",
          ra.load_rating_for_file(photo) == 2 and not os.path.exists(xmp + ".damaged"))

    clear = {
        "stars": ('xmp:Rating="3"', lambda p: ra.write_rating_for_file(p, 0)),
        "the label": ('xmp:Label="Red"', lambda p: ra.write_label_for_file(p, "")),
        "keywords": ("", lambda p: ra.write_keywords_for_file(p, [])),
    }
    for name, (attr, write) in clear.items():
        photo = put(d + "/two.CR3")
        xmp = put(photo + ".xmp", (TWO_BLOCKS % (attr, 'crs:LensBlurAmount="4"')).encode())
        write(photo)
        check(f"clearing {name} keeps the other block",
              os.path.isfile(xmp) and b"LensBlurAmount" in get(xmp))
    put(xmp, (TWO_BLOCKS % ("", 'xmp:Rating="3" crs:LensBlurAmount="4"')).encode())
    ra.write_rating_for_file(photo, 0)
    check("stars in the second block are cleared too", ra.load_rating_for_file(photo) == 0)
    put(xmp, (TWO_BLOCKS % ('xmp:Rating="3"', "")).encode())
    ra.write_rating_for_file(photo, 0)
    check("a sidecar with nothing left goes", not os.path.exists(xmp))


def test_delete_and_discard(d):
    import send2trash

    from photo_files import move_photo_to_discard, sidecars_of, trash_photo

    put(d + "/a.CR3"), put(d + "/a.xmp", b"edit 1"), put(d + "/a.CR3.xmp", b"stars 1")
    target = move_photo_to_discard(d + "/a.CR3")
    D = d + "/Discard/"
    check("Discard takes the sidecars", os.path.samefile(target, D + "a.CR3")
          and get(D + "a.xmp") == b"edit 1" and get(D + "a.CR3.xmp") == b"stars 1"
          and os.listdir(d) == ["Discard"], os.listdir(d))
    put(d + "/a.CR3", b"2"), put(d + "/a.xmp", b"edit 2")
    move_photo_to_discard(d + "/a.CR3")
    check("a name taken there renames photo and sidecar alike",
          get(D + "a_discarded_1.CR3") == b"2" and get(D + "a_discarded_1.xmp") == b"edit 2"
          and get(D + "a.xmp") == b"edit 1")
    put(D + "s.xmp", b"left there"), put(d + "/s.CR3"), put(d + "/s.xmp", b"mine")
    move_photo_to_discard(d + "/s.CR3")
    check("a sidecar already there is not replaced",
          get(D + "s.xmp") == b"left there" and get(D + "s_discarded_1.xmp") == b"mine")

    from photo_files import discard_photos, restore_photos

    put(d + "/f.CR3"), put(d + "/f.xmp", b"edit f")
    real_rename = os.rename

    def sidecar_fails(src, dst):
        if str(src).endswith(".xmp"):
            raise OSError("sidecar locked")
        return real_rename(src, dst)

    os.rename = sidecar_fails
    try:
        try:
            discard_photos([d + "/f.CR3"])
            check("a sidecar failure raises", False)
        except OSError:
            check(
                "a sidecar failure puts the photo back",
                os.path.exists(d + "/f.CR3")
                and get(d + "/f.xmp") == b"edit f"
                and not os.path.exists(D + "f.CR3"),
            )
    finally:
        os.rename = real_rename
    moves = discard_photos([d + "/f.CR3"])
    restore_photos(moves)
    check(
        "Undo still restores after a sidecar failure",
        os.path.exists(d + "/f.CR3") and get(d + "/f.xmp") == b"edit f",
    )

    # RAW + JPEG: b.xmp is the RAW's, b.JPG.xmp the JPEG's.
    for n in ("b.CR3", "b.JPG", "b.xmp", "b.JPG.xmp"):
        put(f"{d}/{n}")
    names = lambda p: sorted(s.name for s in sidecars_of(p))  # noqa: E731
    check("the JPEG leaves the RAW's edit alone", names(d + "/b.JPG") == ["b.JPG.xmp"], names(d + "/b.JPG"))
    check("the RAW takes its own", names(d + "/b.CR3") == ["b.xmp"], names(d + "/b.CR3"))
    put(d + "/b.DNG")
    check("two RAWs share it: it stays", names(d + "/b.CR3") == [])

    binned = []
    real = send2trash.send2trash
    send2trash.send2trash = lambda p: (binned.append(os.path.basename(p)), os.remove(p))
    try:
        put(d + "/c.CR3"), put(d + "/c.xmp")
        trash_photo(d + "/c.CR3")
        check("Delete bins the sidecar too", binned == ["c.CR3", "c.xmp"], binned)

        def refuse(_p):
            raise OSError("no trash here")

        send2trash.send2trash = refuse
        put(d + "/e.CR3"), put(d + "/e.xmp")
        try:
            trash_photo(d + "/e.CR3")
            check("a failed delete raises", False)
        except OSError:
            check("a failed delete keeps both", os.path.exists(d + "/e.CR3") and os.path.exists(d + "/e.xmp"))
    finally:
        send2trash.send2trash = real

    import inspect

    import main as M

    R = M.RAWImageViewer
    for fn, call in (("_delete_path_to_trash", "trash_photo("), ("delete_gallery_selection", "trash_photo("),
                     ("_move_path_to_discard", "_discard_group("), ("discard_gallery_selection", "_discard_group("),
                     ("_discard_group", "discard_photos(")):
        check(f"{fn} goes through it", call in inspect.getsource(getattr(R, fn)))


def main():
    with tempfile.TemporaryDirectory() as d:
        d = os.path.realpath(d)
        for t in (test_import, test_export, test_sidecars, test_delete_and_discard):
            print(t.__name__)
            t(f"{d}/{t.__name__}")
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
