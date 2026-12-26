#!/usr/bin/env python3
"""Duplicate finder: identical files, same picture in another file, near-duplicates.

Synthetic photos only (no sample folders needed):
  - byte-identical copy in a second folder            -> identical
  - resized + recompressed JPEG of the same frame      -> same picture
  - same pixels but a different capture time (a second
    tripod frame)                                       -> near-duplicate, not "same picture"
  - an unrelated photo                                  -> not reported
  - RAW+JPEG of one frame side by side                 -> not reported (pairing helper)
  - near-duplicates from stored embeddings (cosine)
  - the dialog runs a scan, fills the tree, never touches files
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _photo(seed: int, w: int = 900, h: int = 600):
    import cv2
    import numpy as np

    rng = np.random.default_rng(seed)
    small = (rng.random((9, 12, 3)) * 255).astype(np.uint8)
    img = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    cv2.circle(img, (int(w * 0.3 + seed * 37 % 200), int(h * 0.5)), 80, (240, 240, 240), -1)
    return img


def _set_time(path: str, t: str) -> None:
    from metadata_backend import exiv2_image

    with exiv2_image(path, write=True) as im:
        im.modify_exif({"Exif.Photo.DateTimeOriginal": t})


def _digest(folder: str) -> str:
    h = hashlib.sha256()
    for r, _d, fs in sorted(os.walk(folder)):
        for f in sorted(fs):
            p = os.path.join(r, f)
            h.update(p.encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def main() -> int:
    import cv2
    from PyQt6.QtWidgets import QApplication

    # As in the app: the QApplication exists before any worker thread touches
    # Qt (the image cache creates Qt objects), or Qt adopts a pool thread as
    # its main thread and cross-thread signals never arrive.
    app = QApplication.instance() or QApplication([])

    import duplicate_finder as DF

    tmp = tempfile.mkdtemp(prefix="rv_dupes_")
    try:
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        os.makedirs(a)
        os.makedirs(b)
        base = _photo(1)
        cv2.imwrite(os.path.join(a, "frame.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _set_time(os.path.join(a, "frame.jpg"), "2026:05:01 10:00:00")
        shutil.copy2(os.path.join(a, "frame.jpg"), os.path.join(b, "frame_copy.jpg"))
        cv2.imwrite(os.path.join(b, "frame_small.jpg"), cv2.resize(base, (300, 200)), [cv2.IMWRITE_JPEG_QUALITY, 70])
        cv2.imwrite(os.path.join(a, "tripod2.jpg"), base, [cv2.IMWRITE_JPEG_QUALITY, 92])
        _set_time(os.path.join(a, "tripod2.jpg"), "2026:05:01 10:00:02")
        cv2.imwrite(os.path.join(a, "other.jpg"), _photo(7))
        before = _digest(tmp)

        files = DF.list_image_files([a, b])
        check("lists 5 photos across both folders", len(files) == 5, str(len(files)))
        groups = DF.find_duplicates(files)
        by_kind = {}
        for g in groups:
            by_kind.setdefault(g.kind, []).append(sorted(os.path.basename(p) for p in g.paths))
        ident = by_kind.get(DF.KIND_IDENTICAL, [])
        visual = by_kind.get(DF.KIND_VISUAL, [])
        similar = by_kind.get(DF.KIND_SIMILAR, [])
        check("identical copy found", ident == [["frame.jpg", "frame_copy.jpg"]] or any(
            {"frame.jpg", "frame_copy.jpg"} <= set(v) for v in visual), str(by_kind))
        check(
            "resized re-save is the same picture",
            any({"frame.jpg", "frame_small.jpg"} <= set(v) for v in visual),
            str(visual),
        )
        check(
            "different capture time is not 'same picture'",
            not any("tripod2.jpg" in v for v in visual),
            str(visual),
        )
        flat = [n for k in by_kind.values() for g in k for n in g]
        check("unrelated photo not reported", "other.jpg" not in flat, str(flat))
        check("no file in two groups", len(flat) == len(set(flat)), str(flat))

        check("RAW+JPEG same stem, same folder = pair", DF._is_raw_jpeg_pair("/x/IMG_1.CR3", "/x/IMG_1.JPG"))
        check("same stem, other folder = not a pair", not DF._is_raw_jpeg_pair("/x/IMG_1.CR3", "/y/IMG_1.JPG"))

        import numpy as np

        e = {
            "/p/1.jpg": np.array([1.0, 0.0, 0.0], np.float32),
            "/p/2.jpg": np.array([0.99, 0.05, 0.0], np.float32),
            "/p/3.jpg": np.array([0.0, 1.0, 0.0], np.float32),
        }
        g2 = DF.find_duplicates(list(e), visual=False, embeddings=e)
        check(
            "embedding near-duplicates (cosine >= 0.95)",
            [sorted(g.paths) for g in g2] == [["/p/1.jpg", "/p/2.jpg"]] and g2[0].kind == DF.KIND_SIMILAR,
            str([(g.kind, g.paths) for g in g2]),
        )

        # Dialog: one scan, results in the tree, files untouched.
        from rawviewer_ui.duplicate_finder_dialog import DuplicateFinderDialog

        dlg = DuplicateFinderDialog(None, folders=[a, b])
        dlg.show()
        dlg._start()
        t0 = time.time()
        while dlg._running and time.time() - t0 < 60:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        check("dialog scan finishes", not dlg._running)
        check("dialog lists the groups", dlg.tree.topLevelItemCount() == len(groups), f"{dlg.tree.topLevelItemCount()} vs {len(groups)}")
        check("dialog status reports groups", "group" in dlg.status.text(), dlg.status.text())
        dlg.close()
        check("no file was changed, moved or deleted", _digest(tmp) == before)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # Review fixes: index DB under a path with '#'/'?', and an EXIF-rotated
    # file decoded by the PIL fallback comes out upright.
    import numpy as np
    from PIL import Image

    import duplicate_finder as DF
    from semantic_search import SemanticImageIndex

    # '?' is not allowed in Windows file names; '#' and spaces are.
    odd = tempfile.mkdtemp(prefix="dup#odd dir " if sys.platform == "win32" else "dup#odd?dir ")
    idx = SemanticImageIndex(db_path=os.path.join(odd, "sem.db"))
    p_img = os.path.join(odd, "x.jpg")
    Image.new("RGB", (64, 32), (200, 10, 10)).save(p_img)
    vec = np.ones(512, np.float32) / np.sqrt(512)
    idx._conn.execute(
        "INSERT OR REPLACE INTO semantic_index (file_path, file_name, file_signature, model_name, dim, embedding, semantic_ready, file_size, file_mtime, mtime_ns, updated_at) "
        "VALUES (?, 'x.jpg', 'sig', ?, 512, ?, 1, 1, 1, 1, 1)",
        (idx._canonical_path(p_img), idx.model_name, idx._to_blob(vec)),
    )
    idx._conn.commit()
    emb = DF.embeddings_from_semantic_index(idx, [p_img])
    check("index DB under a path with '#' / '?' / space opens read-only", len(emb) == 1, str(list(emb)))

    rot = os.path.join(odd, "rot.webp")
    im = Image.new("RGB", (80, 40), (0, 0, 0))
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90 CW on display
    im.save(rot, exif=exif)
    a = DF._thumbnail_for_hash(rot)
    check("EXIF-rotated file decodes upright (portrait)", a is not None and a.shape[0] > a.shape[1], str(None if a is None else a.shape))
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
