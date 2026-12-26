#!/usr/bin/env python3
"""Card ingest filters: in-camera rating, protect flag, colour label, file type.

1. Pure filter (card_ingest.filter_ingest_files) on a mock card built from
   repo-independent synthetic JPEGs: rating in embedded XMP, a rejected file,
   a colour label, a read-only ("protected in camera") file, a .CR3-named
   RAW stand-in.
2. The real File -> Ingest from Card dialog (unbound method, stub viewer):
   it opens (it used to raise NameError on its first checkbox), shows the
   live "N of M" count, and copies only the filtered files.
"""
from __future__ import annotations

import os
import shutil
import stat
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


def _make_card(root: str) -> dict:
    import cv2
    import numpy as np
    from metadata_backend import exiv2_image

    d = os.path.join(root, "DCIM", "100TEST")
    os.makedirs(d)
    img = (np.random.default_rng(0).random((64, 96, 3)) * 255).astype(np.uint8)
    paths = {}
    for name, rating, label in (
        ("A_unrated.jpg", None, None),
        ("B_3star.jpg", "3", None),
        ("C_5star_red.jpg", "5", "Red"),
        ("D_rejected.jpg", "-1", None),
        ("E_protected.jpg", None, None),
    ):
        p = os.path.join(d, name)
        cv2.imwrite(p, img)
        xmp = {}
        if rating is not None:
            xmp["Xmp.xmp.Rating"] = rating
        if label:
            xmp["Xmp.xmp.Label"] = label
        if xmp:
            with exiv2_image(p, write=True) as im:
                im.modify_xmp(xmp)
        paths[name] = p
    # RAW-typed stand-in (type filter only; never decoded here).
    raw = os.path.join(d, "F_raw.CR3")
    with open(raw, "wb") as fh:
        fh.write(b"\0" * 4096)
    paths["F_raw.CR3"] = raw
    os.chmod(paths["E_protected.jpg"], stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return paths


def test_pure(card: str) -> None:
    from card_ingest import (
        KIND_JPEG,
        KIND_RAW,
        IngestFilter,
        discover_ingest_files,
        filter_ingest_files,
    )

    files = discover_ingest_files(card)
    names = lambda ps: sorted(os.path.basename(p) for p in ps)  # noqa: E731
    cache: dict = {}
    check("discover finds all 6", len(files) == 6, str(names(files)))
    r = filter_ingest_files(files, IngestFilter(), infos=cache)
    check("empty filter keeps all", len(r) == 6)
    r = filter_ingest_files(files, IngestFilter(kinds=frozenset({KIND_RAW})), infos=cache)
    check("type RAW", names(r) == ["F_raw.CR3"], str(names(r)))
    r0 = filter_ingest_files(files, IngestFilter(kinds=frozenset({"__none__"})), infos=cache)
    check("every file type unticked copies nothing (dialog's none-sentinel)", r0 == [], str(len(r0)))
    src_dlg = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "rawviewer_ui", "card_import_dialog.py"), encoding="utf-8").read()
    check("Ingest dialog maps 'none ticked' to the sentinel", 'kinds = frozenset({"__none__"})' in src_dlg)
    r = filter_ingest_files(files, IngestFilter(kinds=frozenset({KIND_JPEG})), infos=cache)
    check("type JPEG", len(r) == 5, str(names(r)))
    r = filter_ingest_files(files, IngestFilter(protected_only=True), infos=cache)
    check("protected only", names(r) == ["E_protected.jpg"], str(names(r)))
    r = filter_ingest_files(files, IngestFilter(min_rating=3), infos=cache)
    check(">= 3 stars", names(r) == ["B_3star.jpg", "C_5star_red.jpg"], str(names(r)))
    r = filter_ingest_files(files, IngestFilter(min_rating=5), infos=cache)
    check(">= 5 stars", names(r) == ["C_5star_red.jpg"], str(names(r)))
    r = filter_ingest_files(files, IngestFilter(labels=frozenset({"red"})), infos=cache)
    check("label Red (case-insensitive)", names(r) == ["C_5star_red.jpg"], str(names(r)))
    r = filter_ingest_files(files, IngestFilter(skip_rejected=True), infos=cache)
    check("skip rejected", "D_rejected.jpg" not in names(r) and len(r) == 5, str(names(r)))


def test_dialog(card: str, dest: str) -> None:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication, QComboBox, QDialog, QLabel, QMessageBox, QPushButton, QFileDialog, QWidget

    import main as M

    app = QApplication.instance() or QApplication([])

    class Stub(QWidget):
        loaded = None

        def get_settings(self):
            return None

        def load_folder_images(self, p):
            Stub.loaded = p

    stub = Stub()
    picks = iter([card, dest])
    orig_dir = QFileDialog.getExistingDirectory
    orig_info = QMessageBox.information
    QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: next(picks))
    infos = []
    QMessageBox.information = staticmethod(lambda *a, **k: infos.append(a[2] if len(a) > 2 else ""))
    seen = {}

    def drive():
        dlg = next((w for w in app.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()), None)
        if dlg is None:
            QTimer.singleShot(50, drive)
            return
        combos = dlg.findChildren(QComboBox)
        rating = next(c for c in combos if c.itemText(0) == "Any" and c.count() == 6)
        rating.setCurrentIndex(3)  # 3+ stars
        t0 = time.time()

        def wait_count():
            lbl = next((l for l in dlg.findChildren(QLabel) if "will be copied" in l.text()), None)
            if lbl is None or "2 of 6" not in lbl.text():
                if time.time() - t0 < 20:
                    QTimer.singleShot(50, wait_count)
                    return
            seen["count"] = lbl.text() if lbl else ""
            start = next(b for b in dlg.findChildren(QPushButton) if b.text() == "Start Ingest")
            start.click()

        QTimer.singleShot(50, wait_count)

    QTimer.singleShot(0, drive)
    try:
        M.RAWImageViewer._open_card_ingest_dialog(stub)
        opened = True
    except NameError as exc:
        opened = False
        seen["err"] = str(exc)
    finally:
        QFileDialog.getExistingDirectory = orig_dir
        QMessageBox.information = orig_info
    check("Ingest dialog opens (no NameError)", opened, seen.get("err", ""))
    check("live count shows 2 of 6 for >= 3 stars", "2 of 6" in seen.get("count", ""), seen.get("count", ""))
    copied = sorted(os.path.basename(os.path.join(r, f)) for r, _d, fs in os.walk(dest) for f in fs)
    check("only the filtered files were copied", copied == ["B_3star.jpg", "C_5star_red.jpg"], str(copied))


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="rv_ingest_")
    try:
        card = os.path.join(tmp, "card")
        dest = os.path.join(tmp, "dest")
        os.makedirs(dest)
        _make_card(card)
        test_pure(card)
        test_dialog(card, dest)
    finally:
        for r, _d, fs in os.walk(tmp):
            for f in fs:
                try:
                    os.chmod(os.path.join(r, f), stat.S_IWUSR | stat.S_IRUSR)
                except OSError:
                    pass
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
