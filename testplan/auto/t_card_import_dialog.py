"""The memory card dialog: its options, what it remembers, and a whole import through it."""

import os
import shutil
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
)

import card_ingest as ci
import i18n
from rawviewer_ui import card_import_dialog as cid

app = QApplication.instance() or QApplication([])
FAILURES = []


def check(name, ok, detail=""):
    print(("  OK   " if ok else "  FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        FAILURES.append(name)


def until(done, seconds=20):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        if done():
            return True
        time.sleep(0.01)
    return False


def make_card(root):
    import cv2
    import numpy as np
    from metadata_backend import exiv2_image

    folder = os.path.join(root, "DCIM", "100TEST")
    os.makedirs(folder)
    img = np.full((32, 48, 3), 90, np.uint8)
    for i in range(4):
        p = os.path.join(folder, f"IMG_{i}.jpg")
        img[0, 0] = i * 40
        cv2.imwrite(p, img)
        with exiv2_image(p, write=True) as im:
            im.modify_exif({
                "Exif.Photo.DateTimeOriginal": f"2026:03:0{i + 1} 10:20:30",
                "Exif.Image.Model": "TestCam",
            })
            if i > 1:
                im.modify_xmp({"Xmp.xmp.Rating": "4"})
    return root


def names(root):
    return sorted(
        os.path.relpath(os.path.join(r, f), root).replace("\\", "/") for r, _d, fs in os.walk(root) for f in fs
    )


def test_form(card, lib, backup, settings):
    files = ci.discover_ingest_files(card)
    dlg = cid.CardImportDialog(None, card, lib, files, settings=settings)
    dlg.show()
    v = dlg.values()
    check("defaults are as before", v["dated"] and v["verify"] and not v["second_folder"]
          and not v["name_template"] and v["filter"].is_empty() and v["files"] == files, v)
    check("start is the default button and ready", dlg.start_btn.isDefault() and dlg.start_btn.isEnabled())
    unnamed = [
        type(w).__name__
        for kind in (QPushButton, QLineEdit, QComboBox, QSpinBox, QProgressBar)
        for w in dlg.findChildren(kind)
        if not w.accessibleName() and w.objectName() != "qt_spinbox_lineedit"
    ]
    check("every field and button has an accessible name", not unnamed, unnamed)

    dlg.rename_cb.setChecked(True)
    dlg.template_edit.clear()
    check("an empty name is a problem", "Enter a name" in dlg.status_label.text(), dlg.status_label.text())
    for action in dlg.insert_menu.actions():
        if action.text() in ("Date", "Camera", "Counter"):
            action.trigger()
            dlg.template_edit.insert("_")
    until(lambda: "TestCam" in dlg.example_label.text())
    check("live example", dlg.example_label.text() == "Example: 2026-03-01_TestCam_001_.jpg", dlg.example_label.text())
    dlg.number_spin.setValue(12)
    check("the example follows the counter", "_012_" in dlg.example_label.text(), dlg.example_label.text())
    dlg.template_edit.setText("{nome}")
    dlg._start()
    check("an unknown placeholder does not start", dlg._worker is None and "{nome}" in dlg.status_label.text())
    dlg.template_edit.setText("{name}")

    dlg.verify_cb.setChecked(False)
    dlg.second_cb.setChecked(True)
    check("two copies are always verified", dlg.verify_cb.isChecked() and not dlg.verify_cb.isEnabled())
    check("a second folder is asked for", "Choose a folder for the second" in dlg.status_label.text())
    for bad in (lib, card, os.path.join(lib, "sub"), os.path.join(backup, "absent")):
        dlg.second_edit.setText(bad)
        dlg._start()
        check(f"refused: {os.path.basename(bad)}", dlg._worker is None
              and "folder" in dlg.status_label.text() and not names(lib), dlg.status_label.text())
    dlg.second_edit.setText(backup)
    dlg._sync()
    check("a good second folder", dlg.status_label.text() == "Ready to ingest.", dlg.status_label.text())
    check("result values", (dlg.values()["second_folder"], dlg.values()["name_template"], dlg.values()["first_number"])
          == (backup, "{name}", 12), dlg.values())
    dlg.second_cb.setChecked(False)
    check("the verify choice comes back", not dlg.verify_cb.isChecked() and dlg.verify_cb.isEnabled())

    for cb in dlg.kind_cbs.values():
        cb.setChecked(False)
    until(lambda: "0 of 4" in dlg.match_label.text())
    check("no file type: nothing to copy", not dlg.start_btn.isEnabled() and dlg.values()["files"] == [])
    QTest.keyClick(dlg, Qt.Key.Key_Escape)
    check("Esc closes", not dlg.isVisible() and dlg.summary is None)
    check("nothing is remembered without an import", settings.value("card_import/template") is None)


def drive(action):
    """Call ``action(dialog)`` once the import dialog is up."""

    def look():
        dlg = next((w for w in app.topLevelWidgets()
                    if isinstance(w, cid.CardImportDialog) and w.isVisible()), None)
        if dlg is None:
            QTimer.singleShot(30, look)
        else:
            action(dlg)

    QTimer.singleShot(0, look)


def test_import(card, lib, backup, settings):
    picks, starts, told = [card, lib], [], []
    QFileDialog.getExistingDirectory = staticmethod(lambda p, title, start="": (starts.append(start), picks.pop(0))[1])
    QMessageBox.information = staticmethod(lambda *a, **k: told.append(a[2]))

    def fill(dlg):
        dlg.rating_combo.setCurrentIndex(3)
        until(lambda: "2 of 4" in dlg.match_label.text())
        dlg.rename_cb.setChecked(True)
        dlg.template_edit.setText("Trip_{seq}")
        dlg.second_cb.setChecked(True)
        dlg.second_edit.setText(backup)
        QTest.keyClick(dlg.template_edit, Qt.Key.Key_Return)

    drive(fill)
    folder = cid.run_card_import(None, settings)
    want = ["2026-03-03/Trip_001.jpg", "2026-03-04/Trip_002.jpg"]
    check("both folders have the filtered photos", names(lib) == want == names(backup), (names(lib), names(backup)))
    check("several date folders: the destination is opened", folder == lib, folder)
    check("the result counts both", "Two verified copies: 2 of 2 photos" in told[0], told)

    picks[:] = [card, lib]
    seen = {}

    def again(dlg):
        seen.update(dlg.values(), rating=dlg.rating_combo.currentIndex())
        dlg.start_btn.click()

    drive(again)
    cid.run_card_import(None, settings)
    check("choices are remembered", (seen["second_folder"], seen["name_template"]) == (backup, "Trip_{seq}"), seen)
    check("filters are not", seen["rating"] == 0 and len(seen["files"]) == 4)
    check("folder choosers start at the last folders", starts[2:] == [card, lib], starts)
    check("photos imported before are skipped", len(names(lib)) == 4 and "Skipped existing: 2" in told[1], told[1:])

    # The second drive fails: a warning that names the files.
    warned = []
    cid.QMessageBox.exec = lambda self: warned.append((self.text(), self.icon()))
    real = ci._copy_to_all

    def failing(read_from, targets, **kw):
        n, errors = real(read_from, targets[:1], **kw)
        errors.update({t: OSError(5, "Drive error") for t in targets[1:]})
        return n, errors

    ci._copy_to_all = failing
    other, picks[:] = os.path.join(os.path.dirname(lib), "lib2"), [card, os.path.join(os.path.dirname(lib), "lib2")]
    spare = os.path.join(os.path.dirname(lib), "spare")
    os.makedirs(spare)

    def with_spare(dlg):
        dlg.second_edit.setText(spare)
        dlg.start_btn.click()

    drive(with_spare)
    cid.run_card_import(None, settings)
    ci._copy_to_all = real
    check("the first copy is complete", len(names(other)) == 4)
    check("missing second copies are named", warned and warned[0][1] == QMessageBox.Icon.Warning
          and "No second copy:\nIMG_0.jpg: Drive error" in warned[0][0]
          and "Two verified copies: 0 of 4" in warned[0][0], warned)


def test_stop(card, lib, settings):
    files = ci.discover_ingest_files(card)
    real_space, real_import = cid.check_free_space, cid.ingest_card_folder
    cid.check_free_space = lambda *a, **k: [ci.SpaceShortage(lib, 3 * 1024 ** 3, 1024 ** 3, False)]
    dlg = cid.CardImportDialog(None, card, lib, files, settings=settings)
    dlg.second_cb.setChecked(False)
    dlg.show()
    dlg.start_btn.click()
    until(lambda: dlg._worker is None)
    check("too little space goes back to the options", dlg.isVisible() and "3.0 GB needed, 1.0 GB free" in
          dlg.status_label.text() and dlg.start_btn.isEnabled() and dlg._options_box.isEnabled(), dlg.status_label.text())
    cid.check_free_space = lambda *a, **k: []

    def broken(*a, **k):
        raise OSError("Drive not ready")

    cid.ingest_card_folder = broken
    dlg.start_btn.click()
    until(lambda: dlg._worker is None)
    check("an error goes back to the options", dlg.isVisible() and "Drive not ready" in dlg.status_label.text())

    def slow(*a, cancel_check=None, progress_cb=None, **k):
        progress_cb(1, 4, "IMG_1.jpg")
        while not cancel_check():
            time.sleep(0.01)
        return ci.IngestSummary(total_found=4, copied=1, processed=1, cancelled=True)

    cid.ingest_card_folder = slow
    dlg.start_btn.click()
    until(lambda: "IMG_1" in dlg.status_label.text())
    check("progress names the photo", dlg.status_label.text() == "[1/4] IMG_1.jpg", dlg.status_label.text())
    dlg.close()
    check("closing the window while copying waits for the copy", dlg.isVisible()
          and dlg.status_label.text() == "Cancelling…")
    until(lambda: not dlg.isVisible())
    text, _details, _good = cid.summary_text(dlg.summary)
    check("the result says what was left out", text.startswith("Ingest cancelled")
          and "because of the cancel: 3" in text, text)
    cid.check_free_space, cid.ingest_card_folder = real_space, real_import


def test_languages(card, lib):
    files = ci.discover_ingest_files(card)
    for code in ("zh_TW", "ja"):
        i18n.set_language(code)
        dlg = cid.CardImportDialog(None, card, lib, files)
        dlg.show()
        dlg.rename_cb.setChecked(True)
        app.processEvents()
        check(f"opens in {code}", dlg.start_btn.text() != "Start Ingest"
              and dlg.width() < 1100 and dlg.values()["filter"].is_empty(), dlg.size())
        dlg.reject()
    i18n.set_language("en")


def main():
    root = tempfile.mkdtemp(prefix="rv_carddlg_").replace("\\", "/")
    try:
        card, lib, backup = make_card(f"{root}/card"), f"{root}/lib", f"{root}/backup"
        os.makedirs(lib)
        os.makedirs(backup)
        settings = QSettings(f"{root}/s.ini", QSettings.Format.IniFormat)
        test_form(card, lib, backup, settings)
        test_import(card, lib, backup, settings)
        test_stop(card, lib, settings)
        test_languages(card, lib)
        shot = os.environ.get("CARD_DIALOG_SHOT")
        if shot:
            dlg = cid.CardImportDialog(None, card, lib, ci.discover_ingest_files(card), settings=settings)
            dlg.show()
            until(lambda: "TestCam" in dlg.example_label.text(), 1)
            dlg.grab().save(shot)
            dlg.reject()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
