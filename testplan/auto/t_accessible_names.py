#!/usr/bin/env python3
"""Controls that only show a picture have a name for screen readers."""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtCore import QObject, QSettings, Qt
    from PyQt6.QtWidgets import (
        QAbstractButton, QApplication, QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
        QPushButton, QSlider, QSpinBox, QToolButton, QVBoxLayout, QWidget,
    )

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui import accessible_names as an

    for tip, want in (
        ("Hide map (M)", "Hide map"),
        ("Settings (⌘,)", "Settings"),
        ("Copy the edit (Ctrl+Shift+C)", "Copy the edit"),
        ("Rate 3 stars (3)", "Rate 3 stars"),
        ("評 3 星（3）", "評 3 星"),
        ("Zoom (Ctrl++ / Ctrl+-)", "Zoom"),
        ("Next photo (Right or Down)", "Next photo"),
        ("Show smart filters (People, Places, Labels)", "Show smart filters (People, Places, Labels)"),
        ("Export baked image (TIFF / JPEG / WebP)", "Export baked image (TIFF / JPEG / WebP)"),
        ("Smart Object — click to pick any object.\nMore.", "Smart Object"),
        ("<b>Bold &amp; bright</b><br>More", "Bold & bright"),
        ("", ""),
    ):
        check(f"tooltip {tip!r}", an._spoken(tip) == want, an._spoken(tip))

    window = QWidget()
    column = QVBoxLayout(window)

    def add(widget, tip="", layout=column):
        widget.setToolTip(tip)
        layout.addWidget(widget)
        return widget

    icon = add(QPushButton(), "Delete this mask (Delete)")
    cross = add(QToolButton(), "Close")
    cross.setText("×")
    words = add(QPushButton("Save"), "Writes the file")
    named = add(QPushButton(), "Tooltip")
    named.setAccessibleName("Given by the program")
    search = add(QLineEdit(), "")
    search.setPlaceholderText("Search photos")
    row = QHBoxLayout()
    row.addWidget(QLabel("&Contrast:"))
    contrast = add(QSlider(Qt.Orientation.Horizontal), "Difference between light and dark", row)
    column.addLayout(row)
    head = QHBoxLayout()
    head.addWidget(QLabel("Exposure"))
    head.addWidget(QLabel("+0.30"))
    column.addLayout(head)
    exposure = add(QSlider(Qt.Orientation.Horizontal))
    form = QFormLayout()
    size = QComboBox()
    form.addRow("Size", size)
    count = QSpinBox()
    form.addRow("Copies", count)
    target, wrapped = QHBoxLayout(), QWidget()
    limit, place = add(QSlider(), layout=target), add(QLineEdit(), layout=QHBoxLayout(wrapped))
    form.addRow("Limit", target)
    form.addRow("Place", wrapped)
    column.addLayout(form)
    buddy = QLabel("Folder")
    column.insertWidget(0, buddy)
    folder = add(QLineEdit(), "Where the copies go")
    buddy.setBuddy(folder)
    bare = add(QPushButton())

    done = an.apply_accessible_names(window)
    check("a button gets its tooltip, without the shortcut", icon.accessibleName() == "Delete this mask")
    check("a sign is no name", cross.accessibleName() == "Close")
    check("a button with words keeps them", words.accessibleName() == "")
    check("a given name stays", named.accessibleName() == "Given by the program")
    check("a field gets its placeholder", search.accessibleName() == "Search photos")
    check("a slider gets the label in its row", contrast.accessibleName() == "Contrast", contrast.accessibleName())
    check("or the one above it", exposure.accessibleName() == "Exposure", exposure.accessibleName())
    check("form rows", (size.accessibleName(), count.accessibleName()) == ("Size", "Copies"))
    check("form rows with more in them", (limit.accessibleName(), place.accessibleName()) == ("Limit", "Place"))
    check("a buddy comes first", folder.accessibleName() == "Folder")
    check("the field inside a spin box is left alone", count.findChild(QLineEdit).accessibleName() == "")
    check("nothing to go by, no name", bare.accessibleName() == "")
    check("it counts them", done == 10, done)
    check("a second run changes nothing", an.apply_accessible_names(window) == 0)
    icon.setToolTip("Delete this group (Delete)")
    buddy.setText("Ordner")
    named.setToolTip("Another")
    check("our names follow the text", an.apply_accessible_names(window) == 2
          and (icon.accessibleName(), folder.accessibleName()) == ("Delete this group", "Ordner"))
    check("given ones do not", named.accessibleName() == "Given by the program")

    # As in the app: the main window's filter passes its events on.
    class Filter(QObject):
        def eventFilter(self, obj, event):
            an.name_when_shown(obj, event.type())
            return False

    events = Filter()
    app.installEventFilter(events)
    passes = []
    whole, an.apply_accessible_names = an.apply_accessible_names, lambda w: passes.append(w) or whole(w)
    dialog = QWidget()
    inside = QVBoxLayout(dialog)
    first, second = add(QPushButton(), "First", inside), add(QPushButton(), "Second", inside)
    check("not before it is shown", first.accessibleName() == "")
    dialog.show()
    app.processEvents()
    check("a window that opens is named", (first.accessibleName(), second.accessibleName()) == ("First", "Second"))
    check("in one pass", passes == [dialog], passes)
    dialog.hide()
    dialog.show()
    app.processEvents()
    check("and not again the next time", len(passes) == 1, passes)
    third = add(QPushButton(), "Third", inside)
    third.show()
    app.processEvents()
    check("a control that comes later is named too", third.accessibleName() == "Third")
    first.setToolTip("Stop (Esc)")
    check("a changed tooltip changes the name", first.accessibleName() == "Stop")
    gone = QWidget()
    add(QPushButton(), "x", QVBoxLayout(gone))
    gone.show()
    from PyQt6 import sip
    sip.delete(gone)
    app.processEvents()
    check("a window closed at once does no harm", True)
    app.removeEventFilter(events)
    an.apply_accessible_names = whole

    # -- the app's own windows ---------------------------------------------------
    import export_options as eo
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget
    from rawviewer_ui.export_options_dialog import ExportOptionsDialog
    from rawviewer_ui.settings_dialog import SettingsDialog

    with tempfile.TemporaryDirectory() as tmp:
        settings = QSettings(os.path.join(tmp, "s.ini"), QSettings.Format.IniFormat)
        for title, widget in (
            ("Adjust panel", ImageAdjustPanelWidget()),
            ("Settings", SettingsDialog()),
            ("Export", ExportOptionsDialog(prefs=eo.load_export_prefs(settings), queue_mode=True, count=2)),
        ):
            an.apply_accessible_names(widget)
            silent = [
                (type(w).__name__, w.objectName(), w.parentWidget().objectName())
                for kind in an._CONTROLS for w in widget.findChildren(kind)
                if an._wants_name(w) and not w.accessibleName()
                and w.objectName() != "qt_tableview_cornerbutton"
                and not (isinstance(w, QAbstractButton) and an._has_words(w.text()))
            ]
            check(f"{title}: no nameless control", not silent, silent)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
