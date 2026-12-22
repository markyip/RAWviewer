"""What keeps gallery scrolling smooth: little Python and little paint per frame.

- the main window's app-wide event filter steps aside while scrolling, and is
  back before the first key, click or gesture reaches a widget;
- a tile handed the pixmap it already shows does nothing;
- the grid is opaque, so the widgets behind it are not painted;
- reading free memory does not start a process on macOS.
"""
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from PyQt6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PyQt6.QtGui import QColor, QPixmap  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit, QWidget  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name} {detail if not ok else ''}")
    if not ok:
        FAILURES.append(name)


class Viewer(QWidget):
    """Stands in for the main window: records what its app filter is shown."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def eventFilter(self, _obj, event):
        self.seen.append(event.type())
        return False


def main() -> int:
    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.event_filter_pause import AppEventFilterPause

    viewer = Viewer()
    edit = QLineEdit(viewer)
    viewer.resize(300, 200)
    viewer.show()
    QTest.qWaitForWindowExposed(viewer)
    edit.setFocus()
    app.installEventFilter(viewer)
    pause = AppEventFilterPause(viewer)
    window = viewer.windowHandle()

    def seen_while(action) -> list:
        viewer.seen.clear()
        action()
        return list(viewer.seen)

    pause.pause()
    check("scrolling pauses the filter", pause.paused)
    check("paints do not reach it", not seen_while(edit.repaint))

    got = seen_while(lambda: QTest.keyClick(window, Qt.Key.Key_A))
    check("the key that ends the pause is seen", QEvent.Type.KeyPress in got, str(got))
    check("and the filter is back", not pause.paused)

    pause.pause()
    got = seen_while(
        lambda: QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=QPoint(150, 150))
    )
    check("so is a click", QEvent.Type.MouseButtonPress in got, str(got))

    pause.pause()
    pause.pause()
    deadline = time.time() + 3
    while pause.paused and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    check("it comes back by itself", not pause.paused)
    got = seen_while(lambda: QTest.keyClick(edit, Qt.Key.Key_B))
    per_object = got.count(QEvent.Type.KeyPress)
    pause.resume()
    got = seen_while(lambda: QTest.keyClick(edit, Qt.Key.Key_B))
    check("and is installed once", got.count(QEvent.Type.KeyPress) == per_object == 1, str(got))

    dialog = QDialog(viewer)
    dialog.setModal(True)
    dialog.show()
    app.processEvents()
    pause.pause()
    check("not paused behind a dialog", not pause.paused)
    dialog.close()
    app.removeEventFilter(viewer)

    from rawviewer_ui.widgets import ThumbnailLabel

    tile = ThumbnailLabel()
    updates = []
    tile._update_rating_badge = lambda: updates.append(1)
    red, blue = QPixmap(20, 20), QPixmap(20, 20)
    red.fill(QColor("red"))
    blue.fill(QColor("blue"))
    tile.setPixmap(red)
    tile.setPixmap(QPixmap(red))
    check("the same picture again does nothing", len(updates) == 1, str(updates))
    tile.setPixmap(blue)
    check("another picture is shown", tile.pixmap().cacheKey() == blue.cacheKey())
    tile.setPixmap(QPixmap())
    check("clearing works", tile.pixmap().isNull())
    tile.setPixmap(blue)
    check("and showing it again after", tile.pixmap().cacheKey() == blue.cacheKey())

    tile = ThumbnailLabel()
    tile.resize(200, 150)
    tile.show()
    tile.setPixmap(blue)
    tile.set_gallery_color_label("Red")
    alone = tile._color_label_badge.x()
    tile.set_gallery_rating(4)
    beside = tile._color_label_badge.x()
    tile.set_gallery_rating(0)
    check(
        "the colour label moves with the stars",
        beside > alone == tile._color_label_badge.x(),
        f"{alone} {beside} {tile._color_label_badge.x()}",
    )

    import theme
    from rawviewer_ui.gallery_view import JustifiedGallery

    grid = JustifiedGallery([], None)
    grid.resize(60, 60)
    check("the grid is opaque", grid.testAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent))
    check(
        "and paints its background",
        grid.grab().toImage().pixelColor(30, 30).name() == QColor(theme.VOID).name(),
    )

    if platform.system() == "Darwin":
        import subprocess

        import image_cache as ic

        def no_process(*_a, **_k):
            raise AssertionError("started a process")

        text = subprocess.check_output(["vm_stat"], text=True)
        want = ic._darwin_page_size_bytes() * sum(
            ic._parse_vm_stat_page_count(text, f"Pages {k}")
            for k in ("free", "inactive", "speculative")
        )
        original, subprocess.check_output = subprocess.check_output, no_process
        try:
            got = ic._darwin_available_bytes()
        finally:
            subprocess.check_output = original
        check("free memory matches vm_stat", bool(got) and abs(got - want) < 2**30, f"{got} {want}")

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
