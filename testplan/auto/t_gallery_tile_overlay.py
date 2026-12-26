#!/usr/bin/env python3
"""Gallery tiles: selection is painted, and the copy-path control is hittable."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QPixmap
    from PyQt6.QtWidgets import QApplication

    from rawviewer_ui.widgets import ThumbnailLabel

    _app = QApplication.instance() or QApplication([])
    tile = ThumbnailLabel()
    tile.resize(120, 80)
    tile.file_path = "/photos/a.CR3"
    pm = QPixmap(120, 80)
    pm.fill()
    tile.set_original_pixmap(pm)

    before = tile.styleSheet()
    tile.set_gallery_selected(True)
    check("selection does not rewrite per-tile QSS", tile.styleSheet() == before, tile.styleSheet())
    check("selection flag is stored", tile._gallery_selected is True)
    tile.set_gallery_selected(False)
    check("clearing selection keeps the same stylesheet", tile.styleSheet() == before)

    tile._set_tile_hovered(True)
    rect = tile.copy_path_rect()
    check("copy-path control sits on the tile", rect.width() > 0 and tile.rect().contains(rect.center()))
    check("copy-path hit test accepts the button centre", tile.hits_copy_path_button(rect.center()))
    check("copy-path hit test rejects the opposite corner", not tile.hits_copy_path_button(QPoint(2, 2)))
    tile._set_tile_hovered(False)
    check("copy-path is inactive when the tile is not hovered", not tile.hits_copy_path_button(rect.center()))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
