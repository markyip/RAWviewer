"""End-to-end tests for:
1. Smooth button hover micro-animations & darkroom glass controls (animated_controls.py)
2. Translucent floating top GallerySearchOverlay + dynamic Smart Facets Drawer
   (1-click Scan Faces, Face Avatars, Geotag Places, Custom Model Labels, Quick Filters)
"""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QPixmap
from PyQt6.QtWidgets import QApplication, QPushButton, QScrollArea, QWidget

app = QApplication.instance() or QApplication(sys.argv)


def test_animated_controls_and_theme_tokens():
    import theme
    from rawviewer_ui.animated_controls import (
        AnimatedFilterChip,
        FaceAvatarChip,
        FlowLayout,
        install_smooth_hover,
    )

    assert hasattr(theme, "GLASS_BG") and hasattr(theme, "GLASS_RIM")
    assert hasattr(theme, "GLASS_FROST_RGB") and hasattr(theme, "GLASS_BLUR_RADIUS")
    btn = QPushButton("Test")
    flt1 = install_smooth_hover(btn, radius=8)
    flt2 = install_smooth_hover(btn, radius=8)
    assert flt1 is flt2, "install_smooth_hover must be idempotent"
    btn.show()
    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(8, 8),
        QPointF(8, 8),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    app.sendEvent(btn, press)
    assert flt1._press_t == 1.0, "press highlight should engage on mouse-down"
    flt1.clear_press()
    assert flt1._press_t == 0.0, "press highlight should collapse after a swallowed mouse-up"

    chip = AnimatedFilterChip("Tokyo · 12", checkable=True)
    chip.show()
    chip.setChecked(True)
    chip.repaint()

    pm = QPixmap(48, 48)
    pm.fill(Qt.GlobalColor.darkGray)
    av = FaceAvatarChip("p1", "Alice", 7, pm)
    av.show()
    av.setChecked(True)
    av.repaint()

    host = QWidget()
    flow = FlowLayout(host)
    flow.addWidget(AnimatedFilterChip("A"))
    flow.addWidget(AnimatedFilterChip("B"))
    assert flow.count() == 2
    flow.clear()
    assert flow.count() == 0
    print("  OK   darkroom glass theme tokens, SmoothHoverFilter, AnimatedFilterChip & FaceAvatarChip")


def test_gallery_search_overlay_facets_and_expansion():
    from rawviewer_ui.gallery_search_overlay import GallerySearchOverlay

    parent = QWidget()
    parent.resize(1100, 720)
    parent.show()
    ov = GallerySearchOverlay(parent)
    ov.show()
    ov.reposition_in_parent()
    app.processEvents()
    ov._refresh_backdrop()
    app.processEvents()
    assert not ov._backdrop.isNull(), "frosted search bar should capture a blurred gallery backdrop"

    ov.search_input.setFocus()
    app.processEvents()
    ov.search_input.setText("savile")
    ov._refresh_backdrop()
    app.processEvents()
    assert ov.search_input.hasFocus(), "backdrop capture must keep keyboard focus on the search field"
    assert ov.search_input.text() == "savile", "backdrop capture must not clear the search text"

    hides = {"n": 0}
    orig_hide = ov.hideEvent

    def _count_hide(event):
        hides["n"] += 1
        orig_hide(event)

    ov.hideEvent = _count_hide
    deadline = time.time() + 0.45
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert ov.isVisible(), "frosted search bar must stay visible after backdrop capture"
    assert hides["n"] <= 4, f"backdrop capture must not hide/show in a loop, hid {hides['n']} times"

    # Scrolling must not grab+blur the gallery on every tick.
    scroll_host = QWidget()
    scroll_host.resize(1100, 720)
    scroll = QScrollArea(scroll_host)
    scroll.setGeometry(0, 0, 1100, 720)
    inner = QWidget()
    inner.resize(1100, 4000)
    scroll.setWidget(inner)
    scroll_host.show()
    scroll_ov = GallerySearchOverlay(scroll_host)
    scroll_ov._backdrop_warmup_armed = True
    scroll_ov.show()
    scroll_ov.reposition_in_parent()
    app.processEvents()
    scroll_ov._refresh_backdrop()
    app.processEvents()
    grabs = {"n": 0}
    orig_refresh = scroll_ov._refresh_backdrop

    def _count_refresh():
        grabs["n"] += 1
        orig_refresh()

    scroll_ov._refresh_backdrop = _count_refresh
    bar = scroll.verticalScrollBar()
    for value in (40, 80, 120, 180, 240):
        bar.setValue(value)
        app.processEvents()
        time.sleep(0.02)
    assert grabs["n"] == 0, f"backdrop recapture ran {grabs['n']} time(s) during scroll"
    settle_deadline = time.time() + 0.45
    while time.time() < settle_deadline and grabs["n"] == 0:
        app.processEvents()
        time.sleep(0.01)
    assert grabs["n"] == 1, f"backdrop should recapture once after scroll settles, got {grabs['n']}"
    scroll_ov._refresh_backdrop = orig_refresh
    scroll_ov.close()
    scroll_host.close()

    # Always-visible slim pill by default
    assert ov.isVisible()
    assert not ov.is_expanded()
    assert ov.height() == ov._PILL_H
    assert not ov._toggle_btn.isVisible()
    ov.search_input.setFocus()
    assert not ov.is_expanded()

    def _click_search_bar():
        ev = QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            QPointF(ov.search_input.width() * 0.5, ov.search_input.height() * 0.5),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        app.sendEvent(ov.search_input, ev)
        deadline = time.time() + 0.5
        while time.time() < deadline and ov._drawer_anim.state():
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    _click_search_bar()
    assert ov.is_expanded() and ov.height() > ov._PILL_H
    _click_search_bar()
    assert not ov.is_expanded() and ov.height() == ov._PILL_H

    # Dynamic sections start hidden when folder has no geotags / custom labels / blinks
    assert not ov._places_section.isVisible()
    assert not ov._labels_section.isVisible()
    assert not ov._quick_chips["blink"].isVisible()
    assert ov.scan_faces_btn.text() == "Scan Faces in Folder"

    # Scan Faces signal
    scans = []
    ov.scan_faces_requested.connect(lambda: scans.append(1))
    ov.scan_faces_btn.click()
    assert scans == [1]

    # Expand drawer
    ov.set_expanded(True, animate=False)
    assert ov.is_expanded() and ov.height() > ov._PILL_H

    # Populate People clusters -> shows circular avatars & emits person_selected on click
    cl1 = SimpleNamespace(person_id="p1", name="Alice", photo_paths=["/a.arw", "/b.arw"])
    cl2 = SimpleNamespace(person_id="p2", name="Bob", photo_paths=["/c.arw"])
    ov.set_people_clusters([cl1, cl2])
    assert ov._faces_scroll.isVisible()
    assert len(ov._face_chips) == 2

    picked_people = []
    ov.person_selected.connect(lambda pid, nm, ps: picked_people.append((pid, nm, ps)))
    ov._face_chips["p1"].click()
    assert picked_people == [("p1", "Alice", ["/a.arw", "/b.arw"])]
    assert ov._active_chip_btn.isVisible() and "Alice" in ov._active_chip_btn.text()

    # Populate Places -> auto-shows Places section
    picked_places = []
    ov.place_toggled.connect(lambda pl, on: picked_places.append((pl, on)))
    ov.set_places([("Tokyo", 24), ("Kyoto", 12)])
    assert ov._places_section.isVisible()
    ov._place_chips["Tokyo"].click()
    assert picked_places == [("Tokyo", True)]

    # Populate Custom Labels & Blinks -> auto-shows both
    picked_labels = []
    ov.custom_label_toggled.connect(lambda lbl, on: picked_labels.append((lbl, on)))
    ov.set_custom_labels([("F-35 Lightning II", 9)])
    assert ov._labels_section.isVisible()
    ov._label_chips["F-35 Lightning II"].click()
    assert picked_labels == [("F-35 Lightning II", True)]

    ov.set_blink_count(4)
    assert ov._quick_chips["blink"].isVisible()
    assert "4" in ov._quick_chips["blink"].text()

    # Clear all resets every facet cleanly
    cleared = []
    ov.clear_all_requested.connect(lambda: cleared.append(1))
    ov._on_clear_all()
    assert cleared == [1]
    assert not ov._active_chip_btn.isVisible()

    # Collapse back to slim pill
    ov.set_expanded(False, animate=False)
    assert not ov.is_expanded() and ov.height() == ov._PILL_H
    print("  OK   GallerySearchOverlay slim pill, expansion, People/Places/Labels/Blinks facets & clear")


def test_facet_counts_for_paths_private_connection():
    """facet_counts_for_paths: place, label & blink totals on a private connection."""
    import sqlite3
    import tempfile

    from semantic_search import SemanticImageIndex

    tmp = tempfile.mkdtemp(prefix="rv_facets_")
    idx = SemanticImageIndex(db_path=os.path.join(tmp, "index.db"))
    a, b, c = (os.path.join(tmp, n) for n in ("a.jpg", "b.jpg", "c.jpg"))
    conn = sqlite3.connect(idx.db_path)
    cols = {r[1]: r for r in conn.execute("PRAGMA table_info(semantic_index)")}
    for fp, city, model in ((a, "Paris, FR", "m1"), (b, "", "m1")):
        row = {"file_path": idx._canonical_path(fp), "city": city, "country": "France", "model_name": model}
        # Fill any other NOT NULL column without a default.
        for name, info in cols.items():
            if name not in row and info[3] and info[4] is None and not info[5]:
                row[name] = b"" if "BLOB" in str(info[2]).upper() else 0
        keys = ",".join(row)
        conn.execute(f"INSERT INTO semantic_index ({keys}) VALUES ({','.join('?' * len(row))})", list(row.values()))
    conn.commit()
    conn.close()
    idx.set_custom_model_prediction(a, "m", "Raptor", 0.9)
    idx.set_custom_model_prediction(c, "m", "Raptor", 0.8)
    idx.set_blink_status(b, 1, 1, 0.1)
    idx.set_blink_status(c, 1, 0, 0.3)

    out = idx.facet_counts_for_paths([a, b, c])
    assert out["places"] == {"Paris": 1, "France": 1}, out["places"]
    assert out["labels"] == {"Raptor": 2}, out["labels"]
    assert out["blink_photos"] == 1, out
    assert idx.facet_counts_for_paths([]) == {"places": {}, "labels": {}, "blink_photos": 0}
    print("  OK   facet_counts_for_paths (places, labels, blinks)")


if __name__ == "__main__":
    print("Running Gallery Search Overlay test suite...")
    test_animated_controls_and_theme_tokens()
    test_gallery_search_overlay_facets_and_expansion()
    test_facet_counts_for_paths_private_connection()
    print("ALL GALLERY SEARCH OVERLAY TESTS PASSED")
