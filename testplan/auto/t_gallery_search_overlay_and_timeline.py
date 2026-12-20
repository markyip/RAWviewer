"""End-to-end tests for:
1. Smooth button hover micro-animations & darkroom glass controls (animated_controls.py)
2. Translucent floating top GallerySearchOverlay + dynamic Smart Facets Drawer
   (1-click Scan Faces, Face Avatars, Geotag Places, Custom Model Labels, Quick Filters)
3. Google Photos-style GalleryTimelineScrubber (adaptive year/month/day ticks,
   live callout bubble, click/drag scrubbing)
"""

from __future__ import annotations

import datetime
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QMouseEvent, QPixmap
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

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
    btn = QPushButton("Test")
    flt1 = install_smooth_hover(btn, radius=8)
    flt2 = install_smooth_hover(btn, radius=8)
    assert flt1 is flt2, "install_smooth_hover must be idempotent"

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

    # Always-visible slim pill by default
    assert ov.isVisible()
    assert not ov.is_expanded()
    assert ov.height() == ov._PILL_H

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


def test_google_photos_timeline_scrubber():
    from rawviewer_ui.gallery_timeline_scrubber import (
        GalleryTimelineScrubber,
        build_timeline_ticks,
    )

    # 1. Multi-year -> year granularity
    multi_year = [(2026, 8, 10)] * 10 + [(2025, 5, 4)] * 10 + [(2024, 1, 2)] * 10
    ticks_y, gran_y = build_timeline_ticks(multi_year)
    assert gran_y == "year"
    assert [t.label for t in ticks_y if t.major] == ["2026", "2025", "2024"]

    # 2. Same year, multiple months -> month granularity
    multi_mo = [(2026, 8, 10)] * 8 + [(2026, 7, 15)] * 8 + [(2026, 6, 1)] * 8
    ticks_m, gran_m = build_timeline_ticks(multi_mo)
    assert gran_m == "month"
    assert "Aug" in [t.label for t in ticks_m] and "Jun" in [t.label for t in ticks_m]

    # 3. Same month, multiple days -> day granularity
    multi_day = [(2026, 8, 14)] * 6 + [(2026, 8, 12)] * 6 + [(2026, 8, 9)] * 6
    ticks_d, gran_d = build_timeline_ticks(multi_day)
    assert gran_d == "day"
    assert any("14 Aug" in t.label for t in ticks_d)

    # 4. Interactive widget scrubbing & callout bubble
    parent = QWidget()
    parent.resize(1100, 720)
    parent.show()
    scrubber = GalleryTimelineScrubber(parent)
    dates = [
        datetime.datetime(2026, 8, 15) if i < 10 else datetime.datetime(2025, 11, 3)
        for i in range(20)
    ]
    scrubber.set_items_dates(dates)
    scrubber.reposition_in_parent()
    assert scrubber.isVisible()

    scrubber.set_scroll_fraction(0.0, reveal=True)
    title0, sub0 = scrubber.current_date_label()
    assert "15 Aug 2026" in title0 and "1 / 20" in sub0

    scrubber.set_scroll_fraction(1.0, reveal=True)
    title1, sub1 = scrubber.current_date_label()
    assert "3 Nov 2025" in title1 and "20 / 20" in sub1

    scrubbed = []
    scrubber.scrub_requested.connect(scrubbed.append)
    ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(scrubber.width() - 10, scrubber.height() * 0.5),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    scrubber.mousePressEvent(ev)
    assert len(scrubbed) == 1 and 0.35 < scrubbed[0] < 0.65
    scrubber._vis_alpha = 1.0
    scrubber.repaint()
    print("  OK   GalleryTimelineScrubber adaptive year/month/day ticks, callout & scrubbing")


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
    print("Running Gallery Search Overlay & Timeline Scrubber test suite...")
    test_animated_controls_and_theme_tokens()
    test_gallery_search_overlay_facets_and_expansion()
    test_google_photos_timeline_scrubber()
    test_facet_counts_for_paths_private_connection()
    print("ALL GALLERY SEARCH OVERLAY & TIMELINE TESTS PASSED")
