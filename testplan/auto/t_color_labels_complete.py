"""End-to-end tests for completed Color Labels (xmp:Label):

1. Single-view bottom-bar color dots highlight active color & mute inactive dots.
2. ImageCache get_multiple(..., fast_mode=True) preserves color_label & keywords.
3. SemanticSearchIndex supports color:<name>, color:red,green, color:any, color:none,
   has:color, no:color, and label:<color>.
4. GallerySearchOverlay renders dynamic COLOR LABELS section with colored dots,
   toggles color_label_toggled signal, and clears cleanly.
5. FilmStripBar positions and updates color label badges on cells.
"""

from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from PyQt6.QtWidgets import QApplication, QPushButton


_APP = None


def _ensure_app():
    global _APP
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    _APP = app
    return app


def test_fast_mode_exif_cache_preserves_color_and_keywords():
    from image_cache import PersistentEXIFCache

    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = os.path.join(tmp, "exif-cache")
        photo = os.path.join(tmp, "IMG_001.jpg")
        with open(photo, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0dummy-jpeg-bytes")

        cache = PersistentEXIFCache(cache_dir)
        try:
            cache.put(
                photo,
                {
                    "orientation": 1,
                    "camera_make": "Sony",
                    "camera_model": "A7IV",
                    "capture_time": "2026:01:15 10:00:00",
                    "original_width": 6000,
                    "original_height": 4000,
                    "rating": 4,
                    "color_label": "Green",
                    "keywords": ["street", "tokyo"],
                    "exif_data": {},
                },
                commit=True,
            )
            got = cache.get_multiple([photo], fast_mode=True)
            row = got.get(photo)
            assert row is not None, "Expected cached row in fast_mode=True"
            assert row.get("color_label") == "Green", f"Expected Green, got {row.get('color_label')!r}"
            assert row.get("keywords") == ["street", "tokyo"], f"Got {row.get('keywords')!r}"
            assert row.get("rating") == 4
        finally:
            # Windows keeps the SQLite file locked until the connection closes,
            # so TemporaryDirectory cleanup fails with WinError 32 if this is skipped.
            cache.close()


def test_semantic_search_color_filters():
    from semantic_search import SemanticImageIndex

    with tempfile.TemporaryDirectory() as tmp:
        p_red = os.path.join(tmp, "red.jpg")
        p_green = os.path.join(tmp, "green.jpg")
        p_none = os.path.join(tmp, "none.jpg")
        for p in (p_red, p_green, p_none):
            with open(p, "wb") as f:
                f.write(b"x")

        idx = SemanticImageIndex(db_path=os.path.join(tmp, "sem.db"))
        fake_rows = [
            {
                "file_path": p_red,
                "file_name": "red.jpg",
                "capture_time": "2026:01:01 12:00:00",
                "camera_model": "Sony A7",
                "lens_model": "50mm",
                "iso": 100,
                "width": 1000,
                "height": 800,
                "gps_lat": None,
                "gps_lon": None,
                "city": "",
                "landmark": "",
                "admin1": "",
                "country": "",
                "country_code": "",
                "face_count": 0,
                "color_label": "Red",
            },
            {
                "file_path": p_green,
                "file_name": "green.jpg",
                "capture_time": "2026:01:02 12:00:00",
                "camera_model": "Sony A7",
                "lens_model": "50mm",
                "iso": 100,
                "width": 1000,
                "height": 800,
                "gps_lat": None,
                "gps_lon": None,
                "city": "",
                "landmark": "",
                "admin1": "",
                "country": "",
                "country_code": "",
                "face_count": 0,
                "color_label": "Green",
            },
            {
                "file_path": p_none,
                "file_name": "none.jpg",
                "capture_time": "2026:01:03 12:00:00",
                "camera_model": "Sony A7",
                "lens_model": "50mm",
                "iso": 100,
                "width": 1000,
                "height": 800,
                "gps_lat": None,
                "gps_lon": None,
                "city": "",
                "landmark": "",
                "admin1": "",
                "country": "",
                "country_code": "",
                "face_count": 0,
                "color_label": "",
            },
        ]
        idx._metadata_rows_for_search = lambda paths, needs_face=False: fake_rows

        all_p = [p_red, p_green, p_none]

        hits, rem = idx.search_metadata_text("color:red", all_p)
        assert [h.file_path for h in hits] == [p_red], f"color:red -> {hits}"
        assert rem == ""

        hits, _ = idx.search_metadata_text("color:red,green", all_p)
        assert {h.file_path for h in hits} == {p_red, p_green}

        hits, _ = idx.search_metadata_text("has:color", all_p)
        assert {h.file_path for h in hits} == {p_red, p_green}

        hits, _ = idx.search_metadata_text("no:color", all_p)
        assert [h.file_path for h in hits] == [p_none]

        hits, _ = idx.search_metadata_text("color:none", all_p)
        assert [h.file_path for h in hits] == [p_none]

        hits, _ = idx.search_metadata_text("label:green", all_p)
        assert [h.file_path for h in hits] == [p_green]

        idx.close()


def test_gallery_search_overlay_color_facets():
    _ensure_app()
    from rawviewer_ui.gallery_search_overlay import GallerySearchOverlay

    ov = GallerySearchOverlay()
    assert ov._colors_section.isHidden(), "Colors section should hide when folder has no color labels"

    events = []
    ov.color_label_toggled.connect(lambda c, on: events.append((c, on)))

    ov.set_color_labels([("Red", 3), ("Green", 1)])
    assert not ov._colors_section.isHidden(), "Colors section should show when color labels exist"
    assert set(ov._color_chips.keys()) == {"Red", "Green"}
    assert ov._color_chips["Red"]._dot_rgb == (220, 64, 64)

    ov._color_chips["Red"].setChecked(True)
    assert events[-1] == ("Red", True)
    assert ov._active_color_label == "Red"
    assert not ov._active_chip_btn.isHidden()

    # Switching to Green unchecks Red
    ov._color_chips["Green"].setChecked(True)
    assert ov._active_color_label == "Green"
    assert not ov._color_chips["Red"].isChecked()

    ov.clear_facet_selections(emit=False)
    assert ov._active_color_label is None
    assert not ov._color_chips["Green"].isChecked()

    ov.set_color_labels([])
    assert ov._colors_section.isHidden()


def test_single_view_color_dot_display_sync():
    _ensure_app()
    import main as main_mod
    from xmp_catalog import COLOR_LABELS

    class _Host:
        def _ui_tip(self, widget, english: str) -> None:
            widget.setToolTip(english or "")

    host = _Host()
    host._color_label_buttons = []
    for name in COLOR_LABELS:
        btn = QPushButton()
        btn._color_label_name = name
        btn._color_label_shortcut = "6" if name == "Red" else ""
        host._color_label_buttons.append(btn)

    main_mod.RAWImageViewer._set_color_label_display(host, "")
    assert all(not b.property("color_label_active") for b in host._color_label_buttons)

    main_mod.RAWImageViewer._set_color_label_display(host, "Red")
    red_btn = host._color_label_buttons[0]
    yellow_btn = host._color_label_buttons[1]
    assert red_btn.property("color_label_active") is True
    assert yellow_btn.property("color_label_active") is False
    assert "active" in red_btn.toolTip().lower()
    assert "rgb(220,64,64)" in red_btn.styleSheet()
    assert "rgba(220,180,40,72)" in yellow_btn.styleSheet()

    main_mod.RAWImageViewer._set_color_label_display(host, "")
    assert red_btn.property("color_label_active") is False


def test_filmstrip_color_label_badge():
    _ensure_app()
    from rawviewer_ui.filmstrip_view import FilmStripBar, FilmstripCell

    bar = FilmStripBar()
    cell = FilmstripCell()
    cell.resize(100, 78)
    bar._set_cell_color_label(cell, "Blue")
    badge = getattr(cell, "_color_label_badge", None)
    assert badge is not None and not badge.isHidden()
    assert "rgb(64,128,220)" in badge.styleSheet()

    bar._set_cell_color_label(cell, "")
    assert badge.isHidden()


if __name__ == "__main__":
    test_fast_mode_exif_cache_preserves_color_and_keywords()
    test_semantic_search_color_filters()
    test_gallery_search_overlay_color_facets()
    test_single_view_color_dot_display_sync()
    test_filmstrip_color_label_badge()
    print("ALL COLOR LABEL TESTS PASSED")
