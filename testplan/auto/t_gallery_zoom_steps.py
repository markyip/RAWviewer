#!/usr/bin/env python3
"""Gallery zoom steps must change the displayed thumbnail size.

Full rows are stretched to the width, so the slider only stops where another
number of photos fits; anywhere else it would move without any visible change.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)


def _pack(aspects, net_width, target, spacing=6):
    from rawviewer_ui.gallery_view import justified_row_geometry, justified_row_is_full

    rows, row = [], []
    for aspect in aspects:
        if justified_row_is_full(len(row), sum(row), aspect, net_width, target, spacing):
            rows.append((row, False))
            row = []
        row = row + [aspect]
    rows.append((row, True))
    return [
        (*justified_row_geometry(r, net_width, target, spacing, justify=not last), last, r)
        for r, last in rows
    ]


def _folders():
    import random

    rng = random.Random(3)
    return {
        "landscape": [1.5] * 300,
        "portrait": [2 / 3] * 300,
        "16:9": [16 / 9] * 300,
        "mixed": [rng.choice([1.5, 1.5, 1.5, 2 / 3]) for _ in range(300)],
        "phone": [rng.choice([4 / 3, 3 / 4, 16 / 9, 1.5, 2.4, 1.0]) for _ in range(300)],
        "panoramas": [rng.choice([1.5, 1.5, 4.0, 2 / 3]) for _ in range(300)],
    }


def test_each_zoom_step_enlarges_tiles_and_leaves_no_gaps() -> None:
    from rawviewer_ui import gallery_zoom as Z

    for name, aspects in _folders().items():
        shape = Z.typical_aspect(aspects)
        for viewport in (820, 1316, 2560):
            net = Z.gallery_net_width(viewport)
            previous = 0.0
            for value, _n in Z.gallery_zoom_stops(viewport):
                t = Z.gallery_zoom_t_from_slider(value)
                target = Z.gallery_row_height_for_zoom(t, viewport, shape)
                full = [row for row in _pack(aspects, net, target) if not row[3]]
                for row_h, widths, gaps, _last, shapes in full:
                    where = f"{name} {viewport}px stop {value}"
                    assert set(gaps) <= {6}, f"{where}: gaps {gaps}"
                    assert sum(widths) + sum(gaps) == net, where
                    for width, aspect in zip(widths, shapes):
                        assert abs(width - row_h * aspect) <= 1 + aspect, where
                mean = sum(row[0] for row in full) / len(full)
                assert mean > previous, f"{name} {viewport}px: stop {value} did not enlarge"
                previous = mean


def test_last_row_is_not_blown_up() -> None:
    row_h, widths, gaps, last, _shapes = _pack([1.5, 1.5], 1376, 220)[0]
    assert last and row_h == 220 and gaps == [6]
    assert sum(widths) + sum(gaps) < 1376
    # Nearly full: filled up. Too wide: shrunk to fit.
    for shapes in ([1.5, 1.5, 1.4], [7.0]):
        row = _pack(shapes, 1000, 220)[-1]
        assert sum(row[1]) + sum(row[2]) == 1000, row


def test_partial_rebuild_matches_a_full_build() -> None:
    from rawviewer_ui.gallery_view import JustifiedGallery

    shapes = {f"photo_{i}.jpg": a for i, a in enumerate(_folders()["phone"])}
    gallery = JustifiedGallery(list(shapes))
    gallery._get_viewport_width = lambda: 1316
    gallery._layout_aspect_for_path = lambda path, pixmap=None: shapes[path]
    gallery.build_gallery(force=True)
    rects = lambda: [tuple(i["rect"].getRect()) for i in gallery._gallery_layout_items]
    ran = 0
    for index in range(20, 300, 7):
        path = f"photo_{index}.jpg"
        shapes[path] = 1.5 if shapes[path] < 1 else 0.75
        start = gallery._partial_rebuild_start_image_index({path})
        ran += bool(gallery._rebuild_layout_from_image_index(start))
        partial = rects()
        gallery.build_gallery(force=True)
        assert ran and partial == rects(), f"{path}: partial layout differs"


def test_zoom_slider_moves_between_stops() -> None:
    from rawviewer_ui.widgets import GalleryZoomSlider

    slider = GalleryZoomSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(75)
    slider.set_stops([0, 40, 71, 95, 100])
    assert slider.value() == 75, "a saved zoom must stay until the slider is moved"
    slider.step_by(1)
    assert slider.value() == 95
    slider.step_by(-2)
    assert slider.value() == 40
    slider.step_by(9)
    assert slider.value() == 100
    slider.setValue(60)
    assert slider.value() == 71


def test_zoom_slider_emits_once_per_step() -> None:
    from rawviewer_ui.widgets import GalleryZoomSlider

    slider = GalleryZoomSlider(Qt.Orientation.Horizontal)
    slider.setRange(220, 380)
    slider.setValue(220)
    seen = []
    slider.valueChanged.connect(seen.append)
    slider.setValue(240)
    assert slider.value() == 240
    assert seen == [240], seen
    slider.setValue(241)
    assert slider.value() == 240
    assert seen == [240], seen


if __name__ == "__main__":
    test_each_zoom_step_enlarges_tiles_and_leaves_no_gaps()
    test_last_row_is_not_blown_up()
    test_partial_rebuild_matches_a_full_build()
    test_zoom_slider_moves_between_stops()
    test_zoom_slider_emits_once_per_step()
    print("gallery zoom steps: ok")
