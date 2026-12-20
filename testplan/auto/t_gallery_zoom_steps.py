#!/usr/bin/env python3
"""Gallery zoom steps must change the displayed thumbnail size.

Justified rows used to rescale to the viewport, so the zoom slider could move
several 20px steps before a column dropped and the tiles actually changed size.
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
    from rawviewer_ui.gallery_view import justified_row_geometry, justified_row_overflows

    rows = []
    row = []
    for aspect in aspects:
        trial = row + [aspect]
        if row and justified_row_overflows(trial, net_width, target, spacing):
            rows.append((list(row), False))
            row = []
        row.append(aspect)
    if row:
        rows.append((list(row), True))
    placed = []
    for aspects_in_row, is_last in rows:
        row_h, widths, gaps = justified_row_geometry(
            aspects_in_row, net_width, target, spacing, justify=not is_last
        )
        placed.append((row_h, widths, gaps, is_last))
    return placed


def test_each_zoom_step_changes_tile_height() -> None:
    aspects = [1.5] * 24
    net_width = 1376
    previous = None
    for target in range(220, 381, 20):
        rows = _pack(aspects, net_width, target)
        full = [row for row in rows if not row[3]]
        assert full, f"expected a full row at target {target}"
        row_h = full[0][0]
        assert row_h == target, f"target {target} displayed height {row_h}"
        if previous is not None:
            assert row_h > previous, (
                f"zoom step to {target} did not grow tiles ({previous} -> {row_h})"
            )
        previous = row_h


def test_full_rows_stay_edge_aligned() -> None:
    rows = _pack([1.5, 0.75, 1.33, 1.0, 1.5, 1.5, 0.8, 1.2] * 3, 1200, 260)
    full = [row for row in rows if not row[3]]
    assert full
    for row_h, widths, gaps, _is_last in full:
        span = sum(widths) + sum(gaps)
        assert span == 1200, f"full row spans {span}, height {row_h}"
        assert row_h == 260


def test_last_row_keeps_natural_spacing() -> None:
    rows = _pack([1.5, 1.5], 1376, 220)
    assert len(rows) == 1 and rows[0][3]
    _row_h, widths, gaps, _is_last = rows[0]
    assert gaps == [6]
    assert sum(widths) + sum(gaps) < 1376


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
    test_each_zoom_step_changes_tile_height()
    test_full_rows_stay_edge_aligned()
    test_last_row_keeps_natural_spacing()
    test_zoom_slider_emits_once_per_step()
    print("gallery zoom steps: ok")
