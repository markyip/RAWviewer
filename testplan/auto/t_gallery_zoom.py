#!/usr/bin/env python3
"""The gallery zoom slider is relative to the window width.

At any width it runs from many small thumbnails to one that fills the row, and
every step changes the thumbnail size. Uses the gallery's own row packing.
"""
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


class _FakeSettings:
    def __init__(self, values):
        self._values = dict(values)

    def contains(self, key):
        return key in self._values

    def value(self, key, default=None):
        return self._values.get(key, default)


def main() -> int:
    from rawviewer_ui import gallery_zoom as Z
    from rawviewer_ui.gallery_view import justified_row_is_full

    def height(slider, width):
        return Z.gallery_row_height_for_zoom(Z.gallery_zoom_t_from_slider(slider), width)

    def columns(slider, width):
        n = 1
        while not justified_row_is_full(
            n, 1.5 * n, 1.5, Z.gallery_net_width(width), height(slider, width), Z.MIN_SPACING
        ):
            n += 1
        return n

    for width in (700, 1100, 1400, 1600, 2400, 3800):
        steps = [value for value, _n in Z.gallery_zoom_stops(width)]
        heights = [height(s, width) for s in steps]
        cols = [columns(s, width) for s in steps]
        check(
            f"{width}px: every step makes thumbnails larger",
            all(b > a for a, b in zip(heights, heights[1:])),
            str(heights),
        )
        check(
            f"{width}px: runs from the most columns to one",
            cols[0] == Z.gallery_column_range(width)[1] and cols[-1] == 1,
            str(cols),
        )
        check(f"{width}px: only the last step is a single column", cols[-2] == 2, str(cols))
        fill = heights[-1] * 1.5 / Z.gallery_net_width(width)
        check(f"{width}px: the largest thumbnail fills the row", 0.98 < fill <= 1.0, f"{fill:.3f}")

    check("tiny widths do not fail", height(50, 0) > 0 and height(100, 200) > 0)
    check(
        "the default matches the previous 220px at a typical width",
        abs(height(Z.SLIDER_DEFAULT, Z.LEGACY_REFERENCE_VIEWPORT) - 220) <= 20,
        str(height(Z.SLIDER_DEFAULT, Z.LEGACY_REFERENCE_VIEWPORT)),
    )

    # Resizing right after a zoom must still relayout for the new width.
    from PyQt6.QtWidgets import QApplication

    from rawviewer_ui.gallery_view import JustifiedGallery

    app = QApplication.instance() or QApplication([])
    gallery = JustifiedGallery([f"photo_{i}.jpg" for i in range(40)])
    view = {"width": 1400}
    gallery._get_viewport_width = lambda: view["width"]
    gallery.apply_gallery_zoom(75)
    gallery.end_zoom_session()
    before = gallery.TARGET_ROW_HEIGHT
    view["width"] = 3000
    gallery._gallery_entry_coalesce_until = 0.0
    gallery._schedule_viewport_width_rebuild(debounce_ms=0)
    gallery.build_gallery()  # what the resize timer runs
    check(
        "resizing right after a zoom rescales the thumbnails",
        before == height(75, 1400) and gallery.TARGET_ROW_HEIGHT == height(75, 3000),
        f"{before} -> {gallery.TARGET_ROW_HEIGHT}",
    )
    _ = app

    load = Z.load_gallery_zoom_slider_value
    check("saved zoom is used", load(_FakeSettings({"gallery_zoom": 70})) == 70)
    check("a damaged value falls back", load(_FakeSettings({"gallery_zoom": "x"})) == Z.SLIDER_DEFAULT)
    check("nothing saved gives the default", load(_FakeSettings({})) == Z.SLIDER_DEFAULT)
    for old in (220, 300, 380):
        new = height(load(_FakeSettings({"gallery_row_height": old})), Z.LEGACY_REFERENCE_VIEWPORT)
        sizes = [height(v, Z.LEGACY_REFERENCE_VIEWPORT)
                 for v, _n in Z.gallery_zoom_stops(Z.LEGACY_REFERENCE_VIEWPORT)]
        nearest = min(sizes, key=lambda h: max(h / old, old / h))
        check(f"an old {old}px setting opens at the nearest size", new == nearest, str(new))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
