"""Gallery zoom mapped to viewport width, not an absolute pixel row height.

The slider is a 0-100 relative zoom. At the current width it runs from many
small thumbnails per row to one that fills the row, so the ends of the slider
are useful on narrow and wide windows alike, and resizing the window keeps the
same relative size. An absolute range (it was 220-380px) covered only a few
column counts on a wide window and could not go small on a narrow one.

The slider stops where a whole number of typical photos fills the row. Rows are
stretched to the width (``justified_row_geometry``), so between two such sizes
the slider would move without the thumbnails changing.
"""

from __future__ import annotations

SLIDER_MIN = 0
SLIDER_MAX = 100
SLIDER_STEP = 5
SLIDER_DEFAULT = 75  # about 220px rows at LEGACY_REFERENCE_VIEWPORT

# Must match JustifiedGallery packing (left gutter; right is the scrollbar).
LAYOUT_LEFT_MARGIN = 24
MIN_SPACING = 6
MEAN_ASPECT = 1.5  # typical 3:2 landscape tile
MAX_TYPICAL_ASPECT = 2.4
MIN_TILE_WIDTH = 120
MIN_COLUMNS = 1
MAX_COLUMNS = 14
LEGACY_REFERENCE_VIEWPORT = 1400


def gallery_net_width(viewport_width: int) -> int:
    return max(1, int(viewport_width) - LAYOUT_LEFT_MARGIN)


def gallery_column_range(viewport_width: int) -> tuple[int, int]:
    """``(min_cols, max_cols)``: fewest tiles (max zoom) … most tiles (min zoom)."""
    net = gallery_net_width(viewport_width)
    max_cols = min(MAX_COLUMNS, max(MIN_COLUMNS, net // MIN_TILE_WIDTH))
    min_cols = MIN_COLUMNS
    if max_cols < min_cols:
        max_cols = min_cols
    return min_cols, max_cols


def gallery_zoom_t_from_slider(
    value: int, vmin: int = SLIDER_MIN, vmax: int = SLIDER_MAX
) -> float:
    span = max(1, int(vmax) - int(vmin))
    t = (int(value) - int(vmin)) / span
    return max(0.0, min(1.0, t))


def gallery_slider_from_zoom_t(
    t: float, vmin: int = SLIDER_MIN, vmax: int = SLIDER_MAX
) -> int:
    span = max(1, int(vmax) - int(vmin))
    value = int(vmin) + int(round(max(0.0, min(1.0, float(t))) * span))
    return max(int(vmin), min(int(vmax), value))


# Slider position of the last step before a single tile fills the row.
_TWO_COLUMNS_T = 1.0 - SLIDER_STEP / (SLIDER_MAX - SLIDER_MIN)


def gallery_zoom_stops(viewport_width: int) -> list[tuple[int, int]]:
    """``(slider value, tiles per row)`` for every size there is at this width."""
    _, max_cols = gallery_column_range(viewport_width)
    stops = [
        (gallery_slider_from_zoom_t(_TWO_COLUMNS_T * (max_cols - n) / max(1, max_cols - 2)), n)
        for n in range(max_cols, 1, -1)
    ]
    return stops + [(SLIDER_MAX, MIN_COLUMNS)]


def gallery_target_columns(t: float, viewport_width: int) -> int:
    """Typical photos per row for relative zoom ``t``: those of the nearest stop."""
    value = max(0.0, min(1.0, float(t))) * (SLIDER_MAX - SLIDER_MIN) + SLIDER_MIN
    return min(gallery_zoom_stops(viewport_width), key=lambda stop: abs(stop[0] - value))[1]


def typical_aspect(aspects) -> float:
    """The shape a zoom stop is measured in: the folder's own, if wider than 3:2.

    With 3:2 for 16:9 photos, two stops could round to the same number per row.
    Narrower photos have no such trouble, and would fill the screen too early.
    """
    known = sorted(aspects)
    middle = known[len(known) // 2] if known else MEAN_ASPECT
    return max(MEAN_ASPECT, min(MAX_TYPICAL_ASPECT, middle))


def gallery_row_height_for_zoom(
    t: float, viewport_width: int, aspect: float = MEAN_ASPECT
) -> int:
    """Row height at which ``gallery_target_columns`` tiles fit the width."""
    net = gallery_net_width(viewport_width)
    n = gallery_target_columns(t, viewport_width)
    return max(48, int((net - (n - 1) * MIN_SPACING) / (n * aspect) + 1e-9))


def gallery_zoom_t_from_legacy_row_height(
    row_height: int, viewport_width: int = LEGACY_REFERENCE_VIEWPORT
) -> float:
    """Best-effort invert of an old absolute row-height setting."""
    min_cols, max_cols = gallery_column_range(viewport_width)
    if max_cols <= 2:
        return gallery_zoom_t_from_slider(SLIDER_DEFAULT)
    net = gallery_net_width(viewport_width)
    h = max(1.0, float(row_height))
    n = (net + MIN_SPACING) / (MEAN_ASPECT * h + MIN_SPACING)
    n = max(2, min(max_cols, n))
    return max(0.0, min(1.0, (max_cols - n) / (max_cols - 2) * _TWO_COLUMNS_T))


def load_gallery_zoom_slider_value(settings) -> int:
    """Slider 0–100 from settings; migrates legacy ``gallery_row_height``."""
    if settings is None:
        return SLIDER_DEFAULT
    try:
        contains = getattr(settings, "contains", None)
        if callable(contains) and contains("gallery_zoom"):
            raw = settings.value("gallery_zoom", SLIDER_DEFAULT)
            return max(SLIDER_MIN, min(SLIDER_MAX, int(float(raw))))
        raw = settings.value("gallery_row_height", None)
        if raw is not None and str(raw).strip() != "":
            t = gallery_zoom_t_from_legacy_row_height(int(float(raw)))
            return gallery_slider_from_zoom_t(t)
    except (TypeError, ValueError):
        pass
    return SLIDER_DEFAULT
