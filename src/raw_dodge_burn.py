"""
Dodge & burn: local exposure brush with edge-aware mask snapping.

Design:
    - The mask is a single-channel float32 array at the edit base's working
      resolution (half-res live-preview base or full-res export base),
      range roughly [-1.5, +1.5]: positive = dodge (brighten), negative =
      burn (darken), accumulated additively per stroke and clipped.
    - Painting stamps a soft (gaussian-falloff) circular brush at the
      cursor position, scaled by trackpad/tablet pressure, directly into
      the mask -- cheap, O(brush area) per point, not O(image).
    - Edge-assisted painting (default on): each stamp is gated by a seed
      flood-fill within a luma tolerance (connected component), so a hard
      subject boundary blocks paint from bleeding onto a neighbor mid-drag
      even when both sides share a similar tone. Soft luma similarity and a
      small gaussian soften the region mask; release-time guided-filter
      edge-snap still tidies the stroke onto real luminance edges.
    - On stroke release the touched region is edge-snapped: a guided
      filter (existing raw_chroma_denoise.apply_guided_filter, reused
      as-is) using the base image's luminance as the guide pulls the
      mask's soft edges onto real image edges (a hand-painted circle over
      a sky/foreground boundary ends up following the boundary, not the
      brush's geometric edge). This is the final tidy-up pass.
    - Applied as a per-pixel exposure multiplier: 2**(mask * stops), where
      stops (typically 1.5-2.0) is the panel's Dodge/Burn Strength slider
      -- consistent with how Exposure2012 is applied elsewhere in the
      scene-linear pipeline (raw_edit_pipeline.process_linear_edit_buffer).
    - Persisted in the XMP sidecar as a base64 PNG blob (see
      serialize_mask/deserialize_mask) -- there is no Lightroom-compatible
      local-adjustment schema to target, so this is a RAWviewer-private
      custom element, additive to the existing crs: attributes.
"""

from __future__ import annotations

import base64
import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

MASK_KEY = "_dodge_burn_mask_v1"
MASK_OBJ_KEY = "_dodge_burn_mask_obj"  # live DodgeBurnMask; never write to XMP
STRENGTH_KEY = "DodgeBurnStrength"
DEFAULT_STRENGTH = 1.75  # stops at mask value +/-1.0
MASK_CLIP = 1.5

# Brush edge softness, 0..1 (the UI's Feather 0..100). Session-level tool state
# like Size and Flow, deliberately NOT an adjustment key: it describes the
# brush, not the photo, so it is no more part of an edit than which hand you
# hold the pen in. Lightroom treats brush feather the same way.
#
# 0.70 rather than the 1.0 this was fixed at: at 1.0 only 4.2% of the brush
# disc reaches 0.9 strength and the disc averages 0.298, so a stamp lays down
# under a third of its nominal strength and solid coverage needs scrubbing.
# 0.70 puts ~16% above 0.9 and averages 0.418 -- still visibly soft-edged, but
# a stroke covers roughly what the cursor ring says it will. Already-saved
# masks are stored as alpha and are unaffected.
DEFAULT_BRUSH_FEATHER = 0.70


def mask_stage_fingerprint(mask: "DodgeBurnMask") -> str:
    """Cheap stage-cache key: shape + mutation version (no PNG encode)."""
    h, w = mask.data.shape[:2]
    return f"mem:{int(h)}x{int(w)}:v{int(mask.version)}"


def resolve_mask_from_adj(adj: dict | None) -> Optional["DodgeBurnMask"]:
    """Prefer live mask object; fall back to XMP/base64 serial (not mem: fingerprints)."""
    if not adj:
        return None
    obj = adj.get(MASK_OBJ_KEY)
    if isinstance(obj, DodgeBurnMask):
        return obj
    serial = str(adj.get(MASK_KEY, "") or "")
    if not serial or serial.startswith("mem:"):
        return None
    return _deserialize_mask_cached(serial)


@dataclass
class DodgeBurnMask:
    """A dodge/burn mask at a fixed working resolution.

    ``version`` bumps on every in-place mutation (stamp_brush,
    edge_snap_region) and gates the caches below: apply_dodge_burn() runs
    on EVERY editor render tick (every slider drag, not just brush
    strokes), but the mask itself only changes during active painting --
    without these caches, an unchanged mask still paid a full is_empty
    scan + resize + gain recompute on every unrelated slider tick,
    measured at ~56ms on a 2200x3300 half-res base (over half the 80ms
    preview throttle window). Cache fields are excluded from dataclass
    __eq__/repr (they're derived, not identity).
    """

    data: np.ndarray  # float32, (H, W), range [-MASK_CLIP, MASK_CLIP]
    version: int = field(default=0, compare=False, repr=False)
    _empty_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _gain_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _gain_lock: threading.Lock = field(
        default_factory=threading.Lock, compare=False, repr=False
    )

    @classmethod
    def empty(cls, height: int, width: int) -> "DodgeBurnMask":
        return cls(np.zeros((height, width), dtype=np.float32))

    def touch(self) -> None:
        """Call after any in-place mutation of ``data`` to invalidate caches."""
        self.version += 1

    @property
    def is_empty(self) -> bool:
        cached = self._empty_cache
        if cached is not None and cached[0] == self.version:
            return cached[1]
        result = not np.any(np.abs(self.data) > 1e-4)
        self._empty_cache = (self.version, result)
        return result


def _sample_luma(luminance: np.ndarray, cx: float, cy: float) -> float:
    """Nearest-pixel luminance at (cx, cy), clamped to bounds."""
    h, w = luminance.shape[:2]
    x = int(np.clip(round(cx), 0, w - 1))
    y = int(np.clip(round(cy), 0, h - 1))
    return float(luminance[y, x])


# Flood-fill cost is O(brush area). Above this patch side length, run the gate
# at reduced resolution and upsample — large brushes stay interactive without
# changing the hard-boundary contract on typical portrait/product edges.
_EDGE_ASSIST_MAX_DIM = 160

# Median |Laplacian| of white noise with sigma 1: the MAD factor times the
# gain of cv2's ksize=3 kernel. Leaving the gain out overstates noise ninefold.
_LAPLACIAN_NOISE_GAIN = 0.6745 * 8.944


def build_edge_guides(
    linear_rgb: np.ndarray, exposure_ev: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """(luma, colour) guides for the brush, from scene-linear RGB.

    Values are gamma-encoded after the photo's Exposure, so a step in the
    shadows counts for as much as it looks. In linear light a dark subject on a
    slightly lighter one is a difference of 0.02, far inside any tolerance that
    works in the midtones, and paint went straight across.
    """
    import cv2

    rgb = np.maximum(linear_rgb[..., :3], 0.0).astype(np.float32, copy=False)
    if exposure_ev:
        rgb = rgb * np.float32(2.0 ** float(exposure_ev))

    def encode(plane: np.ndarray) -> np.ndarray:
        # The small offset keeps near-black noise from being stretched.
        return cv2.pow(plane + 0.002, 1.0 / 2.2) - np.float32(0.0593)

    luma = encode(rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
    r, g, b = (encode(p) for p in cv2.split(np.ascontiguousarray(rgb)))
    return luma, cv2.merge([r - g, b - (r + g) * 0.5])


def _edge_assist_gate(
    luminance: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    cx: float,
    cy: float,
    *,
    luma_tol: float = 0.10,
    chroma: Optional[np.ndarray] = None,
    depth: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Per-pixel [0,1] weight: keep paint on the subject under the brush tip.

    ``luminance`` and ``chroma`` are the guides from ``build_edge_guides``.
    The region is grown from the tip through pixels of similar brightness and
    colour, and never across a sharp step, so a neighbour that happens to share
    the subject's tone still gets no paint.

    ``depth`` (nearness, same size) is a second opinion, see ``_depth_gate``.

    Large patches are shrunk first, so cost stays bounded.
    """
    h = int(y1) - int(y0)
    w = int(x1) - int(x0)
    if h <= 0 or w <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    if h < 3 or w < 3:
        return np.ones((h, w), dtype=np.float32)  # too small to hold an edge
    import cv2

    luma = luminance[y0:y1, x0:x1].astype(np.float32, copy=False)
    colour = None
    if chroma is not None and chroma.shape[:2] == luminance.shape[:2]:
        colour = chroma[y0:y1, x0:x1].astype(np.float32, copy=False)
    tip_x = float(cx) - x0
    tip_y = float(cy) - y0

    scale = float(_EDGE_ASSIST_MAX_DIM) / float(max(h, w))
    if scale >= 1.0:
        gate = _edge_assist_gate_core(luma, colour, tip_x, tip_y, luma_tol)
        return _depth_gate(gate, depth, luminance.shape, y0, x0, y1, x1, tip_x, tip_y)
    sh = max(3, int(round(h * scale)))
    sw = max(3, int(round(w * scale)))
    small = _edge_assist_gate_core(
        cv2.resize(luma, (sw, sh), interpolation=cv2.INTER_AREA),
        None
        if colour is None
        else cv2.resize(colour, (sw, sh), interpolation=cv2.INTER_AREA),
        (tip_x + 0.5) * sw / w - 0.5,
        (tip_y + 0.5) * sh / h - 0.5,
        luma_tol,
    )
    gate = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return _depth_gate(gate, depth, luminance.shape, y0, x0, y1, x1, tip_x, tip_y)


# A depth map is a few hundred pixels wide whatever the photo's size, and its
# outlines can sit a couple of its own pixels away from the real ones.
_DEPTH_MAP_LONGEST = 768.0
_DEPTH_SLACK_PX = 2.0
_DEPTH_STEP = 0.14


def _depth_gate(
    gate: np.ndarray,
    depth: Optional[np.ndarray],
    full_shape: tuple,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    tip_x: float,
    tip_y: float,
) -> np.ndarray:
    """Take paint off things that are clearly at another distance.

    This settles what the picture cannot: two things of one tone, or an edge
    blurred away. The picture still draws the outline. Nothing is refused close
    to a jump in depth, because the map is too coarse to say where that jump is.
    """
    if depth is None or depth.shape[:2] != tuple(full_shape[:2]):
        return gate
    import cv2

    h, w = gate.shape
    patch = depth[y0:y1, x0:x1]
    slack = _DEPTH_SLACK_PX * max(full_shape[:2]) / _DEPTH_MAP_LONGEST
    scale = min(1.0, float(_EDGE_ASSIST_MAX_DIM) / max(h, w))
    if scale < 1.0:
        size = (max(3, round(w * scale)), max(3, round(h * scale)))
        patch = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
    ph, pw = patch.shape
    tx = int(np.clip(round(tip_x * pw / w), 0, pw - 1))
    ty = int(np.clip(round(tip_y * ph / h), 0, ph - 1))
    reach = max(1, int(round(slack * scale)))

    around = patch[
        max(0, ty - 2 * reach) : ty + 2 * reach + 1,
        max(0, tx - 2 * reach) : tx + 2 * reach + 1,
    ]
    tip = float(patch[ty, tx])
    beside_jump = False
    low, high = float(around.min()), float(around.max())
    if high - low > _DEPTH_STEP:
        # The tip is beside a jump, where the map blends the two sides.
        place = (tip - low) / (high - low)
        if 0.25 < place < 0.75:
            return gate  # cannot tell which side it is on
        tip = high if place >= 0.75 else low
        slope = 0.0
        beside_jump = True
    else:
        # Ground or a wall running away from the camera changes steadily.
        slope = (high - low) / max(1.0, 2.0 * np.hypot(*around.shape))
    yy, xx = np.ogrid[0:ph, 0:pw]
    away = np.sqrt(((yy - ty) ** 2 + (xx - tx) ** 2).astype(np.float32))
    other = (np.abs(patch - tip) > _DEPTH_STEP + 3.0 * slope * away).astype(np.uint8)
    if not other.any():
        return gate
    side = 2 * reach + 1
    other = cv2.erode(other, np.ones((side, side), np.uint8), borderValue=1)
    allowed = 1.0 - cv2.GaussianBlur(other.astype(np.float32), (0, 0), max(0.8, 0.4 * reach))
    if scale < 1.0:
        allowed = cv2.resize(allowed, (w, h), interpolation=cv2.INTER_LINEAR)
    kept = gate * allowed
    if beside_jump and float(kept.sum()) < 0.25 * float(gate.sum()):
        # The picture found a clear outline here and the map puts it on the
        # wrong side of the tip. Believe the picture.
        return gate
    return kept


def _edge_assist_gate_core(
    luma: np.ndarray,
    colour: Optional[np.ndarray],
    tip_x: float,
    tip_y: float,
    luma_tol: float,
) -> np.ndarray:
    """Gate for one patch; ``tip_x``/``tip_y`` are in patch pixels."""
    import cv2

    h, w = luma.shape
    sx = int(np.clip(round(tip_x), 0, w - 1))
    sy = int(np.clip(round(tip_y), 0, h - 1))

    def noise_of(plane):
        def sigma(p):
            lap = cv2.Laplacian(p, cv2.CV_32F, ksize=3)
            return float(np.median(np.abs(lap))) / _LAPLACIAN_NOISE_GAIN

        # At full size a photo's grain is several pixels wide and hardly shows
        # in a 3px kernel; it does at half scale, where fine grain has halved.
        half = cv2.resize(plane, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return max(sigma(plane), 1.6 * sigma(half))

    def spread_of(plane):
        lo, hi = np.percentile(plane[::3, ::3], (10, 90))
        return float(hi - lo)

    def slope_of(plane):
        return cv2.magnitude(
            cv2.Sobel(plane, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(plane, cv2.CV_32F, 0, 1, ksize=3),
        )

    planes = [luma] if colour is None else [luma, *cv2.split(colour)]
    noise = [noise_of(p) for p in planes]
    if max(noise) > 0.006:
        # Grain breaks the region into speckles. A bilateral filter takes the
        # grain out and leaves the edges where they are.
        merged = luma if colour is None else cv2.merge(planes)
        merged = cv2.bilateralFilter(merged, 9, max(0.03, 3.0 * sum(noise)), 2.5)
        planes = list(cv2.split(merged))
        noise = [noise_of(p) for p in planes]

    # Texture around the tip (hair, leaves, cloth) widens the tolerance.
    # Measured against a blurred copy: a plain spread would also count a second
    # subject beside the tip as texture, and let paint across to it.
    reach = max(3, min(h, w) // 4)
    near = np.s_[max(0, sy - reach) : sy + reach + 1, max(0, sx - reach) : sx + reach + 1]

    def texture_of(plane):
        part = plane[near]
        return 1.4826 * float(np.median(np.abs(part - cv2.GaussianBlur(part, (0, 0), 8))))

    seed = [
        float(np.median(p[max(0, sy - 2) : sy + 3, max(0, sx - 2) : sx + 3]))
        for p in planes
    ]
    span = max(0.08, spread_of(planes[0]))
    # Low-contrast subjects (skin, haze) get a little more room.
    base_tol = 0.8 * float(luma_tol) * (1.0 + 0.45 * max(0.0, 1.0 - span / 0.18))
    tol = max(
        base_tol,
        min(0.45 * span, 0.20),
        3.0 * noise[0],
        min(4.0 * texture_of(planes[0]), 0.30),
    )
    # 1.0 is the furthest a pixel may be from the tip and still be the subject.
    distance = np.abs(planes[0] - seed[0]) / tol

    slope = slope_of(planes[0])
    slope_tol = max(
        min(0.5 * span, 0.22),
        0.05 + 6.0 * noise[0],
        3.0 * float(np.median(slope[near])),
    )
    step = slope / slope_tol
    if colour is not None:
        c_span = max(0.04, spread_of(planes[1]), spread_of(planes[2]))
        c_noise = max(noise[1:])
        c_tol = max(
            0.06,
            min(0.5 * c_span, 0.15),
            3.5 * c_noise,
            min(4.0 * max(texture_of(planes[1]), texture_of(planes[2])), 0.18),
        )
        distance = np.maximum(
            distance, cv2.magnitude(planes[1] - seed[1], planes[2] - seed[2]) / c_tol
        )
        c_slope_tol = max(min(0.6 * c_span, 0.25), 0.08 + 6.0 * c_noise, slope_tol)
        step = np.maximum(
            step, np.maximum(slope_of(planes[1]), slope_of(planes[2])) / c_slope_tol
        )

    similar = (distance <= 1.0).astype(np.uint8)
    open_px = similar & (step <= 1.0).astype(np.uint8)

    def grow(passable, search):
        """4-connected region from the tip, or from the nearest open pixel."""
        y, x = sy, sx
        if not passable[y, x]:
            top, left = max(0, y - search), max(0, x - search)
            ys, xs = np.nonzero(passable[top : y + search + 1, left : x + search + 1])
            if not ys.size:
                return None
            best = int(np.argmin((ys + top - y) ** 2 + (xs + left - x) ** 2))
            y, x = int(ys[best]) + top, int(xs[best]) + left
        blocked = np.ones((h + 2, w + 2), dtype=np.uint8)
        blocked[1:-1, 1:-1] = 1 - passable
        cv2.floodFill(
            np.zeros((h, w), dtype=np.uint8), blocked, (x, y), 0, 0, 0,
            4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY,
        )
        return (blocked[1:-1, 1:-1] == 255).astype(np.uint8)

    # Grow through a slightly narrowed copy first, so paint cannot slip through
    # a gap of a few pixels in an outline; then give the rim back.
    square = np.ones((3, 3), dtype=np.uint8)
    region = grow(cv2.erode(open_px, square, borderValue=1), 4)
    if region is not None and int(region.sum()) >= 9:
        region = cv2.dilate(region, square) & open_px
    else:
        region = grow(open_px, max(3, min(h, w) // 6))
        if region is None:
            region = np.zeros((h, w), dtype=np.uint8)
    # The brush never goes completely dead under the tip.
    region[sy, sx] = 1
    # The step test also blocks the subject's own last pixel before the edge.
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    region |= cv2.dilate(region, cross) & similar

    # Fill specks left by grain. Something small but clearly different, such as
    # a catchlight or a white dot, stays out.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - region, connectivity=4)
    area = stats[:, cv2.CC_STAT_AREA]
    distinct = np.bincount(labels[distance > 1.6], minlength=count)
    longest = max(h, w)
    speck = (area <= 3) | ((area <= (0.08 * longest) ** 2) & (distinct < 2))
    speck[0] = False
    filled = speck[labels]
    region |= filled.astype(np.uint8)

    gate = np.clip((cv2.blur(region.astype(np.float32), (3, 3)) - 0.4) / 0.4, 0.0, 1.0)
    # Where the subject drifts away gradually there is no edge to stop at, so
    # fade out over the last fifth of the tolerance. Rim pixels take the value
    # of their neighbour inside: at a real edge that keeps the rim crisp.
    fade = np.clip((1.0 - cv2.blur(np.minimum(distance, 2.0), (3, 3))) / 0.2, 0.0, 1.0)
    fade[filled] = 1.0
    inside = cv2.erode(region, square, borderValue=1)
    from_inside = cv2.dilate(fade * inside, square)
    has_inside = cv2.dilate(inside, square) > 0
    rim = (inside == 0) & has_inside
    fade[rim] = from_inside[rim]
    fade[~has_inside] = 1.0
    return (gate * fade).astype(np.float32)


def circular_brush_falloff(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    cx: float,
    cy: float,
    radius: float,
    feather: float = DEFAULT_BRUSH_FEATHER,
) -> np.ndarray:
    """Soft circular brush kernel on ``[y0:y1, x0:x1]`` (peak 1 at center).

    Two-radius profile, as every brush-based editor uses: full strength out to
    ``(1 - feather) * radius``, then a raised-cosine (Hann) fall to zero at
    ``radius``. Hard-clips outside ``radius`` so the axis-aligned stamp bbox
    corners stay empty (avoids rectangular live blits).

    ``feather`` is 0..1 (the UI's 0..100). 1.0 is the single-radius Hann this
    used to be fixed at, which put only 4.2% of the disc above 0.9 strength and
    averaged 0.298 across it -- so a stamp deposited under a third of its
    nominal strength and no setting could produce a crisp edge. 0.0 is a hard
    circle. The default sits between, where a stroke covers what it looks like
    it covers.
    """
    r = max(1.0, float(radius))
    fe = max(0.0, min(1.0, float(feather)))
    try:
        from rust_mask_kernels import brush_falloff

        inner0 = r * (1.0 - fe)
        fast = brush_falloff(
            y0, y1, x0, x1, cx, cy, r, inner0, max(1e-6, r - inner0), fe <= 1e-4
        )
        if fast is not None:
            return fast
    except Exception:
        pass
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist = np.sqrt((xx - float(cx)) ** 2 + (yy - float(cy)) ** 2)

    inner = r * (1.0 - fe)
    if fe <= 1e-4:
        # Hard edge: no transition band to interpolate across.
        falloff = (dist <= r).astype(np.float32)
        return falloff
    t = np.clip((dist - inner) / max(1e-6, r - inner), 0.0, 1.0)
    # Hann window over the transition band: 1 at the core, 0 at the edge,
    # continuous first derivative so repeated stamps do not band.
    falloff = (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
    falloff[dist > r] = 0.0
    return falloff


def stamp_brush(
    mask: DodgeBurnMask,
    cx: float,
    cy: float,
    radius: float,
    strength: float,
    dodge: bool,
    *,
    luminance: Optional[np.ndarray] = None,
    chroma: Optional[np.ndarray] = None,
    edge_assist: bool = True,
    luma_tol: float = 0.10,
    stroke_baseline: Optional[np.ndarray] = None,
    max_stroke_delta: Optional[float] = None,
    feather: float = DEFAULT_BRUSH_FEATHER,
    depth: Optional[np.ndarray] = None,
) -> tuple[int, int, int, int]:
    """Add one soft circular stamp to ``mask`` in place.

    ``strength`` is the per-point delta at the brush center, already scaled
    by pressure and the UI strength slider by the caller (0..~0.35 per
    point is a reasonable single-point delta at 60fps-ish sampling; repeated
    overlapping stamps during a slow drag accumulate to the full effect,
    exactly like a real brush).

    When ``stroke_baseline`` and ``max_stroke_delta`` are provided, the stroke
    accumulation is soft-clamped relative to the baseline before this stroke,
    preventing cursor hesitation or slow movement from creating accidental
    over-darkened or over-brightened spots.

    Returns the touched (x0, y0, x1, y1) bounding box in mask pixel
    coordinates, clamped to the mask bounds, for incremental/edge-snap work.
    """
    h, w = mask.data.shape
    r = max(1.0, float(radius))
    x0 = max(0, int(cx - r - 1))
    x1 = min(w, int(cx + r + 2))
    y0 = max(0, int(cy - r - 1))
    y1 = min(h, int(cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)

    falloff = circular_brush_falloff(y0, y1, x0, x1, cx, cy, r, feather)

    if (
        edge_assist
        and luminance is not None
        and luminance.shape[:2] == (h, w)
    ):
        falloff = falloff * _edge_assist_gate(
            luminance, y0, x0, y1, x1, cx, cy,
            luma_tol=luma_tol, chroma=chroma, depth=depth,
        )

    delta = falloff * float(strength) * (1.0 if dodge else -1.0)
    region = mask.data[y0:y1, x0:x1]

    if (
        stroke_baseline is not None
        and stroke_baseline.shape == mask.data.shape
        and max_stroke_delta is not None
        and max_stroke_delta > 0
    ):
        base_region = stroke_baseline[y0:y1, x0:x1]
        cap = float(max_stroke_delta)
        if dodge:
            max_allowed = base_region + cap
            region[...] = np.clip(np.minimum(region + delta, max_allowed), -MASK_CLIP, MASK_CLIP)
        else:
            min_allowed = base_region - cap
            region[...] = np.clip(np.maximum(region + delta, min_allowed), -MASK_CLIP, MASK_CLIP)
    else:
        np.clip(region + delta, -MASK_CLIP, MASK_CLIP, out=region)

    mask.touch()
    return (x0, y0, x1, y1)


def erase_brush(
    mask: DodgeBurnMask,
    cx: float,
    cy: float,
    radius: float,
    strength: float,
    *,
    luminance: Optional[np.ndarray] = None,
    chroma: Optional[np.ndarray] = None,
    edge_assist: bool = True,
    luma_tol: float = 0.10,
    feather: float = DEFAULT_BRUSH_FEATHER,
) -> tuple[int, int, int, int]:
    """Pull mask values toward zero under a soft circular brush.

    ``strength`` is 0..~1 per stamp (caller scales by flow × pressure): at 1.0
    the center is fully cleared in one stamp; lower values erase gradually.

    Erasing deliberately ignores edge assist, unlike ``stamp_brush``. Edge
    assist exists to stop a *paint* stroke bleeding across a subject boundary,
    which is help when adding coverage. Applied to the eraser it meant mask
    sitting on the far side of a luminance edge could not be removed at all --
    erasing from the dark side of a hard edge left the bright side untouched
    through twelve full-strength passes. An eraser is what you reach for when
    the paint went somewhere wrong, so it has to reach wherever the paint got
    to, including across the very edge assist was protecting.

    The guide/gating arguments stay in the signature so callers need not
    special-case this brush against ``stamp_brush``, but none of them affect
    the result any more.
    """
    del luminance, chroma, edge_assist, luma_tol  # see above: never gate the eraser
    h, w = mask.data.shape
    r = max(1.0, float(radius))
    x0 = max(0, int(cx - r - 1))
    x1 = min(w, int(cx + r + 2))
    y0 = max(0, int(cy - r - 1))
    y1 = min(h, int(cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)

    falloff = circular_brush_falloff(y0, y1, x0, x1, cx, cy, r, feather)

    # Multiplicative erase toward zero: factor 1 at edge, (1-strength) at center.
    amount = np.clip(falloff * float(strength), 0.0, 1.0)
    factor = (1.0 - amount).astype(np.float32)
    region = mask.data[y0:y1, x0:x1]
    region *= factor
    mask.touch()
    return (x0, y0, x1, y1)


def edge_snap_region(
    mask: DodgeBurnMask,
    luminance: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    radius: int = 12,
    eps: float = 1e-3,
    pad: int = 16,
) -> None:
    """Edge-snap ``mask`` within (and a bit around) ``bbox``, in place.

    Uses the guided filter already shipped for chroma denoise
    (raw_chroma_denoise.apply_guided_filter) with the base image's
    luminance as the guide: the mask's soft brush edges relax onto real
    luminance edges within the filter radius, which is what makes a rough
    stroke "stick" to a subject's outline instead of bleeding across it.
    ``pad`` extends the filtered region beyond the touched bbox so the
    guided filter has context outside the stroke.

    The result is feathered in over the ``pad`` margin rather than pasted.
    Pasting it printed the bbox itself into the mask: the filter legitimately
    changes values inside the rectangle (measured 0.563 -> 0.488 on a plain
    stroke) while the pixel just outside keeps the unfiltered value, so the
    rectangle's straight edge landed in the mask as a step ~19x the local
    gradient -- a visible square around wherever the brush happened to stop.
    Feathering means the snap fades out before it reaches the boundary, so
    there is no edge to see. Sides sitting on the image border are not
    feathered; there is nothing outside them to mismatch.
    """
    from raw_chroma_denoise import apply_guided_filter

    h, w = mask.data.shape
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)
    if x1 <= x0 or y1 <= y0:
        return
    guide = luminance[y0:y1, x0:x1]
    if guide.shape != (y1 - y0, x1 - x0):
        return
    src = mask.data[y0:y1, x0:x1]
    # Preserve peak energy: guided filter can flatten soft stamps so the
    # post-settle render looks like "no effect" vs the live uint8 patch.
    src_peak = float(np.max(np.abs(src)))
    snapped = apply_guided_filter(guide, src, radius, eps)
    np.clip(snapped, -MASK_CLIP, MASK_CLIP, out=snapped)
    if src_peak > 1e-4:
        sn_peak = float(np.max(np.abs(snapped)))
        if sn_peak > 1e-6 and sn_peak < src_peak * 0.85:
            snapped *= src_peak / sn_peak
            np.clip(snapped, -MASK_CLIP, MASK_CLIP, out=snapped)

    weight = _feather_window(
        y1 - y0,
        x1 - x0,
        pad,
        feather_top=y0 > 0,
        feather_bottom=y1 < h,
        feather_left=x0 > 0,
        feather_right=x1 < w,
    )
    mask.data[y0:y1, x0:x1] = src * (1.0 - weight) + snapped * weight
    mask.touch()


def _feather_window(
    height: int,
    width: int,
    margin: int,
    *,
    feather_top: bool,
    feather_bottom: bool,
    feather_left: bool,
    feather_right: bool,
) -> np.ndarray:
    """(H, W) weights: 1 in the interior, easing to 0 over ``margin`` px.

    Separable raised-cosine ramps, only on the requested sides. Clamped to
    half the extent so a region narrower than 2*margin still gets a smooth
    window rather than ramps that overlap and re-cross.
    """

    def axis(n: int, lead: bool, trail: bool) -> np.ndarray:
        w = np.ones(n, dtype=np.float32)
        m = int(min(margin, n // 2))
        if m <= 0:
            return w
        # +1 offsets keep the first ramp sample above 0: a hard zero column at
        # the boundary would make the snap stop one pixel early for no gain.
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(m, dtype=np.float32) + 1.0) / (m + 1.0))
        if lead:
            w[:m] = ramp
        if trail:
            w[n - m :] = ramp[::-1]
        return w

    wy = axis(height, feather_top, feather_bottom)
    wx = axis(width, feather_left, feather_right)
    return np.outer(wy, wx).astype(np.float32)


def resize_mask_to(mask: DodgeBurnMask, height: int, width: int) -> np.ndarray:
    """Nearest-scale the mask to a target (H, W) via cv2 (bilinear)."""
    if mask.data.shape == (height, width):
        return mask.data
    import cv2

    return cv2.resize(mask.data, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_dodge_burn(
    img: np.ndarray,
    mask: Optional[DodgeBurnMask],
    stops: float,
    *,
    row_offset: int = 0,
    full_height: Optional[int] = None,
) -> np.ndarray:
    """Scene-linear per-pixel exposure multiplier: img * 2**(mask * stops).

    ``img`` is (H, W, 3) scene-linear float. No-op (returns img unchanged)
    when the mask is None/empty/all-zero -- the common case, so callers can
    unconditionally call this without an extra branch.

    When called on a horizontal band of a larger export frame, pass
    ``row_offset`` and ``full_height`` so the gain map is resolved at
    ``(full_height, W)`` (shared across bands under ``mask._gain_lock``)
    and sliced to ``[row_offset : row_offset + H]`` instead of squashing
    the entire mask into each band.

    The resize+exp2 gain map is cached on the mask, keyed by
    (mask.version, target shape, stops): this function runs on every
    editor render tick (every slider drag, not just brush strokes), and
    without the cache, an UNCHANGED mask still paid a full resize + exp2
    over the whole frame every tick -- measured ~56ms on a 2200x3300 half-
    res base, more than half the 80ms live-preview throttle window.

    ``row_offset`` / ``full_height``: when ``img`` is a horizontal band of a
    taller frame, resize the mask to the full frame and slice — never squash
    the whole mask into the band height.
    """
    if mask is None or mask.is_empty:
        return img
    h, w = img.shape[:2]
    target_h = int(full_height) if (full_height is not None and full_height > 0) else h
    ro = int(row_offset)
    if target_h < h:
        target_h = h
        ro = 0
    cache_key = (mask.version, target_h, w, round(float(stops), 6))
    with mask._gain_lock:
        cached = mask._gain_cache
        if cached is not None and cached[0] == cache_key:
            full_gain = cached[1]
        else:
            try:
                from perf_metrics import perf_mark
                import time as _time

                t0 = _time.perf_counter()
                m = resize_mask_to(mask, target_h, w)
                full_gain = np.exp2(m * float(stops)).astype(np.float32)
                mask._gain_cache = (cache_key, full_gain)
                perf_mark(
                    "db_apply",
                    (_time.perf_counter() - t0) * 1000.0,
                    h=target_h,
                    w=w,
                    cache="miss",
                )
            except Exception:
                m = resize_mask_to(mask, target_h, w)
                full_gain = np.exp2(m * float(stops)).astype(np.float32)
                mask._gain_cache = (cache_key, full_gain)
    if target_h != h or ro != 0:
        gain = full_gain[ro : ro + h]
    else:
        gain = full_gain
    # Not `img * gain[..., np.newaxis]`: numpy's broadcasting iterator does
    # not take the contiguous SIMD path for a trailing size-1 axis. Measured
    # here at 24MP: 220ms broadcast vs 109ms per-channel-out, bit-identical.
    # raw_detail_enhance._multiply_by_2d_factor documents the same finding --
    # dodge/burn simply was not using it.
    if img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.float32:
        try:
            from rawviewer_core_bridge import rust_pyr_accum_f32

            out = np.zeros_like(img)
            if rust_pyr_accum_f32(out, img, gain):
                return out
        except Exception:
            pass
    from raw_detail_enhance import _multiply_by_2d_factor

    return _multiply_by_2d_factor(img, gain)


def serialize_mask(mask: Optional[DodgeBurnMask]) -> str:
    """Encode as base64 PNG (8-bit, mask value = (px/255)*2*CLIP - CLIP)."""
    if mask is None or mask.is_empty:
        return ""
    import cv2

    u8 = np.clip(
        (mask.data + MASK_CLIP) / (2.0 * MASK_CLIP) * 255.0 + 0.5, 0, 255
    ).astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def deserialize_mask(serial: str) -> Optional[DodgeBurnMask]:
    if not serial:
        return None
    try:
        import cv2

        raw = base64.b64decode(serial.encode("ascii"))
        u8 = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if u8 is None:
            return None
        data = (u8.astype(np.float32) / 255.0) * (2.0 * MASK_CLIP) - MASK_CLIP
        return DodgeBurnMask(data)
    except Exception:
        return None


# Bounded memo for the render pipeline's read-only mask lookups (see
# _deserialize_mask_cached). Small (few entries): the working set is
# realistically 1-2 distinct mask strings at a time (current file, maybe a
# stale in-flight render generation).
_DESERIALIZE_CACHE: dict = {}
_DESERIALIZE_CACHE_ORDER: list = []
_DESERIALIZE_CACHE_MAX = 4
_DESERIALIZE_CACHE_LOCK = threading.Lock()


def _deserialize_mask_cached(serial: str) -> Optional[DodgeBurnMask]:
    """Read-only variant of deserialize_mask() for the render pipeline.

    process_linear_edit_buffer(_staged) and _apply_adjustments_to_srgb call
    this on EVERY render tick whenever a mask is present, including ticks
    where an unrelated pre-tone key (Exposure/Temperature/Tint/NR) changed
    but the mask itself did not -- deserialize_mask() re-decodes the PNG
    and builds a brand-new DodgeBurnMask from scratch every call, which
    also defeats apply_dodge_burn's own per-instance gain cache (a fresh
    object always starts at version 0). Caching the decoded object here
    (keyed by the serial string) lets repeated same-string calls reuse
    both the decode AND the gain cache.

    CALLERS MUST NEVER MUTATE THE RETURNED MASK (stamp_brush /
    edge_snap_region) -- the same instance is shared across calls. Use
    plain deserialize_mask() for any call site that intends to paint on
    the result (e.g. loading a file's saved mask into main.py's editable
    ``self._dodge_burn_mask``).
    """
    if not serial:
        return None
    with _DESERIALIZE_CACHE_LOCK:
        cached = _DESERIALIZE_CACHE.get(serial)
        if cached is not None:
            return cached
    mask = deserialize_mask(serial)
    if mask is None:
        return None
    with _DESERIALIZE_CACHE_LOCK:
        _DESERIALIZE_CACHE[serial] = mask
        _DESERIALIZE_CACHE_ORDER.append(serial)
        if len(_DESERIALIZE_CACHE_ORDER) > _DESERIALIZE_CACHE_MAX:
            oldest = _DESERIALIZE_CACHE_ORDER.pop(0)
            _DESERIALIZE_CACHE.pop(oldest, None)
    return mask
