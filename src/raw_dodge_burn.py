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


def _sample_luma_robust(
    luminance: np.ndarray, cx: float, cy: float, *, radius: int = 2
) -> float:
    """Median luma in a small window — survives a noisy/edge pixel under the tip."""
    h, w = luminance.shape[:2]
    x = int(np.clip(round(cx), 0, w - 1))
    y = int(np.clip(round(cy), 0, h - 1))
    y0 = max(0, y - int(radius))
    y1 = min(h, y + int(radius) + 1)
    x0 = max(0, x - int(radius))
    x1 = min(w, x + int(radius) + 1)
    window = luminance[y0:y1, x0:x1]
    if window.size == 0:
        return float(luminance[y, x])
    return float(np.median(window))


def _sample_chroma_robust(
    chroma: np.ndarray, cx: float, cy: float, *, radius: int = 2
) -> np.ndarray:
    """Median opponent-chroma in a small window around the brush tip."""
    h, w = chroma.shape[:2]
    x = int(np.clip(round(cx), 0, w - 1))
    y = int(np.clip(round(cy), 0, h - 1))
    y0 = max(0, y - int(radius))
    y1 = min(h, y + int(radius) + 1)
    x0 = max(0, x - int(radius))
    x1 = min(w, x + int(radius) + 1)
    window = chroma[y0:y1, x0:x1]
    if window.size == 0:
        return np.asarray(chroma[y, x], dtype=np.float32)
    return np.median(window.reshape(-1, window.shape[-1]), axis=0).astype(np.float32)


# Flood-fill cost is O(brush area). Above this patch side length, run the gate
# at reduced resolution and upsample — large brushes stay interactive without
# changing the hard-boundary contract on typical portrait/product edges.
_EDGE_ASSIST_MAX_DIM = 160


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
) -> np.ndarray:
    """Per-pixel [0,1] weight: keep paint on the seed's connected subject.

    Previous approach multiplied by *local* Sobel magnitude — that dims paint
    sitting *on* an edge, but does not stop bleed onto a neighbor across the
    edge (the classic failure mode). Correct behavior is a seed flood-fill
    within a luma tolerance so a hard subject boundary breaks connectivity
    even when the far side happens to share a similar tone.

    Steps:
      1. Soft luma similarity to a robust brush-center seed (median window),
         with the tolerance widened by the patch's own noise floor and a
         low-contrast boost so soft subjects (skin, fog) do not fragment
      2. Optional chroma similarity (``chroma``: (H,W,2) opponent-color
         channels) — catches iso-luminance color boundaries (e.g. a red
         subject against green foliage of similar brightness) a luma-only
         gate would walk straight through
      3. A real gradient-magnitude edge stop: pixels sitting on a strong
         local luminance gradient are excluded from the flood fill outright,
         even if their raw luma still falls inside the (noise-widened)
         tolerance -- stops a thin, high-contrast rim from being bridged
      4. Binary connected component of the combined similar-pixel mask,
         grown from the seed via flood fill (or a nearby similar pixel when
         the tip itself sits on a boundary / noise spike)
      5. Soften the region mask so stamp edges aren't a hard cut

    Large brush patches downsample the flood-fill working resolution, then
    upsample the gate, so cost stays bounded while hard edges still block.
    """
    h = int(y1) - int(y0)
    w = int(x1) - int(x0)
    if h <= 0 or w <= 0:
        return np.zeros((0, 0), dtype=np.float32)

    longest = max(h, w)
    if longest > _EDGE_ASSIST_MAX_DIM:
        scale = float(_EDGE_ASSIST_MAX_DIM) / float(longest)
        small_h = max(1, int(round(h * scale)))
        small_w = max(1, int(round(w * scale)))
        try:
            import cv2

            patch = luminance[y0:y1, x0:x1].astype(np.float32, copy=False)
            small_luma = cv2.resize(patch, (small_w, small_h), interpolation=cv2.INTER_AREA)
            small_chroma = None
            if chroma is not None and chroma.shape[:2] == luminance.shape[:2]:
                cpatch = chroma[y0:y1, x0:x1].astype(np.float32, copy=False)
                small_chroma = cv2.resize(
                    cpatch, (small_w, small_h), interpolation=cv2.INTER_AREA
                )
            # Map brush centre into the downsampled patch's local frame, then
            # into "full image" coords expected by the core (origin at 0,0).
            local_cx = (float(cx) - float(x0)) * (small_w / float(w))
            local_cy = (float(cy) - float(y0)) * (small_h / float(h))
            small_gate = _edge_assist_gate_core(
                small_luma,
                0,
                0,
                small_h,
                small_w,
                local_cx,
                local_cy,
                luma_tol=luma_tol,
                chroma=small_chroma,
            )
            return cv2.resize(
                small_gate, (w, h), interpolation=cv2.INTER_LINEAR
            ).astype(np.float32)
        except Exception:
            pass

    return _edge_assist_gate_core(
        luminance, y0, x0, y1, x1, cx, cy, luma_tol=luma_tol, chroma=chroma
    )


def _edge_assist_gate_core(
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
) -> np.ndarray:
    """Full-resolution gate body (see ``_edge_assist_gate``)."""
    patch = luminance[y0:y1, x0:x1].astype(np.float32, copy=False)
    h, w = patch.shape
    seed = _sample_luma_robust(luminance, cx, cy)

    local_span = float(max(0.08, np.percentile(patch, 90) - np.percentile(patch, 10)))

    # Robust local noise estimate (median-absolute-deviation of a Laplacian
    # response) so a grainy/high-ISO patch widens tolerance instead of the
    # flood fill randomly fragmenting on sensor noise.
    noise_sigma = 0.0
    try:
        import cv2

        lap = cv2.Laplacian(patch, cv2.CV_32F, ksize=3)
        noise_sigma = float(np.median(np.abs(lap))) / 0.6745
    except Exception:
        noise_sigma = 0.0

    # Low-contrast subjects (skin, haze): raise the floor so grain does not
    # shatter connectivity. High-contrast patches keep the tighter base so
    # real edges still stop the flood.
    base_tol = float(luma_tol)
    if local_span < 0.18:
        base_tol *= 1.0 + 0.45 * (1.0 - local_span / 0.18)
    tol = max(base_tol, 0.45 * local_span, 2.5 * noise_sigma)
    diff = np.abs(patch - seed)
    sim = np.clip(1.0 - diff / tol, 0.0, 1.0)
    sim = sim * sim * (3.0 - 2.0 * sim)  # smoothstep
    similar = diff <= tol

    # Gradient-magnitude edge stop: a real boundary pixel can still fall
    # inside a wide (noisy/low-contrast-patch) tolerance window, so block
    # connectivity through any pixel sitting on a strong local gradient
    # regardless of its raw luma distance to the seed.
    try:
        import cv2

        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)
        grad_tol = max(0.5 * local_span, 6.0 * noise_sigma + 0.05)
        similar &= grad_mag <= grad_tol
    except Exception:
        pass

    # Chroma similarity: same seed/flood-fill machinery, gated by color
    # distance instead of luma, so a same-brightness/different-hue boundary
    # (which the luma test alone cannot see) still breaks connectivity.
    if chroma is not None and chroma.shape[:2] == luminance.shape[:2]:
        cpatch = chroma[y0:y1, x0:x1].astype(np.float32, copy=False)
        seed_c = _sample_chroma_robust(chroma, cx, cy)
        cdiff = np.sqrt(np.sum((cpatch - seed_c) ** 2, axis=-1))
        c_span = float(
            max(
                0.04,
                np.percentile(cpatch[..., 0], 90) - np.percentile(cpatch[..., 0], 10),
            )
        )
        ctol = max(0.05, 0.6 * c_span)
        if c_span < 0.10:
            ctol *= 1.0 + 0.35 * (1.0 - c_span / 0.10)
        csim = np.clip(1.0 - cdiff / ctol, 0.0, 1.0)
        csim = csim * csim * (3.0 - 2.0 * csim)
        sim = sim * csim
        similar &= cdiff <= ctol

    sx = int(np.clip(round(cx), x0, max(x0, x1 - 1))) - x0
    sy = int(np.clip(round(cy), y0, max(y0, y1 - 1))) - y0
    sx = int(np.clip(sx, 0, w - 1))
    sy = int(np.clip(sy, 0, h - 1))

    # Tip on a boundary/noise pixel: flood from the nearest similar neighbour
    # so the stamp still covers the subject under the brush instead of dying.
    if not bool(similar[sy, sx]) and bool(similar.any()):
        search_r = max(3, min(h, w) // 6)
        y_lo = max(0, sy - search_r)
        y_hi = min(h, sy + search_r + 1)
        x_lo = max(0, sx - search_r)
        x_hi = min(w, sx + search_r + 1)
        ys, xs = np.nonzero(similar[y_lo:y_hi, x_lo:x_hi])
        if ys.size:
            d2 = (ys + y_lo - sy) ** 2 + (xs + x_lo - sx) ** 2
            best = int(np.argmin(d2))
            sy = int(ys[best] + y_lo)
            sx = int(xs[best] + x_lo)

    connected = np.zeros((h, w), dtype=np.float32)
    if similar[sy, sx]:
        try:
            import cv2

            # FLOODFILL_MASK_ONLY: non-zero mask cells block fill; filled
            # cells are written as 255 in the padded mask.
            ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
            ff_mask[1 : h + 1, 1 : w + 1][~similar] = 1
            fill_img = np.zeros((h, w), dtype=np.uint8)
            flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
            cv2.floodFill(fill_img, ff_mask, (sx, sy), 0, 0, 0, flags)
            connected = (ff_mask[1 : h + 1, 1 : w + 1] == 255).astype(np.float32)
        except Exception:
            # BFS fallback (4-connected) when OpenCV is unavailable.
            from collections import deque

            seen = np.zeros((h, w), dtype=bool)
            q: deque = deque()
            q.append((sy, sx))
            seen[sy, sx] = True
            while q:
                y, x = q.popleft()
                connected[y, x] = 1.0
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if (
                        0 <= ny < h
                        and 0 <= nx < w
                        and not seen[ny, nx]
                        and similar[ny, nx]
                    ):
                        seen[ny, nx] = True
                        q.append((ny, nx))
    else:
        # No similar pixel near the tip — keep a soft core so the brush
        # never fully vanishes under aggressive tolerances.
        connected[sy, sx] = 1.0

    # Soften the hard flood region so stamps don't look cut with scissors.
    try:
        import cv2

        soft_sigma = max(0.8, 0.06 * max(h, w))
        region = cv2.GaussianBlur(connected, (0, 0), soft_sigma)
    except Exception:
        region = connected

    tip_sx = int(np.clip(round(cx), x0, max(x0, x1 - 1))) - x0
    tip_sy = int(np.clip(round(cy), y0, max(y0, y1 - 1))) - y0
    tip_sx = int(np.clip(tip_sx, 0, w - 1))
    tip_sy = int(np.clip(tip_sy, 0, h - 1))

    gate = region * sim
    # Preserve a small core around the tip so the brush never fully dies
    # under aggressive tolerances.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - tip_sx) ** 2 + (yy - tip_sy) ** 2)
    core_r = max(2.0, 0.12 * max(h, w))
    core = np.clip(1.0 - dist / core_r, 0.0, 1.0)
    gate = np.maximum(gate, core * sim)
    return np.clip(gate, 0.0, 1.0).astype(np.float32)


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
            luminance, y0, x0, y1, x1, cx, cy, luma_tol=luma_tol, chroma=chroma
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
