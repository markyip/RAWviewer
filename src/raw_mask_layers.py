"""
Mask Editing / Local Adjustments.

Design (mirrors raw_dodge_burn.DodgeBurnMask):
    - Each MaskLayer carries a float32 [0, 1] alpha buffer at the edit
      base's working resolution plus a per-layer adjustment dict (a
      subset of the global crs: keys -- see SUPPORTED_ADJUSTMENT_KEYS).
      Tone Curve is deliberately NOT supported per mask yet: it is the
      single most expensive item in the global pipeline (a 65,536-entry
      LUT build per evaluation, per docs/FEATURE_FEASIBILITY.md), and
      N per-mask LUT builds per tick needs its own perf pass before it's
      safe to add -- out of scope here.
    - Layers composite back-to-front: out = out*(1-a) + adjusted(out)*a,
      each layer's adjustment computed against the upstream image (not
      the original base), matching how a real stacked local-adjustment
      tool behaves when regions overlap.
    - **bbox-limited compute** (Phase 0 finding): a naive full-frame
      adjustment+blend per layer measured 120-140ms/layer at a 2200x3300
      half-res base -- one layer alone blows the entire 80ms preview
      budget. Real masks (brush/AI) cover a fraction of the frame,
      so each layer's adjustment and blend run only inside the alpha
      channel's non-zero bounding box (cached alongside is_empty, gated
      on version) -- cost scales with mask *area*, not frame area, same
      idea as raw_spot_heal.py's ROI-limited inpaint. Spatially-aware
      adjustments (Dehaze, Sharpness/Clarity/Defringe) additionally pad
      that bbox before filtering and crop back to the tight bbox after
      (same pad-before-filter-crop-after pattern raw_spot_heal.py uses,
      cited explicitly in the feasibility doc as the fix for edge
      fringing when a neighborhood op is cropped tightly to a mask).
    - **stack-level composite cache** (Phase 0 finding): caching each
      layer's adjusted render individually breaks down for N>1 layers,
      because every layer's blend output is a *new* array each call -- so
      layer 2's upstream-image identity never matches between ticks even
      when nothing changed, and the cache never hits past layer 0.
      Instead the whole stack's composite output is cached once, keyed by
      (stack fingerprint, shape, id(base image)): an unrelated LATER
      slider tick (mask layers + everything upstream of them unchanged)
      hits this cache directly, matching how apply_dodge_burn caches its
      single gain map on the mask instance.
    - **Drag-time throttling** (Phase 1, addressing the Phase 0 verdict
      that a mask's OWN edit tick still costs real time): apply_mask_layers
      accepts an optional ``active_index``. While set (a live brush stroke
      or slider drag on that one layer), everything BEFORE it in the stack
      is served from a separate prefix cache keyed the same way as the
      full composite, so a drag on layer i no longer repays layers
      0..i-1 on every tick -- only the active layer (and any layers
      stacked after it, the rare case) recompute. The caller passes
      active_index=None to get the fully-cached, fully up-to-date settle
      render once the drag ends, mirroring the app's existing
      preview_lite (drag) vs. settle split for the main pipeline.
    - This module is the data model + compositing engine only: the sidecar is
      in mask_layers_xmp.py. See docs/FEATURE_FEASIBILITY.md "Mask
      Editing / Local Adjustments" for what limits the design.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from raw_dodge_burn import DEFAULT_BRUSH_FEATHER

MASK_LAYERS_KEY = "_mask_layers_v1"  # XMP serial key, see mask_layers_xmp.py
MASK_LAYERS_OBJ_KEY = "_mask_layers_obj"  # live MaskLayerStack; never write to XMP
# Ephemeral preview hint: while a lite/drag tick edits layer i, the pipeline
# passes this into apply_mask_layers(active_index=i) so prefix layers hit the
# stack's _prefix_cache. Never serialize to XMP.
MASK_ACTIVE_INDEX_KEY = "_mask_layers_active_index"

# WB/Light keys are absolute targets (e.g. Temperature default 5500K = a
# no-op), not deltas, matching the global crs: semantics -- a per-mask
# "Temperature=6500" means "push this region toward 6500K", independent of
# the global WB. Tone Curve is intentionally excluded (see module docstring).
SUPPORTED_ADJUSTMENT_KEYS = (
    "Exposure2012",
    "Contrast2012",
    # Regional linear gain, same math as the global sliders
    # (raw_pv2012.apply_regional_linear_exposure) limited to the layer.
    "Highlights2012",
    "Shadows2012",
    "Temperature",
    "Tint",
    "Saturation",
    "Vibrance",
    "Dehaze",
    # RV-only: a veil of pale haze (with a Depth mask, fog that thickens with
    # distance), and the mask's own colours pulled towards their average.
    "Fog",
    "SkinEven",
    "Sharpness",
    "Clarity2012",
    "Defringe",
    # Local blur / continuous DOF (see raw_depth_blur.py). Not a Lightroom
    # crs: key — RV-only, persisted in our mask-layer JSON.
    "Blur",
    "BlurFocus",
)


# Feather / Grow at full slider: this share of the frame's long edge, so the
# edge looks the same on a fitted preview and in the export.
EDGE_MAX_FRACTION = 0.03
# Computed at whatever size keeps the kernels this small.
_EDGE_GROW_PX = 20.0
_EDGE_SIGMA_PX = 8.0
# The banded renderer asks for one mask from several threads at once.
_EDGE_LOCK = threading.RLock()


def refine_mask_edge(alpha: np.ndarray, feather: float, grow: float) -> np.ndarray:
    """Expand (grow > 0) or shrink a mask, then soften its edge.

    May come back smaller than it went in; callers resize to what they need.
    """
    import cv2

    out = np.ascontiguousarray(alpha, dtype=np.float32)
    long_edge = float(max(out.shape[:2]))
    unit = EDGE_MAX_FRACTION * long_edge / 100.0
    scale = 1.0

    def shrink_to(img, want):
        have = max(img.shape[:2]) / long_edge
        if want >= have * 0.98:
            return img, have
        size = (max(1, round(alpha.shape[1] * want)), max(1, round(alpha.shape[0] * want)))
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA), want

    radius = abs(float(grow)) * unit
    if radius > 0.05:
        out, scale = shrink_to(out, min(1.0, _EDGE_GROW_PX / radius))
        r = radius * scale
        op = cv2.dilate if grow > 0 else cv2.erode

        def at(n: int) -> np.ndarray:
            if n < 1:
                return out
            return op(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1)))

        lo = int(r)
        frac = r - lo  # whole-pixel kernels would make the slider jump
        first = at(lo)
        out = first if frac < 0.02 else first * (1.0 - frac) + at(lo + 1) * frac
    sigma = max(0.0, float(feather)) * unit
    if sigma > 0.05:
        out, scale = shrink_to(out, min(1.0, _EDGE_SIGMA_PX / sigma))
        # Replicated border: a mask that reaches the frame edge stays full there.
        out = cv2.GaussianBlur(
            out, (0, 0), max(0.05, sigma * scale), borderType=cv2.BORDER_REPLICATE
        )
    return np.clip(out, 0.0, 1.0)


def _hsl_keys() -> tuple:
    from raw_hsl import HSL_COLOR_NAMES

    return tuple(
        f"{prefix}Adjustment{color}"
        for color in HSL_COLOR_NAMES
        for prefix in ("Hue", "Saturation", "Luminance")
    )


def _all_fingerprint_keys() -> tuple:
    return SUPPORTED_ADJUSTMENT_KEYS + _hsl_keys()


# Absolute defaults for keys that are not "delta from zero".
_ADJUSTMENT_DEFAULTS = {
    "BlurFocus": 100.0,
}


# Scene-linear colour of the veil: pale, slightly cool, well short of white. Fixed
# rather than measured, so a strip, the preview and the export all agree.
FOG_COLOR = (0.36, 0.38, 0.41)
# At full strength a little of each pixel's own colour is kept.
SKIN_EVEN_MAX = 0.85


def _apply_fog(img: np.ndarray, amount: float) -> np.ndarray:
    mix = float(np.clip(amount / 100.0, 0.0, 1.0))
    return img * (1.0 - mix) + np.array(FOG_COLOR, np.float32) * mix


def _apply_skin_even(img: np.ndarray, weight: np.ndarray, amount: float) -> np.ndarray:
    """Pull colour towards the masked area's average; brightness stays put.

    Shading is what gives a face its shape, so only the ratio between the
    channels moves: blotches and flushes go, light and shadow do not.
    """
    mix = float(np.clip(amount / 100.0, 0.0, 1.0)) * SKIN_EVEN_MAX
    lum = img @ np.array((0.2126, 0.7152, 0.0722), np.float32)
    # Near-black and blown pixels have no colour worth averaging.
    w = weight * ((lum > 0.004) & (img.max(axis=2) < 0.98))
    total = float((w * lum).sum(dtype=np.float64))
    if mix <= 0.0 or total <= 1e-3:
        return img
    mean = np.einsum("ij,ijk->k", w, img, dtype=np.float64) / total
    even = lum[..., None] * mean.astype(np.float32)
    return img * (1.0 - mix) + even * mix


def _adj_value(adjustments: dict, key: str) -> float:
    return float(adjustments.get(key, _ADJUSTMENT_DEFAULTS.get(key, 0.0)))


# Neighborhood ops (blur/guided-filter based) need context outside the
# tight alpha bbox or their result fringes at the crop boundary -- see
# raw_spot_heal.py:191's "clean border of source pixels" comment, the
# precedent this pads-then-crops pattern follows.
_SPATIAL_ADJUSTMENT_KEYS = (
    "Dehaze",
    "Sharpness",
    "Clarity2012",
    "Defringe",
    "Blur",
)
_SPATIAL_FILTER_PAD = 40

# Bbox padding (px, at the mask's own resolution) for the tight alpha
# extent itself, independent of any neighborhood-op padding above.
_BBOX_PAD = 2


def _needs_spatial_pad(adjustments: dict) -> bool:
    return any(abs(float(adjustments.get(k, 0.0))) > 1e-4 for k in _SPATIAL_ADJUSTMENT_KEYS)


def _spatial_pad_px(adjustments: dict, *, preview: bool = True) -> int:
    """Pad for neighborhood ops; Blur scales with amount.

    ``preview`` must match what apply_mask_blur will be given: the export path
    allows a larger sigma, and a pad computed for the preview cap would crop
    the wider kernel's context back off and print a seam at the bbox edge.
    """
    if not _needs_spatial_pad(adjustments):
        return 0
    pad = _SPATIAL_FILTER_PAD
    blur = abs(float(adjustments.get("Blur", 0.0)))
    if blur > 1e-4:
        from raw_depth_blur import blur_pad_px

        pad = max(pad, blur_pad_px(blur, preview=preview))
    return pad


def _apply_layer_adjustments(
    img: np.ndarray, adjustments: dict, *, preview: bool = True
) -> np.ndarray:
    """Apply one layer's adjustment set, reusing the real global adjustment
    math (WB/tint, saturation-vibrance, dehaze, HSL, detail) wherever it
    already operates as a pure per-region function -- only Exposure and
    Contrast use a local approximation here (Contrast2012 is normally
    folded into the global PV2012 tone LUT, out of scope per the module
    docstring). Order mirrors the global pipeline: WB -> exposure ->
    contrast -> highlights/shadows -> saturation/vibrance -> dehaze -> HSL
    -> detail.
    """
    from raw_edit_pipeline import _apply_saturation_vibrance, _apply_wb_tint
    from raw_effects import apply_dehaze
    from raw_detail_enhance import apply_detail_enhancements
    from raw_hsl import apply_hsl_adjustments

    out = img
    temperature = float(adjustments.get("Temperature", 0.0))
    tint = float(adjustments.get("Tint", 0.0))
    if abs(temperature) > 1e-4 or abs(tint) > 1e-4:
        # _apply_wb_tint mutates in place and reads the ref temp (5500,
        # neutral) off an empty dict when Temperature isn't itself passed
        # through -- pass 5500 explicitly when the layer hasn't set an
        # absolute Temperature so Tint-only layers don't accidentally hit
        # the <=1000K "relative scale" branch.
        wb_adj = {
            "Temperature": temperature if abs(temperature) > 1e-4 else 5500.0,
            "Tint": tint,
        }
        out = _apply_wb_tint(out.copy(), wb_adj)

    exposure = float(adjustments.get("Exposure2012", 0.0))
    if abs(exposure) > 1e-4:
        out = out * (2.0 ** exposure)

    contrast = float(adjustments.get("Contrast2012", 0.0))
    if abs(contrast) > 1e-4:
        factor = 1.0 + (contrast / 100.0)
        out = (out - 0.5) * factor + 0.5

    shadows = float(adjustments.get("Shadows2012", 0.0))
    highlights = float(adjustments.get("Highlights2012", 0.0))
    if abs(shadows) > 1e-4 or abs(highlights) > 1e-4:
        from raw_pv2012 import apply_regional_linear_exposure
        from raw_tone_recovery import _luminance

        # Plain per-pixel luminance as the region mask (not the global
        # path's local base layer), so the result doesn't depend on the
        # layer's ROI strip and matches the Android shader.
        lum = _luminance(out).astype(np.float32, copy=False)
        out, _gain = apply_regional_linear_exposure(
            out, shadows, highlights, fast=preview, shadow_mask_lum=lum
        )

    saturation = float(adjustments.get("Saturation", 0.0))
    vibrance = float(adjustments.get("Vibrance", 0.0))
    if abs(saturation) > 1e-4 or abs(vibrance) > 1e-4:
        out = _apply_saturation_vibrance(out, {"Saturation": saturation, "Vibrance": vibrance})

    dehaze = float(adjustments.get("Dehaze", 0.0))
    if abs(dehaze) > 1e-4:
        out = apply_dehaze(out, dehaze, preview=preview)

    fog = float(adjustments.get("Fog", 0.0))
    if fog > 1e-4:
        out = _apply_fog(out, fog)

    if any(abs(float(adjustments.get(k, 0.0))) > 1e-4 for k in _hsl_keys()):
        out = apply_hsl_adjustments(out, adjustments)

    if any(abs(float(adjustments.get(k, 0.0))) > 1e-4 for k in ("Sharpness", "Clarity2012", "Defringe")):
        out = apply_detail_enhancements(out, adjustments)

    # Blur is applied in _composite_one_layer (needs the weight/depth map),
    # not here — a uniform blur of the ROI would ignore continuous CoC.
    return out


def _nonzero_bbox(alpha: np.ndarray, pad: int = _BBOX_PAD) -> Optional[tuple]:
    """(y0, y1, x0, x1) tight bbox around alpha > 0, padded and clamped. None if empty."""
    rows = np.any(alpha > 1e-4, axis=1)
    if not rows.any():
        return None
    cols = np.any(alpha > 1e-4, axis=0)
    h, w = alpha.shape[:2]
    y_idx = np.flatnonzero(rows)
    x_idx = np.flatnonzero(cols)
    y0 = max(0, int(y_idx[0]) - pad)
    y1 = min(h, int(y_idx[-1]) + 1 + pad)
    x0 = max(0, int(x_idx[0]) - pad)
    x1 = min(w, int(x_idx[-1]) + 1 + pad)
    return (y0, y1, x0, x1)


@dataclass
class MaskLayer:
    """A single masked local-adjustment layer at a fixed working resolution."""

    alpha: np.ndarray  # float32, (H, W), range [0, 1]
    adjustments: dict = field(default_factory=dict)
    name: str = ""
    enabled: bool = True
    invert: bool = False
    # VIEW STATE ONLY: hides this layer's coloured overlay while leaving its
    # adjustment fully applied. Distinct from ``enabled``, which turns the
    # adjustment off.
    #
    # Deliberately outside fingerprint(), serialize_stack() and every
    # is_empty/bbox path: showing or hiding a tint changes nothing about the
    # rendered photo, so folding it into the cache key would discard a correct
    # composite and re-render the frame to produce identical pixels.
    overlay_hidden: bool = False
    blend: str = "add"  # "add" | "subtract" | "intersect"
    kind: str = "brush"  # "brush" | "linear" | "radial" | "luma" | "color" | ...
    # Master Amount multiplier (Lightroom-style 0.0..2.0, default 1.0 = 100%).
    # Scales every delta slider on this mask proportionally in one drag.
    amount: float = 1.0
    # Edge of the finished coverage: softened (0..100), grown or shrunk
    # (-100..100). Kept apart from the alpha, so both can be taken back.
    feather: float = 0.0
    grow: float = 0.0
    # Optional parametric gradient geometry (normalized 0..1 coordinates) for
    # linear/radial gradient layers & components.
    gradient_params: Optional[dict] = None
    # Optional multi-cue Smart Object refinement recipe (Edge Snap + opt-in
    # Depth / Color / Luminance fusion; see raw_smart_object.py).
    smart_refine: Optional[dict] = None
    _smart_base_alpha: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    # What produced this layer: "" (hand-painted), "subject", "sky", "depth",
    # "sam", "bokeh".
    # Distinct from ``kind``, which is how the alpha is *stored*. Used to stop
    # a one-shot AI tool being offered again when its mask already exists --
    # matching on the layer NAME would break the moment a user renames a row.
    source: str = ""
    # Grouped masks (Lightroom's model). When non-empty this layer is a GROUP:
    # its coverage is its components combined by each component's ``blend``,
    # not its own ``alpha``. Components are MaskLayer instances too, but only
    # their alpha/kind/blend/invert/enabled are consulted -- the adjustments
    # live on the group, exactly one set per mask.
    #
    # That is precisely why dropping one mask onto another discards the
    # dragged mask's adjustments: a component cannot own any.
    #
    # One pass, not N: a group applies its adjustment once through the
    # combined alpha, so grouping three masks costs less than three separate
    # layers rather than more.
    components: list = field(default_factory=list)
    version: int = field(default=0, compare=False, repr=False)
    _empty_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _bbox_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _group_alpha_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _edge_cache: Optional[tuple] = field(default=None, compare=False, repr=False)

    @classmethod
    def empty(cls, height: int, width: int, **kwargs) -> "MaskLayer":
        return cls(np.zeros((height, width), dtype=np.float32), **kwargs)

    def touch(self) -> None:
        """Call after any in-place mutation of this layer's editable state."""
        self.version += 1
        self._empty_cache = None
        self._bbox_cache = None
        self._group_alpha_cache = None
        self._edge_cache = None

    @property
    def has_edge(self) -> bool:
        return abs(self.feather) > 1e-3 or abs(self.grow) > 1e-3

    def take_edge_from(self, other: "MaskLayer") -> None:
        """Move ``other``'s edge settings here: its coverage now lives here."""
        self.feather, self.grow = other.feather, other.grow
        other.feather = other.grow = 0.0
        other.touch()
        self.touch()

    def _edge_alpha(self) -> np.ndarray:
        """Coverage with feather and grow applied, at a size that suits them."""
        with _EDGE_LOCK:
            key = (self.version, self._components_version(), self.feather, self.grow)
            cache = self._edge_cache
            if cache is not None and cache[0] == key:
                return cache[1]
            raw = self._combined_alpha_at(*self.frame_shape()) if self.is_group else self.alpha
            out = refine_mask_edge(raw, self.feather, self.grow)
            self._edge_cache = (key, out)
            return out

    def _edge_reach_px(self) -> int:
        """How far feather and grow can carry coverage past the raw alpha."""
        if not self.has_edge:
            return 0
        unit = EDGE_MAX_FRACTION * max(self.frame_shape()) / 100.0
        return int(np.ceil((max(0.0, self.grow) + 4.0 * max(0.0, self.feather)) * unit * 1.1)) + 4

    def _widened(self, box: Optional[tuple]) -> Optional[tuple]:
        pad = self._edge_reach_px()
        if box is None or pad == 0:
            return box
        h, w = self.frame_shape()
        return (max(0, box[0] - pad), min(h, box[1] + pad),
                max(0, box[2] - pad), min(w, box[3] + pad))

    @property
    def is_group(self) -> bool:
        return bool(self.components)

    def _combined_alpha_at(self, height: int, width: int) -> np.ndarray:
        """Components combined by their ``blend``, at the given resolution.

        Add is a union (max), not a sum: two overlapping brush strokes should
        cover the overlap once, not twice as hard. Subtract removes coverage
        proportionally, so a soft subtracting component thins the mask rather
        than punching a hard hole.

        The first component is always added regardless of its blend -- a mask
        whose first component subtracts would otherwise be empty forever, and
        silently so.
        """
        cache = self._group_alpha_cache
        key = (self._components_version(), height, width)
        if cache is not None and cache[0] == key:
            return cache[1]

        out = None
        for comp in self.components:
            if not comp.enabled:
                continue
            a = comp.effective_alpha_at(height, width)
            if out is None:
                out = a.astype(np.float32, copy=True)
                continue
            if comp.blend == "subtract":
                out *= 1.0 - a
            elif comp.blend == "intersect":
                np.minimum(out, a, out=out)
            else:
                np.maximum(out, a, out=out)
        if out is None:
            out = np.zeros((height, width), dtype=np.float32)
        np.clip(out, 0.0, 1.0, out=out)
        self._group_alpha_cache = (key, out)
        return out

    def _components_version(self) -> tuple:
        """Version tuple that changes whenever any component does."""
        return tuple(
            (c.version, c.blend, c.enabled, c.invert, c.feather, c.grow)
            for c in self.components
        )

    def alpha_at(self, height: int, width: int) -> np.ndarray:
        """This layer's alpha at a given resolution.

        Plain layers resize their stored buffer. Groups combine their
        components. The compositor asks for the same size every tick, so
        callers benefit from reusing the returned array when possible.
        """
        if self.has_edge:
            return resize_alpha_to(self._edge_alpha(), height, width)
        if self.is_group:
            return self._combined_alpha_at(height, width)
        return resize_alpha_to(self.alpha, height, width)

    def effective_alpha(self) -> np.ndarray:
        return self.effective_alpha_at(*self.frame_shape())

    def effective_alpha_at(self, height: int, width: int) -> np.ndarray:
        """``alpha_at`` with ``invert`` applied -- what the compositor blends."""
        a = self.alpha_at(height, width)
        return (1.0 - a) if self.invert else a

    @property
    def is_empty(self) -> bool:
        if not self.enabled:
            return True
        if self.is_group:
            # Not cached on self.version: a component can be edited without
            # the group's own version moving.
            return all(c.is_empty for c in self.components)
        cached = self._empty_cache
        if cached is not None and cached[0] == self.version:
            return cached[1]
        result = not bool(np.any(self.alpha > 1e-4))
        self._empty_cache = (self.version, result)
        return result

    def effective_bbox(self) -> Optional[tuple]:
        """Where this layer actually *applies* -- what the compositor needs.

        An inverted layer covers everything OUTSIDE its painted region, so its
        applying region is the whole frame. Compositing an inverted layer over
        ``bbox()`` confined the adjustment to the one area where effective
        alpha is near zero, so Invert appeared to do almost nothing beyond a
        small patch while the mask overlay showed it correctly.
        """
        if self.invert:
            if not self.enabled:
                return None
            h, w = self.frame_shape()
            return (0, h, 0, w)
        return self.bbox()

    def frame_shape(self) -> tuple:
        """(h, w) of this mask's coordinate space.

        A group's own ``alpha`` is unused, so its frame comes from a
        component instead -- reading self.alpha.shape there would give the
        placeholder size and confine an inverted group to a corner.
        """
        if self.is_group:
            for c in self.components:
                h, w = c.frame_shape()
                if h > 1 and w > 1:
                    return (h, w)
        return tuple(self.alpha.shape[:2])

    def bbox(self) -> Optional[tuple]:
        """Non-zero alpha bbox in this layer's own (alpha-resolution) coordinates.

        Computed on ``alpha`` regardless of ``invert``: this is the *editable*
        region -- what a brush has touched -- which is what the UI and the mask
        overlay want. The compositor wants ``effective_bbox()``.
        """
        if self.is_group:
            # Union of the ADDING components (plus the first component, which
            # always seeds the group). Subtract and intersect can only shrink
            # coverage, never widen where the group applies.
            boxes = []
            seen_first = False
            for c in self.components:
                if not c.enabled:
                    continue
                if not seen_first or c.blend == "add":
                    seen_first = True
                    b = c.bbox()
                    if b is not None:
                        boxes.append(b)
            if not boxes:
                return None
            return self._widened((
                min(b[0] for b in boxes), max(b[1] for b in boxes),
                min(b[2] for b in boxes), max(b[3] for b in boxes),
            ))
        cached = self._bbox_cache
        if cached is None or cached[0] != self.version:
            cached = self._bbox_cache = (self.version, _nonzero_bbox(self.alpha))
        return self._widened(cached[1])

    def fingerprint(self) -> str:
        """Cheap stage-cache key: shape + mutation version + adjustment values."""
        h, w = self.alpha.shape[:2]
        adj_sig = ",".join(
            f"{k}={_adj_value(self.adjustments, k):.4f}" for k in _all_fingerprint_keys()
        )
        enabled_sig = int(self.enabled)
        group_sig = ""
        if self.is_group:
            group_sig = ":grp[" + "|".join(c.fingerprint() for c in self.components) + "]"
        amt = max(0.0, min(2.0, float(getattr(self, "amount", 1.0))))
        amt_sig = f":amt{amt:.3f}" if abs(amt - 1.0) > 1e-4 else ""
        if self.has_edge:
            amt_sig += f":edge{self.feather:.2f}/{self.grow:.2f}"
        return (
            f"mem:{int(h)}x{int(w)}:v{int(self.version)}:inv{int(self.invert)}"
            f":en{enabled_sig}:bl{self.blend}:k{self.kind}{amt_sig}{group_sig}:{adj_sig}"
        )


@dataclass
class MaskLayerStack:
    """Ordered list of MaskLayer, composited back-to-front."""

    layers: list = field(default_factory=list)
    # Set when the loader could not fit every layer the sidecar contained.
    # Such a stack is an INCOMPLETE view of the user's data, so writing it back
    # would destroy the layers that did not fit -- serialize_stack refuses.
    truncated: bool = field(default=False, compare=False)
    # Filled when truncated=True so the UI can say "loaded N of M" rather than
    # a vague "too many masks". Zeroes when the stack loaded cleanly.
    truncated_loaded: int = field(default=0, compare=False)
    truncated_total: int = field(default=0, compare=False)
    truncated_cap: int = field(default=0, compare=False)
    _composite_cache: Optional[tuple] = field(default=None, compare=False, repr=False)
    _prefix_cache: Optional[tuple] = field(default=None, compare=False, repr=False)

    def is_empty(self) -> bool:
        return not any(not layer.is_empty for layer in self.layers)

    def fingerprint(self) -> str:
        if not self.layers:
            return "empty"
        return "|".join(layer.fingerprint() for layer in self.layers)


def resolve_stack_from_adj(adj: Optional[dict]) -> Optional[MaskLayerStack]:
    """Prefer the live stack object; fall back to the XMP serial form."""
    if not adj:
        return None
    obj = adj.get(MASK_LAYERS_OBJ_KEY)
    if isinstance(obj, MaskLayerStack):
        return obj
    serial = adj.get(MASK_LAYERS_KEY)
    if not serial:
        return None
    from mask_layers_xmp import deserialize_stack_cached

    return deserialize_stack_cached(serial)


def resize_alpha_to(alpha: np.ndarray, height: int, width: int) -> np.ndarray:
    if alpha.shape == (height, width):
        return alpha
    import cv2

    return cv2.resize(alpha, (width, height), interpolation=cv2.INTER_LINEAR)


def _scaled_bbox(bbox: tuple, src_h: int, src_w: int, dst_h: int, dst_w: int) -> tuple:
    """Map a bbox from the mask's own resolution to a differently-sized target."""
    if (src_h, src_w) == (dst_h, dst_w):
        return bbox
    y0, y1, x0, x1 = bbox
    sy = dst_h / float(src_h)
    sx = dst_w / float(src_w)
    ty0 = max(0, int(np.floor(y0 * sy)))
    ty1 = min(dst_h, int(np.ceil(y1 * sy)))
    tx0 = max(0, int(np.floor(x0 * sx)))
    tx1 = min(dst_w, int(np.ceil(x1 * sx)))
    return (ty0, ty1, tx0, tx1)


def _blend_mask_region(base, adjusted, alpha, *, clip=False):
    from rawviewer_core_bridge import rust_mask_blend

    result = rust_mask_blend(base, adjusted, alpha, clip=clip)
    if result is not None:
        return result
    weight = (np.clip(alpha, 0.0, 1.0) if clip else alpha)[..., None]
    return base * (1.0 - weight) + adjusted * weight


def _composite_one_layer(
    img: np.ndarray,
    layer: "MaskLayer",
    *,
    row_offset: int = 0,
    full_height: int | None = None,
    preview: bool = True,
) -> np.ndarray:
    """Blend one layer's adjustment into ``img``, limited to its alpha bbox.

    Spatially-aware adjustments (Dehaze/Sharpness/Clarity/Defringe) render
    over a padded extraction region so their neighborhood ops see clean
    context, then only the tight bbox is cropped back out of that padded
    result before blending -- the pad-before-filter-crop-after pattern.

    ``row_offset`` / ``full_height`` support the banded edit pipeline: ``img``
    may be a horizontal strip of a taller frame. Without them, ``effective_alpha_at``
    would bilinear-squash the *whole* mask into the strip height, so a face
    painted mid-frame lands at the top of every band (drag lite looks right;
    settle/export jumps).
    """
    # effective_bbox, not bbox: an inverted layer applies everywhere outside
    # its painted region, so confining it to the painted bbox made Invert a
    # near no-op. See MaskLayer.effective_bbox.
    bbox = layer.effective_bbox()
    if bbox is None:
        return img
    mh, mw = layer.frame_shape()
    h, w = img.shape[:2]
    fh = int(full_height) if full_height is not None else h
    ro = int(row_offset)
    if fh < h:
        fh = h
        ro = 0

    # Scale bbox into the FULL frame, then intersect with this strip's rows.
    y0, y1, x0, x1 = _scaled_bbox(bbox, mh, mw, fh, w)
    band_y0, band_y1 = ro, ro + h
    y0 = max(y0, band_y0)
    y1 = min(y1, band_y1)
    x0 = max(0, x0)
    x1 = min(w, x1)
    if y1 <= y0 or x1 <= x0:
        return img

    # Local coords inside the strip buffer.
    ly0, ly1 = y0 - ro, y1 - ro

    # Apply Lightroom-style Master Amount multiplier (0.0..2.0) to all delta
    # sliders on this mask (BlurFocus is a focal plane position, never scaled).
    amt = max(0.0, min(2.0, float(getattr(layer, "amount", 1.0))))
    if amt < 1e-4:
        return img
    if abs(amt - 1.0) > 1e-4:
        eff_adj = {}
        for k, v in (layer.adjustments or {}).items():
            fv = float(v)
            if k == "BlurFocus":
                eff_adj[k] = fv
            elif k == "Temperature":
                # Temperature on a mask is absolute Kelvin (5500 K neutral),
                # not a 0-based delta; scale the excursion from neutral.
                eff_adj[k] = 5500.0 + (fv - 5500.0) * amt if fv > 1000.0 else fv * amt
            else:
                eff_adj[k] = fv * amt
    else:
        eff_adj = layer.adjustments

    pad = _spatial_pad_px(eff_adj, preview=preview)
    ey0, ey1 = max(0, ly0 - pad), min(h, ly1 + pad)
    ex0, ex1 = max(0, x0 - pad), min(w, x1 + pad)

    extraction = img[ey0:ey1, ex0:ex1]
    adjusted_padded = _apply_layer_adjustments(
        extraction, eff_adj, preview=preview
    )
    ry0, ry1, rx0, rx1 = ly0 - ey0, ly1 - ey0, x0 - ex0, x1 - ex0
    adjusted_region = adjusted_padded[ry0:ry1, rx0:rx1]

    alpha_full = layer.effective_alpha_at(fh, w)
    alpha_region = alpha_full[y0:y1, x0:x1]
    tight_region = img[ly0:ly1, x0:x1]

    even = float(eff_adj.get("SkinEven", 0.0))
    if even > 1e-4:
        adjusted_region = _apply_skin_even(adjusted_region, alpha_region, even)

    blur_amt = float(eff_adj.get("Blur", 0.0))
    if abs(blur_amt) > 1e-4:
        from raw_depth_blur import apply_mask_blur

        # Depth layers store nearness in alpha (1=near). Continuous CoC uses
        # that map + BlurFocus; Invert does not flip the depth axis — Focus
        # is how you pick the sharp plane. Other masks use effective coverage
        # as a soft blur weight (Smart Object + Invert → blur background).
        continuous = (getattr(layer, "source", "") or "") == "depth"
        if continuous:
            depth_full = layer.alpha_at(fh, w)
            weight = depth_full[y0:y1, x0:x1]
            focus = _adj_value(layer.adjustments, "BlurFocus") / 100.0
            # Two different weights, and conflating them was a bug. The BLUR
            # is continuous and covers the whole bbox (far stays blurred even
            # where nearness is 0), but every OTHER adjustment on this layer is
            # still masked by alpha -- so blur the alpha-blended image rather
            # than the fully-adjusted one.
            #
            # Blurring `adjusted_region` directly applied Exposure/Contrast/etc
            # at full strength across the entire bbox: a Depth mask at +1 EV
            # rendered as a correct gradient until you touched Blur, at which
            # point it became a flat +1 EV. Turning on Blur silently changed
            # what every other slider on the mask did.
            base = _blend_mask_region(tight_region, adjusted_region, alpha_region, clip=True)
            blended = apply_mask_blur(
                base,
                weight,
                blur_amt,
                continuous_depth=True,
                focus=focus,
                preview=preview,
            )
        else:
            blurred = apply_mask_blur(
                adjusted_region,
                alpha_region,
                blur_amt,
                continuous_depth=False,
                preview=preview,
            )
            # Variable blur already scaled by weight; still lerp so zero-
            # coverage pixels stay exact (avoids band quantization noise).
            blended = _blend_mask_region(tight_region, blurred, alpha_region, clip=True)
    else:
        blended = _blend_mask_region(tight_region, adjusted_region, alpha_region)

    if (ly0, ly1, x0, x1) == (0, h, 0, w):
        return blended
    out = img.copy()
    out[ly0:ly1, x0:x1] = blended
    return out


def stamp_mask_layer_brush(
    layer: MaskLayer,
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
    depth: Optional[np.ndarray] = None,
) -> tuple[int, int, int, int]:
    """Accumulate soft brush coverage into ``layer.alpha`` (max-blend, 0..1).

    Max-blend (not additive) matches raw_spot_heal.stamp_heal_brush's
    coverage semantics -- a mask layer's alpha means "how much of this
    pixel belongs to this region", not a signed accumulating strength like
    dodge/burn's exposure delta, so repeated overlapping stamps saturate
    toward full coverage rather than overshooting past it.

    Edge-assist (reused from raw_dodge_burn, same flood-fill-within-
    tolerance gate that keeps dodge/burn strokes from bleeding across a
    subject boundary) is optional since a mask's brush may deliberately
    want to paint across an edge (e.g. hand-erasing part of an AI mask).
    """
    from raw_dodge_burn import circular_brush_falloff

    h, w = layer.alpha.shape
    r = max(1.0, float(radius))
    x0 = max(0, int(cx - r - 1))
    x1 = min(w, int(cx + r + 2))
    y0 = max(0, int(cy - r - 1))
    y1 = min(h, int(cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)

    falloff = circular_brush_falloff(y0, y1, x0, x1, cx, cy, r, feather)

    if edge_assist and luminance is not None and luminance.shape[:2] == (h, w):
        from raw_dodge_burn import _edge_assist_gate

        falloff = falloff * _edge_assist_gate(
            luminance, y0, x0, y1, x1, cx, cy,
            luma_tol=luma_tol, chroma=chroma, depth=depth,
        )

    amount = np.clip(falloff * float(strength), 0.0, 1.0)
    region = layer.alpha[y0:y1, x0:x1]
    np.maximum(region, amount, out=region)
    np.clip(region, 0.0, 1.0, out=region)
    layer.touch()
    return (x0, y0, x1, y1)


def erase_mask_layer_brush(
    layer: MaskLayer,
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
    """Pull ``layer.alpha`` toward zero under a soft circular brush.

    Edge assist is intentionally ignored, matching ``erase_brush`` for
    dodge/burn: an eraser has to reach wherever paint went, including across
    the luminance edge assist was protecting. The guide args stay in the
    signature so callers need not special-case this brush against paint.
    """
    del luminance, chroma, edge_assist, luma_tol
    from raw_dodge_burn import circular_brush_falloff

    h, w = layer.alpha.shape
    r = max(1.0, float(radius))
    x0 = max(0, int(cx - r - 1))
    x1 = min(w, int(cx + r + 2))
    y0 = max(0, int(cy - r - 1))
    y1 = min(h, int(cy + r + 2))
    if x1 <= x0 or y1 <= y0:
        return (x0, y0, x1, y1)

    falloff = circular_brush_falloff(y0, y1, x0, x1, cx, cy, r, feather)

    region = layer.alpha[y0:y1, x0:x1]
    region *= np.clip(1.0 - falloff * float(strength), 0.0, 1.0)
    layer.touch()
    return (x0, y0, x1, y1)


def _composite_layers(
    img: np.ndarray,
    layers: list,
    *,
    row_offset: int = 0,
    full_height: int | None = None,
    preview: bool = True,
) -> np.ndarray:
    out = img
    for layer in layers:
        if layer.is_empty:
            continue
        out = _composite_one_layer(
            out,
            layer,
            row_offset=row_offset,
            full_height=full_height,
            preview=preview,
        )
    return out


def apply_mask_layers(
    img: np.ndarray,
    stack: Optional[MaskLayerStack],
    *,
    active_index: Optional[int] = None,
    row_offset: int = 0,
    full_height: int | None = None,
    preview: bool = True,
) -> np.ndarray:
    """Composite every enabled, non-empty layer's adjustment onto ``img``.

    No-op when the stack is None/empty -- callers can call this
    unconditionally, matching apply_dodge_burn's contract.

    ``active_index=None`` (settle / export / any tick not actively editing
    a mask): the whole composite is cached on the stack instance, keyed by
    (stack fingerprint, target shape, id(base image)) -- see the module
    docstring for why per-layer caching doesn't work here. An unrelated
    LATER slider tick (mask layers and everything upstream of them
    unchanged, so ``img`` is the same object as last call) is then a
    single cache lookup.

    ``active_index=i`` (a live brush stroke or slider drag on layer i):
    layers before ``i`` are served from a separate prefix cache (same
    id(img)-keyed shape), so the drag doesn't repay their cost every tick;
    only layer ``i`` and any layers stacked after it (the rare case)
    recompute. This result is intentionally NOT written to the full
    composite cache -- it's a mid-drag approximation the caller should
    replace with an active_index=None settle call once the drag ends.

    ``row_offset`` / ``full_height``: when ``img`` is a horizontal band of a
    taller frame (banded edit pipeline), pass the band's top row in the full
    frame and the full-frame height so alpha is sliced, not squashed.
    """
    if stack is None or stack.is_empty():
        return img
    h, w = img.shape[:2]
    fh = int(full_height) if full_height is not None else h
    ro = int(row_offset)
    if h > 0 and w > 0:
        if img.ndim == 3 and img.shape[2] >= 3:
            img_sig = (
                id(img),
                img.shape,
                str(img.dtype),
                float(img[0, 0, 0]),
                float(img[h // 2, w // 2, 1]),
                float(img[h - 1, w - 1, 2]),
                float(img[h // 3, w // 3, 0]),
            )
        else:
            img_sig = (
                id(img),
                img.shape,
                str(img.dtype),
                float(img[0, 0]),
                float(img[h // 2, w // 2]),
                float(img[h - 1, w - 1]),
            )
    else:
        img_sig = (id(img), img.shape, str(img.dtype))

    if active_index is None:
        cache_key = (stack.fingerprint(), h, w, img_sig, ro, fh, bool(preview))
        cached = stack._composite_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        out = _composite_layers(
            img, stack.layers, row_offset=ro, full_height=fh, preview=preview
        )
        stack._composite_cache = (cache_key, out)
        return out

    n = len(stack.layers)
    if n == 0:
        return img
    active_index = max(0, min(active_index, n - 1))
    prefix_layers = stack.layers[:active_index]
    prefix_fp = "|".join(l.fingerprint() for l in prefix_layers) if prefix_layers else "empty"
    prefix_key = (prefix_fp, h, w, img_sig, ro, fh, bool(preview))
    cached_prefix = stack._prefix_cache
    prefix_out = None
    if cached_prefix is not None and cached_prefix[0] == prefix_key:
        prefix_out = cached_prefix[1]
    if prefix_out is None:
        prefix_out = _composite_layers(
            img, prefix_layers, row_offset=ro, full_height=fh, preview=preview
        )
        stack._prefix_cache = (prefix_key, prefix_out)

    return _composite_layers(
        prefix_out,
        stack.layers[active_index:],
        row_offset=ro,
        full_height=fh,
        preview=preview,
    )
