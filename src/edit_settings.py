"""Which edit settings travel between photos: copy/paste groups and merging.

One filter for every path that moves settings from one photo to another (the
Adjust panel's Copy/Paste, pasting onto a gallery selection, saved presets),
so they cannot disagree about what "everything except the crop" means.

No Qt here: the merge runs on a worker thread.
"""

from __future__ import annotations

from film_negative import NEGATIVE_KEYS
from typing import Dict, Iterable, Tuple

from raw_adjustments import (
    AS_SHOT_TEMP_KEY,
    DEFAULT_ADJUSTMENTS,
    RECOVERY_BASELINE_KEY,
)
from raw_color_grade import (
    GRADE_BALANCE_KEY,
    GRADE_BLENDING_KEY,
    GRADE_KEYS,
    POINT_KEYS,
)
from raw_effects import GRAIN_KEYS
from raw_hsl import HSL_COLOR_NAMES
from raw_lut import LUT_AMOUNT_KEY, LUT_NAME_KEY, LUT_SPACE_KEY
from raw_tone_curve import (
    TONE_CURVE_BLUE_KEY,
    TONE_CURVE_GREEN_KEY,
    TONE_CURVE_RED_KEY,
    TONE_CURVE_SERIAL_KEY,
)

# "The source used its camera's own white balance." Kelvin alone cannot say
# that: 5200 K may be one photo's as-shot value and a strong warm cast on the
# next, so an as-shot source must leave each target at ITS as-shot value.
WB_AS_SHOT_MARK = "_wb_as_shot"

_CURVE_KEYS = (
    TONE_CURVE_SERIAL_KEY,
    TONE_CURVE_RED_KEY,
    TONE_CURVE_GREEN_KEY,
    TONE_CURVE_BLUE_KEY,
)
_STRING_KEYS = frozenset((*_CURVE_KEYS, LUT_NAME_KEY, LUT_SPACE_KEY))

GEOMETRY_GROUP = "geometry"

# (id, label, keys) in panel order.
SETTING_GROUPS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("white_balance", "White Balance", ("Temperature", "Tint")),
    (
        "light",
        "Light",
        (
            "Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012",
            "Whites2012", "Blacks2012", RECOVERY_BASELINE_KEY,
        ),
    ),
    (
        "curve",
        "Tone Curve",
        (
            "ParametricShadows", "ParametricDarks", "ParametricLights",
            "ParametricHighlights", *_CURVE_KEYS,
        ),
    ),
    ("color", "Vibrance & Saturation", ("Vibrance", "Saturation")),
    (
        "hsl",
        "Color Mixer (HSL)",
        tuple(
            f"{ch}Adjustment{c}"
            for ch in ("Hue", "Saturation", "Luminance")
            for c in HSL_COLOR_NAMES
        ),
    ),
    ("point_color", "Point Color", POINT_KEYS),
    ("grade", "Color Grading", GRADE_KEYS),
    (
        "effects",
        "Effects",
        ("Texture", "Clarity2012", "Dehaze", "PostCropVignetteAmount",
         "PostCropVignetteMidpoint", *GRAIN_KEYS),
    ),
    (
        "detail",
        "Sharpening & Noise",
        (
            "Sharpness", "LuminanceNoiseReduction", "ColorNoiseReduction",
            "DenoiseMethod", "DenoiseDetail", "AIDenoiseAmount",
        ),
    ),
    ("look", "Look (LUT) & Camera Match",
     (LUT_NAME_KEY, LUT_AMOUNT_KEY, LUT_SPACE_KEY, "CameraMatch")),
    ("lens", "Lens Corrections", ("LensCorrectionEnabled", "Defringe")),
    ("negative", "Film Negative", NEGATIVE_KEYS),
    (
        GEOMETRY_GROUP,
        "Crop & Transform",
        (
            "CropLeft", "CropRight", "CropTop", "CropBottom", "CropAngle",
            "PerspectiveVertical", "PerspectiveHorizontal", "Distortion",
            "AnamorphicRatio",
        ),
    ),
)

ALL_GROUPS = tuple(gid for gid, _label, _keys in SETTING_GROUPS)
# Framing belongs to the photo it was made for (Lightroom's default too).
DEFAULT_GROUPS = tuple(g for g in ALL_GROUPS if g != GEOMETRY_GROUP)

# Never copied: this file's own camera reference, and the strength of paint
# that itself stays on its photo.
NEVER_COPIED = frozenset({AS_SHOT_TEMP_KEY, "DodgeBurnStrength"})

_KEYS_BY_GROUP = {gid: keys for gid, _label, keys in SETTING_GROUPS}


def _default_for(key: str):
    if key in _STRING_KEYS:
        return ""
    return DEFAULT_ADJUSTMENTS.get(key, 0.0)


def _is_as_shot(adj: Dict) -> bool:
    ref = adj.get(AS_SHOT_TEMP_KEY)
    if ref is None:
        return False
    return abs(float(adj.get("Temperature", ref)) - float(ref)) <= 0.5


def capture_settings(adj: Dict, groups: Iterable[str] = DEFAULT_GROUPS) -> Dict:
    """The part of ``adj`` in ``groups``, with every key of a group present.

    Absent keys are filled with their default: a source with a straight tone
    curve carries no curve key at all, and pasting it must straighten the
    target's curve, not leave it.
    """
    adj = adj or {}
    out: Dict = {}
    for gid in groups:
        for key in _KEYS_BY_GROUP.get(gid, ()):
            value = adj.get(key)
            out[key] = _default_for(key) if value is None else value
    if "Temperature" in out and _is_as_shot(adj):
        del out["Temperature"]
        out[WB_AS_SHOT_MARK] = True
    return out


def merge_settings(target: Dict, clip: Dict) -> Dict:
    """``target`` (a full load of its photo) with the copied settings on top.

    Everything the clip does not name -- masks, healing, dodge/burn, crop --
    comes through unchanged. The sidecar writer rebuilds from the dict it is
    given, so ``target`` must be the complete load, never a partial one.
    """
    out = dict(target or {})
    for key, value in (clip or {}).items():
        if key == WB_AS_SHOT_MARK or key in NEVER_COPIED:
            continue
        out[key] = value
    if (clip or {}).get(WB_AS_SHOT_MARK):
        out["Temperature"] = float(
            out.get(AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS["Temperature"])
        )
    return out


def modified_groups(adj: Dict) -> Tuple[str, ...]:
    """Groups in which ``adj`` differs from an untouched photo."""
    found = []
    for gid, _label, keys in SETTING_GROUPS:
        for key in keys:
            if key == "Temperature":
                changed = not _is_as_shot(adj or {})
            elif key in (LUT_SPACE_KEY, "DenoiseDetail", "AIDenoiseAmount", "PostCropVignetteMidpoint",
                         "DenoiseMethod", "GrainSize", "GrainFrequency",
                         GRADE_BALANCE_KEY, GRADE_BLENDING_KEY):
                continue  # qualifies another setting; no effect on its own
            else:
                value = (adj or {}).get(key)
                default = _default_for(key)
                value = default if value is None else value
                if isinstance(default, str):
                    changed = str(value).strip() != ""
                else:
                    changed = abs(float(value) - float(default)) > 1e-4
            if changed:
                found.append(gid)
                break
    return tuple(found)


def drop_companion_duplicates(paths: Iterable[str], is_raw, sidecar_of) -> list:
    """One entry per sidecar, and no JPEG whose RAW is also in the list.

    A stacked RAW+JPEG pair arrives as two paths but is one photo to the
    user; its edits live with the RAW. Two RAWs of one name (CR3 + DNG) share
    a sidecar, and merging into it twice would record a wrong undo step.
    """
    import os

    paths = [p for p in paths if p]
    raw_stems = {
        os.path.normcase(os.path.splitext(os.path.abspath(p))[0])
        for p in paths
        if is_raw(p)
    }
    out, seen = [], set()
    for p in paths:
        stem = os.path.normcase(os.path.splitext(os.path.abspath(p))[0])
        if not is_raw(p) and stem in raw_stems:
            continue
        sidecar = os.path.normcase(os.path.abspath(sidecar_of(p) or p))
        if sidecar in seen:
            continue
        seen.add(sidecar)
        out.append(p)
    return out
