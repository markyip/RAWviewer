"""
RAW adjustments parser and NumPy math helper.
Applies Exposure, Contrast, Highlights, Shadows, Whites, Blacks, Temp, Tint, Saturation, and Vibrance.
"""

from __future__ import annotations

import logging
import math
import os
from rawpy_gil import rawpy_imread_warm, read_white_balance
import tempfile
import time
import threading
import unicodedata
import zlib
from contextlib import contextmanager
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

logger = logging.getLogger(__name__)

# Per-sidecar-path locks serializing write_xmp_rating/write_xmp_adjustments.
# Both read the existing file, compute a full replacement in memory, then
# os.replace() it -- os.replace() is atomic against corruption but not
# against a lost update, so two writers to the SAME sidecar racing (e.g. a
# background export-time adjustments save and a same-moment rating click)
# could each read-before-the-other's-write and one would silently clobber
# the other's change. Not capped/evicted like other per-path caches in this
# codebase: a Lock is a few hundred bytes (thousands of files in a session
# is still negligible), and evicting one while another thread might still
# hold a reference to it would defeat the whole point -- a second thread
# creating a fresh Lock for the same path after eviction would no longer be
# synchronized with the first.
_xmp_write_locks: Dict[str, "_SidecarLock"] = {}
_xmp_write_locks_guard = threading.Lock()

# The AI editing server is a program of its own, so a lock in this one is not enough.
_LOCK_SLOTS = 64
_LOCK_WAIT_SECONDS = 5.0


def _open_lock_file(slot: int):
    """Wait for and take lock file ``slot``; None if it cannot be had (then go on without)."""
    fh = None
    try:
        folder = os.path.join(os.path.expanduser("~"), ".rawviewer", "locks")
        os.makedirs(folder, exist_ok=True)
        fh = open(os.path.join(folder, f"{slot:02d}.lock"), "ab")
        deadline = time.monotonic() + _LOCK_WAIT_SECONDS
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except OSError:
                if time.monotonic() >= deadline:
                    logger.warning("Sidecar lock %02d is still taken; going on without it", slot)
                    break
                time.sleep(0.003)
    except OSError as exc:
        logger.debug("No sidecar lock file: %s", exc)
    if fh is not None:
        fh.close()
    return None


class _SidecarLock:
    """One sidecar's lock, across threads and programs. The holder may take it again."""

    def __init__(self, key: str) -> None:
        self._slot = zlib.crc32(unicodedata.normalize("NFC", key).casefold().encode("utf-8", "replace")) % _LOCK_SLOTS
        self._threads = threading.RLock()
        self._depth = 0
        self._file = None

    def __enter__(self):
        self._threads.acquire()
        self._depth += 1
        if self._depth == 1:
            self._file = _open_lock_file(self._slot)
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0 and self._file is not None:
            self._file.close()  # lets go of the lock, as does the program ending
            self._file = None
        self._threads.release()


def _xmp_write_lock(xmp_path: str) -> _SidecarLock:
    key = os.path.normcase(os.path.realpath(xmp_path)) if xmp_path else ""
    with _xmp_write_locks_guard:
        lock = _xmp_write_locks.get(key)
        if lock is None:
            lock = _xmp_write_locks[key] = _SidecarLock(key)
        return lock


DEFAULT_ADJUSTMENTS: Dict[str, float] = {
    "Exposure2012": 0.0,
    "Contrast2012": 0.0,
    "Highlights2012": 0.0,
    "Shadows2012": 0.0,
    "Whites2012": 0.0,
    "Blacks2012": 0.0,
    "Temperature": 5500.0,
    "Tint": 0.0,
    "Saturation": 0.0,
    "Vibrance": 0.0,
    "Sharpness": 0.0,
    "Clarity2012": 0.0,
    "Defringe": 0.0,
    "ColorNoiseReduction": 0.0,
    "LuminanceNoiseReduction": 0.0,
    # AI denoise detail preservation (export-only): 0 = maximum smoothness,
    # 100 = maximum original fine detail. Drives the half-res AI denoise
    # edge-weighted high-frequency restore gain in onnx_scunet.process().
    "DenoiseDetail": 50.0,
    # AI denoise amount: 0 = original untouched, 100 = full model output.
    # Blends the model result with the input, like Lightroom's Denoise Amount.
    "AIDenoiseAmount": 100.0,
    "ParametricShadows": 0.0,
    "ParametricDarks": 0.0,
    "ParametricLights": 0.0,
    "ParametricHighlights": 0.0,
    # Off by default -- an automatic geometry change should never apply
    # silently. Baked into the decoded edit base at decode time (see
    # unified_image_processor.decode_raw_edit_base), not a per-tick pipeline
    # adjustment -- see raw_lens_correction.py.
    "LensCorrectionEnabled": 0.0,
    # Camera Match (camera_match.py): on by default for new edits so Adjust
    # opens looking like the camera JPEG. Sidecars written before it existed
    # load with it OFF (load_adjustments_for_file) so their look is unchanged.
    "CameraMatch": 1.0,
    "DenoiseMethod": 0.0,
    # Geometry (see raw_transform.py): straighten + keystone perspective +
    # per-edge crop insets. Applied once at the head of both pipelines;
    # always stays within the original pixel frame (auto inscribed-rect crop).
    "CropAngle": 0.0,
    "PerspectiveVertical": 0.0,
    "PerspectiveHorizontal": 0.0,
    "CropLeft": 0.0,
    "CropRight": 0.0,
    "CropTop": 0.0,
    "CropBottom": 0.0,
    # Manual radial lens distortion, -100..+100 (see raw_transform.py).
    # Positive corrects PINCUSHION (telephoto bowing lines inward), negative
    # corrects BARREL (wide-angle bulge). Independent of the automatic
    # profile-based LensCorrectionEnabled above, which is baked in at decode
    # time and only fires when a lens profile actually matches -- this is the
    # by-hand fallback for every lens that has no profile.
    "Distortion": 0.0,
    # Anamorphic lens desqueeze factor (1.0 = Off, 1.33 = 1.33x, 1.5 = 1.5x, 1.6 = 1.6x, 2.0 = 2.0x).
    "AnamorphicRatio": 1.0,
    # Dodge & burn stops-per-mask-unit (see raw_dodge_burn.py). The mask
    # itself (a base64 PNG blob, potentially large) is NOT a plain numeric
    # attribute -- it's stored as its own XMP child element, mirroring
    # ToneCurvePV2012 (see write_xmp_adjustments / parse_dodge_burn_mask_from_xmp).
    "DodgeBurnStrength": 1.75,
    # Look / effects (see raw_effects.py) — display-linear after tone-map.
    "PostCropVignetteAmount": 0.0,
    "PostCropVignetteMidpoint": 50.0,
    "Dehaze": 0.0,
    # Creative 3D LUT amount 0–100 (see raw_lut.py). LUT basename is a string
    # key (CreativeLUTName), handled like tone-curve serials — not in this float map.
    "CreativeLUTAmount": 0.0,
}

from film_negative import NEGATIVE_DEFAULTS  # noqa: E402

DEFAULT_ADJUSTMENTS.update(NEGATIVE_DEFAULTS)

from raw_hsl import HSL_COLOR_NAMES  # noqa: E402

for _hsl_color in HSL_COLOR_NAMES:
    DEFAULT_ADJUSTMENTS[f"HueAdjustment{_hsl_color}"] = 0.0
    DEFAULT_ADJUSTMENTS[f"SaturationAdjustment{_hsl_color}"] = 0.0
    DEFAULT_ADJUSTMENTS[f"LuminanceAdjustment{_hsl_color}"] = 0.0

from raw_color_grade import (  # noqa: E402
    GRADE_BALANCE_KEY,
    GRADE_BLENDING_KEY,
    GRADE_DEFAULTS,
    GRADE_REGIONS,
    POINT_DEFAULTS,
)
from raw_effects import GRAIN_DEFAULTS  # noqa: E402

DEFAULT_ADJUSTMENTS["Texture"] = 0.0
DEFAULT_ADJUSTMENTS.update(GRAIN_DEFAULTS)
DEFAULT_ADJUSTMENTS.update(GRADE_DEFAULTS)
DEFAULT_ADJUSTMENTS.update(POINT_DEFAULTS)

RELEVANT_ADJUSTMENT_KEYS = frozenset(DEFAULT_ADJUSTMENTS.keys())
AS_SHOT_TEMP_KEY = "AsShotTemperature"

# Common photographic white-balance presets (Kelvin). These are industry-
# standard illuminant targets (Lightroom-style), not EXIF enums — cameras
# rarely store "Cloudy"/"Shade" as a named mode with a reliable K value.
# "As Shot" uses read_as_shot_temperature() / AsShotTemperature from EXIF.
WB_PRESETS: tuple[tuple[str, float | None], ...] = (
    ("As Shot", None),
    ("Daylight", 5500.0),
    ("Cloudy", 6500.0),
    ("Shade", 7500.0),
    ("Tungsten", 2850.0),
    ("Fluorescent", 3800.0),
    ("Flash", 5500.0),
)
CHROMA_NR_ON_VALUE = 50.0
ANAMORPHIC_DESQUEEZE_PRESETS: tuple[tuple[str, float], ...] = (
    ("Off (1.0x)", 1.0),
    ("1.33x", 1.33),
    ("1.5x", 1.5),
    ("1.6x", 1.6),
    ("2.0x", 2.0),
)
RECOVERY_BASELINE_KEY = "_recovery_baseline"
# UI hints when recovery look is on (local S/H recovery ≈ these PV2012 readouts).
RECOVERY_BASELINE_SHADOWS2012 = 40.0
RECOVERY_BASELINE_HIGHLIGHTS2012 = -35.0

_PV2012_TONE_SLIDER_KEYS = frozenset(
    {
        "Contrast2012",
        "Highlights2012",
        "Shadows2012",
        "Whites2012",
        "Blacks2012",
        "ParametricShadows",
        "ParametricDarks",
        "ParametricLights",
        "ParametricHighlights",
    }
)

# Sliders that disable recovery tone when moved (Highlights/Shadows are hint-only while recovery on).
_PV2012_RECOVERY_EXCLUSIVE_KEYS = _PV2012_TONE_SLIDER_KEYS - {
    "Highlights2012",
    "Shadows2012",
}


def tone_curve_serial_is_active(serial: object) -> bool:
    """True when a tone-curve serial encodes a non-identity edit."""
    text = str(serial or "").strip()
    if not text:
        return False
    from raw_tone_curve import (
        deserialize_tone_curve_points,
        is_identity_tone_curve_points,
    )

    points = deserialize_tone_curve_points(text)
    if len(points) < 2:
        return False
    return not is_identity_tone_curve_points(points)


def uses_recovery_tone_map(adj: dict[str, float] | None) -> bool:
    """True when adjust should use P-key recovery tone instead of Reinhard + PV2012."""
    if not adj:
        return False
    if float(adj.get(RECOVERY_BASELINE_KEY, 0.0)) <= 0.5:
        return False
    from raw_tone_curve import CHANNEL_CURVE_KEYS, TONE_CURVE_SERIAL_KEY

    if tone_curve_serial_is_active(adj.get(TONE_CURVE_SERIAL_KEY)):
        return False
    for key in CHANNEL_CURVE_KEYS:
        if tone_curve_serial_is_active(adj.get(key)):
            return False
    for key in _PV2012_RECOVERY_EXCLUSIVE_KEYS:
        default = float(DEFAULT_ADJUSTMENTS.get(key, 0.0))
        if abs(float(adj.get(key, default)) - default) > 1e-4:
            return False
    return True


def recovery_baseline_slider_hints() -> dict[str, float]:
    """PV2012 Highlights/Shadows readouts shown when recovery look is enabled."""
    return {
        "Shadows2012": RECOVERY_BASELINE_SHADOWS2012,
        "Highlights2012": RECOVERY_BASELINE_HIGHLIGHTS2012,
    }


def is_pv2012_tone_slider(key: str) -> bool:
    return key in _PV2012_TONE_SLIDER_KEYS

CRS_NS = "http://ns.adobe.com/camera-raw-settings/1.0/"
# What RAWviewer wrote until 2026-12-21: missing the "ns.", so Lightroom never
# saw our edits nor we its. Still read (_normalize_crs_namespace), never written.
OLD_CRS_NS = "http://adobe.com/camera-raw-settings/1.0/"
# RAWviewer's own develop keys (no Adobe equivalent) live in a private
# namespace so they can never clash with a current or future Adobe name.
# Sidecars written before 4.0 kept them under crs:; both are read.
RV_NS = "https://rawviewer.app/ns/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
X_NS = "adobe:ns:meta/"
XMP_NS = "http://ns.adobe.com/xap/1.0/"
DC_NS = "http://purl.org/dc/elements/1.1/"
EXIF_NS = "http://ns.adobe.com/exif/1.0/"
PHOTOSHOP_NS = "http://ns.adobe.com/photoshop/1.0/"
# Registered once here, so every writer below keeps the usual prefixes.
ET.register_namespace("exif", EXIF_NS)
ET.register_namespace("photoshop", PHOTOSHOP_NS)


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    minimum: int
    maximum: int
    default_value: float
    single_step: int
    slider_to_value: Callable[[int], float]
    value_to_slider: Callable[[float], int]
    format_value: Callable[[float], str]
    tooltip: str = ""


def _slider_linear(
    key: str,
    label: str,
    minimum: int,
    maximum: int,
    default: float,
    *,
    scale: float = 1.0,
    fmt: Callable[[float], str] | None = None,
    tooltip: str = "",
) -> SliderSpec:
    def slider_to_value(v: int) -> float:
        return float(v) * scale

    def value_to_slider(v: float) -> int:
        return int(round(float(v) / scale))

    return SliderSpec(
        key=key,
        label=label,
        minimum=minimum,
        maximum=maximum,
        default_value=default,
        single_step=max(1, int(round(scale * 10)) if scale < 1 else 1),
        slider_to_value=slider_to_value,
        value_to_slider=value_to_slider,
        format_value=fmt or (lambda x: f"{x:+.0f}"),
        tooltip=tooltip,
    )


SLIDER_SPECS: tuple[SliderSpec, ...] = (
    _slider_linear("Exposure2012", "Exposure", -500, 500, 0.0, scale=0.01, fmt=lambda x: f"{x:+.2f}"),
    _slider_linear("Contrast2012", "Contrast", -100, 100, 0.0),
    _slider_linear(
        "Highlights2012",
        "Highlights",
        -100,
        100,
        0.0,
        tooltip=(
            "Compress or lift scene-linear highlights, including a clipped "
            "single channel (RGB×same gain — hue is kept).\n"
            "The edit base is LibRaw Reconstruct (browse-matched brightness), "
            "so recovered CFA chroma is already in the buffer. Opening Adjust "
            "is not the P-key preview (Reconstruct + polish + exposure anchor)."
        ),
    ),
    _slider_linear(
        "Shadows2012",
        "Shadows",
        -100,
        100,
        0.0,
        tooltip=(
            "Lift or crush scene-linear shadows (luminance-masked).\n"
            "Not the P-key recovery preview, which uses Reconstruct + polish "
            "and does not move this slider."
        ),
    ),
    _slider_linear("Whites2012", "Whites", -100, 100, 0.0),
    _slider_linear("Blacks2012", "Blacks", -100, 100, 0.0),
    _slider_linear("ParametricShadows", "PV Shad", -100, 100, 0.0),
    _slider_linear("ParametricDarks", "PV Dark", -100, 100, 0.0),
    _slider_linear("ParametricLights", "PV Light", -100, 100, 0.0),
    _slider_linear(
        "ParametricHighlights",
        "PV High",
        -100,
        100,
        0.0,
        tooltip=(
            "Tone-curve highlight region (ParametricHighlights). "
            "Not the Light-panel Highlights slider (Highlights2012)."
        ),
    ),
    SliderSpec(
        key="Temperature",
        label="Temp",
        minimum=2000,
        maximum=12000,
        default_value=5500.0,
        single_step=50,
        slider_to_value=lambda v: float(v),
        value_to_slider=lambda v: int(round(float(v))),
        format_value=lambda x: f"{int(round(x))}K",
    ),
    _slider_linear("Tint", "Tint", -150, 150, 0.0),
    _slider_linear("Saturation", "Saturation", -100, 100, 0.0),
    _slider_linear("Vibrance", "Vibrance", -100, 100, 0.0),
    _slider_linear("Sharpness", "Sharpness", 0, 150, 0.0, fmt=lambda x: f"{x:.0f}"),
    _slider_linear(
        "Texture", "Texture", -100, 100, 0.0,
        tooltip="Bring out or soften medium-size detail such as skin, bark or hair",
    ),
    _slider_linear("Clarity2012", "Clarity", -100, 100, 0.0),
    _slider_linear("Defringe", "Defringe", 0, 100, 0.0),
    _slider_linear("LuminanceNoiseReduction", "Luma NR", 0, 100, 0.0, fmt=lambda x: f"{x:.0f}"),
    _slider_linear(
        "AIDenoiseAmount",
        "AI Amount",
        0,
        100,
        100.0,
        fmt=lambda x: f"{x:.0f}",
        tooltip="Blend of the AI denoise result with the original (0 = original, 100 = full denoise).",
    ),
    _slider_linear("DenoiseDetail", "AI Detail", 0, 100, 50.0, fmt=lambda x: f"{x:.0f}"),
    # Transform (raw_transform.py). Straighten in 0.1-degree steps; keystone
    # sliders mirror Lightroom's slider-based Transform panel; crop insets as
    # per-edge percentages (stored as fractions).
    _slider_linear("CropAngle", "Straighten", -450, 450, 0.0, scale=0.1, fmt=lambda x: f"{x:+.1f}°"),
    _slider_linear("PerspectiveVertical", "Vertical", -100, 100, 0.0),
    _slider_linear("PerspectiveHorizontal", "Horizontal", -100, 100, 0.0),
    _slider_linear("Distortion", "Distortion", -100, 100, 0.0),
    # Per-edge crop-inset sliders were removed by request: cropping stays out
    # of the UI until a proper interactive overlay (visible crop rectangle
    # with drag handles) exists. raw_transform.apply_geometry still honors
    # the keys, so the future overlay only needs to write them.
    # (Crop overlay writes CropLeft/Right/Top/Bottom; no numeric sliders.)
    _slider_linear("PostCropVignetteAmount", "Vignette", -100, 100, 0.0),
    _slider_linear(
        "PostCropVignetteMidpoint",
        "Midpoint",
        0,
        100,
        50.0,
        fmt=lambda x: f"{x:.0f}",
    ),
    _slider_linear("Dehaze", "Dehaze", -100, 100, 0.0),
    _slider_linear("GrainAmount", "Grain", 0, 100, 0.0, fmt=lambda x: f"{x:.0f}"),
    _slider_linear("GrainSize", "Grain Size", 0, 100, 25.0, fmt=lambda x: f"{x:.0f}"),
    _slider_linear("GrainFrequency", "Roughness", 0, 100, 50.0, fmt=lambda x: f"{x:.0f}"),
    *(
        spec
        for _id, _label, _hue, _sat, _lum in GRADE_REGIONS
        for spec in (
            _slider_linear(_hue, "Hue", 0, 360, 0.0, fmt=lambda x: f"{x:.0f}°"),
            _slider_linear(_sat, "Saturation", 0, 100, 0.0, fmt=lambda x: f"{x:.0f}"),
            _slider_linear(_lum, "Luminance", -100, 100, 0.0),
        )
    ),
    _slider_linear(
        GRADE_BLENDING_KEY, "Blending", 0, 100, 50.0, fmt=lambda x: f"{x:.0f}",
        tooltip="How far the shadow, midtone and highlight tints overlap",
    ),
    _slider_linear(
        GRADE_BALANCE_KEY, "Balance", -100, 100, 0.0,
        tooltip="Right: more of the picture counts as highlights. Left: as shadows",
    ),
)


def resolve_xmp_path(image_path: str) -> str:
    """Sidecar path next to the image (Lightroom-style basename.xmp or image.ext.xmp)."""
    if not image_path:
        return ""
    companion = image_path + ".xmp"
    if os.path.isfile(companion):
        return companion
    from common_image_loader import is_raw_file
    if is_raw_file(image_path):
        stem_xmp = os.path.splitext(image_path)[0] + ".xmp"
        if os.path.isfile(stem_xmp):
            return stem_xmp
    return companion


def editing_features_enabled() -> bool:
    """Whether the Adjust panel, XMP writes, and edit export are available.

    On by default on the development branch
    (``RAWVIEWER_ENABLE_EDITING=0`` to disable). Rating read/write and plain
    browse/export-without-adjustments stay available either way.
    """
    return os.environ.get("RAWVIEWER_ENABLE_EDITING", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def sidecar_adjustments_enabled() -> bool:
    """Whether browse/full-res display applies saved XMP edit sliders to pixels.

    Off by default (RAWVIEWER_SIDECAR_ADJUST=1 to enable): saved XMP edits
    render ONLY inside the Adjust panel (explicit
    `apply_sidecar_adjustments=True` callers). Browse surfaces show the
    original pixels — gallery tiles and single-view non-RAW show the embedded
    JPEG as shot, the RAW tier shows the unadjusted raw decode. Rendering
    edits per-tier produced visible mismatches between the thumbnail and the
    single-image edited version (tone pipeline differs at thumbnail scale),
    which was worse than not previewing edits at all. Requires
    `editing_features_enabled()` even when the env var opts in.
    """
    if not editing_features_enabled():
        return False
    return os.environ.get("RAWVIEWER_SIDECAR_ADJUST", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def edited_previews_enabled() -> bool:
    """Whether gallery tiles and the fit preview render saved XMP edits.

    Off by default (RAWVIEWER_EDITED_PREVIEWS=1 to enable): edits render only
    in the Adjust panel; browse tiers show original pixels (see
    sidecar_adjustments_enabled for why — tier-to-tier edit rendering
    mismatched). Applied at display/delivery time only -- adjusted pixels are
    never written back to any pixel cache, so there is no stale-thumbnail
    invalidation problem: re-editing simply changes what the next delivery
    applies.
    """
    if not editing_features_enabled():
        return False
    return os.environ.get("RAWVIEWER_EDITED_PREVIEWS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


_SRGB_DECODE_LUT = None


def _decode_srgb_uint8_to_linear(arr: np.ndarray) -> np.ndarray:
    """Standard sRGB EOTF, uint8 [0,255] -> linear [0,1] float32.

    Gallery/thumbnail buffers for RAW files are the camera's embedded JPEG
    (extract_embedded_jpeg_by_scan / rawpy.extract_thumb) or, absent that,
    LibRaw's own raw.postprocess() output -- both approximately sRGB gamma
    (~2.2 with a linear toe), NOT the app's own dcraw-style BT.709
    linear16->uint8 encode from fast_raw_decode._gamma_lut8. This function
    used to invert THAT LUT (see git history), which assumes an input this
    code path never actually receives: the flatter BT.709 shadow curve,
    inverted, overestimates linear values versus the steeper true sRGB toe,
    so the reconstructed "linear" buffer was too bright even before edits --
    then process_linear_edit_buffer's exposure/tone stage (built for a
    genuinely linear-RAW input, e.g. decode_raw_edit_base) amplified that
    overestimate further, making edited gallery thumbnails visibly brighter
    than the same edit applied in single view (which decodes true
    scene-linear RAW, never through an 8-bit round trip at all). Report:
    "thumbnail preview brightness significantly higher than edited image."
    """
    global _SRGB_DECODE_LUT
    if _SRGB_DECODE_LUT is None:
        c = np.arange(256, dtype=np.float64) / 255.0
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        _SRGB_DECODE_LUT = lin.astype(np.float32)
    return _SRGB_DECODE_LUT[arr]


import threading
import weakref

# id(arr) -> weakref to that exact array.
#
# This was a bare set of id()s, which was wrong in BOTH directions. numpy
# hands the same address back for the next same-shaped allocation, so a fresh
# preview at a recycled address was read as "already adjusted" and skipped its
# XMP edits. And the overflow guard called set.pop(), which removes an
# ARBITRARY element -- often a live, still-in-flight buffer -- so that one got
# adjusted a second time.
#
# The weakref settles identity (a recycled address cannot match, because the
# referent is dead or different) and the finalizer keeps the map from growing,
# which removes the need to evict live entries at all.
_already_adjusted_ids: "dict[int, weakref.ref]" = {}
_already_adjusted_lock = threading.Lock()


def mark_array_as_already_adjusted(arr):
    if arr is None:
        return
    key = id(arr)

    def _drop(_ref, _key=key):
        with _already_adjusted_lock:
            _already_adjusted_ids.pop(_key, None)

    try:
        ref = weakref.ref(arr, _drop)
    except TypeError:
        # Not weak-referenceable: better to re-apply than to record a mark
        # that can never be validated.
        return
    with _already_adjusted_lock:
        _already_adjusted_ids[key] = ref


def is_array_already_adjusted(arr) -> bool:
    """Whether THIS array object was marked -- not merely its address."""
    if arr is None:
        return False
    with _already_adjusted_lock:
        ref = _already_adjusted_ids.get(id(arr))
    return ref is not None and ref() is arr

def apply_saved_edits_for_display(file_path: str, arr):
    """Apply saved XMP edits to a display-bound uint8 RGB ndarray."""
    if is_array_already_adjusted(arr):
        return arr
    """Apply saved XMP edits to a display-bound uint8 RGB ndarray.

    Returns the input unchanged when previews-with-edits is disabled, the
    file is not RAW, the file has no (non-default) saved adjustments, or the
    buffer is not an ndarray (QImage branches skip). Never raises. Callers
    must NOT persist the result into pixel caches -- caches hold the
    unadjusted base.

    RAW-only by contract: sidecars are resolved by BASENAME (Lightroom
    convention), so a JPEG sharing its basename with an edited RAW resolves
    to the RAW's sidecar -- without this gate the JPEG's gallery tile showed
    the RAW's edits applied to it ("also flagged as edited" report). Edits
    can only ever be created for RAW files (the Adjust panel requires a
    demosaiced RAW base), so non-RAW is always pass-through.

    Renders through the REAL scene-linear pipeline (sRGB decode ->
    process_linear_edit_buffer -> linear_to_display_uint8), not the legacy
    gamma-space approximation: the gamma path's tone math diverges visibly
    from the Adjust panel's render (reported as the gallery/fit preview
    being "way off" from the edited image). Working from an already
    tone-curved camera JPEG is still an approximation of the true RAW edit
    base, but the tone/color processing applied on top is now the same code
    the editor runs. The uint8->linear decode uses the standard sRGB EOTF,
    matching the actual gamma of the embedded-JPEG/LibRaw-postprocess
    thumbnail buffers this function receives (see
    _decode_srgb_uint8_to_linear's docstring for why the BT.709 LUT this
    used previously was the wrong inverse and made edited thumbnails read
    brighter than the true edited image).
    """
    try:
        if arr is None or not hasattr(arr, "shape") or not edited_previews_enabled():
            return arr
        from common_image_loader import is_raw_file

        if not is_raw_file(file_path):
            return arr
        # Sidecar existence FIRST (two isfile checks, ~0.05ms). Going straight
        # to load_adjustments_for_file ran read_as_shot_temperature -- a full
        # EXIF parse of the RAW file -- for EVERY delivered gallery tile,
        # edited or not, before the is_default early-out could save it. On a
        # cold session that extra per-tile file-open competed with thumbnail
        # extraction on the same disk: "gallery scrolling slower than before".
        xmp_path = resolve_xmp_path(file_path)
        if not (xmp_path and os.path.isfile(xmp_path)):
            return arr
        adj = load_adjustments_for_file(file_path)
        if is_default_adjustments(adj):
            return arr
        from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer

        lin = _decode_srgb_uint8_to_linear(np.ascontiguousarray(arr))
        out = process_linear_edit_buffer(lin, adj, preview=True)
        rendered = linear_to_display_uint8(out, adj)
        mark_array_as_already_adjusted(rendered)
        return rendered
    except Exception:
        return arr



def _parse_rating_value(raw: object) -> int:
    if raw is None:
        return 0
    try:
        text = str(raw).strip()
        if not text:
            return 0
        return max(0, min(5, int(float(text.split()[0]))))
    except (TypeError, ValueError):
        return 0


_XMP_ROOT_CACHE: "OrderedDict[str, tuple[tuple[int, int, int], object]]" = OrderedDict()
_XMP_ROOT_CACHE_MAX = 8
_XMP_ROOT_CACHE_LOCK = threading.Lock()
_XMP_ROOT_CACHE_GEN = 0  # counts writes, so a read overtaken by one is not kept


_OLD_CRS_FLAG = "rawviewer-old-crs"  # on a cached (never written) root only
_WB_LOCALS = ("WhiteBalance", "Temperature", "Tint")
_CROP_LOCALS = ("HasCrop", "CropLeft", "CropTop", "CropRight", "CropBottom", "CropAngle")


def _top_descriptions(root) -> list:
    """The photo's own rdf:Description elements (direct children of rdf:RDF).

    Lightroom nests more of them inside crs:Look and its masks, with their own
    Exposure2012 / ToneCurvePV2012; those are not the photo's settings.
    """
    out = []
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.split("}")[-1] == "RDF":
            out += [c for c in el if isinstance(c.tag, str) and c.tag.split("}")[-1] == "Description"]
    return out


def _process_version(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _normalize_crs_namespace(root) -> bool:
    """Move OLD_CRS_NS settings to Adobe's namespace in place; True if there were any.

    A file can hold both (Lightroom's settings plus an older RAWviewer's). For
    a key in both, the old one wins: it is what RAWviewer has been showing.
    Crop and white balance are each taken as a whole, since their keys only
    mean something together. Android's XmpSidecar.normalizeCrs is the same rule.
    """
    old, new = "{" + OLD_CRS_NS + "}", "{" + CRS_NS + "}"
    descs = _top_descriptions(root)
    names = set()
    marked = False
    for d in descs:
        names.update(k[len(old):] for k in d.attrib if k.startswith(old))
        names.update(c.tag[len(old):] for c in d if isinstance(c.tag, str) and c.tag.startswith(old))
        marked = marked or "{" + RV_NS + "}" + TEMPERATURE_FORMAT_KEY in d.attrib
    if not names:
        return False
    drop = set(names)
    if names & set(_CROP_LOCALS):
        drop.update(_CROP_LOCALS)
    # Without the direction marker a kept Adobe Temperature would be taken for
    # one of our old, reversed ones.
    if names & set(_WB_LOCALS) or not marked:
        drop.update(_WB_LOCALS)
    adobe_pv = max((_process_version(d.get(new + "ProcessVersion")) for d in descs), default=0.0)
    for d in descs:
        for k in [k for k in d.attrib if k.startswith(new) and k[len(new):] in drop]:
            if k != new + "ProcessVersion":
                del d.attrib[k]
        for c in [c for c in d if isinstance(c.tag, str) and c.tag.startswith(new) and c.tag[len(new):] in drop]:
            d.remove(c)
        for k in [k for k in d.attrib if k.startswith(old)]:
            v = d.attrib.pop(k)
            if k != old + "ProcessVersion" or _process_version(v) > adobe_pv:
                d.set(new + k[len(old):], v)
        for c in d:
            if isinstance(c.tag, str) and c.tag.startswith(old):
                c.tag = new + c.tag[len(old):]
    return True


def forget_cached_sidecar(xmp_path: str) -> None:
    """Drop the parsed copy of a sidecar that was just written.

    Its time and size are not enough to notice: memory cards (FAT32) count time in
    steps of two seconds, and +0.50 is as long as +0.60.
    """
    global _XMP_ROOT_CACHE_GEN
    wanted = os.path.normcase(os.path.abspath(xmp_path))
    with _XMP_ROOT_CACHE_LOCK:
        _XMP_ROOT_CACHE_GEN += 1
        for key in [k for k in _XMP_ROOT_CACHE if os.path.normcase(os.path.abspath(k)) == wanted]:
            del _XMP_ROOT_CACHE[key]


def _cached_xmp_root(xmp_path: str):
    """Parsed root element for a sidecar, memoised on (mtime_ns, size, file id).

    A single ``load_adjustments_for_file`` calls ~11 different parse helpers,
    each of which used to re-read and re-parse the whole sidecar.  On a mask-
    heavy sidecar (>1 MB of base64 PNG) that parse dominates load time, so the
    root is shared across helpers instead.

    Callers must treat the returned tree as read-only -- the sidecar *write*
    path mutates its tree and so deliberately parses its own fresh copy.
    Returns ``None`` if the file is missing or malformed.
    """
    if not xmp_path:
        return None
    generation = _XMP_ROOT_CACHE_GEN
    try:
        st = os.stat(xmp_path)
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size, st.st_ino)
    with _XMP_ROOT_CACHE_LOCK:
        hit = _XMP_ROOT_CACHE.get(xmp_path)
        if hit is not None and hit[0] == sig:
            _XMP_ROOT_CACHE.move_to_end(xmp_path)
            return hit[1]
    try:
        root = ET.parse(xmp_path).getroot()
        if _normalize_crs_namespace(root):
            root.set(_OLD_CRS_FLAG, "1")
    except Exception:
        return None
    with _XMP_ROOT_CACHE_LOCK:
        if generation != _XMP_ROOT_CACHE_GEN:
            return root
        _XMP_ROOT_CACHE[xmp_path] = (sig, root)
        _XMP_ROOT_CACHE.move_to_end(xmp_path)
        while len(_XMP_ROOT_CACHE) > _XMP_ROOT_CACHE_MAX:
            _XMP_ROOT_CACHE.popitem(last=False)
    return root


def parse_xmp_catalog(xmp_path: str) -> tuple[int, str, list[str]]:
    """One sidecar parse: rating, color label, keywords.

    Skips missing files. Walks rdf:Description attributes and *direct*
    children only so mask-heavy sidecars are not fully iterated.
    """
    if not xmp_path or not os.path.isfile(xmp_path):
        return 0, "", []
    try:
        from xmp_catalog import normalize_color_label, normalize_keywords

        root = _cached_xmp_root(xmp_path)
        if root is None:
            return 0, "", []
        rating = 0
        label = ""
        words: list[str] = []
        for desc in root.findall(f".//{{{RDF_NS}}}Description"):
            for key, val in desc.attrib.items():
                local_key = key.split("}", 1)[-1] if "}" in key else key.split(":")[-1]
                if local_key == "Rating" and not rating:
                    rating = _parse_rating_value(val)
                elif local_key == "Label" and not label:
                    label = normalize_color_label(val)
            if not rating:
                rating_el = desc.find(f"{{{XMP_NS}}}Rating")
                if rating_el is not None and rating_el.text:
                    rating = _parse_rating_value(rating_el.text)
            if not label:
                label_el = desc.find(f"{{{XMP_NS}}}Label")
                if label_el is not None and label_el.text:
                    label = normalize_color_label(label_el.text)
            for child in list(desc):
                local = child.tag.split("}", 1)[-1] if "}" in child.tag else child.tag
                if local != "subject":
                    continue
                for li in child:
                    li_local = li.tag.split("}", 1)[-1] if "}" in li.tag else li.tag
                    if li_local == "Bag":
                        for bag_li in li:
                            bag_local = (
                                bag_li.tag.split("}", 1)[-1]
                                if "}" in bag_li.tag
                                else bag_li.tag
                            )
                            if bag_local == "li" and (bag_li.text or "").strip():
                                words.append(bag_li.text.strip())
                    elif li_local == "li" and (li.text or "").strip():
                        words.append(li.text.strip())
        return rating, label, normalize_keywords(words)
    except Exception:
        return 0, "", []


def parse_xmp_rating(xmp_path: str) -> int:
    """Parse xmp:Rating from a sidecar without loading adjustment sliders."""
    rating, _, _ = parse_xmp_catalog(xmp_path)
    return rating


def load_rating_for_file(image_path: str) -> int:
    """Lightweight star rating from the image's XMP sidecar (no edit sliders)."""
    return parse_xmp_rating(resolve_xmp_path(image_path))


def write_xmp_rating(xmp_path: str, rating: int) -> None:
    """Write (or clear) xmp:Rating in a sidecar, preserving everything else.

    Independent of editing_features_enabled() -- ratings must persist even
    in browse-only builds that never touch the crs adjustment sliders.
    Edits the existing tree in place rather than rebuilding it (unlike
    write_xmp_adjustments) so a rating set here survives untouched even if
    the sidecar also holds crs sliders / tone curve / dodge-burn data from
    a build with editing enabled.

    Holds this sidecar's write lock for the whole read-modify-write so a
    concurrent write_xmp_adjustments() call (runs on the export worker
    thread) can't interleave with this one and lose either change -- see
    the _xmp_write_lock module comment.
    """
    if not xmp_path:
        raise ValueError("Invalid xmp path")
    with _xmp_write_lock(xmp_path):
        _write_xmp_rating_locked(xmp_path, rating)


def _write_xmp_rating_locked(xmp_path: str, rating: int) -> None:
    rating = max(0, min(5, int(rating)))

    ET.register_namespace("x", X_NS)
    ET.register_namespace("rdf", RDF_NS)
    ET.register_namespace("crs", CRS_NS)
    ET.register_namespace("rv", RV_NS)
    ET.register_namespace("xmp", XMP_NS)
    ET.register_namespace("dc", DC_NS)

    root = None
    if os.path.isfile(xmp_path):
        root = _parse_sidecar_for_update(xmp_path)

    if root is None:
        if rating == 0:
            return
        root = ET.Element(f"{{{X_NS}}}xmpmeta")
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    else:
        desc = _find_or_create_rdf_description(root)

    for other in _top_descriptions(root):
        if other is not desc:
            _set_xmp_rating_on_desc(other, 0)
    _set_xmp_rating_on_desc(desc, rating)
    if _sidecar_is_empty(root):
        if os.path.isfile(xmp_path):
            os.remove(xmp_path)
        return

    tree = ET.ElementTree(root)
    parent = os.path.dirname(os.path.abspath(xmp_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Atomic write -- see write_xmp_adjustments for why (crash/race safety).
    fd, tmp_path = tempfile.mkstemp(
        dir=parent or None, prefix=os.path.basename(xmp_path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            tree.write(f, encoding="utf-8", xml_declaration=True)
        _replace_with_retry(tmp_path, xmp_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def write_rating_for_file(image_path: str, rating: int) -> None:
    """Persist a star rating (0-5) to the image's XMP sidecar."""
    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    write_xmp_rating(xmp_path, rating)


def _set_xmp_rating_on_desc(desc: ET.Element, rating: int) -> None:
    rating_attr = f"{{{XMP_NS}}}Rating"
    rating = max(0, min(5, int(rating)))
    if rating > 0:
        desc.set(rating_attr, str(rating))
    else:
        desc.attrib.pop(rating_attr, None)
        for child in list(desc):
            local = child.tag.split("}", 1)[-1] if "}" in child.tag else child.tag
            if local == "Rating":
                desc.remove(child)


def _set_xmp_label_on_desc(desc: ET.Element, label: str) -> None:
    from xmp_catalog import normalize_color_label

    label_attr = f"{{{XMP_NS}}}Label"
    label = normalize_color_label(label)
    if label:
        desc.set(label_attr, label)
    else:
        desc.attrib.pop(label_attr, None)
        for child in list(desc):
            local = child.tag.split("}", 1)[-1] if "}" in child.tag else child.tag
            if local == "Label":
                desc.remove(child)


def _set_dc_subject_on_desc(desc: ET.Element, keywords: list[str]) -> None:
    from xmp_catalog import normalize_keywords

    keywords = normalize_keywords(keywords)
    for child in list(desc):
        local = child.tag.split("}", 1)[-1] if "}" in child.tag else child.tag
        if local == "subject":
            desc.remove(child)
    if not keywords:
        return
    subj = ET.SubElement(desc, f"{{{DC_NS}}}subject")
    bag = ET.SubElement(subj, f"{{{RDF_NS}}}Bag")
    for word in keywords:
        li = ET.SubElement(bag, f"{{{RDF_NS}}}li")
        li.text = word


def _parse_sidecar_for_update(xmp_path: str):
    """The sidecar's root, or None when there is nothing in it to keep.

    A damaged sidecar (cut short by a sync or a crash) may still hold most of
    an edit, so it is kept as ``<name>.damaged`` before a new one is written.
    A file that cannot be read at all raises: it must not be replaced.
    """
    for wait in (0.05, 0.1, None):
        try:
            return ET.parse(xmp_path).getroot()
        except (ET.ParseError, LookupError, ValueError) as exc:
            error = exc
        if wait is not None:
            time.sleep(wait)  # another program may be half way through saving it
    with open(xmp_path, "rb") as f:
        data = f.read()
    if not data.strip():
        return None
    n = 0
    while True:
        kept = f"{xmp_path}.damaged{n or ''}"
        try:
            with open(kept, "xb") as f:
                f.write(data)
            break
        except FileExistsError:
            with open(kept, "rb") as f:
                if f.read() == data:
                    break
            n += 1
    logger.warning("Sidecar %s is damaged (%s); kept as %s", xmp_path, error, kept)
    return None


def _sidecar_is_empty(root: ET.Element) -> bool:
    """Whether none of the sidecar's Descriptions holds anything to keep."""
    return all(_sidecar_description_is_empty(d) for d in _top_descriptions(root))


def _sidecar_description_is_empty(desc: ET.Element) -> bool:
    """True when the Description holds nothing worth keeping on disk."""
    rating_attr = f"{{{XMP_NS}}}Rating"
    label_attr = f"{{{XMP_NS}}}Label"
    try:
        # != 0, not > 0: a Bridge/Lightroom reject is "-1" and must keep
        # the sidecar alive.
        if int(desc.attrib.get(rating_attr) or 0) != 0:
            return False
    except ValueError:
        if desc.attrib.get(rating_attr):
            return False
    if str(desc.attrib.get(label_attr) or "").strip():
        return False
    for attr in desc.attrib:
        if attr in (f"{{{RDF_NS}}}about", rating_attr, label_attr):
            continue
        return False
    if len(list(desc)) > 0:
        return False
    return True


def parse_xmp_label(xmp_path: str) -> str:
    _, label, _ = parse_xmp_catalog(xmp_path)
    return label


def load_label_for_file(image_path: str) -> str:
    return parse_xmp_label(resolve_xmp_path(image_path))


def parse_xmp_keywords(xmp_path: str) -> list[str]:
    _, _, keywords = parse_xmp_catalog(xmp_path)
    return keywords


def load_keywords_for_file(image_path: str) -> list[str]:
    return parse_xmp_keywords(resolve_xmp_path(image_path))


def load_catalog_for_file(image_path: str) -> tuple[int, str, list[str]]:
    """Rating, color label, and keywords from one sidecar parse (or skip)."""
    return parse_xmp_catalog(resolve_xmp_path(image_path))


def write_xmp_label(xmp_path: str, label: str) -> None:
    if not xmp_path:
        raise ValueError("Invalid xmp path")
    with _xmp_write_lock(xmp_path):
        _write_xmp_label_locked(xmp_path, label)


def _write_xmp_label_locked(xmp_path: str, label: str) -> None:
    from xmp_catalog import normalize_color_label

    label = normalize_color_label(label)
    ET.register_namespace("x", X_NS)
    ET.register_namespace("rdf", RDF_NS)
    ET.register_namespace("crs", CRS_NS)
    ET.register_namespace("rv", RV_NS)
    ET.register_namespace("xmp", XMP_NS)
    ET.register_namespace("dc", DC_NS)

    root = None
    if os.path.isfile(xmp_path):
        root = _parse_sidecar_for_update(xmp_path)
    if root is None:
        if not label:
            return
        root = ET.Element(f"{{{X_NS}}}xmpmeta")
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    else:
        desc = _find_or_create_rdf_description(root)
    for other in _top_descriptions(root):
        if other is not desc:
            _set_xmp_label_on_desc(other, "")
    _set_xmp_label_on_desc(desc, label)
    if _sidecar_is_empty(root):
        if os.path.isfile(xmp_path):
            os.remove(xmp_path)
        return
    _write_xmp_tree_atomic(root, xmp_path)


def write_label_for_file(image_path: str, label: str) -> None:
    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    write_xmp_label(xmp_path, label)


def write_xmp_keywords(xmp_path: str, keywords: list[str]) -> None:
    if not xmp_path:
        raise ValueError("Invalid xmp path")
    with _xmp_write_lock(xmp_path):
        _write_xmp_keywords_locked(xmp_path, keywords)


def _write_xmp_keywords_locked(xmp_path: str, keywords: list[str]) -> None:
    from xmp_catalog import normalize_keywords

    keywords = normalize_keywords(keywords)
    ET.register_namespace("x", X_NS)
    ET.register_namespace("rdf", RDF_NS)
    ET.register_namespace("crs", CRS_NS)
    ET.register_namespace("rv", RV_NS)
    ET.register_namespace("xmp", XMP_NS)
    ET.register_namespace("dc", DC_NS)

    root = None
    if os.path.isfile(xmp_path):
        root = _parse_sidecar_for_update(xmp_path)
    if root is None:
        if not keywords:
            return
        root = ET.Element(f"{{{X_NS}}}xmpmeta")
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    else:
        desc = _find_or_create_rdf_description(root)
    for other in _top_descriptions(root):
        if other is not desc:
            _set_dc_subject_on_desc(other, [])
    _set_dc_subject_on_desc(desc, keywords)
    if _sidecar_is_empty(root):
        if os.path.isfile(xmp_path):
            os.remove(xmp_path)
        return
    _write_xmp_tree_atomic(root, xmp_path)


def write_keywords_for_file(image_path: str, keywords: list[str]) -> None:
    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    write_xmp_keywords(xmp_path, keywords)


# Photo information: what each field is called in dc:.
PHOTO_INFO_TEXTS = {
    "title": "title",
    "caption": "description",
    "creator": "creator",
    "copyright": "rights",
}
# Where Lightroom keeps the capture time, in the order it is trusted here.
_CAPTURE_TIME_NAMES = (
    (EXIF_NS, "DateTimeOriginal"),
    (PHOTOSHOP_NS, "DateCreated"),
    (XMP_NS, "CreateDate"),
)
_XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"


def _dc_text_of(el: ET.Element) -> str:
    """The text of a dc: element: its x-default language, or its names joined."""
    items = list(el.iter(f"{{{RDF_NS}}}li"))
    if not items:
        return (el.text or "").strip()
    if el.tag == f"{{{DC_NS}}}creator":
        return "; ".join(t for t in ((li.text or "").strip() for li in items) if t)
    chosen = next((li for li in items if li.get(_XML_LANG, "").lower() == "x-default"), items[0])
    return (chosen.text or "").strip()


def photo_info_from_xmp_root(root) -> Dict[str, str]:
    """Title, caption, creator, copyright and capture time an XMP tree states.

    A field it does not mention is left out; "" is one that was emptied on
    purpose. The time is as written: ``2024-05-01T10:20:30.25+08:00``.
    """
    out: Dict[str, str] = {}
    descs = _top_descriptions(root)
    for field, local in PHOTO_INFO_TEXTS.items():
        name = f"{{{DC_NS}}}{local}"
        for desc in descs:
            el = desc.find(name)
            if el is not None:
                out[field] = _dc_text_of(el)
                break
            if name in desc.attrib:
                out[field] = desc.attrib[name].strip()
                break
    # xmp:CreateDate alone is when the file was digitised or made, not taken.
    for uri, local in _CAPTURE_TIME_NAMES[:2]:
        name = f"{{{uri}}}{local}"
        for desc in descs:
            value = (desc.get(name) or desc.findtext(name) or "").strip()
            if "T" in value and "capture_time" not in out:  # a date alone is no time
                out["capture_time"] = value
    return out


def parse_xmp_photo_info(xmp_path: str) -> Dict[str, str]:
    root = _cached_xmp_root(xmp_path)
    return {} if root is None else photo_info_from_xmp_root(root)


def load_photo_info_for_file(image_path: str) -> Dict[str, str]:
    """Photo information in the image's sidecar (see photo_info_from_xmp_root)."""
    return parse_xmp_photo_info(resolve_xmp_path(image_path))


def write_xmp_photo_info(xmp_path: str, changes: Dict[str, "str | None"]) -> None:
    """Change the named photo information fields; every other field stays.

    ``None`` takes a field out of the sidecar, so what the photo file says
    counts again. "" keeps it there as empty, which hides the file's own text.
    """
    if not xmp_path:
        raise ValueError("Invalid xmp path")
    unknown = set(changes) - set(PHOTO_INFO_TEXTS) - {"capture_time"}
    if unknown:
        raise ValueError(f"Unknown photo information: {sorted(unknown)}")
    if not changes:
        return
    with _xmp_write_lock(xmp_path):
        _write_xmp_photo_info_locked(xmp_path, changes)


def _write_xmp_photo_info_locked(xmp_path: str, changes: Dict[str, "str | None"]) -> None:
    _register_xmp_namespaces()
    root = None
    if os.path.isfile(xmp_path):
        root = _parse_sidecar_for_update(xmp_path)
    if root is None:
        if all(value is None for value in changes.values()):
            return
        root = ET.Element(f"{{{X_NS}}}xmpmeta")
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    else:
        desc = _find_or_create_rdf_description(root)
    descs = _top_descriptions(root) or [desc]
    for field, value in changes.items():
        if field == "capture_time":
            for uri, local in _CAPTURE_TIME_NAMES:
                name = f"{{{uri}}}{local}"
                _drop_field(descs, name)
                if value:
                    desc.set(name, value)
        else:
            _set_dc_text(descs, desc, PHOTO_INFO_TEXTS[field], value)
    if _sidecar_is_empty(root):
        if os.path.isfile(xmp_path):
            os.remove(xmp_path)
            forget_cached_sidecar(xmp_path)
        return
    _write_xmp_tree_atomic(root, xmp_path)


def _drop_field(descs: list, name: str) -> None:
    for d in descs:
        d.attrib.pop(name, None)
        for child in d.findall(name):
            d.remove(child)


def _set_dc_text(descs: list, desc: ET.Element, local: str, value: "str | None") -> None:
    name = f"{{{DC_NS}}}{local}"
    li_tag = f"{{{RDF_NS}}}li"
    if value and local != "creator":
        # Other languages in there are not ours: only the default one changes.
        alt = next((a for d in descs for a in d.findall(f"{name}/{{{RDF_NS}}}Alt")), None)
        if alt is not None and len(alt):
            li = next((x for x in alt if x.get(_XML_LANG, "").lower() == "x-default"), None)
            if li is None:
                li = ET.Element(li_tag, {_XML_LANG: "x-default"})
                alt.insert(0, li)
            old = li.text
            for x in alt:
                if x is li or (old and x.text == old):  # XMP repeats the default under its language
                    x.text = value
            return
    _drop_field(descs, name)
    if value is None:
        return
    el = ET.SubElement(desc, name)
    if local == "creator":
        seq = ET.SubElement(el, f"{{{RDF_NS}}}Seq")
        for person in [p.strip() for p in value.split(";") if p.strip()] or [""]:
            ET.SubElement(seq, li_tag).text = person
    else:
        alt = ET.SubElement(el, f"{{{RDF_NS}}}Alt")
        ET.SubElement(alt, li_tag, {_XML_LANG: "x-default"}).text = value


def write_photo_info_for_file(image_path: str, changes: Dict[str, "str | None"]) -> None:
    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    write_xmp_photo_info(xmp_path, changes)


# Per-path memo for read_as_shot_temperature: the value is a per-file constant
# (as-shot metadata), but computing it may need a rawpy.imread -- which ran on
# the GUI thread on EVERY panel sync (a 100-900ms stall per file open), and
# ran WITHOUT _rawpy_global_lock (racing worker decodes; every other imread in
# the app serializes on that lock). Session-scoped LRU (one float per path).
_AS_SHOT_TEMP_CACHE: "OrderedDict[str, float]" = OrderedDict()
_AS_SHOT_TEMP_CACHE_MAX = 2048


def _as_shot_temp_cache_put(cache_key: str, value: float) -> None:
    _AS_SHOT_TEMP_CACHE[cache_key] = float(value)
    _AS_SHOT_TEMP_CACHE.move_to_end(cache_key)
    while len(_AS_SHOT_TEMP_CACHE) > _AS_SHOT_TEMP_CACHE_MAX:
        _AS_SHOT_TEMP_CACHE.popitem(last=False)


def read_as_shot_temperature(image_path: str) -> float:
    """Best-effort as-shot CCT from EXIF or RAW metadata (not a UI preset)."""
    if not image_path:
        return DEFAULT_ADJUSTMENTS["Temperature"]
    cache_key = os.path.normcase(os.path.abspath(image_path))
    cached = _AS_SHOT_TEMP_CACHE.get(cache_key)
    if cached is not None:
        _AS_SHOT_TEMP_CACHE.move_to_end(cache_key)
        return cached
    result = DEFAULT_ADJUSTMENTS["Temperature"]
    resolved = False
    try:
        import metadata_backend

        tags = metadata_backend.process_file_from_path(image_path, details=False)
        for tag in (
            "EXIF ColorTemperature",
            "MakerNote ColorTemperature",
            "EXIF WB_RGGBLevelsAsShot",
        ):
            raw = tags.get(tag)
            if raw is None:
                continue
            if tag.endswith("ColorTemperature"):
                val = int(float(str(raw).split()[0]))
                if 2000 <= val <= 12000:
                    result = float(val)
                    resolved = True
                    break
    except Exception:
        pass
    if not resolved:
        try:
            balance = read_white_balance(image_path)
            if balance is None:
                from enhanced_raw_processor import _rawpy_global_lock

                with _rawpy_global_lock:
                    raw_ctx = rawpy_imread_warm(image_path)
                with raw_ctx as raw:
                    balance = raw.camera_whitebalance[:3], raw.daylight_whitebalance[:3]
            cam, day = (np.array(b, dtype=np.float64) for b in balance)
            if np.all(cam > 0) and np.all(day > 0):
                rb_cam = cam[0] / cam[2]
                rb_day = day[0] / day[2]
                ratio = rb_cam / max(rb_day, 1e-6)
                est = 5500.0 * (ratio ** -0.35)
                result = float(np.clip(est, 2000.0, 12000.0))
        except Exception:
            pass
    _as_shot_temp_cache_put(cache_key, result)
    return result


def _parse_point_curve_from_xmp(xmp_path: str, tag_name: str) -> str:
    """Read a crs:<tag_name> point list → 'x,y;x,y' serialized string.

    Shared by the main luminance curve (ToneCurvePV2012) and the three
    Standard-mode channel curves (ToneCurvePV2012Red/Green/Blue) -- same
    XMP shape (an rdf:Seq of "x, y" li entries), different tag name.
    """
    if not xmp_path or not os.path.isfile(xmp_path):
        return ""
    from raw_tone_curve import serialize_tone_curve_points

    points: list[tuple[float, float]] = []
    try:
        root = _cached_xmp_root(xmp_path)
        if root is None:
            return ""
        ns = {
            "rdf": RDF_NS,
            "crs": CRS_NS,
        }
        for desc in _top_descriptions(root):
            for child in desc:
                tag = child.tag
                local_key = tag.split("}")[-1] if "}" in tag else tag.split(":")[-1]
                if local_key != tag_name:
                    continue
                for li in child.findall(".//rdf:li", ns):
                    if not li.text:
                        continue
                    parts = [p.strip() for p in li.text.replace(" ", "").split(",")]
                    if len(parts) < 2:
                        continue
                    try:
                        points.append((float(parts[0]), float(parts[1])))
                    except ValueError:
                        continue
    except Exception:
        return ""
    return serialize_tone_curve_points(points)


def parse_tone_curve_pv2012_from_xmp(xmp_path: str) -> str:
    """Read crs:ToneCurvePV2012 point list → 'x,y;x,y' serialized string."""
    return _parse_point_curve_from_xmp(xmp_path, "ToneCurvePV2012")


def parse_dodge_burn_mask_from_xmp(xmp_path: str) -> str:
    """Read the custom DodgeBurnMask child element -> base64 PNG string."""
    return _parse_crs_child_text_from_xmp(xmp_path, "DodgeBurnMask")


def parse_spot_heal_mask_from_xmp(xmp_path: str) -> str:
    """Read the custom SpotHealMask child element -> base64 PNG string."""
    return _parse_crs_child_text_from_xmp(xmp_path, "SpotHealMask")


def parse_mask_layers_from_xmp(xmp_path: str) -> str:
    """Read the custom RVMaskLayers child element -> JSON string (see mask_layers_xmp.py)."""
    return _parse_crs_child_text_from_xmp(xmp_path, "RVMaskLayers")


def _parse_crs_child_text_from_xmp(xmp_path: str, local_name: str) -> str:
    if not xmp_path or not os.path.isfile(xmp_path) or not local_name:
        return ""
    try:
        root = _cached_xmp_root(xmp_path)
        if root is None:
            return ""
        for desc in _top_descriptions(root):
            for child in desc:
                tag = child.tag
                local_key = tag.split("}")[-1] if "}" in tag else tag.split(":")[-1]
                if local_key == local_name and child.text:
                    return child.text.strip()
    except Exception:
        pass
    return ""

def parse_creative_lut_name_from_xmp(xmp_path: str) -> str:
    """Read rv:CreativeLUTName (or pre-4.0 crs:): basename of a managed .cube."""
    return _parse_crs_string_from_xmp(xmp_path, "CreativeLUTName")


def parse_creative_lut_space_from_xmp(xmp_path: str) -> str:
    """Read rv:CreativeLUTWorkingSpace (or pre-4.0 crs:): ``Rec709`` / ``Linear``."""
    return _parse_crs_string_from_xmp(xmp_path, "CreativeLUTWorkingSpace")


def _parse_crs_string_from_xmp(xmp_path: str, local_name: str) -> str:
    if not xmp_path or not os.path.isfile(xmp_path) or not local_name:
        return ""
    try:
        root = _cached_xmp_root(xmp_path)
        if root is None:
            return ""
        for desc in _top_descriptions(root):
            for key, val in desc.attrib.items():
                local_key = key.split("}")[-1] if "}" in key else key.split(":")[-1]
                if local_key == local_name and val:
                    return str(val).strip()
            for child in desc:
                tag = child.tag
                local_key = tag.split("}")[-1] if "}" in tag else tag.split(":")[-1]
                if local_key == local_name and child.text:
                    return child.text.strip()
    except Exception:
        pass
    return ""


def xmp_temperature_is_legacy(xmp_path: str, *, rv_only: bool = False) -> bool:
    """True when the sidecar's Kelvin Temperature uses RAWviewer's old direction.

    Sidecars written since the flip carry rv:RVTemperatureFormat. Without it,
    a sidecar is RAWviewer-authored (old direction) when it has any rv: key
    (every RAWviewer develop write adds rv:CameraMatch), or uses OLD_CRS_NS
    (only RAWviewer did) and lacks crs:HasCrop; anything else is Adobe's own
    and already uses Lightroom's direction. A Lightroom sidecar later re-saved by
    an old RAWviewer is indistinguishable from a RAWviewer one and is treated
    as RAWviewer's.

    ``rv_only`` drops the missing-HasCrop rule, for preset files: Lightroom
    presets usually carry no crop settings at all.
    """
    if not xmp_path or not os.path.isfile(xmp_path):
        return False
    try:
        root = _cached_xmp_root(xmp_path)
    except Exception:
        return False
    if root is None:
        return False
    rv_prefix = "{" + RV_NS + "}"
    has_rv = False
    has_crop_flag = False
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.startswith(rv_prefix):
            if el.tag[len(rv_prefix):] == TEMPERATURE_FORMAT_KEY:
                return False
            has_rv = True
        for key in el.attrib:
            if key.startswith(rv_prefix):
                if key[len(rv_prefix):] == TEMPERATURE_FORMAT_KEY:
                    return False
                has_rv = True
            elif key == "{" + CRS_NS + "}HasCrop":
                has_crop_flag = True
    return has_rv or (not rv_only and not has_crop_flag and root.get(_OLD_CRS_FLAG) is not None)


def _convert_legacy_mask_temperatures(serial: str) -> str:
    """Rewrite old-direction mask Temperatures (absolute K, 5500 neutral) in RVMaskLayers JSON."""
    import json

    try:
        data = json.loads(serial)
    except Exception:
        return serial
    neutral = float(DEFAULT_ADJUSTMENTS["Temperature"])
    changed = False

    def walk(node):
        nonlocal changed
        if isinstance(node, dict):
            adjs = node.get("adjustments")
            if isinstance(adjs, dict) and "Temperature" in adjs:
                try:
                    t = float(adjs["Temperature"])
                except (TypeError, ValueError):
                    t = 0.0
                if t > 1000.0:
                    adjs["Temperature"] = legacy_temperature_to_current(t, neutral)
                    changed = True
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return json.dumps(data) if changed else serial


def load_adjustments_from_xmp(xmp_path: str) -> Dict[str, float]:
    """Load edit settings from an arbitrary XMP file (sidecar or managed preset).

    Does not invent AsShotTemperature — callers that apply onto an image should
    keep the current file's as-shot reference. Omits nothing the sidecar path
    would load (sliders, tone curves, LUT name, dodge/burn mask).
    """
    adj: Dict[str, float] = dict(DEFAULT_ADJUSTMENTS)
    if not xmp_path or not os.path.isfile(xmp_path):
        return adj
    parsed = parse_xmp_adjustments(xmp_path)
    adj.update(parsed)
    from raw_tone_curve import (
        TONE_CURVE_BLUE_KEY,
        TONE_CURVE_GREEN_KEY,
        TONE_CURVE_RED_KEY,
        TONE_CURVE_SERIAL_KEY,
    )

    serial = parse_tone_curve_pv2012_from_xmp(xmp_path)
    if serial:
        adj[TONE_CURVE_SERIAL_KEY] = serial
    for key, tag in (
        (TONE_CURVE_RED_KEY, "ToneCurvePV2012Red"),
        (TONE_CURVE_GREEN_KEY, "ToneCurvePV2012Green"),
        (TONE_CURVE_BLUE_KEY, "ToneCurvePV2012Blue"),
    ):
        ch = _parse_point_curve_from_xmp(xmp_path, tag)
        if ch:
            adj[key] = ch
    from raw_dodge_burn import MASK_KEY

    mask_serial = parse_dodge_burn_mask_from_xmp(xmp_path)
    if mask_serial:
        adj[MASK_KEY] = mask_serial
    from raw_spot_heal import MASK_KEY as HEAL_MASK_KEY

    heal_serial = parse_spot_heal_mask_from_xmp(xmp_path)
    if heal_serial:
        adj[HEAL_MASK_KEY] = heal_serial
    from raw_mask_layers import MASK_LAYERS_KEY

    mask_layers_serial = parse_mask_layers_from_xmp(xmp_path)
    if mask_layers_serial:
        if xmp_temperature_is_legacy(xmp_path):
            mask_layers_serial = _convert_legacy_mask_temperatures(mask_layers_serial)
        adj[MASK_LAYERS_KEY] = mask_layers_serial
    from raw_lut import LUT_NAME_KEY, LUT_SPACE_DEFAULT, LUT_SPACE_KEY

    lut_name = parse_creative_lut_name_from_xmp(xmp_path)
    if lut_name:
        adj[LUT_NAME_KEY] = lut_name
    lut_space = parse_creative_lut_space_from_xmp(xmp_path)
    if lut_space:
        adj[LUT_SPACE_KEY] = lut_space
    elif lut_name:
        adj[LUT_SPACE_KEY] = LUT_SPACE_DEFAULT
    return adj


_PROFILE_STALE_WARNED: set = set()


def _warn_if_profile_decode_stale(prof, make, model, iso_val, image_path) -> None:
    """Log once per profile when the decode it was calibrated against changed.

    Once per key, not once per file: this runs for every image from the body,
    and a per-file warning would bury the one line that matters under a
    folder's worth of duplicates. The profile is still applied -- it is the
    user's measurement and may well still be closer than nothing; what is not
    acceptable is the change happening silently.
    """
    try:
        from color_calibration import normalize_camera_key, profile_decode_mismatch

        reason = profile_decode_mismatch(prof, image_path)
        if not reason:
            return
        key = normalize_camera_key(make, model, iso=iso_val)
        if key in _PROFILE_STALE_WARNED:
            return
        _PROFILE_STALE_WARNED.add(key)
        logger.warning(
            "[CALIBRATION] Camera profile for %s may no longer match this "
            "decode: %s (still applied)",
            key,
            reason,
        )
    except Exception:
        pass


# Sidecars found damaged, as they were then: not waited for again until they change.
_DAMAGED_SIDECARS: Dict[str, tuple] = {}


def _sidecar_unreadable(xmp_path: str) -> bool:
    """Whether the sidecar exists but cannot be read, after giving a program that
    is half way through saving it a moment to finish."""
    if not xmp_path or _cached_xmp_root(xmp_path) is not None:
        return False
    for wait in (0.05, 0.1, None):
        try:
            st = os.stat(xmp_path)
        except OSError:
            return False
        sig = (st.st_mtime_ns, st.st_size)
        if _DAMAGED_SIDECARS.get(xmp_path) == sig:
            return True
        if wait is None:
            _DAMAGED_SIDECARS[xmp_path] = sig
            return True
        time.sleep(wait)
        if _cached_xmp_root(xmp_path) is not None:
            _DAMAGED_SIDECARS.pop(xmp_path, None)
            return False
    return True


def sidecar_unreadable(image_path: str) -> bool:
    """Whether ``image_path`` has a sidecar whose edits cannot be read right now.
    What was loaded for it are defaults, and must not be saved over the real edit."""
    return _sidecar_unreadable(resolve_xmp_path(image_path))


def sidecar_has_edits(xmp_path: str) -> bool:
    """Whether the sidecar holds develop settings, not just stars, labels, keywords
    or saved versions. One that cannot be read counts: there may be an edit in it."""
    if not xmp_path or not os.path.isfile(xmp_path):
        return False
    return (
        _sidecar_unreadable(xmp_path)
        or bool(parse_xmp_adjustments(xmp_path))
        or not is_default_adjustments_for_sidecar(load_adjustments_from_xmp(xmp_path))
    )


def load_adjustments_for_file(image_path: str) -> Dict[str, float]:
    adj = dict(DEFAULT_ADJUSTMENTS)
    as_shot = read_as_shot_temperature(image_path)
    adj[AS_SHOT_TEMP_KEY] = as_shot
    xmp_path = resolve_xmp_path(image_path)
    has_xmp_temp = False
    if xmp_path and os.path.isfile(xmp_path):
        _sidecar_unreadable(xmp_path)  # waits for one that is being written
        # Only crs:Temperature present in the file counts — defaults from
        # load_adjustments_from_xmp must not fake an authored WB.
        has_xmp_temp = "Temperature" in parse_xmp_adjustments(xmp_path)
        parsed = load_adjustments_from_xmp(xmp_path)
        parsed.pop(AS_SHOT_TEMP_KEY, None)
        if has_xmp_temp and xmp_temperature_is_legacy(xmp_path):
            # Old RAWviewer direction: convert against this photo's as-shot
            # reference so the photo looks exactly as it did.
            parsed["Temperature"] = legacy_temperature_to_current(
                float(parsed.get("Temperature", as_shot)), as_shot
            )
        adj.update(parsed)
        if not has_xmp_temp:
            # Before the check below: a default Temperature is not an edit, and
            # took Camera Match off photos with only a rating or versions.
            adj["Temperature"] = as_shot
        # Edits authored before Camera Match existed (crs:CameraMatch absent
        # but other edits present) keep the look they were made with.
        if "CameraMatch" not in parse_xmp_adjustments(xmp_path) and not is_default_adjustments_for_sidecar(
            {**adj, "CameraMatch": 1.0}
        ):
            adj["CameraMatch"] = 0.0
    if not has_xmp_temp:
        adj["Temperature"] = as_shot
    if not sidecar_has_edits(xmp_path):
        try:
            from color_calibration import camera_identity_for_file, get_camera_profile

            make, model, iso_val = camera_identity_for_file(image_path)
            if make or model:
                prof = get_camera_profile(make, model, iso=iso_val)
                if prof:
                    _warn_if_profile_decode_stale(prof, make, model, iso_val, image_path)
                    if "temperature_shift" in prof:
                        adj["Temperature"] = float(adj.get("Temperature", as_shot)) + float(prof["temperature_shift"])
                    if "tint_shift" in prof:
                        adj["Tint"] = float(adj.get("Tint", 0.0)) + float(prof["tint_shift"])
                    # Key names MUST match what raw_hsl.apply_hsl_adjustments
                    # reads ("HueAdjustmentRed", not "HueRed"). These were
                    # written as Hue/Sat/Lum + band, which are in neither
                    # DEFAULT_ADJUSTMENTS nor RELEVANT_ADJUSTMENT_KEYS, so
                    # every calibrated HSL value was dropped -- a second,
                    # independent defect that would have surfaced the moment
                    # the identity lookup above was repaired. Band list and
                    # prefixes now come from the same source the pipeline
                    # uses, so they cannot drift apart again.
                    from raw_hsl import HSL_COLOR_NAMES

                    for band in HSL_COLOR_NAMES:
                        for prof_key, adj_prefix in (
                            ("hsl_hue", "HueAdjustment"),
                            ("hsl_sat", "SaturationAdjustment"),
                            ("hsl_lum", "LuminanceAdjustment"),
                        ):
                            values = prof.get(prof_key)
                            if isinstance(values, dict) and band in values:
                                adj[f"{adj_prefix}{band}"] = float(values[band])
        except Exception:
            # Logged, not swallowed: a bare `pass` here hid a dead import
            # (`exif_extractor`, a module that does not exist) for the
            # entire life of this feature. A camera profile that cannot be
            # applied must still leave a trace.
            import logging

            logging.getLogger(__name__).warning(
                "[CALIB] Could not apply camera profile to %s", image_path, exc_info=True
            )
    return adj


def wb_reference_temperature(adj: Dict[str, float] | None) -> float:
    if not adj:
        return DEFAULT_ADJUSTMENTS["Temperature"]
    return float(adj.get(AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS["Temperature"]))


# Marks a sidecar whose crs:Temperature (Kelvin) uses Lightroom's direction:
# a LOWER value cools the image (it names a warmer light to correct for).
# RAWviewer sidecars without it were written with the reversed direction
# (lower = warmer) and are converted on read; see legacy_temperature_to_current.
TEMPERATURE_FORMAT_KEY = "RVTemperatureFormat"
TEMPERATURE_FORMAT_CURRENT = "2"


# Kelvin range of the Temperature slider; also the domain the light-colour
# model (_kelvin_to_rgb) is evaluated on for WB gains.
WB_TEMPERATURE_MIN = 2000.0
WB_TEMPERATURE_MAX = 12000.0


def wb_temperature_reflect(temp: float, ref_temp: float) -> float:
    """Reflect ``temp`` about ``ref_temp`` within [WB_TEMPERATURE_MIN, WB_TEMPERATURE_MAX].

    Log-linear on each side: [ref, max] maps onto [ref, min] and back, so the
    map is its own inverse and never leaves the slider range (where the light
    colour model is well behaved, even for a 3000 K tungsten reference).
    """
    lo, hi = WB_TEMPERATURE_MIN, WB_TEMPERATURE_MAX
    ref = min(max(float(ref_temp), lo * 1.001), hi / 1.001)
    t = min(max(float(temp), lo), hi)
    if t >= ref:
        frac = math.log(t / ref) / math.log(hi / ref)
        return ref * (lo / ref) ** frac
    frac = math.log(ref / t) / math.log(ref / lo)
    return ref * (hi / ref) ** frac


def wb_temperature_rb_gains(temp: float, ref_temp: float) -> tuple[float, float]:
    """R and B gains (G = 1) for an absolute Kelvin Temperature vs the reference.

    Lightroom direction: Temperature names the light being corrected for, so a
    value below the reference cools the image and above warms it. Implemented
    as the original light-colour ratio evaluated at the reflected Kelvin
    (wb_temperature_reflect): the slider reaches exactly the looks it always
    could, in the opposite direction, and old sidecars convert exactly
    (legacy_temperature_to_current). Android's ColorTemperature.kt matches.
    """
    ref = float(ref_temp)
    t = float(temp)
    if t <= 1e-6 or ref <= 1e-6 or abs(t - ref) <= 0.5:
        return 1.0, 1.0
    eff = wb_temperature_reflect(t, ref)
    r_tgt, g_tgt, b_tgt = _kelvin_to_rgb(eff)
    r_ref, g_ref, b_ref = _kelvin_to_rgb(ref)
    if g_ref <= 1e-5 or g_tgt <= 1e-5:
        return 1.0, 1.0
    return (r_tgt / r_ref) / (g_tgt / g_ref), (b_tgt / b_ref) / (g_tgt / g_ref)


def legacy_temperature_to_current(temp: float, ref_temp: float) -> float:
    """Convert a pre-RVTemperatureFormat Kelvin value so it renders the same.

    Old sidecars used the light-colour ratio at ``temp`` directly (the slider
    kept it within 2000-12000 K); the current formula evaluates it at the
    reflected Kelvin, and the reflection is its own inverse, so this is exact.
    Relative values (<= 1000, non-RAW) already used Lightroom's direction.
    """
    t = float(temp)
    ref = float(ref_temp)
    if t <= 1000.0 or ref <= 0.0:
        return t
    if abs(t - ref) <= 0.5:
        return t
    return round(wb_temperature_reflect(t, ref), 1)


def is_neutral_wb(adj: Dict[str, float] | None) -> bool:
    if not adj:
        return True
    ref = wb_reference_temperature(adj)
    temp = float(adj.get("Temperature", ref))
    tint = float(adj.get("Tint", 0.0))
    return abs(temp - ref) <= 0.5 and abs(tint) <= 1e-4


def solve_white_balance_from_sample(
    r: float, g: float, b: float, ref_temp: float
) -> tuple[float, float]:
    """
    White-balance dropper: solve Temperature/Tint so a sampled scene-linear RGB
    pixel (as-shot camera WB, pre Temperature/Tint) becomes neutral gray.

    Exact inverse of ``_apply_wb_tint`` rather than a new color model: Temperature
    scales R/B oppositely relative to G, so the R/B ratio depends only on
    Temperature (bisection, monotonic over the 2000-12000K slider range); Tint then
    scales G alone, solved algebraically once Temperature is fixed. Samples outside
    what the slider range / Tint's +/-10% G scaling can correct are clamped to the
    nearest achievable value rather than raising an error.
    """
    r = max(float(r), 1e-6)
    g = max(float(g), 1e-6)
    b = max(float(b), 1e-6)
    ref_temp = float(ref_temp) if ref_temp and ref_temp > 0 else DEFAULT_ADJUSTMENTS["Temperature"]

    def rb_scale_ratio(t: float) -> float:
        scale_r, scale_b = wb_temperature_rb_gains(t, ref_temp)
        return scale_r / scale_b

    # Neutral needs r*scale_r == b*scale_b, i.e. scale_r/scale_b == b/r. In
    # Lightroom's direction the R/B gain ratio RISES with Temperature.
    target = b / r
    lo, hi = 2000.0, 12000.0
    ratio_lo, ratio_hi = rb_scale_ratio(lo), rb_scale_ratio(hi)
    if target <= ratio_lo:
        temperature = lo
    elif target >= ratio_hi:
        temperature = hi
    else:
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if rb_scale_ratio(mid) < target:
                lo = mid
            else:
                hi = mid
        temperature = (lo + hi) / 2.0

    scale_r, _scale_b = wb_temperature_rb_gains(temperature, ref_temp)
    final_r = r * scale_r
    tint = ((1.0 - final_r / g) / 0.1) * 150.0 if g > 1e-6 else 0.0
    tint = max(-150.0, min(150.0, tint))
    return temperature, tint


def is_default_adjustments(adj: Dict[str, float] | None) -> bool:
    if not adj:
        return True
    from raw_dodge_burn import MASK_KEY
    from raw_spot_heal import MASK_KEY as HEAL_MASK_KEY
    from raw_lut import LUT_AMOUNT_KEY, LUT_NAME_KEY
    from raw_tone_curve import CHANNEL_CURVE_KEYS, TONE_CURVE_SERIAL_KEY

    # Identity serials ("0,0;255,255") are visually a no-op; treat them as
    # default so Reset / clear can delete the sidecar and skip baking a stale
    # edited preview back into gallery thumbs.
    if tone_curve_serial_is_active(adj.get(TONE_CURVE_SERIAL_KEY)):
        return False
    for key in CHANNEL_CURVE_KEYS:
        if tone_curve_serial_is_active(adj.get(key)):
            return False
    if str(adj.get(MASK_KEY, "") or "").strip():
        return False
    if str(adj.get(HEAL_MASK_KEY, "") or "").strip():
        return False
    from raw_mask_layers import MASK_LAYERS_KEY

    if str(adj.get(MASK_LAYERS_KEY, "") or "").strip():
        return False
    # Live paint injects mask objects without a PNG serial yet — still non-default.
    try:
        from raw_dodge_burn import MASK_OBJ_KEY
        from raw_spot_heal import MASK_OBJ_KEY as HEAL_MASK_OBJ_KEY
        from raw_mask_layers import MASK_LAYERS_OBJ_KEY

        if (
            adj.get(MASK_OBJ_KEY) is not None
            or adj.get(HEAL_MASK_OBJ_KEY) is not None
            or adj.get(MASK_LAYERS_OBJ_KEY) is not None
        ):
            return False
    except Exception:
        pass
    lut_name = str(adj.get(LUT_NAME_KEY, "") or "").strip()
    try:
        lut_amt = float(adj.get(LUT_AMOUNT_KEY, 0.0) or 0.0)
    except (TypeError, ValueError):
        lut_amt = 0.0
    if lut_name and abs(lut_amt) > 1e-4:
        return False
    ref_temp = wb_reference_temperature(adj)
    for key, default in DEFAULT_ADJUSTMENTS.items():
        # Strength only matters with a painted mask; alone it must not keep
        # an otherwise-empty sidecar after Reset.
        if key == "DodgeBurnStrength":
            continue
        # AI-denoise knobs: they must not mark the image as edited on their
        # own (gallery badge / skip-reencode), matching DenoiseDetail.
        if key in {"DenoiseDetail", "AIDenoiseAmount"}:
            continue
        try:
            av = float(adj.get(key, default) if adj.get(key, default) is not None else default)
        except (TypeError, ValueError):
            return False
        bv = float(default)
        if key == "Temperature":
            if abs(av - ref_temp) > 0.5:
                return False
        elif abs(av - bv) > 1e-4:
            return False
    return True


def is_default_adjustments_for_sidecar(adj: Dict[str, float] | None) -> bool:
    """Like is_default_adjustments, but does NOT ignore AI denoise knobs.

    is_default_adjustments() deliberately skips DenoiseDetail and
    AIDenoiseAmount so they do not mark a file "edited" for the gallery
    badge. write_xmp_adjustments must still persist a change to either
    knob, or the value would be dropped on save.
    """
    if not is_default_adjustments(adj):
        return False
    if not adj:
        return True
    for key in ("DenoiseDetail", "AIDenoiseAmount"):
        default = DEFAULT_ADJUSTMENTS[key]
        try:
            value = float(adj.get(key, default))
        except (TypeError, ValueError):
            return False
        if abs(value - default) > 1e-4:
            return False
    return True


def adjustments_equal(a: Dict[str, float], b: Dict[str, float]) -> bool:
    from raw_lut import LUT_NAME_KEY, LUT_SPACE_KEY, lut_working_space

    if str(a.get(LUT_NAME_KEY, "") or "").strip() != str(b.get(LUT_NAME_KEY, "") or "").strip():
        return False
    if lut_working_space(a) != lut_working_space(b):
        # Only matters when a LUT is active; still compare so UI dirty-checks work.
        if str(a.get(LUT_NAME_KEY, "") or "").strip() or str(b.get(LUT_NAME_KEY, "") or "").strip():
            return False
        if str(a.get(LUT_SPACE_KEY, "") or "").strip() != str(b.get(LUT_SPACE_KEY, "") or "").strip():
            return False
    ref_a = wb_reference_temperature(a)
    ref_b = wb_reference_temperature(b)
    for key, default in DEFAULT_ADJUSTMENTS.items():
        av = float(a.get(key, default))
        bv = float(b.get(key, default))
        if key == "Temperature":
            da = av - ref_a
            db = bv - ref_b
            if abs(da - db) > 0.5:
                return False
        elif abs(av - bv) > 1e-4:
            return False
    return True

def _adobe_interop_on_read(adjustments: dict, strings: dict) -> None:
    """Translate Adobe crs semantics that differ from RAWviewer's (in place).

    * Crop: Adobe stores edge COORDINATES (CropRight/CropBottom = 1.0 means
      no crop) gated by crs:HasCrop; RAWviewer works in per-edge INSETS.
      Lightroom writes CropRight="1" CropBottom="1" in nearly every sidecar,
      which used to be read as a 100% inset (clamped to 45%): every
      Lightroom-edited photo opened with its right and bottom cut off.
      A sidecar is Adobe-semantics when it carries crs:HasCrop or our
      RVCropFormat marker; otherwise it is a legacy RAWviewer inset sidecar.
    * White balance: crs:WhiteBalance "As Shot"/"Auto" means Temperature/Tint
      are Adobe's own computed values, not a user choice -- they would import
      as a WB shift against RAWviewer's as-shot reference, so drop them.
    """
    has_crop = strings.get("HasCrop", "").lower()
    adobe_crop = bool(has_crop) or _RV_CROP_FORMAT_KEY in strings
    if adobe_crop:
        if has_crop == "false" or (has_crop == "" and _RV_CROP_FORMAT_KEY not in strings):
            for k in ("CropLeft", "CropTop", "CropRight", "CropBottom", "CropAngle"):
                adjustments.pop(k, None)
        else:
            if "CropRight" in adjustments:
                adjustments["CropRight"] = max(0.0, 1.0 - float(adjustments["CropRight"]))
            if "CropBottom" in adjustments:
                adjustments["CropBottom"] = max(0.0, 1.0 - float(adjustments["CropBottom"]))
    wb = strings.get("WhiteBalance", "").strip().lower()
    if wb in ("as shot", "auto"):
        adjustments.pop("Temperature", None)
        adjustments.pop("Tint", None)


def parse_xmp_adjustments(xmp_path: str) -> dict[str, float]:
    """Parse Lightroom-compatible crs adjustment sliders from an XMP sidecar file."""
    adjustments = {}
    strings: dict[str, str] = {}
    try:
        root = _cached_xmp_root(xmp_path)
        if root is None:
            return adjustments

        # crs: first, then rv: (RAWviewer's own keys; wins over a legacy
        # crs: copy of the same key).
        for want_uri, want_prefix in ((CRS_NS, 'crs'), (RV_NS, 'rv')):
            # 1. Attributes on rdf:Description elements
            for desc in _top_descriptions(root):
                for key, val in desc.attrib.items():
                    local_key = key
                    if '}' in key:
                        ns_uri, local_key = key.split('}', 1)
                        if ns_uri != '{' + want_uri:
                            continue
                    elif ':' in key:
                        prefix, local_key = key.split(':', 1)
                        if prefix != want_prefix:
                            continue
                    elif want_prefix != 'crs':
                        continue

                    if want_prefix == 'rv':
                        strings[local_key] = str(val).strip()
                    else:
                        strings.setdefault(local_key, str(val).strip())
                    try:
                        adjustments[local_key] = float(val)
                    except ValueError:
                        pass

            # 2. Child elements under rdf:Description
            for desc in _top_descriptions(root):
                for child in desc:
                    tag = child.tag
                    local_key = tag
                    if '}' in tag:
                        ns_uri, local_key = tag.split('}', 1)
                        if ns_uri != '{' + want_uri:
                            continue
                    elif ':' in tag:
                        prefix, local_key = tag.split(':', 1)
                        if prefix != want_prefix:
                            continue
                    elif want_prefix != 'crs':
                        continue
                    # Painted masks are megabytes of text; just failing to read one
                    # as a number took 10 ms, several times per photo.
                    if child.text and len(child.text) <= 256 and child.text.strip():
                        if want_prefix == 'rv':
                            strings[local_key] = child.text.strip()
                        else:
                            strings.setdefault(local_key, child.text.strip())
                        try:
                            adjustments[local_key] = float(child.text.strip())
                        except ValueError:
                            pass
    except Exception:
        pass
    
    for ours, adobe in _ADOBE_ALIASES.items():
        if ours not in adjustments and adobe in adjustments:
            adjustments[ours] = adjustments[adobe]
    _adobe_interop_on_read(adjustments, strings)

    relevant_keys = RELEVANT_ADJUSTMENT_KEYS
    out = {k: v for k, v in adjustments.items() if k in relevant_keys}
    if "Defringe" not in out:
        purple = float(adjustments.get("DefringePurpleAmount", 0.0))
        green = float(adjustments.get("DefringeGreenAmount", 0.0))
        if purple > 0.0 or green > 0.0:
            out["Defringe"] = max(purple, green)
    return out


def write_xmp_adjustments(xmp_path: str, adj: Dict[str, float]) -> None:
    """Merge Lightroom-compatible crs sliders into an XMP sidecar.

    Updates only RAWviewer-owned ``crs:`` attributes / child elements and
    preserves foreign Lightroom fields (Look, masks, Grain, Profile, …).
    Rating is preserved (also written independently via write_xmp_rating).

    Holds this sidecar's write lock for the whole read-modify-write —
    this runs on the export worker thread (see write_xmp_adjustments_for_file
    callers), so without it a same-moment write_xmp_rating() call from the
    main thread could interleave and lose either change.
    """
    if not editing_features_enabled():
        return
    with _xmp_write_lock(xmp_path):
        _write_xmp_adjustments_locked(xmp_path, adj)


# crs: attributes / children that RAWviewer authors. Everything else on the
# rdf:Description is left untouched on merge write.
# Adobe-compatible names for keys RAWviewer stores under its own name (read
# when ours is absent -- i.e. a Lightroom/ACR sidecar -- and written too).
_ADOBE_ALIASES = {
    "LuminanceNoiseReduction": "LuminanceSmoothing",
    "LensCorrectionEnabled": "LensProfileEnable",
}
# Marks a sidecar whose crs:Crop* use Adobe semantics (edge coordinates,
# right/bottom = 1 - inset). Older RAWviewer sidecars stored insets.
_RV_CROP_FORMAT_KEY = "RVCropFormat"

_OUR_CRS_ATTR_LOCALS = frozenset(RELEVANT_ADJUSTMENT_KEYS) | frozenset(
    {
        "DefringePurpleAmount",
        "DefringeGreenAmount",
        "ProcessVersion",
        "ToneCurveName2012",
        "CreativeLUTName",
        "CreativeLUTWorkingSpace",
        # Adobe-interop flags/aliases RAWviewer writes alongside its own keys.
        "HasSettings",
        "HasCrop",
        "WhiteBalance",
        "LuminanceSmoothing",
        "LensProfileEnable",
        _RV_CROP_FORMAT_KEY,
        TEMPERATURE_FORMAT_KEY,
    }
)
_OUR_CRS_CHILD_LOCALS = frozenset(
    {
        "ToneCurvePV2012",
        "ToneCurvePV2012Red",
        "ToneCurvePV2012Green",
        "ToneCurvePV2012Blue",
        "DodgeBurnMask",
        "SpotHealMask",
        "RVMaskLayers",
        "CreativeLUTName",
        "CreativeLUTWorkingSpace",
    }
)


# Keys with no Adobe equivalent: written under rv:, read from rv: or crs:.
_RV_ONLY_LOCALS = frozenset(POINT_DEFAULTS) | frozenset(NEGATIVE_DEFAULTS) | frozenset(
    {
        "AnamorphicRatio",
        "CameraMatch",
        "CreativeLUTAmount",
        "CreativeLUTName",
        "CreativeLUTWorkingSpace",
        "AIDenoiseAmount",
        "DenoiseDetail",
        "DenoiseMethod",
        "Distortion",
        "DodgeBurnStrength",
        "LensCorrectionEnabled",  # Adobe alias LensProfileEnable stays crs:
        "LuminanceNoiseReduction",  # Adobe alias LuminanceSmoothing stays crs:
        _RV_CROP_FORMAT_KEY,
        TEMPERATURE_FORMAT_KEY,
        "DodgeBurnMask",
        "SpotHealMask",
        "RVMaskLayers",
    }
)


def _dev_ns(local: str) -> str:
    """Namespace URI a develop key is written under."""
    return RV_NS if local in _RV_ONLY_LOCALS else CRS_NS


def _crs_local_name(tag_or_attr: str) -> str:
    if "}" in tag_or_attr:
        return tag_or_attr.split("}", 1)[-1]
    if ":" in tag_or_attr:
        return tag_or_attr.split(":")[-1]
    return tag_or_attr


def _find_or_create_rdf_description(root: ET.Element) -> ET.Element:
    rdf = root.find(f"{{{RDF_NS}}}RDF")
    if rdf is None:
        # Some sidecars use a default/prefixed form; fall back to any RDF.
        for el in root.iter():
            if _crs_local_name(el.tag) == "RDF":
                rdf = el
                break
    if rdf is None:
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
    desc = rdf.find(f"{{{RDF_NS}}}Description")
    if desc is None:
        for el in rdf:
            if _crs_local_name(el.tag) == "Description":
                desc = el
                break
    if desc is None:
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    return desc


def _strip_our_crs_fields(desc: ET.Element) -> None:
    """Remove only RAWviewer-owned crs attributes and child elements."""
    for attr in list(desc.attrib.keys()):
        local = _crs_local_name(attr)
        if local in _OUR_CRS_ATTR_LOCALS and (
            attr.startswith(f"{{{CRS_NS}}}")
            or attr.startswith("crs:")
            or (not attr.startswith("{") and local in _OUR_CRS_ATTR_LOCALS)
        ):
            # Only strip crs-scoped attrs (never dc:/xmp: with same local name).
            if attr.startswith(f"{{{CRS_NS}}}") or attr.startswith("crs:"):
                desc.attrib.pop(attr, None)
    # Everything in rv: is RAWviewer's.
    for attr in list(desc.attrib.keys()):
        if attr.startswith(f"{{{RV_NS}}}") or attr.startswith("rv:"):
            desc.attrib.pop(attr, None)
    for child in list(desc):
        if child.tag.startswith(f"{{{RV_NS}}}") or child.tag.startswith("rv:"):
            desc.remove(child)
    for child in list(desc):
        local = _crs_local_name(child.tag)
        # Some tools write the sliders as elements; left behind, they would
        # override the attributes written next.
        slider = local in _OUR_CRS_ATTR_LOCALS and len(child) == 0
        if local not in _OUR_CRS_CHILD_LOCALS and not slider:
            continue
        if child.tag.startswith(f"{{{CRS_NS}}}") or (
            not child.tag.startswith("{") and local in _OUR_CRS_CHILD_LOCALS
        ):
            desc.remove(child)


def _sidecar_has_foreign_content(desc: ET.Element) -> bool:
    """True if Description still holds non-RAWviewer / non-empty content."""
    rating_attr = f"{{{XMP_NS}}}Rating"
    if rating_attr in desc.attrib:
        try:
            # != 0: a reject ("-1") is content worth keeping too.
            if int(desc.attrib.get(rating_attr) or 0) != 0:
                return True
        except ValueError:
            return True
    for attr, val in desc.attrib.items():
        if attr in (f"{{{RDF_NS}}}about", rating_attr):
            continue
        if attr.startswith(f"{{{RV_NS}}}"):
            continue
        local = _crs_local_name(attr)
        if attr.startswith(f"{{{CRS_NS}}}"):
            if local not in _OUR_CRS_ATTR_LOCALS:
                return True
        elif not attr.startswith("{"):
            # Unprefixed / other — treat as foreign to be safe.
            if local not in _OUR_CRS_ATTR_LOCALS and local != "about":
                return True
        else:
            # Other namespaces (dc, photoshop, …)
            if not attr.startswith(f"{{{CRS_NS}}}") and not attr.startswith(f"{{{RDF_NS}}}"):
                return True
    for child in desc:
        local = _crs_local_name(child.tag)
        if child.tag.startswith(f"{{{RV_NS}}}"):
            continue
        if child.tag.startswith(f"{{{CRS_NS}}}"):
            if local not in _OUR_CRS_CHILD_LOCALS:
                return True
        else:
            return True
    return False


def _replace_with_retry(src: str, dst: str, attempts: int = 8) -> None:
    """os.replace, retrying the transient Windows sharing violation.

    On Windows a rename onto a file that another process has open without
    FILE_SHARE_DELETE (Lightroom/Bridge reading the sidecar, the search
    indexer, antivirus, OneDrive/Dropbox sync) fails with PermissionError
    (WinError 5/32) for a few ms to ~1 s. POSIX never raises it here, so the
    retry only ever engages on Windows.
    """
    import time as _time

    delay = 0.02
    for i in range(attempts):
        try:
            os.replace(src, dst)
            forget_cached_sidecar(dst)
            return
        except PermissionError:
            if os.name != "nt" or i == attempts - 1:
                raise
            _time.sleep(delay)
            delay = min(delay * 2.0, 0.4)


def _write_xmp_tree_atomic(root: ET.Element, xmp_path: str) -> None:
    tree = ET.ElementTree(root)
    parent = os.path.dirname(os.path.abspath(xmp_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent or None, prefix=os.path.basename(xmp_path) + ".", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as f:
            tree.write(f, encoding="utf-8", xml_declaration=True)
        _replace_with_retry(tmp_path, xmp_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def _register_xmp_namespaces() -> None:
    ET.register_namespace("x", X_NS)
    ET.register_namespace("rdf", RDF_NS)
    ET.register_namespace("crs", CRS_NS)
    ET.register_namespace("rv", RV_NS)
    ET.register_namespace("xmp", XMP_NS)
    ET.register_namespace("dc", DC_NS)


def _sidecar_has_own_content(desc: ET.Element) -> bool:
    """Whether RAWviewer settings are stored here, format markers aside."""
    markers = (_RV_CROP_FORMAT_KEY, TEMPERATURE_FORMAT_KEY)
    names = [a for a in desc.attrib if a.startswith((f"{{{RV_NS}}}", f"{{{CRS_NS}}}"))]
    names += [c.tag for c in desc if c.tag.startswith((f"{{{RV_NS}}}", f"{{{CRS_NS}}}"))]
    return any(_crs_local_name(n) not in markers for n in names)


def _write_xmp_adjustments_locked(xmp_path: str, adj: Dict[str, float]) -> None:
    existing_rating = parse_xmp_rating(xmp_path)
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})

    _register_xmp_namespaces()

    root = None
    if os.path.isfile(xmp_path):
        root = _parse_sidecar_for_update(xmp_path)
        if root is not None:
            _normalize_crs_namespace(root)

    from raw_versions import put_versions, versions_text

    if is_default_adjustments_for_sidecar(merged):
        if root is None:
            if existing_rating > 0:
                _write_xmp_rating_locked(xmp_path, existing_rating)
            elif os.path.isfile(xmp_path):
                os.remove(xmp_path)
            return
        desc = _find_or_create_rdf_description(root)
        descs = _top_descriptions(root) or [desc]
        versions_kept = versions_text(descs)
        for d in descs:
            _strip_our_crs_fields(d)
        if versions_kept:
            put_versions(desc, versions_kept)
            desc.set(f"{{{RV_NS}}}{TEMPERATURE_FORMAT_KEY}", TEMPERATURE_FORMAT_CURRENT)
        rating_attr = f"{{{XMP_NS}}}Rating"
        if existing_rating > 0:
            desc.set(rating_attr, str(existing_rating))
        # else: leave xmp:Rating as found. A Bridge/Lightroom reject is "-1",
        # which RAWviewer reads as 0; popping it here silently un-rejected
        # the photo whenever its edits were reset.
        if (
            not versions_kept
            and not any(_sidecar_has_foreign_content(d) for d in descs)
            and existing_rating <= 0
        ):
            if os.path.isfile(xmp_path):
                os.remove(xmp_path)
            return
        _write_xmp_tree_atomic(root, xmp_path)
        return

    if root is None:
        root = ET.Element(f"{{{X_NS}}}xmpmeta")
        rdf = ET.SubElement(root, f"{{{RDF_NS}}}RDF")
        desc = ET.SubElement(rdf, f"{{{RDF_NS}}}Description")
        desc.set(f"{{{RDF_NS}}}about", "")
    else:
        desc = _find_or_create_rdf_description(root)

    # Replace our fields in place; leave Look / masks / Grain / etc. alone.
    from raw_pv2012 import PROCESS_VERSION, TONE_CURVE_NAME_2012

    # Never downgrade Lightroom's process version: its masks and Look need it.
    descs = _top_descriptions(root) or [desc]
    versions = [PROCESS_VERSION] + [d.get(f"{{{CRS_NS}}}ProcessVersion") for d in descs]
    versions_kept = versions_text(descs)
    for d in descs:
        _strip_our_crs_fields(d)
    if versions_kept:
        put_versions(desc, versions_kept)

    desc.set(f"{{{CRS_NS}}}ProcessVersion", max(versions, key=_process_version))
    desc.set(f"{{{CRS_NS}}}ToneCurveName2012", TONE_CURVE_NAME_2012)
    if existing_rating > 0:
        desc.set(f"{{{XMP_NS}}}Rating", str(existing_rating))

    for key in sorted(RELEVANT_ADJUSTMENT_KEYS):
        if key == "Defringe":
            continue
        value = float(merged.get(key, DEFAULT_ADJUSTMENTS[key]))
        default = DEFAULT_ADJUSTMENTS[key]
        if key == "Temperature":
            ref = wb_reference_temperature(merged)
            if abs(value - ref) <= 0.5:
                continue
        elif abs(value - default) <= 1e-4:
            continue
        if key == "Temperature" and value <= 0:
            value = default
        if key in ("CropLeft", "CropTop", "CropRight", "CropBottom"):
            continue  # written below with Adobe semantics
        desc.set(f"{{{_dev_ns(key)}}}{key}", _format_xmp_value(key, value))
        if key in _ADOBE_ALIASES:
            desc.set(f"{{{CRS_NS}}}{_ADOBE_ALIASES[key]}", _format_xmp_value(key, value))

    # Lightroom/ACR interop flags. HasSettings marks the sidecar as carrying
    # develop settings; WhiteBalance="Custom" makes Adobe honour our
    # Temperature/Tint (without it they are treated as As Shot).
    desc.set(f"{{{CRS_NS}}}HasSettings", "True")
    if f"{{{CRS_NS}}}Temperature" in desc.attrib or f"{{{CRS_NS}}}Tint" in desc.attrib:
        desc.set(f"{{{CRS_NS}}}WhiteBalance", "Custom")

    # Crop: Adobe edge coordinates + HasCrop (see _adobe_interop_on_read).
    insets = {
        k: max(0.0, float(merged.get(k, 0.0) or 0.0))
        for k in ("CropLeft", "CropTop", "CropRight", "CropBottom")
    }
    if any(v > 1e-4 for v in insets.values()):
        desc.set(f"{{{CRS_NS}}}CropLeft", _format_crop(insets["CropLeft"]))
        desc.set(f"{{{CRS_NS}}}CropTop", _format_crop(insets["CropTop"]))
        desc.set(f"{{{CRS_NS}}}CropRight", _format_crop(1.0 - insets["CropRight"]))
        desc.set(f"{{{CRS_NS}}}CropBottom", _format_crop(1.0 - insets["CropBottom"]))
        # Exact in Lightroom for an axis-aligned crop; with straighten or
        # keystone RAWviewer's auto-inscribed frame differs from Adobe's, so
        # leave HasCrop off there (Lightroom then shows the uncropped frame
        # rather than a wrong crop).
        from raw_transform import has_geometry

        if not has_geometry({k: v for k, v in merged.items() if k not in insets}):
            desc.set(f"{{{CRS_NS}}}HasCrop", "True")
        desc.set(f"{{{RV_NS}}}{_RV_CROP_FORMAT_KEY}", "2")

    # Every develop write states its Temperature direction, so a sidecar is
    # only ever converted once (see TEMPERATURE_FORMAT_KEY).
    desc.set(f"{{{RV_NS}}}{TEMPERATURE_FORMAT_KEY}", TEMPERATURE_FORMAT_CURRENT)

    # CameraMatch is written even at its default (on): a sidecar with edits
    # but no CameraMatch is read as a pre-Camera-Match edit and loads with it
    # OFF (so old looks don't change), which would flip every new edit off on
    # its next open.
    desc.set(
        f"{{{RV_NS}}}CameraMatch",
        _format_xmp_value("CameraMatch", float(merged.get("CameraMatch", 1.0))),
    )

    defringe = float(merged.get("Defringe", 0.0))
    if defringe > 1e-4:
        amt = _format_xmp_value("Defringe", defringe)
        desc.set(f"{{{CRS_NS}}}DefringePurpleAmount", amt)
        desc.set(f"{{{CRS_NS}}}DefringeGreenAmount", amt)

    from raw_tone_curve import (
        TONE_CURVE_BLUE_KEY,
        TONE_CURVE_GREEN_KEY,
        TONE_CURVE_RED_KEY,
        TONE_CURVE_SERIAL_KEY,
        deserialize_tone_curve_points,
    )

    def _write_point_curve(key: str, tag: str) -> None:
        serial = str(merged.get(key, "") or "")
        points = deserialize_tone_curve_points(serial)
        if len(points) < 2 or not tone_curve_serial_is_active(serial):
            return
        desc.set(f"{{{CRS_NS}}}ToneCurveName2012", "Custom")
        tc = ET.SubElement(desc, f"{{{CRS_NS}}}{tag}")
        seq = ET.SubElement(tc, f"{{{RDF_NS}}}Seq")
        for x, y in points:
            li = ET.SubElement(seq, f"{{{RDF_NS}}}li")
            li.text = f"{int(round(x))}, {int(round(y))}"

    _write_point_curve(TONE_CURVE_SERIAL_KEY, "ToneCurvePV2012")
    _write_point_curve(TONE_CURVE_RED_KEY, "ToneCurvePV2012Red")
    _write_point_curve(TONE_CURVE_GREEN_KEY, "ToneCurvePV2012Green")
    _write_point_curve(TONE_CURVE_BLUE_KEY, "ToneCurvePV2012Blue")

    from raw_dodge_burn import MASK_KEY

    mask_serial = str(merged.get(MASK_KEY, "") or "")
    if mask_serial:
        db = ET.SubElement(desc, f"{{{RV_NS}}}DodgeBurnMask")
        db.text = mask_serial

    from raw_spot_heal import MASK_KEY as HEAL_MASK_KEY

    heal_serial = str(merged.get(HEAL_MASK_KEY, "") or "")
    if heal_serial:
        heal = ET.SubElement(desc, f"{{{RV_NS}}}SpotHealMask")
        heal.text = heal_serial

    from raw_mask_layers import MASK_LAYERS_KEY

    mask_layers_serial = str(merged.get(MASK_LAYERS_KEY, "") or "")
    if mask_layers_serial:
        mask_layers_el = ET.SubElement(desc, f"{{{RV_NS}}}RVMaskLayers")
        mask_layers_el.text = mask_layers_serial

    from raw_lut import (
        LUT_AMOUNT_KEY,
        LUT_NAME_KEY,
        LUT_SPACE_DEFAULT,
        LUT_SPACE_KEY,
        lut_working_space,
    )

    lut_name = str(merged.get(LUT_NAME_KEY, "") or "").strip()
    lut_amt = float(merged.get(LUT_AMOUNT_KEY, 0.0) or 0.0)
    if lut_name and abs(lut_amt) > 1e-4:
        desc.set(f"{{{RV_NS}}}CreativeLUTName", lut_name)
        space = lut_working_space(merged)
        # Persist explicitly so older builds that assumed Linear can detect Rec709.
        desc.set(f"{{{RV_NS}}}CreativeLUTWorkingSpace", space or LUT_SPACE_DEFAULT)

    _write_xmp_tree_atomic(root, xmp_path)


def write_xmp_adjustments_for_file(image_path: str, adj: Dict[str, float]) -> None:
    if not editing_features_enabled():
        return
    xmp_path = resolve_xmp_path(image_path)
    if not xmp_path:
        raise ValueError("Invalid image path")
    write_xmp_adjustments(xmp_path, adj)


def _format_crop(v: float) -> str:
    return f"{min(1.0, max(0.0, float(v))):.6f}".rstrip("0").rstrip(".") or "0"


def _format_xmp_value(key: str, value: float) -> str:
    if key == "Exposure2012":
        return f"{value:.2f}".rstrip("0").rstrip(".") if abs(value) < 10 else f"{value:.1f}"
    if key == "Temperature":
        return str(int(round(value)))
    if float(value).is_integer():
        return str(int(value))
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def apply_adjustments_to_rgb(rgb_image: np.ndarray, adj: dict[str, float]) -> np.ndarray:
    """Apply adjustments via the scene-linear edit pipeline.

    uint16/float32 buffers are already scene-linear. uint8 display buffers
    (embedded JPEG / LibRaw postprocess) are decoded with the sRGB EOTF,
    processed with the same pipeline as the Adjust panel, then encoded back
    to display uint8 — the legacy gamma-space path is no longer used here
    (it diverged on PV2012, HSL, vignette, dehaze, LUT, NR, and AsShot WB).
    """
    if rgb_image is None:
        return rgb_image
    if adj is None:
        return rgb_image
    from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer

    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})
    if rgb_image.dtype in (np.uint16, np.float32):
        use_recovery = uses_recovery_tone_map(merged)
        if is_default_adjustments(merged) and not use_recovery:
            processed = process_linear_edit_buffer(rgb_image, {}, preview=True)
            return linear_to_display_uint8(processed, {})
        processed = process_linear_edit_buffer(rgb_image, merged, preview=True)
        return linear_to_display_uint8(processed, merged)
    if rgb_image.dtype != np.uint8 or getattr(rgb_image, "ndim", 0) != 3:
        return rgb_image
    if is_default_adjustments(merged) and not uses_recovery_tone_map(merged):
        return rgb_image
    lin = _decode_srgb_uint8_to_linear(np.ascontiguousarray(rgb_image))
    processed = process_linear_edit_buffer(lin, merged, preview=True)
    return linear_to_display_uint8(processed, merged)


def apply_adjustments_to_linear(rgb_image: np.ndarray, adj: dict[str, float]) -> np.ndarray:
    """Scene-linear edit path: PV2012 + NLM chroma, tone-map, encode sRGB uint8."""
    from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer

    if rgb_image is None:
        return rgb_image
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})
    use_recovery = uses_recovery_tone_map(merged)
    if is_default_adjustments(merged) and not use_recovery:
        processed = process_linear_edit_buffer(rgb_image, {}, preview=True)
        return linear_to_display_uint8(processed, {})
    processed = process_linear_edit_buffer(rgb_image, merged, preview=True)
    return linear_to_display_uint8(processed, merged)


def apply_adjustments_to_linear_uint16(rgb_image: np.ndarray, adj: dict[str, float]) -> np.ndarray:
    """Full-quality export: PV2012 pipeline → 16-bit display-referred sRGB."""
    from raw_edit_pipeline import linear_to_export_uint16_srgb, process_linear_edit_buffer

    if rgb_image is None:
        return rgb_image
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})
    processed = process_linear_edit_buffer(rgb_image, merged, preview=False, chroma_denoise=True)
    return linear_to_export_uint16_srgb(processed, merged)


def _apply_adjustments_to_srgb(rgb_image: np.ndarray, adj: dict[str, float]) -> np.ndarray:
    """Legacy gamma-space core — not the product preview/export path.

    Browse, Adjust, and ``apply_adjustments_to_rgb`` (including uint8 JPEG /
    cached display buffers) decode to linear and run
    ``process_linear_edit_buffer``. This function remains for banded
    detail-enhance unit tests that pin the old gamma-space core.
    """
    if rgb_image is None or not adj:
        return rgb_image
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj)
    if is_default_adjustments(merged):
        return rgb_image

    # Geometry first (straighten/perspective/crop, raw_transform.py) so this
    # legacy core matches the linear pipeline's framing when tests call it.
    # Must run before the row-band split below: it changes the buffer's shape.
    from raw_transform import apply_geometry

    rgb_image = apply_geometry(rgb_image, merged)

    # Row-band parallelism: every stage below is per-pixel except the small-
    # radius Gaussian blurs inside detail-enhance (Sharpness/Clarity/
    # Defringe), so splitting rows across threads with enough padding to
    # cover those blur radii gives byte-identical output, just computed
    # concurrently -- numpy/cv2 release the GIL for these array sizes, so a
    # plain ThreadPoolExecutor gets real parallelism without the IPC cost of
    # multiprocessing. Dodge & Burn is excluded (its mask needs its own
    # per-band slicing, not implemented here) and falls back to the
    # single-threaded path below.
    from raw_dodge_burn import MASK_KEY as _db_mask_key

    mask_serial = str(merged.get(_db_mask_key, "") or "")
    n_workers = _detail_pipeline_worker_count(rgb_image.shape[0])
    if not mask_serial and n_workers > 1:
        return _apply_adjustments_to_srgb_banded(rgb_image, merged, n_workers)

    img = rgb_image.astype(np.float32) / 255.0
    img = _apply_adjustments_to_srgb_core(img, merged)
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def banded_worker_count(height: int) -> int:
    """Row-band thread count for the banded pixel pipelines (shared by
    raw_adjustments and raw_edit_pipeline -- one tuning point, not several).
    """
    # Thread-pool overhead isn't worth it below a few hundred rows.
    if height < 512:
        return 1
    cores = os.cpu_count() or 1
    explicit = os.environ.get("RAWVIEWER_BANDED_WORKERS", "").strip()
    if explicit:
        try:
            return max(1, min(int(explicit), cores, 8))
        except ValueError:
            pass
    omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    omp_n = cores
    if omp:
        try:
            omp_n = max(1, int(omp))
        except ValueError:
            pass
    # More than 4 bands on a laptop fights gallery ILM + OpenCV's own pool.
    return max(1, min(4, cores, omp_n))


# Back-compat alias (older call sites/tests reference the private name).
_detail_pipeline_worker_count = banded_worker_count


def band_ranges(h: int, n_workers: int, pad_px: int = 0) -> list:
    """Split ``h`` rows into up to ``n_workers`` contiguous bands.

    Returns [(y0, y1, pad_top, pad_bot), ...] where pads are clamped to the
    image edges. Single source of truth for the band-boundary math used by
    every banded pipeline (a boundary off-by-one fixed here fixes all of
    them; previously three near-identical copies existed).
    """
    import math

    band_h = math.ceil(h / max(1, n_workers))
    bands = []
    for i in range(n_workers):
        y0 = i * band_h
        y1 = min(h, y0 + band_h)
        if y0 >= y1:
            break
        bands.append((y0, y1, min(pad_px, y0), min(pad_px, h - y1)))
    return bands


_BANDED_EXECUTOR = None
_BANDED_EXECUTOR_LOCK = threading.Lock()
_CV_BAND_LOCK = threading.Lock()
_CV_BAND_USERS = 0
_CV_PREVIOUS_THREADS = 1


@contextmanager
def banded_opencv():
    """OpenCV's pool setting is process-wide, not per worker or export."""
    import cv2
    global _CV_BAND_USERS, _CV_PREVIOUS_THREADS
    with _CV_BAND_LOCK:
        if not _CV_BAND_USERS:
            _CV_PREVIOUS_THREADS = cv2.getNumThreads()
            # OpenCV's macOS GCD backend still reports all cores for 1;
            # zero explicitly disables parallel regions on every backend.
            if _CV_PREVIOUS_THREADS > 1:
                cv2.setNumThreads(0)
        _CV_BAND_USERS += 1
    try:
        yield
    finally:
        with _CV_BAND_LOCK:
            _CV_BAND_USERS -= 1
            if not _CV_BAND_USERS and _CV_PREVIOUS_THREADS > 1:
                cv2.setNumThreads(_CV_PREVIOUS_THREADS)


def run_bands(fn, bands):
    from concurrent.futures import wait
    from rawviewer_core_bridge import rust_thread_limit

    def run(band):
        with rust_thread_limit(1):
            return fn(band)

    # Drain even on error before restoring OpenCV settings or releasing inputs.
    with banded_opencv():
        pool = banded_executor()
        futures = []
        try:
            for band in bands:
                futures.append(pool.submit(run, band))
        finally:
            wait(futures)
        return [f.result() for f in futures]


def banded_executor():
    """Shared lazily-created pool for banded pixel stages.

    The banded functions used to build (spawn + join up to 8 OS threads) a
    fresh ThreadPoolExecutor per call -- on the Adjust-panel live-preview
    path that's pool churn on every slider tick. One idle pool costs nothing
    between calls; concurrent callers share it safely (Executor.map is
    thread-safe).
    """
    global _BANDED_EXECUTOR
    with _BANDED_EXECUTOR_LOCK:
        if _BANDED_EXECUTOR is None:
            from concurrent.futures import ThreadPoolExecutor

            _BANDED_EXECUTOR = ThreadPoolExecutor(
                max_workers=min(8, os.cpu_count() or 1),
                thread_name_prefix="banded-pixels",
            )
        return _BANDED_EXECUTOR


# Comfortably larger than 3x any Gaussian sigma used in apply_detail_enhancements
# (defringe 1.5, sharpness 0.9, clarity's downsampled effective ~10) -- a band's
# padded region always has enough real neighboring pixels for every blur stage
# to produce the same result as processing the full image in one pass.
_BAND_PAD_PX = 48


def _apply_adjustments_to_srgb_banded(
    rgb_image: np.ndarray, merged: dict[str, float], n_workers: int
) -> np.ndarray:
    """Row-band parallel version of _apply_adjustments_to_srgb's core pipeline."""
    h = rgb_image.shape[0]
    bands = band_ranges(h, n_workers, pad_px=_BAND_PAD_PX)

    def _process_band(band):
        y0, y1, pad_top, pad_bot = band
        src = rgb_image[y0 - pad_top : y1 + pad_bot]
        img = src.astype(np.float32) / 255.0
        out = _apply_adjustments_to_srgb_core(img, merged)
        out_u8 = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)
        return out_u8[pad_top : pad_top + (y1 - y0)]

    results = run_bands(_process_band, bands)

    return np.concatenate(results, axis=0)


def _apply_adjustments_to_srgb_core(img: np.ndarray, merged: dict[str, float]) -> np.ndarray:
    """All per-pixel/local-only adjustment stages on a float32 [0,1] (H,W,3)
    buffer -- may be a padded row-band slice, see _apply_adjustments_to_srgb_banded.
    """
    # 1. Temperature & Tint (neutral gray preserved — scale R/B vs G)
    # Use AsShot / authored reference — never hard-code 5500K (that made
    # legacy uint8 WB disagree with the linear Adjust pipeline).
    temp_val = float(merged.get("Temperature", DEFAULT_ADJUSTMENTS["Temperature"]))
    tint_val = float(merged.get("Tint", 0.0))
    ref_temp = wb_reference_temperature(merged)
    if temp_val > 1000.0 and abs(temp_val - ref_temp) > 0.5:
        r_gain, b_gain = wb_temperature_rb_gains(temp_val, ref_temp)
        img[:, :, 0] *= r_gain
        img[:, :, 2] *= b_gain
    elif abs(temp_val) > 1e-4 and temp_val <= 1000.0:
        # Lightroom-style relative offset when not stored as Kelvin
        scale = temp_val / 100.0
        img[:, :, 0] *= 1.0 + scale * 0.1
        img[:, :, 2] *= 1.0 - scale * 0.1

    if abs(tint_val) > 1e-4:
        img[:, :, 1] *= 1.0 - (tint_val / 150.0) * 0.1

    # 2. Exposure
    exp_val = float(merged.get("Exposure2012", 0.0))
    if abs(exp_val) > 1e-4:
        img *= 2.0 ** exp_val

    # 2b. Dodge & burn (see raw_dodge_burn.py). Kept so the legacy gamma
    # core stays complete; product uint8 redisplay uses
    # process_linear_edit_buffer via apply_adjustments_to_rgb.
    from raw_dodge_burn import MASK_KEY as _db_mask_key

    mask_serial = str(merged.get(_db_mask_key, "") or "")
    if mask_serial:
        from raw_dodge_burn import DEFAULT_STRENGTH as _db_default_strength
        from raw_dodge_burn import STRENGTH_KEY as _db_strength_key
        from raw_dodge_burn import _deserialize_mask_cached, apply_dodge_burn

        mask = _deserialize_mask_cached(mask_serial)
        if mask is not None:
            stops = float(merged.get(_db_strength_key, _db_default_strength))
            img = apply_dodge_burn(img, mask, stops)

    # 2c. Spot heal (cv2.inpaint) — same rationale as dodge/burn above.
    from raw_spot_heal import MASK_KEY as _heal_mask_key

    heal_serial = str(merged.get(_heal_mask_key, "") or "")
    if heal_serial:
        from raw_spot_heal import _deserialize_mask_cached as _heal_deserialize
        from raw_spot_heal import apply_spot_heal

        heal_mask = _heal_deserialize(heal_serial)
        if heal_mask is not None:
            img = apply_spot_heal(img, heal_mask)

    # 3. Contrast
    contrast_val = float(merged.get("Contrast2012", 0.0))
    if abs(contrast_val) > 1e-4:
        c = contrast_val / 100.0
        factor = (259.0 * (c * 100.0 + 255.0)) / (255.0 * (259.0 - c * 100.0))
        img = factor * (img - 0.5) + 0.5

    # 4. Highlights & Shadows — legacy gamma-space luminance mask.
    # Live Adjust / export use scene-linear apply_regional_linear_exposure.
    hi_val = float(merged.get("Highlights2012", 0.0))
    sh_val = float(merged.get("Shadows2012", 0.0))
    if abs(hi_val) > 1e-4 or abs(sh_val) > 1e-4:
        img = _apply_highlights_shadows(img, hi_val, sh_val)

    # 5. Whites & Blacks
    white_val = float(merged.get("Whites2012", 0.0))
    black_val = float(merged.get("Blacks2012", 0.0))
    if abs(white_val) > 1e-4 or abs(black_val) > 1e-4:
        lum = _channel_luminance(img)
        if abs(black_val) > 1e-4:
            img = _apply_masked_luminance_adjust(
                img, lum, _black_region_weight(lum), black_val / 100.0, lift=True,
                lift_up_strength=0.03,
            )
            lum = _channel_luminance(img)
        if abs(white_val) > 1e-4:
            img = _apply_masked_luminance_adjust(
                img, lum, _highlight_region_weight(lum), white_val / 100.0, lift=True
            )

    # 6. Saturation & Vibrance
    sat_val = float(merged.get("Saturation", 0.0))
    vib_val = float(merged.get("Vibrance", 0.0))
    if abs(sat_val) > 1e-4 or abs(vib_val) > 1e-4:
        luma = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        luma = np.expand_dims(luma, axis=-1)

        sat_scale = 1.0
        if abs(sat_val) > 1e-4:
            sat_scale += sat_val / 100.0

        if abs(vib_val) > 1e-4:
            # np.max/min(img, axis=-1) is ~8x slower than a direct elementwise
            # chain for a size-3 last axis (measured 356ms vs 45ms at 32MP).
            r_c, g_c, b_c = img[:, :, 0:1], img[:, :, 1:2], img[:, :, 2:3]
            max_val = np.maximum(np.maximum(r_c, g_c), b_c)
            min_val = np.minimum(np.minimum(r_c, g_c), b_c)
            s = (max_val - min_val) / (max_val + 1e-5)
            vib_factor = (vib_val / 100.0) * (1.0 - s)
            sat_scale += vib_factor

        img = luma + (img - luma) * sat_scale

    from raw_detail_enhance import apply_detail_enhancements

    img = np.clip(img, 0.0, 1.0)
    img = apply_detail_enhancements(img, merged)
    return img


def _linear_float_from_buffer(rgb_image: np.ndarray) -> np.ndarray:
    """Normalize uint16 linear or uint8 inputs to float32 scene-linear."""
    if rgb_image.dtype == np.uint16:
        return rgb_image.astype(np.float32) / 65535.0
    if rgb_image.dtype == np.float32:
        return np.clip(rgb_image, 0.0, None)
    return rgb_image.astype(np.float32) / 255.0


def _linear_buffer_to_display_uint8(rgb_image: np.ndarray) -> np.ndarray:
    if rgb_image is None:
        return rgb_image
    from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer

    processed = process_linear_edit_buffer(rgb_image, {}, preview=True)
    return linear_to_display_uint8(processed)


def _tone_map_linear_to_srgb8(
    img: np.ndarray,
    encode_srgb8,
    luminance_fn,
) -> np.ndarray:
    """Luminance-preserving Reinhard shoulder, then sRGB encode."""
    lum = luminance_fn(img)
    mapped = lum / (1.0 + np.maximum(lum, 0.0))
    scale = mapped / np.maximum(lum, 1e-6)
    display = img * scale[..., np.newaxis]
    return encode_srgb8(display)


_SHADOW_LUM_MAX = 0.22
_HIGHLIGHT_LUM_MIN = 0.55
_BLACK_LUM_MAX = 0.07


def _channel_luminance(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]


def _shadow_region_weight(lum: np.ndarray) -> np.ndarray:
    return np.clip((_SHADOW_LUM_MAX - lum) / _SHADOW_LUM_MAX, 0.0, 1.0) ** 2.5


def _highlight_region_weight(lum: np.ndarray) -> np.ndarray:
    span = max(1.0 - _HIGHLIGHT_LUM_MIN, 1e-6)
    return np.clip((lum - _HIGHLIGHT_LUM_MIN) / span, 0.0, 1.0) ** 2.0


def _black_region_weight(lum: np.ndarray) -> np.ndarray:
    return np.clip((_BLACK_LUM_MAX - lum) / _BLACK_LUM_MAX, 0.0, 1.0) ** 2.0


def _apply_masked_luminance_adjust(
    img: np.ndarray,
    lum: np.ndarray,
    mask: np.ndarray,
    amount: float,
    *,
    lift: bool,
    lift_up_strength: float = 0.55,
) -> np.ndarray:
    """
    Hue-preserving tone tweak: scale RGB by a luminance ratio inside ``mask`` only.
    Positive amount lifts; negative amount darkens the masked region.

    ``lift_up_strength`` (the ``lift and amount > 0`` branch) is the only branch
    whose safe coefficient depends on how steep ``mask`` is: the shared 0.55
    default is safe for ``_highlight_region_weight`` (worst slope -1.0) but not
    for ``_shadow_region_weight`` (-12.36) or ``_black_region_weight`` (-29.57,
    a narrower 0.07-wide region) -- both produced verified tone-curve reversals
    (banding) well within slider range. Callers using those masks must pass a
    safe override (see call sites below); the other three branches are safe
    for every mask used in this module at their existing fixed coefficients.
    """
    if abs(amount) < 1e-6:
        return img
    if lift and amount > 0:
        lum_new = lum + mask * amount * (1.0 - lum) * lift_up_strength
    elif lift and amount < 0:
        lum_new = lum + mask * amount * lum * 0.45
    elif not lift and amount < 0:
        knee = np.maximum(lum - _HIGHLIGHT_LUM_MIN, 0.0)
        lum_new = lum + mask * amount * knee * 0.65
    else:
        lum_new = lum + mask * amount * (1.0 - lum) * 0.35
    ratio = lum_new / np.maximum(lum, 1e-6)
    # A per-channel loop with a sliced out= beats both a plain (H,W,3)*(H,W)
    # broadcast and pre-tiling ratio to (H,W,3) via np.repeat (measured at
    # 32MP: broadcast 142ms, repeat-tile 119ms, per-channel-out 91ms) --
    # numpy's broadcasting iterator doesn't take the fast contiguous SIMD
    # path for a trailing size-1 axis, and repeat pays its own full-size
    # allocation+copy. Bit-identical to the broadcast result.
    out = np.empty_like(img)
    for c in range(img.shape[-1]):
        np.multiply(img[:, :, c], ratio, out=out[:, :, c])
    return out


def _apply_highlights_shadows(img: np.ndarray, hi_val: float, sh_val: float) -> np.ndarray:
    """Gamma-space HS using the same masked luminance ratios."""
    lum = _channel_luminance(img)
    if abs(sh_val) > 1e-4:
        img = _apply_masked_luminance_adjust(
            img, lum, _shadow_region_weight(lum), sh_val / 100.0, lift=True,
            lift_up_strength=0.07,
        )
        lum = _channel_luminance(img)
    if abs(hi_val) > 1e-4:
        amt = hi_val / 100.0
        if amt < 0:
            img = _apply_masked_luminance_adjust(
                img, lum, _highlight_region_weight(lum), amt, lift=False
            )
        else:
            img = _apply_masked_luminance_adjust(
                img, lum, _highlight_region_weight(lum), amt, lift=True
            )
    return img


def _kelvin_to_rgb(k: float) -> tuple[float, float, float]:
    k = max(1000.0, min(40000.0, k))
    temp = k / 100.0
    
    # Red
    if temp <= 66.0:
        r = 255.0
    else:
        r = temp - 60.0
        r = 329.698727446 * (r ** -0.1332047592)
        r = max(0.0, min(255.0, r))
        
    # Green
    if temp <= 66.0:
        g = temp
        g_val = max(1.0, g)
        g = 99.4708025861 * np.log(g_val) - 161.1195681661
        g = max(0.0, min(255.0, g))
    else:
        g = temp - 60.0
        g = 288.1221695283 * (g ** -0.0755148492)
        g = max(0.0, min(255.0, g))
        
    # Blue
    if temp >= 66.0:
        b = 255.0
    else:
        if temp <= 19.0:
            b = 0.0
        else:
            b = temp - 10.0
            b_val = max(1.0, b)
            b = 138.5177312231 * np.log(b_val) - 305.0447927307
            b = max(0.0, min(255.0, b))
            
    return r / 255.0, g / 255.0, b / 255.0


EXCLUDED_BURST_GROUP_KEYS = frozenset({
    "CropAngle",
    "PerspectiveVertical",
    "PerspectiveHorizontal",
    "CropLeft",
    "CropRight",
    "CropTop",
    "CropBottom",
    "AnamorphicRatio",
    "Distortion",
    "LensCorrectionEnabled",
    "DodgeBurnStrength",
})


def fundamental_adjustments_for_burst(adj: dict) -> dict:
    """Return a copy of adj containing only fundamental/basic parameters.

    Excludes geometry, straighten, keystone, crop insets, anamorphic desqueeze,
    lens correction, and local brush/heal mask properties so burst-group
    batch application does not overwrite individual photo framing or strokes.
    """
    if not adj:
        return {}
    return {k: v for k, v in adj.items() if k not in EXCLUDED_BURST_GROUP_KEYS}

