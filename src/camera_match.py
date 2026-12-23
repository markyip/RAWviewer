"""Camera Match: start RAW edits from the camera's own tone, not LibRaw's flat one.

In Preview mode the viewer shows the camera's embedded JPEG; the Adjust panel
renders the scene-referred RAW, which on every body measured is 0.7-1.4 EV
darker and flatter (docs/RAW_COLOR_AUDIT.md). Lightroom and Capture One hide
that gap with a base profile; RawTherapee offers an "auto-matched" curve fitted
to the embedded JPEG. This is the latter.

For each RAW file one monotone tone curve is fitted that maps the Adjust
panel's neutral render onto the embedded JPEG by CDF (histogram) matching of
luma. Histogram matching is spatially invariant, so the embed's orientation,
crop or size need not match the RAW. The curve is applied to R, G and B alike
on the display-encoded image (Lightroom "Standard" curve behaviour: contrast
and a little saturation, the way camera JPEGs look), before the user's own
R/G/B curves. White balance and colour are left to the RAW.

The curve is a pure function of the file, so it is never written to the XMP:
it is cached in memory and on disk (keyed by path, size and mtime). Only the
on/off switch, ``CameraMatch``, is an adjustment.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from film_negative import is_negative
from collections import OrderedDict
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

CAMERA_MATCH_KEY = "CameraMatch"
CURVE_KEY = "_camera_match_curve"
# x positions (display-encoded 0..1) of the fitted control points.
_X_GRID = (0.0, 0.03, 0.08, 0.15, 0.25, 0.38, 0.5, 0.62, 0.75, 0.87, 0.95, 1.0)
_MAX_SLOPE = 3.0
_MIN_SLOPE = 0.2
_FIT_EDGE = 512
_VERSION = 2

_MEM: "OrderedDict[str, Optional[str]]" = OrderedDict()
_MEM_MAX = 64
_LOCK = threading.Lock()


def _luma(u8: np.ndarray) -> np.ndarray:
    a = np.asarray(u8, dtype=np.float32)
    if a.ndim == 2:
        return a / 255.0
    return (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]) / 255.0


def fit_camera_match_points(neutral_u8: np.ndarray, camera_u8: np.ndarray) -> Optional[list]:
    """Monotone curve points mapping ``neutral_u8`` luma onto ``camera_u8``'s.

    Returns ``[(x, y), ...]`` in 0..1, or None when the images are too
    uninformative (near-flat histograms) to fit safely.
    """
    yn = _luma(neutral_u8).ravel()
    yc = _luma(camera_u8).ravel()
    if yn.size < 1000 or yc.size < 1000:
        return None
    # Ignore the clipped ends: blown highlights / crushed blacks carry no
    # tonal information and would pull the curve's ends around.
    if float(np.percentile(yn, 99.5) - np.percentile(yn, 0.5)) < 0.05:
        return None
    qs = np.linspace(0.5, 99.5, 199)
    src = np.percentile(yn, qs)
    dst = np.percentile(yc, qs)
    # Make the source strictly increasing for interpolation.
    src = np.maximum.accumulate(src + np.arange(src.size) * 1e-7)
    xs = np.asarray(_X_GRID, dtype=np.float64)
    ys = np.interp(xs, src, dst, left=np.nan, right=np.nan)
    # Outside the measured range, extend with the end slopes toward (0,0)/(1,1).
    lo_x, lo_y, hi_x, hi_y = float(src[0]), float(dst[0]), float(src[-1]), float(dst[-1])
    for i, x in enumerate(xs):
        if np.isnan(ys[i]):
            if x <= lo_x:
                ys[i] = lo_y * (x / lo_x) if lo_x > 1e-6 else 0.0
            else:
                ys[i] = hi_y + (1.0 - hi_y) * ((x - hi_x) / max(1e-6, 1.0 - hi_x))
    ys[0], ys[-1] = 0.0, 1.0
    # Limit local slope so noise in one bin cannot make a cliff, then force
    # monotone non-decreasing.
    for i in range(1, len(xs)):
        dx = xs[i] - xs[i - 1]
        ys[i] = float(np.clip(ys[i], ys[i - 1] + _MIN_SLOPE * dx, ys[i - 1] + _MAX_SLOPE * dx))
    ys = np.clip(ys, 0.0, 1.0)
    ys[-1] = 1.0
    return [(round(float(x), 4), round(float(y), 4)) for x, y in zip(xs, ys)]


def serialize_points(points: list) -> str:
    """0..1 points -> the tone-curve serial format (0..255 scale), keeping
    decimals: integer rounding would cost up to 2% in the deep shadows."""
    return ";".join(f"{x * 255.0:.2f},{y * 255.0:.2f}" for x, y in points)


def _file_key(path: str) -> str:
    try:
        st = os.stat(path)
        ident = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|v{_VERSION}"
    except OSError:
        ident = f"{os.path.abspath(path)}|v{_VERSION}"
    return hashlib.sha1(ident.encode("utf-8", "replace")).hexdigest()


def _disk_dir() -> str:
    d = os.path.join(os.path.expanduser("~"), ".rawviewer_cache", "camera_match")
    os.makedirs(d, exist_ok=True)
    return d


def cached_curve(path: str) -> Optional[str]:
    """Serialized curve for ``path`` if already fitted (memory, then disk)."""
    if not path:
        return None
    key = _file_key(path)
    with _LOCK:
        if key in _MEM:
            _MEM.move_to_end(key)
            return _MEM[key]
    try:
        with open(os.path.join(_disk_dir(), key + ".json"), "r", encoding="utf-8") as fh:
            serial = json.load(fh).get("curve") or None
    except (OSError, ValueError):
        return None
    _remember(key, serial)
    return serial


def _remember(key: str, serial: Optional[str]) -> None:
    with _LOCK:
        _MEM[key] = serial
        _MEM.move_to_end(key)
        while len(_MEM) > _MEM_MAX:
            _MEM.popitem(last=False)


def ensure_curve(path: str, base_linear: np.ndarray) -> Optional[str]:
    """Fit (once) and cache the Camera Match curve for a RAW file.

    ``base_linear`` is the Adjust edit base (scene-linear float/uint16). Cheap:
    renders a ~512 px neutral preview and reads the embedded JPEG by byte
    scan. Safe on worker threads. Returns the serialized curve or None (no
    embedded JPEG, non-RAW, or nothing to fit).
    """
    if not path or base_linear is None:
        return None
    hit = cached_curve(path)
    key = _file_key(path)
    if hit is not None:
        return hit
    with _LOCK:
        if key in _MEM:  # fitted before and found nothing (None cached)
            return _MEM[key]
    serial = None
    try:
        import cv2

        from common_image_loader import is_raw_file
        from enhanced_raw_processor import extract_embedded_jpeg_by_scan
        from raw_adjustments import AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS, read_as_shot_temperature
        from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint8
        if is_raw_file(path):
            cam = extract_embedded_jpeg_by_scan(path, 1024)
            if cam is not None:
                cam = np.asarray(cam)
                b = np.asarray(base_linear)
                h, w = b.shape[:2]
                s = _FIT_EDGE / float(max(h, w))
                if s < 1.0:
                    b = cv2.resize(b, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
                adj = dict(DEFAULT_ADJUSTMENTS)
                t = read_as_shot_temperature(path)
                adj[AS_SHOT_TEMP_KEY] = t
                adj["Temperature"] = t
                adj[CAMERA_MATCH_KEY] = 0.0
                neutral = render_adjust_preview_uint8(b, adj, PreviewStageCache())
                pts = fit_camera_match_points(neutral, cam[..., :3] if cam.ndim == 3 else cam)
                if pts:
                    serial = serialize_points(pts)
    except Exception:
        logger.debug("[CAMERA_MATCH] fit failed for %s", path, exc_info=True)
        serial = None
    _remember(key, serial)
    tmp = None
    try:
        import tempfile

        # A unique temp name per write: two threads fitting the same file
        # (or two app instances) must not truncate each other's temp file.
        fd, tmp = tempfile.mkstemp(dir=_disk_dir(), prefix=key + ".", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"path": os.path.basename(path), "curve": serial or ""}, fh)
        os.replace(tmp, os.path.join(_disk_dir(), key + ".json"))
        tmp = None
    except OSError:
        pass
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return serial


def with_camera_match(adj: dict, path: str) -> dict:
    """``adj`` plus the cached curve for ``path`` when Camera Match is on."""
    # The camera's JPEG of a film negative is a negative: nothing to match.
    if not adj or float(adj.get(CAMERA_MATCH_KEY, 1.0) or 0.0) < 0.5 or is_negative(adj):
        return adj
    serial = cached_curve(path)
    if not serial:
        return adj
    out = dict(adj)
    out[CURVE_KEY] = serial
    return out


def camera_match_lut(adj: dict) -> Optional[np.ndarray]:
    """LUT (0..1 -> 0..1, 65536 entries) to apply, or None."""
    # The camera's JPEG of a film negative is a negative: nothing to match.
    if not adj or float(adj.get(CAMERA_MATCH_KEY, 1.0) or 0.0) < 0.5 or is_negative(adj):
        return None
    serial = adj.get(CURVE_KEY)
    if not serial:
        return None
    from raw_tone_curve import _lut_for_serial

    return _lut_for_serial(str(serial))
