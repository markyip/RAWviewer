"""HDR and Panorama stitching engine for RAWviewer.

Domain contract: every engine here expects **display-referred** frames (uint8,
or uint16 carrying the dcraw BT.709 encode). The Adjust-panel edit base is
scene-linear, so the caller converts once via :func:`to_display_referred`
before handing frames over. This is not cosmetic -- exposure fusion's
well-exposedness Gaussians are defined on display-referred values, MTB's
``exclude_range`` band is measured in 8-bit code values, and the panorama
Stitcher quantizes to 8 bits internally. Fed scene-linear data, all three
misbehave in ways that never raise.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple, Dict

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Every frame stays resident with working copies on top, and merges now run at
# full resolution. Cap the set (override for machines with the RAM to spare).
try:
    _MAX_MERGE_FRAMES = max(2, int(os.environ.get("RAWVIEWER_MERGE_MAX_FRAMES", "48")))
except ValueError:
    _MAX_MERGE_FRAMES = 48


@dataclass
class StitchResult:
    """Result of an HDR, Panorama, or HDR Panorama stitching operation."""
    success: bool
    image: Optional[np.ndarray] = None
    output_path: str = ""
    error_message: str = ""
    rejected_paths: List[str] = None

    def __post_init__(self):
        if self.rejected_paths is None:
            self.rejected_paths = []


def to_display_referred(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Scene-linear edit base -> display-referred uint16 (browse/Adjust parity).

    Applies the same dcraw BT.709 encode the viewer and the Adjust panel use
    (``fast_raw_decode.gamma_curve16``, the curve behind
    ``raw_edit_pipeline.linear_to_display_uint8``), so a merged frame matches
    what the user saw while browsing the sources.

    uint8 input is passed through untouched: 8-bit bases in this app are
    embedded JPEGs and ordinary rasters, which are display-referred already --
    encoding them again would wash them out.
    """
    if img is None:
        return None
    if img.dtype == np.uint8:
        return img

    from fast_raw_decode import gamma_curve16

    # In strips: whole-photo float copies would take six times the result.
    curve = gamma_curve16()
    out = np.empty(img.shape, dtype=curve.dtype)
    for y in range(0, img.shape[0], 256):
        rows = img[y:y + 256]
        if img.dtype == np.uint16:
            lin = rows.astype(np.float32) / 65535.0
        else:
            # Scene-linear float where 1.0 = camera clip; values above it are the
            # Blend-reconstructed highlight headroom, which display clips to white
            # exactly as browse does.
            lin = np.clip(rows.astype(np.float32), 0.0, 1.0)
        idx = np.clip(lin * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
        out[y:y + 256] = curve[idx]
    return out


# An 8-bit view of a frame from to_extended_display: this much is display white.
EXTENDED_WHITE = 0.5
_extended_curve: Optional[np.ndarray] = None


def to_extended_display(img: np.ndarray) -> np.ndarray:
    """Scene-linear edit base -> uint16 on the display curve at half scale.

    Unlike :func:`to_display_referred` this keeps two stops above white, so
    :func:`from_extended_display` brings the scene-linear picture back.
    """
    out = np.empty(img.shape, dtype=np.uint16)
    for y in range(0, img.shape[0], 256):
        x = _unit_float(img[y:y + 256])
        x = np.clip(np.nan_to_num(x), 0.0, 4.0)
        v = np.where(x < 0.018053968, 4.5 * x, 1.0992968 * np.power(x, np.float32(0.45)) - 0.0992968)
        out[y:y + 256] = v * np.float32(65535.0 * EXTENDED_WHITE) + 0.5
    return out


def from_extended_display(img: np.ndarray) -> np.ndarray:
    """Scene-linear float32 of a (part of a) frame from to_extended_display."""
    global _extended_curve
    if _extended_curve is None:
        v = np.arange(65536, dtype=np.float64) / (65535.0 * EXTENDED_WHITE)
        x = np.where(v < 0.081242858, v / 4.5, ((v + 0.0992968) / 1.0992968) ** (1.0 / 0.45))
        _extended_curve = x.astype(np.float32)
    return np.take(_extended_curve, img)


def _luma_u8(img: np.ndarray) -> np.ndarray:
    """8-bit luma of a display-referred frame, whatever its depth."""
    from focus_stacking import _to_gray_u8

    return _to_gray_u8(img)


def _translate(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Exact integer translation (nearest sampling, zero fill outside)."""
    if dx == 0 and dy == 0:
        return img
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img, m, (img.shape[1], img.shape[0]),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def align_hdr_images(
    images: List[np.ndarray],
    *,
    refine_rotation: bool = True,
    consume: bool = False,
    keep: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple[List[np.ndarray], bool]:
    """Align handheld bracketed exposures using MTB + optional ECC Euclidean roll refinement.

    Frames must be display-referred (see the module docstring). Uses the middle
    exposure (typically best-exposed) as the reference frame, estimates integer
    translation via OpenCV Median Threshold Bitmap, and optionally refines small
    handheld camera roll/sub-pixel shift via ``cv2.MOTION_EUCLIDEAN`` (accepted
    only when correlation is high and rotation is small, <= ~3.4 deg).
    Returns ``(aligned_images, success)``; on failure inputs come back untouched.

    ``consume``: replace entries of ``images`` as they are aligned, so that the
    original and the aligned photo are never both held for all frames.
    ``keep``: stores a finished frame elsewhere (on disk) and returns it.
    """
    keep = keep or (lambda im: im)
    if not images or len(images) < 2:
        return list(images), True

    try:
        align_mtb = cv2.createAlignMTB(max_bits=4, exclude_range=4, cut=False)
        ref_idx = (len(images) - 1) // 2
        lumas = [_luma_u8(im) for im in images]
        ref_gray = lumas[ref_idx]
        shifts: List[Tuple[int, int]] = [(0, 0)] * len(images)
        for idx in range(len(images)):
            if idx == ref_idx:
                continue
            dx, dy = align_mtb.calculateShift(ref_gray, lumas[idx])
            shifts[idx] = (int(dx), int(dy))

        h, w = images[0].shape[:2]
        x0 = max(0, max(s[0] for s in shifts))
        x1 = w + min(0, min(s[0] for s in shifts))
        y0 = max(0, max(s[1] for s in shifts))
        y1 = h + min(0, min(s[1] for s in shifts))
        if (x1 - x0) < w * 0.5 or (y1 - y0) < h * 0.5:
            logger.warning(
                "MTB shifts %s would crop away more than half the frame; "
                "merging unaligned", shifts,
            )
            return list(images), False

        del lumas
        aligned: List[np.ndarray] = []
        for i, (dx, dy) in enumerate(shifts):
            moved = _translate(images[i], dx, dy)
            if moved is not images[i]:
                moved = keep(moved)
                if consume:
                    images[i] = moved  # the original is no longer needed
            aligned.append(moved[y0:y1, x0:x1])
            del moved

        # Optional sub-pixel Euclidean (rotation + translation) refinement for
        # handheld roll that MTB's integer translation alone cannot fix.
        if refine_rotation and (x1 - x0) >= 64 and (y1 - y0) >= 64:
            ah, aw = aligned[0].shape[:2]
            scale = min(1.0, 640.0 / max(ah, aw))
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

            def _norm_small(im_arr: np.ndarray) -> np.ndarray:
                g = clahe.apply(_luma_u8(im_arr))
                if scale < 1.0:
                    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                return g.astype(np.float32)

            ref_s = _norm_small(aligned[ref_idx])
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
            ones = np.ones((ah, aw), dtype=np.uint8)
            valid_mask = ones.copy()
            any_rot = False
            refined = list(aligned)
            for idx in range(len(aligned)):
                if idx == ref_idx:
                    continue
                mov_s = _norm_small(aligned[idx])
                warp = np.eye(2, 3, dtype=np.float32)
                try:
                    cc, warp = cv2.findTransformECC(
                        ref_s, mov_s, warp, cv2.MOTION_EUCLIDEAN, criteria, None, 3
                    )
                    sin_t = abs(float(warp[0, 1]))
                    tx_full = float(warp[0, 2]) / scale
                    ty_full = float(warp[1, 2]) / scale
                    # Accept only high-confidence, plausible small handheld roll
                    # (<= ~3.4 deg) and sub-pixel / minor residual shift (<= 16 px)
                    if (
                        np.isfinite(cc)
                        and cc >= 0.72
                        and sin_t <= 0.06
                        and abs(tx_full) <= 16.0
                        and abs(ty_full) <= 16.0
                        and (sin_t > 5e-4 or abs(tx_full) > 0.25 or abs(ty_full) > 0.25)
                    ):
                        warp[0, 2] = tx_full
                        warp[1, 2] = ty_full
                        refined[idx] = keep(cv2.warpAffine(
                            aligned[idx],
                            warp,
                            (aw, ah),
                            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT,
                        ))
                        if consume:
                            aligned[idx] = images[idx] = refined[idx]
                        cov = cv2.warpAffine(
                            ones,
                            warp,
                            (aw, ah),
                            flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0,
                        )
                        valid_mask &= cov
                        any_rot = True
                except cv2.error:
                    pass
            if any_rot:
                rows = np.where(valid_mask.min(axis=1) > 0)[0]
                cols = np.where(valid_mask.min(axis=0) > 0)[0]
                if len(rows) > ah * 0.7 and len(cols) > aw * 0.7:
                    ry0, ry1 = int(rows[0]), int(rows[-1]) + 1
                    rx0, rx1 = int(cols[0]), int(cols[-1]) + 1
                    aligned = [im[ry0:ry1, rx0:rx1] for im in refined]
                else:
                    aligned = refined

        logger.info(
            "HDR aligned %d frames (ref=%d), shifts=%s, size=%dx%d",
            len(aligned),
            ref_idx,
            shifts,
            aligned[0].shape[1],
            aligned[0].shape[0],
        )
        return aligned, True
    except Exception as exc:
        logger.warning("HDR alignment failed: %s", exc)
        return list(images), False


def crop_panorama_borders(img: np.ndarray) -> np.ndarray:
    """Crop the warped black border off a panorama, leaving a clean rectangle.

    Both steps key off the stitcher's *coverage* rather than off luminance,
    because a photograph legitimately contains black pixels:

    * The largest contour is used, not ``contours[0]``. RETR_EXTERNAL returns
      every bright blob, and on a dark-background panorama (night sky, black
      backdrop) the first one OpenCV happened to find was a speck -- a
      600x1200 stitch cropped to 1x2 px.
    * The inner rectangle is measured on the FILLED contour mask, not on the
      grey values. A single black scene pixel used to disqualify its entire
      row, so a normal frame lost ~38% of its width.
    """
    if img is None or img.size == 0:
        return img
    try:
        if img.ndim == 3:
            gray = cv2.cvtColor(
                img, cv2.COLOR_RGB2GRAY if img.shape[2] == 3 else cv2.COLOR_RGBA2GRAY
            )
        else:
            gray = img
        if gray.dtype != np.uint8:
            gray = _luma_u8(img)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        # The warp border is the black that REACHES THE EDGE of the canvas.
        # Flood-filling it from the border separates "no data here" from a
        # black object in the photograph, which no threshold can tell apart:
        # dark scene pixels enclosed by picture stay covered, and only the
        # border-connected black is carved away.
        border_black = np.zeros((thresh.shape[0] + 2, thresh.shape[1] + 2), np.uint8)
        filled = thresh.copy()
        th_h, th_w = filled.shape
        # Seed EVERY zero pixel along all 4 perimeter edges (not just the 4
        # corners): curved cylindrical/spherical panoramas often have concave
        # black notches touching the top/bottom/side mid-edges disconnected
        # from the corners.
        for sx in range(th_w):
            if filled[0, sx] == 0:
                cv2.floodFill(filled, border_black, (sx, 0), 255)
            if filled[th_h - 1, sx] == 0:
                cv2.floodFill(filled, border_black, (sx, th_h - 1), 255)
        for sy in range(1, th_h - 1):
            if filled[sy, 0] == 0:
                cv2.floodFill(filled, border_black, (0, sy), 255)
            if filled[sy, th_w - 1] == 0:
                cv2.floodFill(filled, border_black, (th_w - 1, sy), 255)
        # `filled` is now coverage plus the border region; the border region
        # alone is what floodFill added.
        thresh = np.where(filled > 0, 255, 0).astype(np.uint8)
        thresh[border_black[1:-1, 1:-1] > 0] = 0
        # Bridge the 1px gaps warping leaves inside the covered area so the
        # outer contour traces the panorama, not its speckle.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        biggest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(biggest)
        if w < 2 or h < 2:
            return img
        cropped = img[y:y + h, x:x + w]

        coverage = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(coverage, [biggest], -1, 255, thickness=cv2.FILLED)
        sub = coverage[y:y + h, x:x + w]
        valid_rows = np.where(sub.min(axis=1) > 0)[0]
        valid_cols = np.where(sub.min(axis=0) > 0)[0]
        if len(valid_rows) > 0 and len(valid_cols) > 0:
            r_start, r_end = valid_rows[0], valid_rows[-1] + 1
            c_start, c_end = valid_cols[0], valid_cols[-1] + 1
            if (r_end - r_start) > h * 0.5 and (c_end - c_start) > w * 0.5:
                cropped = cropped[r_start:r_end, c_start:c_end]
        return cropped
    except Exception as exc:
        logger.warning("Auto-crop panorama borders failed: %s", exc)
        return img


def estimate_ev_offsets(images: List[np.ndarray]) -> List[float]:
    """Estimate relative EV offsets across a set of images based on mean luminance."""
    if not images:
        return []
    lum_list = []
    for img in images:
        if img.ndim == 3:
            lum = np.mean(0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2])
        else:
            lum = np.mean(img)
        lum_list.append(float(lum))
    
    mid_idx = len(lum_list) // 2
    ref_lum = max(1e-4, lum_list[mid_idx])
    
    ev_offsets = []
    for l in lum_list:
        ratio = max(1e-4, l) / ref_lum
        ev = math.log2(ratio)
        ev_offsets.append(round(ev, 1))
    return ev_offsets


def _exif_ratio_to_float(tag: Any) -> Optional[float]:
    """Best-effort float from an exifread Ratio/IfdTag value ('−2/1', Fraction, int)."""
    if tag is None:
        return None
    try:
        values = getattr(tag, "values", None)
        v = values[0] if values else tag
        num = getattr(v, "num", None)
        den = getattr(v, "den", None)
        if num is not None and den:
            return float(num) / float(den)
        return float(str(v).strip())
    except Exception:
        s = str(tag).strip()
        if "/" in s:
            try:
                num_s, den_s = s.split("/", 1)
                den_f = float(den_s)
                if den_f:
                    return float(num_s) / den_f
            except Exception:
                return None
        return None


def exposure_ev_offsets_for_paths(
    paths: List[str], images: Optional[List[np.ndarray]] = None
) -> List[float]:
    """Per-frame relative EV offsets for a bracketed set, best source first.

    1. EXIF ExposureBiasValue when present on every frame and not uniform
       (the camera's own bracketing record -- exact).
    2. EXIF ExposureTime: log2(t / median t) -- correct when the bracket
       was shot varying shutter (the normal case; aperture/ISO brackets
       fall through to 3).
    3. Pixel-luminance estimate via estimate_ev_offsets(images) when
       decoded frames are available, else all zeros.

    Used by the HDR dialog for its exposure-ladder sort, EV badges and the
    default shadow/highlight recovery prior -- so this returns a usable
    list for ANY input rather than raising.
    """
    n = len(paths)
    if n == 0:
        return []

    biases: List[Optional[float]] = []
    times: List[Optional[float]] = []
    for p in paths:
        tags: Dict[str, Any] = {}
        try:
            import metadata_backend

            tags = metadata_backend.process_file_from_path(p, details=False) or {}
        except Exception:
            tags = {}
        biases.append(_exif_ratio_to_float(tags.get("EXIF ExposureBiasValue")))
        times.append(_exif_ratio_to_float(tags.get("EXIF ExposureTime")))

    if all(b is not None for b in biases) and len({round(b, 2) for b in biases}) > 1:
        return [round(float(b), 1) for b in biases]

    valid_times = [t for t in times if t is not None and t > 0]
    if len(valid_times) == n and len({round(t, 6) for t in valid_times}) > 1:
        ref = sorted(valid_times)[n // 2]
        return [round(math.log2(t / ref), 1) for t in valid_times]

    if images:
        return estimate_ev_offsets(images)
    return [0.0] * n


def capture_times_for_paths(paths: List[str]) -> List[Optional[float]]:
    """Unix timestamps from DateTimeOriginal (plus SubSec when present).

    Missing EXIF yields None -- file mtime is *not* used, because a copy onto
    a working volume would then sort by copy order rather than shoot order.
    """
    from common_image_loader import parse_capture_time_to_timestamp

    out: List[Optional[float]] = []
    for p in paths:
        tags: Dict[str, Any] = {}
        try:
            import metadata_backend

            tags = metadata_backend.process_file_from_path(p, details=False) or {}
        except Exception:
            tags = {}
        ts = 0.0
        for tag_name in (
            "EXIF DateTimeOriginal",
            "Image DateTime",
            "EXIF DateTime",
        ):
            raw = tags.get(tag_name)
            if not raw:
                continue
            ts = parse_capture_time_to_timestamp(str(raw))
            if ts > 0:
                break
        if ts <= 0:
            out.append(None)
            continue
        sub = tags.get("EXIF SubSecTimeOriginal") or tags.get("EXIF SubSecTime")
        if sub is not None:
            try:
                digits = "".join(c for c in str(sub) if c.isdigit())
                if digits:
                    ts += int(digits[:6].ljust(6, "0")) / 1e6
            except Exception:
                pass
        out.append(ts)
    return out


def _natural_name_key(path: str) -> tuple:
    import re

    name = os.path.basename(path).lower()
    parts = re.split(r"(\d+)", name)
    return tuple(int(p) if p.isdigit() else p for p in parts)


def infer_bracket_period(evs: List[float]) -> Optional[int]:
    """Smallest repeating EV period, or None when the set is not a bracketed pano."""
    n = len(evs)
    if n < 4 or len({round(e, 1) for e in evs}) <= 1:
        return None
    for g in range(2, n // 2 + 1):
        if n % g:
            continue
        if len({round(evs[i], 1) for i in range(g)}) < g:
            continue
        if all(abs(evs[i] - evs[i % g]) <= 0.34 for i in range(n)):
            return g
    return None


def reorder_merge_paths(
    paths: List[str],
    mode: str = "hdr",
    *,
    evs: Optional[List[float]] = None,
    capture_times: Optional[List[Optional[float]]] = None,
    group_size: Optional[int] = None,
) -> Tuple[List[str], str]:
    """Put a merge selection into shoot / bracket order.

    Gallery selection order is whatever the user clicked, which is rarely the
    order the camera wrote the bracket. Returns ``(paths, note)``; ``note`` is
    empty when the order did not change.

    * HDR: darkest → brightest (EXIF EV), capture time as a tie-break.
    * Panorama / focus stack: capture time (filename if EXIF time is missing).
    * Panorama HDR: capture time for panel order, then darkest → brightest
      inside each bracket of ``group_size``.
    """
    n = len(paths)
    if n < 2:
        return list(paths), ""

    mode = (mode or "hdr").lower()
    if evs is None:
        try:
            evs = exposure_ev_offsets_for_paths(list(paths))
        except Exception:
            evs = [0.0] * n
    if len(evs) != n:
        evs = list(evs) + [0.0] * n
        evs = evs[:n]
    if capture_times is None:
        try:
            capture_times = capture_times_for_paths(list(paths))
        except Exception:
            capture_times = [None] * n
    if len(capture_times) != n:
        capture_times = list(capture_times) + [None] * n
        capture_times = capture_times[:n]

    def seq_key(i: int) -> tuple:
        t = capture_times[i]
        return (t is None, t if t is not None else 0.0, _natural_name_key(paths[i]), i)

    if mode == "hdr":
        order = sorted(range(n), key=lambda i: (float(evs[i]),) + seq_key(i))
        note = "Sorted darkest → brightest from EXIF."
    elif mode == "hdr_panorama":
        order = sorted(range(n), key=seq_key)
        ordered_evs = [evs[i] for i in order]
        g = int(group_size) if group_size else infer_bracket_period(ordered_evs)
        if g and n % g == 0:
            grouped: List[int] = []
            for start in range(0, n, g):
                chunk = order[start:start + g]
                chunk.sort(key=lambda i: (float(evs[i]), i))
                grouped.extend(chunk)
            order = grouped
            note = (
                "Sorted by capture time into panels, "
                "darkest → brightest within each bracket."
            )
        else:
            note = "Sorted by capture time."
    else:
        # panorama, focus_stack, anything else: shooting order
        order = sorted(range(n), key=seq_key)
        note = "Sorted by capture time."

    ordered = [paths[i] for i in order]
    if ordered == list(paths):
        return ordered, ""
    return ordered, note


def default_recovery_weights(ev_offsets: List[float]) -> Tuple[List[float], List[float]]:
    """(shadow_weights, highlight_weights) prior from a set's EV offsets.

    The darkest frame is the natural highlight donor (its bright areas are
    the only unclipped record of the scene's highlights) and the brightest
    frame the shadow donor -- so they open biased that way (1.5x/0.5x)
    while middle frames stay neutral. All-equal offsets (no usable EV
    info) return all-neutral so the dialog never fakes a confident prior.
    """
    n = len(ev_offsets)
    if n == 0:
        return [], []
    shadow = [1.0] * n
    highlight = [1.0] * n
    if n >= 2 and len({round(e, 2) for e in ev_offsets}) > 1:
        darkest = int(np.argmin(ev_offsets))
        brightest = int(np.argmax(ev_offsets))
        highlight[darkest] = 1.5
        shadow[darkest] = 0.5
        shadow[brightest] = 1.5
        highlight[brightest] = 0.5
    return shadow, highlight


def _estimate_bracket_gain(ref_gray: np.ndarray, mov_gray: np.ndarray) -> float:
    """Robust exposure gain mapping ``mov_gray`` onto ``ref_gray`` over unclipped midtones."""
    valid = (
        (ref_gray > 0.08)
        & (ref_gray < 0.92)
        & (mov_gray > 0.04)
        & (mov_gray < 0.96)
    )
    if int(np.count_nonzero(valid)) > 64:
        gain = float(np.median(ref_gray[valid] / mov_gray[valid]))
        return float(np.clip(gain, 0.15, 6.0))
    return 1.0


# Rows per band in the full-resolution half of HDR motion compensation.
_HDR_MC_BAND_ROWS = 512


def _unit_float(img: np.ndarray) -> np.ndarray:
    """A frame (or some of its rows) as float32, 0 to 1."""
    out = np.asarray(img, dtype=np.float32)
    if img.dtype == np.uint8:
        out /= np.float32(255.0)
    elif img.dtype == np.uint16:
        out /= np.float32(65535.0)
    return out


def _unit_uint16(img: np.ndarray) -> np.ndarray:
    """Float 0 to 1 as 16-bit, rounded."""
    out = img * np.float32(65535.0)
    np.rint(out, out=out)
    return np.clip(out, 0.0, 65535.0, out=out).astype(np.uint16)


def _luma_float(img: np.ndarray) -> np.ndarray:
    """Float luma of a whole frame, converted a strip at a time."""
    out = np.empty(img.shape[:2], dtype=np.float32)
    for y in range(0, img.shape[0], 512):
        rgb = _unit_float(img[y:y + 512])
        out[y:y + 512] = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return out


# The fusion runs in strips of this many rows. Each strip is worked out with
# _HDR_FUSE_HALO extra rows on both sides, which is further than the pyramid and
# the blurs reach, so the strips join exactly. The halo is a multiple of 32 (the
# coarsest pyramid level) to keep every strip on the same grid as the whole photo.
_HDR_FUSE_ROWS = 512
_HDR_FUSE_HALO = 160


def merge_memory_bytes(
    mode: str, n: int, h: int, w: int, group: Optional[int] = None
) -> Tuple[float, float]:
    """Memory a merge of ``n`` photos takes: (the photos themselves, the work on top).

    The photos can be kept on disk instead (not for a plain panorama: OpenCV's
    stitcher wants them all). Fitted to whole merges of 26 MP photos.
    """
    px = float(h * w)
    if mode == "panorama":
        return 0.0, n * px * 22.0 + 0.9e9
    if mode == "focus_stack":
        return n * px * 12.0, px * 100.0 + n * px + 0.9e9
    if mode == "noise_stack":
        return n * px * 12.0, px * 80.0 + 0.9e9
    group = n if mode == "hdr" else max(2, int(group or 3))
    strip = w * min(h, _HDR_FUSE_ROWS + 2 * _HDR_FUSE_HALO)
    work = group * strip * 8.0 + px * 70.0 + 0.9e9
    if mode == "hdr_panorama":
        work = max(work, math.ceil(n / group) * px * 28.0 + 0.9e9)
    return n * px * 12.0, work


def _motion_compensate_hdr_bracket(
    ref_rgb: np.ndarray,
    ref_gray: np.ndarray,
    mov_rgb: np.ndarray,
    mov_gray: np.ndarray,
    *,
    flow_max_dim: int = 768,
    as_uint16: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Video-codec-inspired motion compensation for an HDR bracket.

    Uses multi-scale Dense Inverse Search (``cv2.DISOpticalFlow``, a fast
    coarse-to-fine patch-matching pyramid analogous to video ME/MC) on
    exposure-normalized brackets to warp moving subjects in ``mov_rgb`` onto
    ``ref_rgb``, followed by a bidirectional forward–backward flow consistency
    check (analogous to video B-frame / Intra-block occlusion fallback).

    Returns ``(compensated_rgb, flow_confidence)`` where ``flow_confidence`` is
    a float32 ``[0, 1]`` map (``None`` when the frame is static and skipped).
    ``as_uint16`` returns both as 16-bit (65535 = 1.0), which takes half the memory.
    """
    h, w = ref_gray.shape[:2]
    if min(h, w) < 32 or not hasattr(cv2, "DISOpticalFlow_create"):
        return mov_rgb, None

    gain = _estimate_bracket_gain(ref_gray, mov_gray)

    # Downsample to a fast pyramid working size for motion estimation.
    scale = min(1.0, float(flow_max_dim) / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))

    # Exposure-normalized luminance proxies (clamped to [0, 0.98] so clipped
    # areas stay quiet during block matching).
    ref_proxy = np.clip(ref_gray, 0.0, 0.98)
    mov_proxy = np.clip(mov_gray * np.float32(gain), 0.0, 0.98)
    if scale < 1.0:
        ref_s = cv2.resize(ref_proxy, (sw, sh), interpolation=cv2.INTER_AREA)
        mov_s = cv2.resize(mov_proxy, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        ref_s = ref_proxy
        mov_s = mov_proxy

    ref_u8 = np.clip(ref_s * 255.0, 0.0, 255.0).astype(np.uint8)
    mov_u8 = np.clip(mov_s * 255.0, 0.0, 255.0).astype(np.uint8)
    del ref_proxy, mov_proxy, ref_s, mov_s

    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        # Forward flow: for each pixel x in ref, mov matches at x + flow_fwd(x).
        flow_fwd = dis.calc(ref_u8, mov_u8, None)
        # Backward flow: for each pixel y in mov, ref matches at y + flow_bwd(y).
        flow_bwd = dis.calc(mov_u8, ref_u8, None)
    except cv2.error:
        return mov_rgb, None

    # Scale flow magnitude check: if the scene is effectively static, avoid any
    # resampling so tripod shots keep 100% un-interpolated sharpness.
    sx = float(w) / float(sw)
    sy = float(h) / float(sh)
    mag_full_est = np.hypot(flow_fwd[:, :, 0] * sx, flow_fwd[:, :, 1] * sy)
    if float(np.percentile(mag_full_est, 99.0)) < 0.6:
        return mov_rgb, None

    # Bidirectional forward–backward consistency check (occlusion detector):
    # consistent motion satisfies flow_fwd(x) + flow_bwd(x + flow_fwd(x)) ≈ 0.
    grid_x, grid_y = np.meshgrid(
        np.arange(sw, dtype=np.float32),
        np.arange(sh, dtype=np.float32),
    )
    bwd_warped = cv2.remap(
        flow_bwd,
        grid_x + flow_fwd[:, :, 0],
        grid_y + flow_fwd[:, :, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fb_err = np.hypot(
        flow_fwd[:, :, 0] + bwd_warped[:, :, 0],
        flow_fwd[:, :, 1] + bwd_warped[:, :, 1],
    ).astype(np.float32)

    # Reject implausibly huge jumps (> 12% of frame) and out-of-bounds pulls.
    max_disp_s = max(8.0, 0.12 * float(max(sh, sw)))
    mag_s = np.hypot(flow_fwd[:, :, 0], flow_fwd[:, :, 1])
    dest_x = grid_x + flow_fwd[:, :, 0]
    dest_y = grid_y + flow_fwd[:, :, 1]
    in_bounds = (
        (dest_x >= 0.0)
        & (dest_x <= float(sw - 1))
        & (dest_y >= 0.0)
        & (dest_y <= float(sh - 1))
        & (mag_s <= max_disp_s)
    )

    # Confidence in [0, 1]: high where forward/backward motion vectors agree,
    # low at disocclusions or chaotic motion (triggers reference fallback).
    fb_thresh = max(1.75, 0.004 * float(max(sh, sw)))
    conf_s = np.exp(-0.5 * (fb_err / fb_thresh) ** 2).astype(np.float32)
    conf_s = np.where(in_bounds, conf_s, 0.0).astype(np.float32)
    conf_s = cv2.GaussianBlur(conf_s, (0, 0), 1.5)

    # Upsample smooth flow and confidence to full resolution.
    if scale < 1.0:
        fx = cv2.resize(flow_fwd[:, :, 0], (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(sx)
        fy = cv2.resize(flow_fwd[:, :, 1], (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(sy)
        conf = cv2.resize(conf_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        fx = flow_fwd[:, :, 0].astype(np.float32)
        fy = flow_fwd[:, :, 1].astype(np.float32)
        conf = conf_s

    # Everything below is per-pixel except one small Gaussian (sigma 1.0) on
    # the accept mask, so it runs in row bands with a halo instead of on whole
    # frames: at 24 MP the whole-frame version held a dozen full-size float32
    # temporaries (maps, warped RGB, two gain-mapped copies, error planes) --
    # several GB per bracket. Bands give identical output at a fraction of the
    # peak. Sources stay whole: remap may pull from anywhere in mov_rgb.
    mov_rgb = _unit_float(mov_rgb)
    gain32 = np.float32(gain)
    out_dtype = np.uint16 if as_uint16 else np.float32
    out_rgb = np.empty((h, w, mov_rgb.shape[2]), dtype=out_dtype)
    effective_conf = np.empty((h, w), dtype=out_dtype)
    halo = 4  # OpenCV's float Gaussian kernel radius at sigma 1.0
    band = max(64, int(_HDR_MC_BAND_ROWS))
    cols = np.arange(w, dtype=np.float32)
    for y0 in range(0, h, band):
        y1 = min(h, y0 + band)
        a0 = max(0, y0 - halo)
        a1 = min(h, y1 + halo)
        bfx = fx[a0:a1]
        bfy = fy[a0:a1]
        # Smooth deadzone under 0.75 px so stationary background stays bit-sharp.
        deadzone = np.clip((np.hypot(bfx, bfy) - 0.25) / 0.50, 0.0, 1.0).astype(np.float32)
        map_x = cols[None, :] + bfx * deadzone
        map_y = np.arange(a0, a1, dtype=np.float32)[:, None] + bfy * deadzone
        del deadzone
        # Warp mov_rgb onto ref coordinates.
        warped = cv2.remap(
            mov_rgb,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        del map_x, map_y
        # Guard against unnecessary or harmful warping:
        # - On unclipped reference pixels, ONLY accept the warped pixel when it
        #   genuinely improves alignment over the unwarped pixel (zero regression
        #   on static backgrounds or disoccluded edges).
        # - On clipped reference pixels (where highlight/shadow recovery lives),
        #   accept the warped pixel when bidirectional flow confidence is high.
        mov_b = mov_rgb[a0:a1]
        ref_b = _unit_float(ref_rgb[a0:a1])
        orig_err = np.max(np.abs(np.clip(mov_b * gain32, 0.0, 1.0) - ref_b), axis=-1)
        warp_err = np.max(np.abs(np.clip(warped * gain32, 0.0, 1.0) - ref_b), axis=-1)
        ref_g = ref_gray[a0:a1]
        conf_b = conf[a0:a1]
        unclipped_ref = (ref_g > 0.06) & (ref_g < 0.94)
        use_warp = ((~unclipped_ref) & (conf_b >= 0.35)) | (
            unclipped_ref & (warp_err + 0.015 < orig_err) & (conf_b >= 0.25)
        )
        del orig_err, warp_err, unclipped_ref
        blend = cv2.GaussianBlur(use_warp.astype(np.float32), (0, 0), 1.0)
        i0, i1 = y0 - a0, y1 - a0
        bm = blend[i0:i1, :, None]
        res = warped[i0:i1] * bm + mov_b[i0:i1] * (1.0 - bm)
        np.clip(res, 0.0, 1.0, out=res)
        out_rgb[y0:y1] = _unit_uint16(res) if as_uint16 else res
        # Confidence only penalizes pixels that were actually warped (or had
        # large unresolved motion); static unwarped pixels keep conf=1.0 and
        # rely on the standard post-warp RGB residual check.
        conf_out = np.where(blend[i0:i1] > 0.1, conf_b[i0:i1], np.float32(1.0))
        effective_conf[y0:y1] = _unit_uint16(conf_out) if as_uint16 else conf_out
        del warped, blend, res, use_warp
    return out_rgb, effective_conf


def merge_hdr_exposure_fusion(
    images: List[np.ndarray],
    highlight_weight: float = 1.0,
    shadow_weight: float = 1.0,
    midtone_weight: float = 1.0,
    image_weights: Optional[List[float]] = None,
    contrast_weight: float = 1.0,
    saturation_weight: float = 1.0,
    highlight_weights: Optional[List[float]] = None,
    shadow_weights: Optional[List[float]] = None,
    return_weight_maps: bool = False,
    deghost: bool = False,
    motion_compensate: bool = True,
    consume: bool = False,
    keep: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    progress: Optional[Callable[[float], None]] = None,
    max_workers: int = 3,
):
    """Mertens Exposure Fusion with custom Highlight, Shadow, Midtone & Per-Image weights.

    Frames must be display-referred (see the module docstring).

    Every control reaches the output, because the fusion is always a
    Laplacian-pyramid blend of the weight maps built below
    (focus_stacking._fuse_pyramid, seam-free like Mertens itself).
    cv2.createMergeMertens used to run whenever no per-image list was given,
    and its process() honours only the three constructor scalars -- so the
    maps were computed and discarded, and the dialog's Highlight and Shadow
    sliders moved the output by nothing more than cv2's own 1-ULP
    parallel-reduction jitter. The maps carry the same three Mertens metrics
    (well-exposedness, contrast, saturation), so this is the same fusion with
    the extra controls actually connected.

    ``highlight_weights`` / ``shadow_weights``: optional per-image exponent
    lists (same 0-2.0 scale as the global scalars, which they override
    per-image when given) -- "recover highlights mostly from frame 1,
    shadows from frame 3".

    ``return_weight_maps``: also return the normalized per-image weight
    maps (list of float32 HxW summing to 1 per pixel) for contribution
    visualization -- returns ``(result, weight_maps)`` instead of just
    ``result``.

    Memory: only the frames themselves are held whole; everything else exists
    for one strip of rows at a time. ``consume`` lets frames in ``images`` be
    replaced as they are processed, ``keep`` stores a finished frame elsewhere
    (on disk) and returns it, ``progress`` gets the finished share (0 to 1), and
    ``max_workers=1`` corrects moving objects in one photo at a time.
    """
    if not images:
        raise ValueError("No images provided for HDR merge")
    if len(images) == 1:
        res_single = images[0].copy()
        if return_weight_maps:
            return res_single, [np.ones(images[0].shape[:2], dtype=np.float32)]
        return res_single

    is_uint8 = (images[0].dtype == np.uint8)
    frames = images if consume else list(images)
    keep = keep or (lambda im: im)
    n = len(frames)
    if n > _MAX_MERGE_FRAMES:
        raise ValueError(
            f"Too many frames for an HDR merge ({n}; limit {_MAX_MERGE_FRAMES}). "
            "Raise RAWVIEWER_MERGE_MAX_FRAMES if this machine has the RAM."
        )
    as_uint16 = all(im.dtype in (np.uint8, np.uint16) for im in frames)
    if not as_uint16:
        frames = [
            _unit_float(im) if im.dtype in (np.uint8, np.uint16)
            else np.clip(im.astype(np.float32), 0.0, 1.0)
            for im in frames
        ]
    if image_weights is None or len(image_weights) != n:
        image_weights = [1.0] * n
    per_image_hl = highlight_weights is not None and len(highlight_weights) == n
    per_image_sh = shadow_weights is not None and len(shadow_weights) == n

    # Reference frame index for deghosting: middle-luminance bracket.
    mean_lumas = [float(_luma_float(im).mean()) for im in frames]
    ref_idx = int(np.argsort(mean_lumas)[n // 2])
    ref_frame = frames[ref_idx]

    # Video-codec-inspired motion compensation pass: warp moving subjects in
    # non-reference brackets onto the reference bracket before weight/pyramid
    # fusion so moving objects keep full HDR highlight/shadow recovery instead
    # of falling back to a single bracket. Occlusions are flagged in flow_confs.
    flow_confs: List[Optional[np.ndarray]] = [None] * n
    gains = [1.0] * n
    if deghost:
        ref_frame_gray = _luma_float(ref_frame)

        def _mc_one(idx: int) -> None:
            gray = _luma_float(frames[idx])
            if motion_compensate:
                comp, conf = _motion_compensate_hdr_bracket(
                    ref_frame, ref_frame_gray, frames[idx], gray, as_uint16=as_uint16
                )
                if conf is not None:
                    frames[idx] = keep(comp)
                    flow_confs[idx] = keep(conf)
                    del comp, conf
                    gray = _luma_float(frames[idx])
            gains[idx] = _estimate_bracket_gain(ref_frame_gray, gray)

        mc_indices = [
            idx
            for idx in range(n)
            if idx != ref_idx and max(0.0, float(image_weights[idx])) >= 1e-4
        ]
        # Each worker needs about 1 GB for a 33 MP photo: two for large photos.
        big = ref_frame.shape[0] * ref_frame.shape[1] > 16_000_000
        mc_workers = min(max_workers, 2 if big else 3, max(1, (os.cpu_count() or 2) // 2), len(mc_indices))
        done = 0
        if mc_workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            prev_cv = cv2.getNumThreads()
            cv2.setNumThreads(max(1, prev_cv // mc_workers))
            ex = ThreadPoolExecutor(max_workers=mc_workers, thread_name_prefix="hdr-mc")
            try:
                for _ in ex.map(_mc_one, mc_indices):
                    done += 1
                    if progress:
                        progress(0.5 * done / len(mc_indices))
            finally:
                ex.shutdown(wait=True, cancel_futures=True)
                cv2.setNumThreads(prev_cv)
        else:
            for idx in mc_indices:
                _mc_one(idx)
                done += 1
                if progress:
                    progress(0.5 * done / len(mc_indices))
        del ref_frame_gray

    def _weigh(idx, a0, a1, gray, ref_gray, scene_hl, scene_sh, ref_rgb, ref_g):
        """Rows a0:a1 of one frame (moving objects suppressed) and their weights."""
        img = _unit_float(frames[idx][a0:a1])
        user_w = max(0.0, float(image_weights[idx]))
        if user_w < 1e-4:
            return img, np.zeros(img.shape[:2], dtype=np.float32)

        hl_exp = float(highlight_weights[idx]) if per_image_hl else float(highlight_weight)
        sh_exp = float(shadow_weights[idx]) if per_image_sh else float(shadow_weight)

        lap = (
            np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
            if contrast_weight > 0.0
            else None
        )
        w_combined = None
        if img.ndim == 3 and img.shape[2] == 3:
            try:
                from rawviewer_core_bridge import rust_hdr_mertens_weight_f32

                w_combined = rust_hdr_mertens_weight_f32(
                    img,
                    gray,
                    ref_gray,
                    scene_hl,
                    scene_sh,
                    lap,
                    midtone_weight=float(midtone_weight),
                    hl_exp=hl_exp,
                    sh_exp=sh_exp,
                    per_image_hl=per_image_hl,
                    per_image_sh=per_image_sh,
                    contrast_weight=float(contrast_weight),
                    saturation_weight=float(saturation_weight),
                    user_weight=float(user_w),
                )
            except Exception:
                w_combined = None

        if w_combined is None:
            # Well-exposedness, per channel and multiplied, exactly as Mertens
            # defines it: a pixel blown in one channel only is still penalised.
            well_exp = np.ones(gray.shape, dtype=np.float32)
            for c in range(3):
                well_exp *= np.exp(-0.5 * ((img[:, :, c] - 0.5) ** 2) / (0.2 ** 2))
            if midtone_weight != 1.0:
                well_exp = well_exp ** midtone_weight

            exp_w = well_exp
            if hl_exp != 1.0:
                if per_image_hl:
                    hl_mod = scene_hl
                else:
                    dark_affinity = np.clip((ref_gray - gray) / 0.25, 0.0, 1.0)
                    hl_mod = scene_hl * dark_affinity
                exp_w = exp_w * np.maximum(1.0 + (hl_exp - 1.0) * hl_mod, 0.0)
            if sh_exp != 1.0:
                if per_image_sh:
                    sh_mod = scene_sh
                else:
                    bright_affinity = np.clip((gray - ref_gray) / 0.25, 0.0, 1.0)
                    sh_mod = scene_sh * bright_affinity
                exp_w = exp_w * np.maximum(1.0 + (sh_exp - 1.0) * sh_mod, 0.0)

            contrast_w = (lap + 1e-4) ** contrast_weight if lap is not None else 1.0

            if saturation_weight > 0.0:
                # Closed-form 3-channel std avoids slow np.std(..., axis=-1)
                _m = (img[:, :, 0] + img[:, :, 1] + img[:, :, 2]) * np.float32(1.0 / 3.0)
                _vr = (img[:, :, 0] - _m) ** 2
                _vr += (img[:, :, 1] - _m) ** 2
                _vr += (img[:, :, 2] - _m) ** 2
                sat_w = (np.sqrt(_vr * np.float32(1.0 / 3.0)) + 1e-4) ** saturation_weight
            else:
                sat_w = 1.0

            w_combined = (exp_w * contrast_w * sat_w * user_w) + 1e-12

        # Exposure-normalized motion deghosting (post-warp residual + occlusion
        # fallback): align this frame's global exposure to the reference bracket
        # using the robust median gain, then attenuate pixels whose RGB still
        # disagrees with the unclipped reference OR whose forward–backward flow
        # flagged an occlusion (video-codec Intra fallback).
        if deghost and idx != ref_idx:
            gain = gains[idx]
            mapped_rgb = np.clip(img * np.float32(gain), 0.0, 1.0)
            diff = np.maximum(
                np.maximum(
                    np.abs(mapped_rgb[:, :, 0] - ref_rgb[:, :, 0]),
                    np.abs(mapped_rgb[:, :, 1] - ref_rgb[:, :, 1]),
                ),
                np.abs(mapped_rgb[:, :, 2] - ref_rgb[:, :, 2]),
            ).astype(np.float32, copy=False)
            # Only skip penalty where the REFERENCE frame is clipped (preserve
            # highlight/shadow recovery where ref has clipped to 0 or 1).
            unclipped = (ref_g > 0.06) & (ref_g < 0.94)
            diff = np.where(unclipped, diff, 0.0).astype(np.float32)
            diff = cv2.GaussianBlur(diff, (0, 0), 2.0)
            # Tight sigma (0.065) ensures highly saturated moving intruders
            # (which get a large Mertens saturation weight) cannot outvote the
            # reference bracket, while static noise (diff < 0.03) stays > 0.90.
            ghost_keep = np.exp(-0.5 * (diff / 0.065) ** 2).astype(np.float32)
            if flow_confs[idx] is not None:
                fconf = _unit_float(flow_confs[idx][a0:a1])
                ghost_keep = ghost_keep * np.maximum(fconf * fconf, 1e-3)
            # Suppress rejected ghost pixels inside the frame as well so
            # coarse Laplacian pyramid levels cannot bleed a rejected intruder's
            # low-frequency color blob across the zero-weight hole.
            ref_at_mov_ev = np.clip(ref_rgb / np.float32(max(gain, 1e-3)), 0.0, 1.0)
            gk3 = ghost_keep[..., None]
            img = (img * gk3 + ref_at_mov_ev * (1.0 - gk3)).astype(np.float32)
            w_combined = w_combined * np.maximum(ghost_keep, 1e-5)

        return img, w_combined.astype(np.float32)

    # Seam-free multi-band blend of the weight maps (same primitive focus
    # stacking uses). Deterministic, and unlike cv2 Mertens it cannot ignore
    # the weights it is handed.
    from focus_stacking import _fuse_pyramid

    h, w = frames[0].shape[:2]
    out = np.empty(frames[0].shape, dtype=np.uint8 if is_uint8 else np.uint16)
    maps = [np.empty((h, w), dtype=np.float32) for _ in range(n)] if return_weight_maps else None
    rows, halo = int(_HDR_FUSE_ROWS), int(_HDR_FUSE_HALO)
    if h <= rows + halo:
        rows = h
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        a0, a1 = max(0, y0 - halo), min(h, y1 + halo)
        grays = [_luma_float(im[a0:a1]) for im in frames]
        # Scene-level reference luminance (per-pixel median across aligned brackets):
        # identifies which regions are truly scene highlights (ref_gray ~ 0.85)
        # vs scene shadows (ref_gray ~ 0.15), independent of each bracket's EV.
        ref_gray = np.empty_like(grays[0])
        for y in range(0, a1 - a0, 64):
            ref_gray[y:y + 64] = np.median(np.stack([g[y:y + 64] for g in grays]), axis=0)
        scene_hl = np.exp(-0.5 * ((ref_gray - 0.85) ** 2) / (0.25 ** 2)).astype(np.float32)
        scene_sh = np.exp(-0.5 * ((ref_gray - 0.15) ** 2) / (0.25 ** 2)).astype(np.float32)
        ref_rgb = _unit_float(ref_frame[a0:a1]) if deghost else None

        strips, weights_maps = [], []
        for idx in range(n):
            img, wmap = _weigh(
                idx, a0, a1, grays[idx], ref_gray, scene_hl, scene_sh, ref_rgb, grays[ref_idx]
            )
            if deghost and idx != ref_idx:
                strips.append(_unit_uint16(img) if as_uint16 else img)
            else:
                strips.append(frames[idx][a0:a1])  # unchanged: no copy
            weights_maps.append(wmap)
            del img, wmap
            if idx != ref_idx:
                grays[idx] = None
        del grays, ref_gray, scene_hl, scene_sh, ref_rgb

        sum_w = np.zeros_like(weights_maps[0])
        for wmap in weights_maps:
            sum_w += wmap
        np.maximum(sum_w, 1e-12, out=sum_w)
        for wmap in weights_maps:
            wmap /= sum_w

        res = _fuse_pyramid(strips, weights_maps, load=_unit_float)[y0 - a0:y1 - a0]
        del strips
        if is_uint8:
            out[y0:y1] = (res * 255.0).round().clip(0, 255).astype(np.uint8)
        else:
            out[y0:y1] = _unit_uint16(res)
        if maps is not None:
            for full, wmap in zip(maps, weights_maps):
                full[y0:y1] = wmap[y0 - a0:y1 - a0]
        del res, weights_maps
        if progress:
            progress((0.5 if deghost else 0.0) + (0.5 if deghost else 1.0) * y1 / h)

    if maps is not None:
        return out, maps
    return out


def _exposure_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per channel, what ``b`` must be multiplied by to match ``a``."""
    clear = (a.max(axis=-1) < 0.8) & (b.max(axis=-1) < 0.8)
    out = np.ones(3, np.float32)
    for c in range(3):
        for floor in (0.01, 0.001):
            use = clear & (a[..., c] > floor) & (b[..., c] > floor)
            if np.count_nonzero(use) >= 500:
                out[c] = np.median(a[..., c][use] / b[..., c][use])
                break
        else:
            return np.full(3, np.nan, np.float32)
    return out


def merge_hdr_linear(
    frames: List[np.ndarray],
    image_weights: Optional[List[float]] = None,
    deghost: bool = True,
    progress: Optional[Callable[[float], None]] = None,
) -> np.ndarray:
    """Merge a bracket into one scene-linear picture, for a DNG.

    ``frames`` come aligned from :func:`to_extended_display`. The result has the
    exposure of the middle photo; what was too bright for it comes from the
    darker photos and lies above 1.0, and all photos share in the shadows.
    Nothing is tone mapped, so the result looks like the middle photo until its
    highlights and shadows are adjusted.

    Each photo is scaled to the middle exposure (measured from the pixels, per
    channel) and averaged by the light it caught, leaving out what is clipped.
    ``deghost``: where a photo disagrees with the middle one, or with the
    brightest darker photo that is not clipped there, it is left out.
    """
    n = len(frames)
    weights = list(image_weights) if image_weights and len(image_weights) == n else [1.0] * n
    used = [i for i in range(n) if weights[i] > 1e-4]
    if not used:
        raise ValueError("No images provided for HDR merge")
    h, w = frames[used[0]].shape[:2]
    step = max(1, int((h * w / 400_000) ** 0.5))
    small = {i: from_extended_display(np.ascontiguousarray(frames[i][::step, ::step])) for i in used}
    order = sorted(used, key=lambda i: float(np.minimum(small[i], 1.0).mean()))
    middle = len(order) // 2
    gains = {order[middle]: np.ones(3, np.float32)}
    for k in [*range(middle + 1, len(order)), *range(middle - 1, -1, -1)]:
        near = order[k - 1] if k > middle else order[k + 1]
        ratio = _exposure_ratio(small[near], small[order[k]])
        if not np.all(np.isfinite(ratio)):
            raise ValueError("the exposures are too far apart to merge")
        gains[order[k]] = gains[near] * ratio
    del small

    out = np.empty((h, w, 3), np.float32)
    rows, halo = 128, 16

    def trust(x: np.ndarray) -> np.ndarray:
        """1 for a pixel well below clipping, 0 for a clipped one."""
        t = np.clip((0.95 - x.max(axis=-1)) / 0.2, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t))[..., None]

    def strip(y0: int) -> None:
        y1 = min(h, y0 + rows)
        a0, a1 = max(0, y0 - halo), min(h, y1 + halo)
        # The picture to compare with: the middle photo or, where that is
        # clipped, the next darker one.
        guide = from_extended_display(frames[order[0]][a0:a1]) * gains[order[0]]
        for i in order[1:middle + 1]:
            x = from_extended_display(frames[i][a0:a1])
            t = trust(x)
            x *= gains[i]
            # Clipped here means at least this bright. A darker photo that says
            # otherwise shows something else (it moved, or is not aligned).
            fits = guide.max(axis=-1) / np.maximum(x.max(axis=-1), 1e-6)
            fits = np.clip((cv2.GaussianBlur(fits, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT) - 0.6) / 0.2, 0.0, 1.0)
            t = 1.0 - (1.0 - t) * fits[..., None]
            guide += (x - guide) * t
        root = np.sqrt(guide)
        total = guide * np.float32(1e-3)
        share = np.full(guide.shape[:2] + (1,), 1e-3, np.float32)
        for i in order:
            x = from_extended_display(frames[i][a0:a1])
            weight = trust(x) * np.float32(weights[i] / gains[i].mean())
            x *= gains[i]
            if deghost:
                # Smoothed before its size is taken, so that noise cancels out.
                diff = np.abs(cv2.GaussianBlur(np.sqrt(x) - root, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT))
                diff /= 0.02 + 0.04 * root
                weight *= np.exp(-0.5 * np.square(diff.max(axis=-1)))[..., None]
            total += x * weight
            share += weight
        out[y0:y1] = (total / share)[y0 - a0:y1 - a0]

    from concurrent.futures import ThreadPoolExecutor

    starts = range(0, h, rows)
    ex = ThreadPoolExecutor(min(4, os.cpu_count() or 2), thread_name_prefix="hdr-linear")
    try:
        for done, _ in enumerate(ex.map(strip, starts), 1):
            if progress:
                progress(done / len(starts))
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
    return out


PANORAMA_PROJECTIONS: Tuple[str, ...] = ("spherical", "cylindrical", "planar")


def to_stitcher_uint8(img: np.ndarray) -> np.ndarray:
    """A display-referred frame as the 8-bit image OpenCV's stitcher takes."""
    if img.dtype == np.uint8:
        return img
    out = np.empty(img.shape, dtype=np.uint8)
    for y in range(0, img.shape[0], 512):
        rows = img[y:y + 512]
        if img.dtype == np.uint16:
            out[y:y + 512] = (rows / 257.0).astype(np.uint8)
        elif np.issubdtype(img.dtype, np.floating):
            out[y:y + 512] = (np.clip(rows, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            out[y:y + 512] = np.clip(rows, 0, 255).astype(np.uint8)
    return out


def _cylindrical_warp_image(img: np.ndarray, focal_px: float) -> np.ndarray:
    """Project an image onto a cylinder of radius ``focal_px`` (pure OpenCV)."""
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    xs = np.arange(w, dtype=np.float32) - np.float32(cx)
    ys = np.arange(h, dtype=np.float32) - np.float32(cy)
    f = np.float32(max(1.0, focal_px))
    theta = xs / f
    # Source coordinates on planar image
    src_x = (f * np.tan(theta) + np.float32(cx))[None, :]
    cos_t = np.cos(theta)[None, :]
    src_y = (ys[:, None] / np.maximum(cos_t, np.float32(1e-4))) + np.float32(cy)
    map_x = np.broadcast_to(src_x, (h, w)).astype(np.float32)
    map_y = src_y.astype(np.float32)
    return cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def stitch_panorama(
    images: List[np.ndarray],
    paths: Optional[List[str]] = None,
    auto_crop: bool = True,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    projection: str = "spherical",
    consume: bool = False,
) -> StitchResult:
    """Stitch images into a panorama with selectable projection and border crop.

    ``projection``:
      - ``"spherical"`` (default): OpenCV ``Stitcher_PANORAMA`` spherical warp.
      - ``"cylindrical"``: cylindrical pre-warp + planar stitch (keeps vertical
        lines straight on wide landscape/architectural panos), falling back to
        ``Stitcher_PANORAMA`` if affine registration does not converge.
      - ``"planar"``: OpenCV ``Stitcher_SCANS`` affine/homography stitch (best
        for flat/architectural facades and 2-3 shot linear pans).

    The result is 8-bit: OpenCV's stitcher works in 8 bits. ``consume`` empties
    ``images`` as they are converted, so the 16-bit ones are not held as well.
    """
    if not images or len(images) < 2:
        return StitchResult(
            success=False,
            error_message="Panorama stitching requires at least 2 images."
        )

    proj = str(projection or "spherical").strip().lower()
    if proj not in PANORAMA_PROJECTIONS:
        proj = "spherical"

    n = len(images)
    paths = paths or [f"Image {i+1}" for i in range(n)]
    if n > _MAX_MERGE_FRAMES:
        return StitchResult(
            success=False,
            error_message=(
                f"Too many frames for a panorama ({n}; limit {_MAX_MERGE_FRAMES}). "
                "Every frame is held in memory at once. Select fewer, or raise "
                "RAWVIEWER_MERGE_MAX_FRAMES."
            ),
            rejected_paths=paths,
        )

    if progress_callback:
        progress_callback(10, "Detecting features & matching keypoints…")

    prep_imgs = []
    for i in range(n):
        prep_imgs.append(to_stitcher_uint8(images[i]))
        if consume:
            images[i] = None

    try:
        status = cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL
        stitched = None

        if progress_callback:
            progress_callback(40, f"Estimating camera poses ({proj})…")

        if proj == "planar":
            stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
            status, stitched = stitcher.stitch(prep_imgs)
            if status != cv2.Stitcher_OK:
                stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
                status, stitched = stitcher.stitch(prep_imgs)
        elif proj == "cylindrical":
            # Cylindrical projection preserves vertical straight lines.
            # Estimate a moderate focal length (~0.95 * width) and stitch in
            # SCANS mode; fall back seamlessly to spherical PANORAMA if needed.
            focal_px = max(float(prep_imgs[0].shape[1]), float(prep_imgs[0].shape[0])) * 0.95
            cyl_imgs = [_cylindrical_warp_image(im, focal_px) for im in prep_imgs]
            stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
            status, stitched = stitcher.stitch(cyl_imgs)
            del cyl_imgs
            if status != cv2.Stitcher_OK:
                stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
                status, stitched = stitcher.stitch(prep_imgs)
        else:
            stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
            status, stitched = stitcher.stitch(prep_imgs)

        if status == cv2.Stitcher_OK and stitched is not None and stitched.size > 0:
            if auto_crop:
                if progress_callback:
                    progress_callback(85, "Auto-cropping warped black borders…")
                stitched = crop_panorama_borders(stitched)
            if progress_callback:
                progress_callback(95, "Finalizing panorama blend…")
            return StitchResult(
                success=True,
                image=stitched,
            )

        error_reasons = {
            cv2.Stitcher_ERR_NEED_MORE_IMGS: "Insufficient feature overlap between images (minimum 20% overlap required).",
            cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "Camera homography estimation failed due to severe misalignment or parallax.",
            cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "Camera pose parameter adjustment failed.",
        }
        err_detail = error_reasons.get(status, f"Stitching failed with status code {status}.")
        logger.warning("Stitcher failed for %d images: %s", n, err_detail)

        return StitchResult(
            success=False,
            error_message=f"Stitching failed: {err_detail}",
            rejected_paths=paths,
        )

    except Exception as exc:
        logger.exception("Panorama stitching exception: %s", exc)
        return StitchResult(
            success=False,
            error_message=f"Panorama stitching failed: {str(exc)}",
            rejected_paths=paths,
        )


def infer_bracket_group_size(
    paths: List[str], images: Optional[List[np.ndarray]] = None
) -> int:
    """Exposures per panel for a bracketed panorama, read off the EV pattern.

    A bracketed pano is shot panel by panel, so its EV offsets repeat with the
    bracket's period: [-2, 0, +2, -2, 0, +2, ...] is 3 exposures per panel. The
    period is the smallest divisor of n whose first cycle holds distinct EVs and
    which every later frame matches.

    Replaces ``2 if n % 2 == 0 else 3``, which was right only by luck: 12 frames
    shot as 4 panels x 3 stops -- an entirely ordinary bracketed pano -- grouped
    in twos and fused exposures belonging to *different panels*. Falls back to
    that old guess when no usable EXIF exposure record exists, so the caller
    always gets a workable default to show the user.
    """
    n = len(paths)
    if n < 4:
        return max(1, n)

    try:
        evs = exposure_ev_offsets_for_paths(list(paths), images=images)
    except Exception:
        evs = []

    period = infer_bracket_period(evs) if len(evs) == n else None
    if period:
        return period

    return 2 if n % 2 == 0 else 3


def _harmonize_panel_exposures(panels: List[np.ndarray]) -> List[np.ndarray]:
    """Gently harmonize midtone gain across adjacent HDR-fused panels.

    Independent per-panel exposure fusion can map overlapping sky/ground regions
    to slightly different brightnesses when one panel faces the sun and the next
    faces shade. Nudge each panel's midtone luminance toward the global median
    (clamped to a subtle ±15% gain) so stitch seams stay seamless.
    """
    if len(panels) < 2:
        return panels
    medians = []
    for p in panels:
        g = _luma_u8(p).astype(np.float32) / 255.0
        # Use non-extreme pixels (avoid clipped black/white skewing panel median)
        mid = g[(g > 0.05) & (g < 0.95)]
        medians.append(float(np.median(mid)) if mid.size > 64 else float(np.median(g)))
    target = float(np.median(medians))
    if target <= 1e-3:
        return panels
    out = []
    for p, med in zip(panels, medians):
        if med <= 1e-3:
            out.append(p)
            continue
        # Softly pull 50% of the way toward global median, clamped to [0.85, 1.15]
        raw_gain = target / med
        gain = float(np.clip(1.0 + 0.5 * (raw_gain - 1.0), 0.85, 1.15))
        if abs(gain - 1.0) < 0.015:
            out.append(p)
            continue
        if p.dtype in (np.uint8, np.uint16):
            top = 255.0 if p.dtype == np.uint8 else 65535.0
            adjusted = np.empty(p.shape, dtype=p.dtype)
            for y in range(0, p.shape[0], 512):
                adjusted[y:y + 512] = np.clip(
                    p[y:y + 512].astype(np.float32) * gain + 0.5, 0.0, top
                )
            out.append(adjusted)
        else:
            out.append(np.clip(p.astype(np.float32) * gain, 0.0, 1.0))
    return out


def merge_hdr_panorama(
    images: List[np.ndarray],
    paths: List[str],
    weights: Optional[Dict[str, float]] = None,
    auto_crop: bool = True,
    group_size: Optional[int] = None,
    align: bool = True,
    image_weights: Optional[List[float]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    projection: str = "spherical",
    deghost: bool = False,
    consume: bool = False,
    keep: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    max_workers: int = 3,
) -> StitchResult:
    """Combined Panorama HDR processing: fuses bracketed exposures then stitches panels.

    Releases each bracket slice from the working list as soon as its panel is
    fused (reducing peak RAM on multi-panel high-MP sets) and harmonizes
    panel-to-panel midtone exposure before stitching. ``consume`` empties
    ``images``; ``keep`` and ``max_workers`` as in the HDR merge.
    """
    if not images or len(images) < 4:
        return StitchResult(
            success=False,
            error_message="Panorama HDR requires at least 4 images (bracketed exposure pairs)."
        )

    weights = weights or {}
    hl_w = float(weights.get("highlight", 1.0))
    sh_w = float(weights.get("shadow", 1.0))
    mid_w = float(weights.get("midtone", 1.0))

    n = len(images)
    if group_size is None:
        group_size = infer_bracket_group_size(paths, images=images)
    group_size = max(2, int(group_size))
    if n % group_size:
        return StitchResult(
            success=False,
            error_message=(
                f"{n} photos do not divide into brackets of {group_size}. "
                "Set the exposures-per-panel to match how the set was shot, or "
                "select a complete set of panels."
            ),
            rejected_paths=list(paths),
        )
    n_panels = n // group_size
    logger.info("Panorama HDR: %d frames as %d panels x %d exposures",
                n, n_panels, group_size)

    work: List[Optional[np.ndarray]] = list(images)
    if consume:
        images.clear()
    panels = []
    panel_paths = []
    for panel_idx, i in enumerate(range(0, n, group_size)):
        if progress_callback:
            progress_callback(
                10 + int(35 * panel_idx / max(1, n_panels)),
                f"Fusing panel {panel_idx + 1}/{n_panels}…",
            )
        chunk = [im for im in work[i:i + group_size] if im is not None]
        # Drop our references to this bracket slice immediately after copying
        # into `chunk` so fused panels don't sit alongside all raw brackets.
        for j in range(i, min(n, i + group_size)):
            work[j] = None
        chunk_paths = paths[i:i + group_size]
        chunk_weights = (
            list(image_weights[i:i + group_size])
            if image_weights and len(image_weights) == n
            else None
        )
        if len(chunk) < 2:
            panels.append(chunk[0])
            panel_paths.append(chunk_paths[0])
            continue
        if align:
            chunk, _ok = align_hdr_images(chunk, consume=True, keep=keep)
        hdr_panel = merge_hdr_exposure_fusion(
            chunk,
            highlight_weight=hl_w,
            shadow_weight=sh_w,
            midtone_weight=mid_w,
            image_weights=chunk_weights,
            deghost=deghost,
            consume=True,
            keep=keep,
            max_workers=max_workers,
        )
        del chunk
        panels.append(keep(hdr_panel) if keep else hdr_panel)
        del hdr_panel
        panel_paths.append(chunk_paths[0])

    if len({p.shape[:2] for p in panels}) > 1:
        min_h = min(p.shape[0] for p in panels)
        min_w = min(p.shape[1] for p in panels)
        panels = [p[:min_h, :min_w] for p in panels]

    panels = _harmonize_panel_exposures(panels)

    if progress_callback:
        progress_callback(50, "Stitching HDR panels into panorama…")

    return stitch_panorama(
        panels,
        paths=panel_paths,
        auto_crop=auto_crop,
        projection=projection,
        progress_callback=progress_callback,
        consume=True,
    )
