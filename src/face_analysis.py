"""Face landmark analysis, Blink / Eyes-Closed detection, Eye sharpness, and
Lightroom-style Face / Portrait sub-mask generation.

Backends:
1. macOS Apple Vision ``VNDetectFaceLandmarksRequest`` (0 MB, Neural Engine,
   76-point dense facial contours: faceContour, leftEye, rightEye, pupils,
   eyebrows, outerLips, innerLips, nose).
2. Cross-platform OpenCV YuNet (5 keypoints) + Haar fallback (0 extra deps)
   with anatomically anchored facial polygons and eye-openness heuristic.

Used by:
- Masks tab -> Create new mask -> Face / Portrait (Full Face, Face Skin,
  Eyes, Eyebrows, Lips, Teeth) for all people or selected individual faces.
- Burst ranking (``burst_sharpness.py``): prefers sharp open eyes and
  penalizes blinked frames automatically.
- Gallery / Compare / Search: ``has:blink`` / ``no:blink`` search filters and
  live face/blink status indicators during culling.
"""

from __future__ import annotations

import io
import logging
import math
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Eye Aspect Ratio (height / width of eye contour).
# Open human eyes typically measure 0.23 - 0.38; closed/blinking eyes fall below ~0.165.
DEFAULT_BLINK_EAR_THRESHOLD = 0.168
# Below this the outline alone is enough, when nothing else can judge the eye.
CLEARLY_SHUT_EAR = 0.12

# Raise when blink results change: stored blinks from older versions are then
# checked again by the next folder scan (semantic_search.scan_folder_blinks).
BLINK_DETECTOR_VERSION = 2

FACE_MASK_PARTS: Tuple[Tuple[str, str, str], ...] = (
    ("face_skin", "Face Skin", "Face area excluding eyes, eyebrows, and lips — ideal for skin tone & softening."),
    ("eyes", "Eyes", "Left and right eyes — ideal for subtle brightening and sharpening."),
    ("eyebrows", "Eyebrows", "Left and right eyebrows — ideal for darkening or adding definition."),
    ("lips", "Lips", "Lips region — ideal for color, contrast, or saturation tweaks."),
    ("teeth", "Teeth", "Inner mouth / teeth highlights — ideal for subtle whitening."),
    ("full_face", "Full Face", "Complete face oval including forehead — ideal for lifting face exposure."),
)

# Offered only for photos in which the camera stored a hair cut-out.
HAIR_MASK_PART: Tuple[str, str, str] = (
    "hair", "Hair", "Hair as the phone cut it out — ideal for shine, color, or lifting shadows.",
)

# Subtle, tasteful optional starter adjustments (applied only when user opts in).
FACE_PART_STARTER_ADJUSTMENTS: Dict[str, Dict[str, float]] = {
    # Mask-pipeline keys (raw_mask_layers): "Clarity2012" / "Contrast2012",
    # not the slider labels -- unknown keys are silently ignored.
    "face_skin": {"Clarity2012": -18.0},
    "eyes": {"Exposure2012": 0.25, "Clarity2012": 18.0, "Sharpness": 20.0},
    "eyebrows": {"Contrast2012": 15.0, "Clarity2012": 15.0},
    "lips": {"Saturation": 14.0},
    "teeth": {"Exposure2012": 0.20, "Saturation": -28.0},
    "hair": {"Shadows2012": 15.0, "Clarity2012": 10.0},
    "full_face": {"Exposure2012": 0.20},
}


@dataclass
class FaceAnalysis:
    """Single detected face with normalized [0, 1] top-left coords & blink metrics."""

    index: int  # 1-based display index
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) normalized top-left [0, 1]
    confidence: float = 1.0
    left_eye_ear: Optional[float] = None
    right_eye_ear: Optional[float] = None
    min_ear: Optional[float] = None
    is_blinking: bool = False
    eyes_sharpness: float = 0.0
    regions: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)
    backend: str = "apple_vision"


@dataclass
class PhotoFaceSummary:
    """Aggregated face & blink report for a single photo."""

    face_count: int = 0
    blink_count: int = 0
    open_eye_count: int = 0
    min_ear: Optional[float] = None
    max_eyes_sharpness: float = 0.0
    faces: List[FaceAnalysis] = field(default_factory=list)

    @property
    def has_blink(self) -> bool:
        return self.blink_count > 0

    def status_label(self) -> str:
        if self.face_count <= 0:
            return ""
        f_txt = f"{self.face_count} face{'s' if self.face_count != 1 else ''}"
        if self.blink_count > 0:
            return f"{f_txt} · {self.blink_count} blink{'s' if self.blink_count != 1 else ''}"
        return f"{f_txt} · eyes open"


# ---------------------------------------------------------------------------
# Rotation-invariant Eye Aspect Ratio (EAR) & Eye Sharpness
# ---------------------------------------------------------------------------


def compute_eye_aspect_ratio(
    eye_pts: Sequence[Tuple[float, float]],
    img_w: float = 1.0,
    img_h: float = 1.0,
) -> Optional[float]:
    """Compute rotation-invariant Eye Aspect Ratio (vertical span / horizontal span).

    Points are normalized ``(x, y)`` in ``[0, 1]``; scaling by ``(img_w, img_h)``
    preserves true geometric aspect ratio on non-square photos.
    """
    if not eye_pts or len(eye_pts) < 4:
        return None
    pts = np.asarray(
        [(float(x) * img_w, float(y) * img_h) for x, y in eye_pts],
        dtype=np.float64,
    )
    # Find the two farthest points — the inner and outer eye corners.
    diff = pts[:, None, :] - pts[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    flat_idx = int(np.argmax(dist_sq))
    i0, i1 = divmod(flat_idx, len(pts))
    width = float(math.sqrt(max(0.0, float(dist_sq[i0, i1]))))
    if width < 1e-5:
        return None

    axis = (pts[i1] - pts[i0]) / width
    perp = np.array([-axis[1], axis[0]], dtype=np.float64)
    rel = pts - pts[i0]
    proj_x = rel @ axis  # 0..width along eye axis
    proj_y = rel @ perp  # perpendicular distance from eye midline

    # Restrict height measurement to central 70% of the eye width so corner
    # tapering doesn't dilute vertical openness.
    mid_mask = (proj_x >= width * 0.15) & (proj_x <= width * 0.85)
    if int(np.count_nonzero(mid_mask)) >= 2:
        height = float(np.max(proj_y[mid_mask]) - np.min(proj_y[mid_mask]))
    else:
        height = float(np.max(proj_y) - np.min(proj_y))
    return max(0.0, height / width)


def _score_eyes_sharpness(
    rgb_u8: np.ndarray,
    left_eye: Sequence[Tuple[float, float]],
    right_eye: Sequence[Tuple[float, float]],
    bbox: Tuple[float, float, float, float],
) -> float:
    """Measure local Tenengrad sharpness on the eye ROIs (or upper-face fallback)."""
    h, w = rgb_u8.shape[:2]
    rois: List[Tuple[int, int, int, int]] = []
    for pts in (left_eye, right_eye):
        if pts and len(pts) >= 2:
            xs = [p[0] * w for p in pts]
            ys = [p[1] * h for p in pts]
            ew = max(8.0, max(xs) - min(xs))
            eh = max(8.0, max(ys) - min(ys))
            pad_x = ew * 0.35
            pad_y = max(eh * 0.6, ew * 0.35)
            x0 = max(0, int(math.floor(min(xs) - pad_x)))
            x1 = min(w, int(math.ceil(max(xs) + pad_x)))
            y0 = max(0, int(math.floor(min(ys) - pad_y)))
            y1 = min(h, int(math.ceil(max(ys) + pad_y)))
            if x1 - x0 >= 6 and y1 - y0 >= 6:
                rois.append((y0, x0, y1, x1))
    if not rois:
        bx, by, bw, bh = bbox
        x0 = max(0, int(round((bx + bw * 0.12) * w)))
        x1 = min(w, int(round((bx + bw * 0.88) * w)))
        y0 = max(0, int(round((by + bh * 0.20) * h)))
        y1 = min(h, int(round((by + bh * 0.52) * h)))
        if x1 - x0 >= 6 and y1 - y0 >= 6:
            rois.append((y0, x0, y1, x1))

    scores: List[float] = []
    for y0, x0, y1, x1 in rois:
        crop = rgb_u8[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
        scores.append(float(np.mean(gx * gx + gy * gy)))
    return max(scores) if scores else 0.0


def _classify_blink(
    left_ear: Optional[float],
    right_ear: Optional[float],
    threshold: float = DEFAULT_BLINK_EAR_THRESHOLD,
) -> Tuple[Optional[float], bool]:
    ears = [e for e in (left_ear, right_ear) if e is not None]
    if not ears:
        return None, False
    min_ear = float(min(ears))
    avg_ear = float(sum(ears) / len(ears))
    # Flag blink if either eye is clearly shut, or both eyes are nearly shut.
    is_blink = (min_ear < float(threshold)) or (
        len(ears) == 2 and avg_ear < float(threshold) + 0.015
    )
    return min_ear, bool(is_blink)


# ---------------------------------------------------------------------------
# Backend 1: macOS Apple Vision VNDetectFaceLandmarksRequest (0 MB)
# ---------------------------------------------------------------------------

_VISION_LOCK = threading.Lock()
_VISION_READY: Optional[bool] = None


def apple_vision_landmarks_available() -> bool:
    global _VISION_READY
    if _VISION_READY is not None:
        return _VISION_READY
    with _VISION_LOCK:
        if _VISION_READY is not None:
            return _VISION_READY
        if sys.platform != "darwin":
            _VISION_READY = False
            return False
        if os.environ.get("RAWVIEWER_DISABLE_APPLE_VISION", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            _VISION_READY = False
            return False
        try:
            import Vision  # noqa: F401
            from Foundation import NSData  # noqa: F401

            _VISION_READY = hasattr(Vision, "VNDetectFaceLandmarksRequest")
        except Exception:
            _VISION_READY = False
        return _VISION_READY


def _extract_vision_region_points(
    region,
    bx: float,
    by: float,
    bw: float,
    bh: float,
) -> List[Tuple[float, float]]:
    """Convert Vision face-local bottom-left landmark points -> image top-left [0, 1]."""
    if region is None:
        return []
    try:
        n = int(region.pointCount())
    except Exception:
        return []
    if n <= 0:
        return []
    pts: List[Tuple[float, float]] = []
    # Prefer normalizedPoints() sequence; fall back to pointAtIndex_ if needed.
    raw_seq = None
    try:
        raw_seq = region.normalizedPoints()
    except Exception:
        raw_seq = None

    for i in range(n):
        pt = None
        if raw_seq is not None:
            try:
                pt = raw_seq[i]
            except Exception:
                pt = None
        if pt is None:
            try:
                pt = region.pointAtIndex_(i)
            except Exception:
                continue
        px = float(pt.x)
        py = float(pt.y)
        img_x = max(0.0, min(1.0, bx + px * bw))
        img_y = max(0.0, min(1.0, 1.0 - (by + py * bh)))
        pts.append((img_x, img_y))
    return pts


_EYE_DETECTOR = None
_EYE_DETECTOR_LOCK = threading.Lock()


def _eyes_closed_second_opinion(
    rgb_u8: np.ndarray, bbox: Tuple[float, float, float, float]
) -> Optional[bool]:
    """Core Image's own closed-eye check for one face; None when it can't tell.

    Outline height alone can't separate a shut eye from a narrowed one (a smile,
    bright light), so a suspected blink is only believed when this agrees. About
    0.3 s a face, which is why it runs on suspects only.
    """
    global _EYE_DETECTOR
    try:
        import objc
        import Quartz
        from Foundation import NSData

        h, w = rgb_u8.shape[:2]
        bx, by, bw, bh = bbox
        pad = 0.35
        x0, x1 = int(max(0.0, bx - pad * bw) * w), int(math.ceil(min(1.0, bx + bw * (1 + pad)) * w))
        y0, y1 = int(max(0.0, by - pad * bh) * h), int(math.ceil(min(1.0, by + bh * (1 + pad)) * h))
        crop = rgb_u8[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 8:
            return None
        scale = 600.0 / max(crop.shape[:2])  # small faces are missed at their own size
        crop = cv2.resize(crop, None, fx=scale, fy=scale)
        ok, png = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        if not ok:
            return None
        data = png.tobytes()
        with _EYE_DETECTOR_LOCK, objc.autorelease_pool():
            if _EYE_DETECTOR is None:
                _EYE_DETECTOR = Quartz.CIDetector.detectorOfType_context_options_(
                    "CIDetectorTypeFace", None, {"CIDetectorAccuracy": "CIDetectorAccuracyHigh"}
                )
            image = Quartz.CIImage.imageWithData_(NSData.dataWithBytes_length_(data, len(data)))
            found = _EYE_DETECTOR.featuresInImage_options_(image, {"CIDetectorEyeBlink": True})
            if not found:
                return None
            # The crop may catch a neighbour: ours is the biggest.
            face = max(found, key=lambda f: f.bounds().size.width)
            return bool(face.leftEyeClosed() or face.rightEyeClosed())
    except Exception as exc:
        logger.debug("[FACE] Eye check failed: %s", exc)
        return None


def _confirm_blink(min_ear: Optional[float], suspected: bool, second: Optional[bool]) -> bool:
    """Final verdict from the outline and the second opinion (None: it found no face)."""
    if not suspected or second is not None:
        return bool(suspected and second)
    return min_ear is not None and min_ear < CLEARLY_SHUT_EAR


def _detect_with_apple_vision(
    rgb_u8: np.ndarray,
    *,
    blink_threshold: float = DEFAULT_BLINK_EAR_THRESHOLD,
) -> Optional[List[FaceAnalysis]]:
    if not apple_vision_landmarks_available():
        return None
    try:
        import objc
        import Vision
        from Foundation import NSData
        from PIL import Image

        h, w = rgb_u8.shape[:2]
        work = rgb_u8
        max_edge = 1600
        if max(h, w) > max_edge:
            scale = float(max_edge) / float(max(h, w))
            nw = max(16, int(round(w * scale)))
            nh = max(16, int(round(h * scale)))
            work = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)

        buf = io.BytesIO()
        Image.fromarray(work, mode="RGB").save(buf, format="JPEG", quality=92)
        jpg_bytes = buf.getvalue()

        results: List[FaceAnalysis] = []
        with objc.autorelease_pool():
            ns_data = NSData.dataWithBytes_length_(jpg_bytes, len(jpg_bytes))
            req = Vision.VNDetectFaceLandmarksRequest.alloc().init()
            handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
                ns_data, None
            )
            ok, _err = handler.performRequests_error_([req], None)
            if not ok:
                return None
            obs_list = req.results() or []

            region_attrs = (
                ("face_contour", "faceContour"),
                ("left_eye", "leftEye"),
                ("right_eye", "rightEye"),
                ("left_eyebrow", "leftEyebrow"),
                ("right_eyebrow", "rightEyebrow"),
                ("outer_lips", "outerLips"),
                ("inner_lips", "innerLips"),
                ("nose", "nose"),
                ("left_pupil", "leftPupil"),
                ("right_pupil", "rightPupil"),
            )

            for obs in obs_list:
                bb = obs.boundingBox()
                bx = float(bb.origin.x)
                by = float(bb.origin.y)
                bw = float(bb.size.width)
                bh = float(bb.size.height)
                if bw <= 0.005 or bh <= 0.005:
                    continue
                top_bbox = (
                    max(0.0, min(1.0, bx)),
                    max(0.0, min(1.0, 1.0 - by - bh)),
                    max(0.0, min(1.0, bw)),
                    max(0.0, min(1.0, bh)),
                )
                conf = float(obs.confidence()) if hasattr(obs, "confidence") else 1.0
                lm = obs.landmarks()
                regions: Dict[str, List[Tuple[float, float]]] = {}
                if lm is not None:
                    for key, attr in region_attrs:
                        fn = getattr(lm, attr, None)
                        reg = fn() if callable(fn) else None
                        pts = _extract_vision_region_points(reg, bx, by, bw, bh)
                        if pts:
                            regions[key] = pts

                le_ear = compute_eye_aspect_ratio(
                    regions.get("left_eye", ()), float(w), float(h)
                )
                re_ear = compute_eye_aspect_ratio(
                    regions.get("right_eye", ()), float(w), float(h)
                )
                min_ear, is_blink = _classify_blink(le_ear, re_ear, blink_threshold)
                if is_blink:
                    is_blink = _confirm_blink(
                        min_ear, True, _eyes_closed_second_opinion(rgb_u8, top_bbox)
                    )
                eye_sharp = _score_eyes_sharpness(
                    rgb_u8,
                    regions.get("left_eye", ()),
                    regions.get("right_eye", ()),
                    top_bbox,
                )
                results.append(
                    FaceAnalysis(
                        index=0,
                        bbox=top_bbox,
                        confidence=conf,
                        left_eye_ear=le_ear,
                        right_eye_ear=re_ear,
                        min_ear=min_ear,
                        is_blinking=is_blink,
                        eyes_sharpness=eye_sharp,
                        regions=regions,
                        backend="apple_vision",
                    )
                )

        # Sort largest/most prominent faces first (deterministic UX in multi-face picker).
        results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        for i, f in enumerate(results, 1):
            f.index = i
        return results
    except Exception as exc:
        logger.debug("[FACE] Apple Vision landmarks failed: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Backend 2: Cross-platform YuNet / Haar geometric + eye-openness fallback
# ---------------------------------------------------------------------------


def _ellipse_points(
    cx: float, cy: float, rx: float, ry: float, n: int = 16
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(n):
        ang = (2.0 * math.pi * i) / n
        pts.append(
            (
                max(0.0, min(1.0, cx + math.cos(ang) * rx)),
                max(0.0, min(1.0, cy + math.sin(ang) * ry)),
            )
        )
    return pts


def _estimate_eye_ear_from_patch(
    rgb_u8: np.ndarray, cx: float, cy: float, ew: float, eh: float
) -> Optional[float]:
    """Estimate eye openness from an eye crop when dense landmarks are unavailable.

    Open eyes exhibit strong vertical intensity contrast (dark iris/pupil flanked
    by brighter sclera) and stronger vertical edges than a smooth closed eyelid.
    """
    h, w = rgb_u8.shape[:2]
    x0 = max(0, int(round((cx - ew * 0.5) * w)))
    x1 = min(w, int(round((cx + ew * 0.5) * w)))
    y0 = max(0, int(round((cy - eh * 0.5) * h)))
    y1 = min(h, int(round((cy + eh * 0.5) * h)))
    if x1 - x0 < 8 or y1 - y0 < 6:
        return None
    crop = rgb_u8[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Horizontal profile across central band: open eyes show a bright-dark-bright dip
    ch = gray.shape[0]
    band = gray[ch // 4 : max(ch // 4 + 1, (3 * ch) // 4), :]
    contrast = float(np.percentile(band, 90) - np.percentile(band, 10))
    # Map contrast heuristic to EAR-compatible scale (~0.10 closed, ~0.28 open)
    return float(max(0.08, min(0.36, 0.08 + contrast * 0.55)))


def _detect_with_opencv_fallback(
    rgb_u8: np.ndarray,
    *,
    blink_threshold: float = DEFAULT_BLINK_EAR_THRESHOLD,
) -> List[FaceAnalysis]:
    h, w = rgb_u8.shape[:2]
    raw_faces: List[Tuple[Tuple[float, float, float, float], float, Optional[dict], str]] = []

    # 1. Try YuNet (returns exact 5 keypoints: left_eye, right_eye, nose, mouth_l, mouth_r)
    try:
        from semantic_search import _yunet_model_path

        model_path = _yunet_model_path()
        if model_path and os.path.isfile(model_path) and hasattr(cv2, "FaceDetectorYN"):
            scale = min(1.0, 640.0 / float(max(h, w)))
            sw = max(32, int(round(w * scale)))
            sh = max(32, int(round(h * scale)))
            small_bgr = cv2.cvtColor(
                cv2.resize(rgb_u8, (sw, sh), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2BGR,
            )
            from common_image_loader import cv2_onnx_model

            det = cv2_onnx_model(cv2.FaceDetectorYN, model_path, (sw, sh), 0.72, 0.3, 50)
            _, faces = det.detect(small_bgr)
            if faces is not None:
                for row in faces:
                    fx, fy, fw, fh = (
                        float(row[0]) / sw,
                        float(row[1]) / sh,
                        float(row[2]) / sw,
                        float(row[3]) / sh,
                    )
                    if fw <= 0.01 or fh <= 0.01:
                        continue
                    kps = {
                        "re": (float(row[4]) / sw, float(row[5]) / sh),
                        "le": (float(row[6]) / sw, float(row[7]) / sh),
                        "nose": (float(row[8]) / sw, float(row[9]) / sh),
                        "rm": (float(row[10]) / sw, float(row[11]) / sh),
                        "lm": (float(row[12]) / sw, float(row[13]) / sh),
                    }
                    conf = float(row[14]) if len(row) > 14 else 0.9
                    raw_faces.append(
                        ((max(0.0, fx), max(0.0, fy), min(1.0, fw), min(1.0, fh)), conf, kps, "yunet_geom")
                    )
    except Exception:
        pass

    # 2. Haar cascade fallback (0 MB, always bundled in OpenCV)
    if not raw_faces:
        try:
            from people_clustering import _detect_faces_haar

            bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
            for bbox, conf in _detect_faces_haar(bgr):
                raw_faces.append((bbox, float(conf), None, "haar_geom"))
        except Exception:
            pass

    results: List[FaceAnalysis] = []
    for bbox, conf, kps, backend in raw_faces:
        bx, by, bw, bh = bbox
        if kps is not None:
            le_c = kps["le"]
            re_c = kps["re"]
            mouth_cx = 0.5 * (kps["lm"][0] + kps["rm"][0])
            mouth_cy = 0.5 * (kps["lm"][1] + kps["rm"][1])
            mouth_rx = max(bw * 0.16, 0.55 * abs(kps["lm"][0] - kps["rm"][0]))
            eye_rx = max(bw * 0.10, 0.22 * abs(le_c[0] - re_c[0]))
            eye_ry = eye_rx * 0.45 * (w / max(1.0, float(h)))
        else:
            re_c = (bx + bw * 0.33, by + bh * 0.38)
            le_c = (bx + bw * 0.67, by + bh * 0.38)
            mouth_cx = bx + bw * 0.50
            mouth_cy = by + bh * 0.74
            mouth_rx = bw * 0.20
            eye_rx = bw * 0.11
            eye_ry = bh * 0.055

        regions: Dict[str, List[Tuple[float, float]]] = {
            "face_contour": _ellipse_points(bx + bw * 0.5, by + bh * 0.52, bw * 0.46, bh * 0.52, 24),
            "left_eye": _ellipse_points(le_c[0], le_c[1], eye_rx, eye_ry, 12),
            "right_eye": _ellipse_points(re_c[0], re_c[1], eye_rx, eye_ry, 12),
            "left_eyebrow": _ellipse_points(le_c[0], le_c[1] - bh * 0.09, eye_rx * 1.25, bh * 0.032, 10),
            "right_eyebrow": _ellipse_points(re_c[0], re_c[1] - bh * 0.09, eye_rx * 1.25, bh * 0.032, 10),
            "outer_lips": _ellipse_points(mouth_cx, mouth_cy, mouth_rx, bh * 0.075, 14),
            "inner_lips": _ellipse_points(mouth_cx, mouth_cy, mouth_rx * 0.70, bh * 0.032, 10),
        }

        le_ear = _estimate_eye_ear_from_patch(rgb_u8, le_c[0], le_c[1], eye_rx * 2.2, eye_ry * 3.0)
        re_ear = _estimate_eye_ear_from_patch(rgb_u8, re_c[0], re_c[1], eye_rx * 2.2, eye_ry * 3.0)
        min_ear, is_blink = _classify_blink(le_ear, re_ear, blink_threshold)
        eye_sharp = _score_eyes_sharpness(
            rgb_u8, regions["left_eye"], regions["right_eye"], bbox
        )
        results.append(
            FaceAnalysis(
                index=0,
                bbox=bbox,
                confidence=conf,
                left_eye_ear=le_ear,
                right_eye_ear=re_ear,
                min_ear=min_ear,
                is_blinking=is_blink,
                eyes_sharpness=eye_sharp,
                regions=regions,
                backend=backend,
            )
        )

    results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
    for i, f in enumerate(results, 1):
        f.index = i
    return results


# ---------------------------------------------------------------------------
# Public Analysis Entry Points
# ---------------------------------------------------------------------------


def _ensure_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        mx = float(np.max(arr)) if arr.size else 1.0
        if mx <= 1.5:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def analyze_faces_and_blinks(
    rgb: np.ndarray,
    *,
    blink_threshold: float = DEFAULT_BLINK_EAR_THRESHOLD,
) -> PhotoFaceSummary:
    """Detect faces, 76-pt landmarks (macOS Vision), blink state, and eye sharpness."""
    if rgb is None or getattr(rgb, "size", 0) == 0:
        return PhotoFaceSummary()
    rgb_u8 = _ensure_rgb_u8(rgb)

    faces = _detect_with_apple_vision(rgb_u8, blink_threshold=blink_threshold)
    if faces is None:
        faces = _detect_with_opencv_fallback(rgb_u8, blink_threshold=blink_threshold)

    if not faces:
        return PhotoFaceSummary()

    blink_count = sum(1 for f in faces if f.is_blinking)
    open_count = sum(1 for f in faces if not f.is_blinking)
    ears = [f.min_ear for f in faces if f.min_ear is not None]
    min_ear = float(min(ears)) if ears else None
    max_sharp = max((float(f.eyes_sharpness) for f in faces), default=0.0)
    return PhotoFaceSummary(
        face_count=len(faces),
        blink_count=blink_count,
        open_eye_count=open_count,
        min_ear=min_ear,
        max_eyes_sharpness=max_sharp,
        faces=faces,
    )


def analyze_file_faces(
    file_path: str,
    *,
    max_size: int = 1024,
    blink_threshold: float = DEFAULT_BLINK_EAR_THRESHOLD,
) -> PhotoFaceSummary:
    """Load a photo/RAW fast preview and run face + blink analysis."""
    rgb: Optional[np.ndarray] = None
    try:
        from semantic_search import _load_index_source_image

        im = _load_index_source_image(file_path, max_size=max_size)
        if im is not None:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        rgb = None
    if rgb is None:
        try:
            from PIL import Image

            with Image.open(file_path) as im:
                im = im.convert("RGB")
                if max(im.size) > max_size:
                    im.thumbnail((max_size, max_size))
                rgb = np.asarray(im, dtype=np.uint8)
        except Exception:
            return PhotoFaceSummary()
    return analyze_faces_and_blinks(rgb, blink_threshold=blink_threshold)


# ---------------------------------------------------------------------------
# Lightroom-Style Portrait Sub-Mask Rasterizer
# ---------------------------------------------------------------------------


def _poly_px(
    pts: Sequence[Tuple[float, float]], w: int, h: int
) -> Optional[np.ndarray]:
    if not pts or len(pts) < 3:
        return None
    arr = np.array(
        [[int(round(x * (w - 1))), int(round(y * (h - 1)))] for x, y in pts],
        dtype=np.int32,
    )
    return arr.reshape((-1, 1, 2))


def _build_full_face_polygon(face: FaceAnalysis, w: int, h: int) -> Optional[np.ndarray]:
    """Close Vision's U-shaped jawline contour with an anatomical forehead dome."""
    contour = list(face.regions.get("face_contour") or [])
    bx, by, bw, bh = face.bbox
    if len(contour) < 5:
        pts = _ellipse_points(bx + bw * 0.5, by + bh * 0.50, bw * 0.45, bh * 0.50, 24)
        return _poly_px(pts, w, h)

    # Vision's faceContour goes from left temple -> chin -> right temple.
    # Synthesize a smooth forehead arch above the eyebrows connecting the ends.
    p_start = contour[0]
    p_end = contour[-1]
    forehead_y = max(0.0, by - bh * 0.06)
    brows = list(face.regions.get("left_eyebrow") or []) + list(
        face.regions.get("right_eyebrow") or []
    )
    if brows:
        brow_top = min(p[1] for p in brows)
        forehead_y = max(0.0, min(forehead_y, brow_top - bh * 0.22))

    # Build 7 arch points from p_end back to p_start over the forehead
    arch: List[Tuple[float, float]] = []
    for k in range(1, 7):
        t = k / 7.0
        ax = p_end[0] * (1.0 - t) + p_start[0] * t
        mid_y = p_end[1] * (1.0 - t) + p_start[1] * t
        lift = math.sin(math.pi * t)
        ay = mid_y * (1.0 - lift) + forehead_y * lift
        arch.append((max(0.0, min(1.0, ax)), max(0.0, min(1.0, ay))))

    full = contour + arch
    return _poly_px(full, w, h)


def _cutout_near_faces(
    cutout: np.ndarray,
    faces: Sequence[FaceAnalysis],
    selected: Sequence[FaceAnalysis],
    kind: str,
    w: int,
    h: int,
) -> Optional[np.ndarray]:
    """The part of a stored cut-out that belongs to the selected faces.

    None when it covers nothing there, so the caller falls back to landmarks.
    """
    if kind == "hair" and len(selected) == len(faces):
        return cutout if float(cutout.max()) > 0.3 else None

    # (left, top, right, bottom) reach around the face box, in box sizes. Skin
    # stays on the face: the cut-out also covers neck, arms and hands.
    left, top, right, bottom = {
        "face_skin": (0.12, 0.35, 0.12, 0.12),
        "teeth": (0.0, 0.0, 0.0, 0.1),
        "hair": (0.7, 0.9, 0.7, 1.6),
    }.get(kind, (0.1, 0.1, 0.1, 0.1))
    region = np.zeros((h, w), dtype=np.float32)
    size = 8.0
    for face in selected:
        x, y, fw, fh = face.bbox
        cv2.rectangle(
            region,
            (int((x - left * fw) * w), int((y - top * fh) * h)),
            (int((x + (1 + right) * fw) * w), int((y + (1 + bottom) * fh) * h)),
            1.0,
            -1,
        )
        size = max(size, min(fw * w, fh * h))
    soft = max(1.0, size * 0.04)
    out = cutout * cv2.GaussianBlur(region, (0, 0), soft)
    return out if float(out.max()) > 0.3 else None


def generate_face_part_mask(
    rgb: np.ndarray,
    faces: Sequence[FaceAnalysis],
    part: str,
    *,
    face_indices: Optional[Sequence[int]] = None,
    target_hw: Optional[Tuple[int, int]] = None,
    edge_snap: bool = True,
    stored: Optional[Dict[str, np.ndarray]] = None,
) -> Optional[np.ndarray]:
    """Generate a smooth float32 [0, 1] portrait mask for one anatomical region.

    ``part``: ``"face_skin" | "eyes" | "eyebrows" | "lips" | "teeth" | "full_face" | "hair"``.
    ``face_indices``: optional 1-based face indices to include (None = all detected faces).
    ``stored``: cut-outs from the photo file (``skin``, ``teeth``, ``hair``) at
    ``target_hw``. They follow the real outline, which the landmarks only sketch.
    """
    if not faces:
        return None
    rgb_u8 = _ensure_rgb_u8(rgb)
    src_h, src_w = rgb_u8.shape[:2]
    h, w = (int(target_hw[0]), int(target_hw[1])) if target_hw else (src_h, src_w)
    if h < 4 or w < 4:
        return None

    selected = (
        [f for f in faces if f.index in set(face_indices)]
        if face_indices is not None
        else list(faces)
    )
    if not selected:
        return None

    mask = np.zeros((h, w), dtype=np.float32)
    kind = (part or "face_skin").strip().lower()

    cutout = (stored or {}).get({"face_skin": "skin"}.get(kind, kind))
    if cutout is not None and cutout.shape == (h, w):
        out = _cutout_near_faces(cutout, faces, selected, kind, w, h)
        if out is not None:
            return out
    if kind == "hair":
        return None  # landmarks say nothing about hair

    for face in selected:
        f_px_w = max(8.0, face.bbox[2] * w)
        f_px_h = max(8.0, face.bbox[3] * h)
        scale_px = min(f_px_w, f_px_h)

        if kind == "full_face":
            poly = _build_full_face_polygon(face, w, h)
            if poly is not None:
                cv2.fillPoly(mask, [poly], 1.0)
        elif kind == "face_skin":
            poly = _build_full_face_polygon(face, w, h)
            if poly is not None:
                part_m = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(part_m, [poly], 1.0)
                # Cut out eyes, eyebrows, and outer lips so skin edits stay strictly on skin!
                cut = np.zeros((h, w), dtype=np.float32)
                for key in ("left_eye", "right_eye", "left_eyebrow", "right_eyebrow", "outer_lips"):
                    p = _poly_px(face.regions.get(key, ()), w, h)
                    if p is not None:
                        cv2.fillPoly(cut, [p], 1.0)
                # Slight dilation of eye/lip cutouts for clean transition
                k_dil = max(3, int(round(scale_px * 0.025)) | 1)
                if float(cut.max()) > 0:
                    cut = cv2.dilate(cut, np.ones((k_dil, k_dil), np.uint8))
                    part_m = np.clip(part_m - cut, 0.0, 1.0)
                np.maximum(mask, part_m, out=mask)
        elif kind == "eyes":
            for key in ("left_eye", "right_eye"):
                p = _poly_px(face.regions.get(key, ()), w, h)
                if p is not None:
                    cv2.fillPoly(mask, [p], 1.0)
        elif kind == "eyebrows":
            for key in ("left_eyebrow", "right_eyebrow"):
                p = _poly_px(face.regions.get(key, ()), w, h)
                if p is not None:
                    cv2.fillPoly(mask, [p], 1.0)
        elif kind == "lips":
            outer = _poly_px(face.regions.get("outer_lips", ()), w, h)
            if outer is not None:
                part_m = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(part_m, [outer], 1.0)
                inner = _poly_px(face.regions.get("inner_lips", ()), w, h)
                if inner is not None:
                    cv2.fillPoly(part_m, [inner], 0.0)
                np.maximum(mask, part_m, out=mask)
        elif kind == "teeth":
            inner = _poly_px(face.regions.get("inner_lips", ()), w, h)
            if inner is None:
                inner = _poly_px(face.regions.get("outer_lips", ()), w, h)
            if inner is not None:
                part_m = np.zeros((h, w), dtype=np.float32)
                cv2.fillPoly(part_m, [inner], 1.0)
                # Gate teeth region to brighter, lower-chroma pixels inside mouth opening
                ref_rgb = (
                    cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
                    if (src_h, src_w) != (h, w)
                    else rgb_u8
                )
                hsv = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2HSV)
                val_gate = np.clip((hsv[..., 2].astype(np.float32) - 85.0) / 80.0, 0.0, 1.0)
                sat_gate = np.clip((140.0 - hsv[..., 1].astype(np.float32)) / 80.0, 0.0, 1.0)
                gated = part_m * val_gate * sat_gate
                # Fall back to raw inner-lip mask if photo is dark/low-contrast
                if float(gated.max()) > 0.25:
                    part_m = gated
                np.maximum(mask, part_m, out=mask)

    if float(mask.max()) < 0.02:
        return None

    # Proportional feathering so mask edges blend naturally without harsh cutouts.
    avg_face = float(
        np.mean([min(f.bbox[2] * w, f.bbox[3] * h) for f in selected])
    )
    sigma_frac = {
        "full_face": 0.030,
        "face_skin": 0.022,
        "eyes": 0.010,
        "eyebrows": 0.012,
        "lips": 0.010,
        "teeth": 0.008,
    }.get(kind, 0.018)
    sigma = max(1.0, avg_face * sigma_frac)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Optional 0-MB Guided Filter edge-snap onto luminance edges (same pass as AI masks).
    if edge_snap and kind in ("face_skin", "full_face", "lips"):
        try:
            from raw_ai_masks import edge_snap_alpha

            ref = (
                cv2.resize(rgb_u8, (w, h), interpolation=cv2.INTER_AREA)
                if (src_h, src_w) != (h, w)
                else rgb_u8
            )
            snapped = edge_snap_alpha(mask, ref)
            if snapped is not None and float(snapped.max()) > 0.05:
                mask = np.clip(snapped, 0.0, 1.0).astype(np.float32)
        except Exception:
            pass

    return np.ascontiguousarray(np.clip(mask, 0.0, 1.0), dtype=np.float32)
