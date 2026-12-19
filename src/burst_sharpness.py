"""Auto-rank burst frames by local sharpness (AF subject box or center ROI).

Uses the hybrid Rust Tenengrad (Sobel energy) kernel (~2.9ms per 1.5MP frame)
with an OpenCV fallback so burst stacks can automatically surface the sharpest
keeper as cover or show sharpness scores in Compare mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SharpnessRankEntry:
    path: str
    score: float
    roi_source: str  # "eyes" | "eyes_blink" | "af_box" | "center"
    face_count: int = 0
    blink_count: int = 0
    has_blink: bool = False
    eyes_sharpness: float = 0.0


def _roi_from_af_boxes(
    h: int,
    w: int,
    af_boxes: Optional[Sequence[Tuple[float, float, float, float]]],
) -> Tuple[Tuple[int, int, int, int], str]:
    """Convert normalized (cx, cy, bw, bh) AF boxes into a pixel ROI (y0, x0, y1, x1)."""
    if af_boxes:
        try:
            cx, cy, bw, bh = af_boxes[0]
            # Expand tight AF points slightly so surrounding eye/edge texture is captured.
            bw = max(float(bw), 0.12)
            bh = max(float(bh), 0.12)
            x0 = max(1, int(round((float(cx) - bw * 0.5) * w)))
            x1 = min(w - 1, int(round((float(cx) + bw * 0.5) * w)))
            y0 = max(1, int(round((float(cy) - bh * 0.5) * h)))
            y1 = min(h - 1, int(round((float(cy) + bh * 0.5) * h)))
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                return (y0, x0, y1, x1), "af_box"
        except Exception:
            pass
    # Center 50% ROI fallback.
    y0 = max(1, h // 4)
    y1 = min(h - 1, (3 * h) // 4)
    x0 = max(1, w // 4)
    x1 = min(w - 1, (3 * w) // 4)
    return (y0, x0, y1, x1), "center"


def score_image_sharpness(
    rgb: np.ndarray,
    *,
    af_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    max_edge: int = 1024,
) -> Tuple[float, str]:
    """Return ``(sharpness_score, roi_source)`` for an RGB uint8 image."""
    if rgb is None or getattr(rgb, "ndim", 0) != 3 or rgb.shape[2] < 3:
        return 0.0, "center"
    src = rgb[:, :, :3]
    if src.dtype != np.uint8:
        src = np.clip(src, 0, 255).astype(np.uint8)
    h, w = src.shape[:2]
    if h < 8 or w < 8:
        return 0.0, "center"

    if max_edge > 0 and max(h, w) > max_edge:
        import cv2

        scale = float(max_edge) / float(max(h, w))
        nw = max(8, int(round(w * scale)))
        nh = max(8, int(round(h * scale)))
        src = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)
        h, w = src.shape[:2]

    roi, roi_source = _roi_from_af_boxes(h, w, af_boxes)

    # Fast path: hybrid Rust Tenengrad kernel (~2.9ms).
    try:
        from rawviewer_core_bridge import rust_sharpness_score_u8

        val = rust_sharpness_score_u8(src, roi=roi)
        if val is not None:
            return float(val), roi_source
    except Exception:
        pass

    # OpenCV fallback.
    import cv2

    y0, x0, y1, x1 = roi
    crop = np.ascontiguousarray(src[y0:y1, x0:x1])
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    score = float(np.mean(gx * gx + gy * gy))
    return score, roi_source


def rank_burst_by_sharpness(
    file_paths: Sequence[str],
    image_loader: Callable[[str], Optional[np.ndarray]],
    *,
    af_boxes_provider: Optional[
        Callable[[str], Optional[Sequence[Tuple[float, float, float, float]]]]
    ] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    detect_blinks: bool = True,
) -> List[SharpnessRankEntry]:
    """Score and sort ``file_paths`` sharpest-first, preferring open eyes over blinks."""
    ranked: List[SharpnessRankEntry] = []
    for path in file_paths:
        if cancel_check is not None and cancel_check():
            break
        try:
            rgb = image_loader(path)
            if rgb is None:
                ranked.append(SharpnessRankEntry(path=path, score=0.0, roi_source="center"))
                continue
            boxes = af_boxes_provider(path) if af_boxes_provider is not None else None
            sc, src_kind = score_image_sharpness(rgb, af_boxes=boxes)

            face_count = 0
            blink_count = 0
            has_blink = False
            eyes_sharp = 0.0
            if detect_blinks:
                try:
                    from face_analysis import analyze_faces_and_blinks

                    fsum = analyze_faces_and_blinks(rgb)
                    face_count = int(fsum.face_count)
                    blink_count = int(fsum.blink_count)
                    has_blink = bool(fsum.has_blink)
                    eyes_sharp = float(fsum.max_eyes_sharpness)
                    if face_count > 0 and eyes_sharp > 0.0:
                        # Blend eye sharpness heavily so sharp eyes win over sharp background.
                        sc = 0.70 * eyes_sharp + 0.30 * sc
                        src_kind = "eyes_blink" if has_blink else "eyes"
                except Exception:
                    pass

            ranked.append(
                SharpnessRankEntry(
                    path=path,
                    score=sc,
                    roi_source=src_kind,
                    face_count=face_count,
                    blink_count=blink_count,
                    has_blink=has_blink,
                    eyes_sharpness=eyes_sharp,
                )
            )
        except Exception as exc:
            logger.debug("[BURST_SHARP] Failed scoring %s: %s", path, exc)
            ranked.append(SharpnessRankEntry(path=path, score=0.0, roi_source="center"))

    # In portrait bursts with both open-eye and blinked frames, always prefer open eyes first.
    ranked.sort(key=lambda e: (0 if e.has_blink else 1, e.score), reverse=True)
    return ranked


def pick_sharpest_burst_cover(
    file_paths: Sequence[str],
    image_loader: Callable[[str], Optional[np.ndarray]],
    *,
    af_boxes_provider: Optional[
        Callable[[str], Optional[Sequence[Tuple[float, float, float, float]]]]
    ] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Tuple[Optional[str], Dict[str, float]]:
    """Return ``(best_path, {path: score})`` for a burst group."""
    ranked = rank_burst_by_sharpness(
        file_paths,
        image_loader,
        af_boxes_provider=af_boxes_provider,
        cancel_check=cancel_check,
    )
    scores = {e.path: e.score for e in ranked}
    best = ranked[0].path if ranked else None
    return best, scores
