"""macOS Apple Vision foreground subject separation (0 MB, Neural Engine).

Uses ``VNGenerateForegroundInstanceMaskRequest`` (macOS 14 Sonoma+) via
dynamic ``NSBundle`` loading so zero extra Python packages or ONNX weight
downloads are needed on Apple Silicon Macs (~25-80 ms per frame vs ~7.6 s
for BiRefNet ONNX on CPU).

Supports both single combined subject mattes and multi-instance picking
(selecting the specific foreground subject under an AF point or listing all
detected instances individually).
"""

from __future__ import annotations

import ctypes
import io
import logging
import os
import sys
import threading
import warnings
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INITIALIZED = False
_AVAILABLE = False
_CV_LIB = None
_CF_LIB = None
_VN_REQ_CLS = None
_VN_HANDLER_CLS = None
_NS_DATA_CLS = None
_NS_INDEX_SET_CLS = None

# Vision runs internally at ~1024-1536 px; capping input long edge keeps JPEG
# encoding under ~5 ms even on 50 MP RAWs while preserving full Vision fidelity.
_VISION_MAX_INPUT_EDGE = 1600


def _ensure_loaded() -> bool:
    global _INITIALIZED, _AVAILABLE, _CV_LIB, _CF_LIB
    global _VN_REQ_CLS, _VN_HANDLER_CLS, _NS_DATA_CLS, _NS_INDEX_SET_CLS

    if _INITIALIZED:
        return _AVAILABLE
    with _INIT_LOCK:
        if _INITIALIZED:
            return _AVAILABLE
        _INITIALIZED = True
        if sys.platform != "darwin":
            _AVAILABLE = False
            return False
        try:
            import objc
            from Foundation import NSBundle, NSData, NSIndexSet

            for fw in (
                "/System/Library/Frameworks/Vision.framework",
                "/System/Library/Frameworks/CoreVideo.framework",
            ):
                bundle = NSBundle.bundleWithPath_(fw)
                if bundle is None or not bundle.load():
                    _AVAILABLE = False
                    return False

            req_cls = objc.lookUpClass("VNGenerateForegroundInstanceMaskRequest")
            handler_cls = objc.lookUpClass("VNImageRequestHandler")
            if req_cls is None or handler_cls is None:
                _AVAILABLE = False
                return False

            cv = ctypes.CDLL("/System/Library/Frameworks/CoreVideo.framework/CoreVideo")
            cv.CVPixelBufferLockBaseAddress.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            cv.CVPixelBufferUnlockBaseAddress.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
            cv.CVPixelBufferGetWidth.argtypes = [ctypes.c_void_p]
            cv.CVPixelBufferGetWidth.restype = ctypes.c_size_t
            cv.CVPixelBufferGetHeight.argtypes = [ctypes.c_void_p]
            cv.CVPixelBufferGetHeight.restype = ctypes.c_size_t
            cv.CVPixelBufferGetBytesPerRow.argtypes = [ctypes.c_void_p]
            cv.CVPixelBufferGetBytesPerRow.restype = ctypes.c_size_t
            cv.CVPixelBufferGetPixelFormatType.argtypes = [ctypes.c_void_p]
            cv.CVPixelBufferGetPixelFormatType.restype = ctypes.c_uint32
            cv.CVPixelBufferGetBaseAddress.argtypes = [ctypes.c_void_p]
            cv.CVPixelBufferGetBaseAddress.restype = ctypes.c_void_p

            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf.CFRelease.argtypes = [ctypes.c_void_p]

            _CV_LIB = cv
            _CF_LIB = cf
            _VN_REQ_CLS = req_cls
            _VN_HANDLER_CLS = handler_cls
            _NS_DATA_CLS = NSData
            _NS_INDEX_SET_CLS = NSIndexSet
            _AVAILABLE = True
            return True
        except Exception as exc:
            logger.debug("[VISION] Apple Vision foreground mask unavailable: %s", exc)
            _AVAILABLE = False
            return False


def is_available() -> bool:
    """True on macOS 14+ when VNGenerateForegroundInstanceMaskRequest is usable."""
    if os.environ.get("RAWVIEWER_DISABLE_APPLE_VISION", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    return _ensure_loaded()


def _rgb_to_jpeg_bytes(rgb: np.ndarray) -> Optional[bytes]:
    import cv2
    from PIL import Image

    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
        arr = (arr * 255.0 + 0.5).astype(np.uint8)

    h, w = arr.shape[:2]
    long_edge = max(h, w)
    if long_edge > _VISION_MAX_INPUT_EDGE:
        scale = float(_VISION_MAX_INPUT_EDGE) / float(long_edge)
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _pixel_buffer_to_alpha(pb_obj, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    """Copy a CVPixelBuffer (L00f float32 or L008 uint8) to a float32 [0, 1] array."""
    import cv2

    if pb_obj is None:
        return None
    ptr = getattr(pb_obj, "pointerAsInteger", None)
    if not ptr:
        try:
            import objc

            ptr = objc.pyobjc_id(pb_obj)
        except Exception:
            return None
    if not ptr:
        return None

    _CV_LIB.CVPixelBufferLockBaseAddress(ptr, 1)
    try:
        w = int(_CV_LIB.CVPixelBufferGetWidth(ptr))
        h = int(_CV_LIB.CVPixelBufferGetHeight(ptr))
        bpr = int(_CV_LIB.CVPixelBufferGetBytesPerRow(ptr))
        fmt = int(_CV_LIB.CVPixelBufferGetPixelFormatType(ptr))
        base = _CV_LIB.CVPixelBufferGetBaseAddress(ptr)
        if w < 1 or h < 1 or bpr < w or not base:
            return None
        raw = np.ctypeslib.as_array((ctypes.c_uint8 * (h * bpr)).from_address(base)).copy()
    finally:
        _CV_LIB.CVPixelBufferUnlockBaseAddress(ptr, 1)
        _CF_LIB.CFRelease(ptr)

    fourcc = fmt.to_bytes(4, "big").decode("ascii", errors="replace")
    rows = raw.reshape(h, bpr)
    if fourcc == "L008" or bpr < w * 4:
        alpha = rows[:, :w].astype(np.float32) * np.float32(1.0 / 255.0)
    else:
        # kCVPixelFormatType_OneComponent32Float ('L00f')
        alpha = np.frombuffer(
            np.ascontiguousarray(rows[:, : w * 4]).tobytes(), dtype=np.float32
        ).reshape(h, w)

    th, tw = int(target_hw[0]), int(target_hw[1])
    if alpha.shape != (th, tw):
        alpha = cv2.resize(alpha, (tw, th), interpolation=cv2.INTER_LINEAR)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


def _iter_index_set(index_set) -> List[int]:
    """Return all integer indices in an NSIndexSet."""
    out: List[int] = []
    if index_set is None:
        return out
    try:
        idx = int(index_set.firstIndex())
        # NSNotFound is 2**63 - 1 on 64-bit macOS
        while 0 <= idx < 1_000_000:
            out.append(idx)
            nxt = int(index_set.indexGreaterThanIndex_(idx))
            if nxt <= idx or nxt >= 1_000_000:
                break
            idx = nxt
    except Exception:
        pass
    return out



def _objc_ret(value):
    """First element of a PyObjC ``*_error_`` return, whichever form it has.

    Without Vision's bridge metadata loaded, PyObjC returns the bare result;
    once any module imports the ``Vision`` framework package (face analysis,
    semantic search), the same call returns ``(result, error)`` for the rest
    of the process. Code that assumed the bare form silently broke after
    face analysis had run (the tuple was treated as a pixel buffer).
    """
    if isinstance(value, tuple):
        return value[0] if value else None
    return value

def _run_vision_request(rgb: np.ndarray):
    jpg = _rgb_to_jpeg_bytes(rgb)
    if not jpg:
        return None, None
    ns_data = _NS_DATA_CLS.dataWithBytes_length_(jpg, len(jpg))
    handler = _VN_HANDLER_CLS.alloc().initWithData_options_(ns_data, None)
    req = _VN_REQ_CLS.alloc().init()
    ok = _objc_ret(handler.performRequests_error_([req], None))
    if not ok:
        return None, None
    results = req.results() or []
    if not results:
        return None, None
    return results[0], handler


def _render_instances(obs, handler, index_set, target_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pb = _objc_ret(
            obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
                index_set, handler, None
            )
        )
    return _pixel_buffer_to_alpha(pb, target_hw)


def list_subject_instances_vision(
    rgb: np.ndarray,
    target_hw: Tuple[int, int],
) -> List[Tuple[int, np.ndarray]]:
    """Return ``[(instance_id, alpha), ...]`` for every foreground subject instance."""
    if not is_available():
        return []
    try:
        obs, handler = _run_vision_request(rgb)
        if obs is None or handler is None:
            return []
        inst_ids = _iter_index_set(obs.allInstances())
        out: List[Tuple[int, np.ndarray]] = []
        for inst_id in inst_ids:
            idx_set = _NS_INDEX_SET_CLS.indexSetWithIndex_(int(inst_id))
            alpha = _render_instances(obs, handler, idx_set, target_hw)
            if alpha is not None and float(alpha.max()) > 0.05:
                out.append((inst_id, alpha))
        return out
    except Exception as exc:
        logger.debug("[VISION] list_subject_instances_vision failed: %s", exc)
        return []


def segment_subject_vision(
    rgb: np.ndarray,
    target_hw: Tuple[int, int],
    focus_xy: Optional[Tuple[float, float]] = None,
    *,
    instance_index: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Generate a foreground subject matte via Apple Vision (macOS 14+).

    - If ``instance_index`` is provided, returns only that specific foreground instance.
    - If ``focus_xy`` is provided and Vision detects multiple foreground instances,
      automatically selects the instance covering (or nearest to) ``focus_xy``.
    - Otherwise returns the combined mask of all foreground instances.
    """
    if not is_available():
        return None
    try:
        obs, handler = _run_vision_request(rgb)
        if obs is None or handler is None:
            return None
        all_inst = obs.allInstances()
        inst_ids = _iter_index_set(all_inst)
        if not inst_ids:
            return None

        if instance_index is not None:
            if int(instance_index) not in inst_ids:
                return None
            idx_set = _NS_INDEX_SET_CLS.indexSetWithIndex_(int(instance_index))
            return _render_instances(obs, handler, idx_set, target_hw)

        # Multi-instance picking driven by AF / focus point.
        if focus_xy is not None and len(inst_ids) > 1:
            th, tw = int(target_hw[0]), int(target_hw[1])
            fx = int(np.clip(round(float(focus_xy[0])), 0, max(0, tw - 1)))
            fy = int(np.clip(round(float(focus_xy[1])), 0, max(0, th - 1)))
            best_alpha: Optional[np.ndarray] = None
            best_score = -1.0
            best_dist = float("inf")
            for inst_id in inst_ids:
                idx_set = _NS_INDEX_SET_CLS.indexSetWithIndex_(int(inst_id))
                cand = _render_instances(obs, handler, idx_set, target_hw)
                if cand is None:
                    continue
                y0, y1 = max(0, fy - 2), min(th, fy + 3)
                x0, x1 = max(0, fx - 2), min(tw, fx + 3)
                local_hit = float(cand[y0:y1, x0:x1].mean())
                if local_hit >= 0.25 and local_hit > best_score:
                    best_score = local_hit
                    best_alpha = cand
                elif best_score < 0.25:
                    ys, xs = np.nonzero(cand > 0.35)
                    if ys.size > 0:
                        cy, cx = float(ys.mean()), float(xs.mean())
                        d2 = (cx - fx) ** 2 + (cy - fy) ** 2
                        if d2 < best_dist:
                            best_dist = d2
                            best_alpha = cand
            if best_alpha is not None:
                return best_alpha

        return _render_instances(obs, handler, all_inst, target_hw)
    except Exception as exc:
        logger.debug("[VISION] segment_subject_vision failed: %s", exc)
        return None
