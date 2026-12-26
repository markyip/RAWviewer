"""Depth and cut-outs that a phone stored inside the photo.

iPhone portraits (HEIC or JPEG) carry a coarse depth map and, usually, soft
mattes of the person, hair, skin, teeth, glasses and sky. Reading them costs
milliseconds and no model download, so masks prefer them to an AI estimate.

HEIC goes through pillow-heif and JPEG through Pillow's multi-picture reader,
so this works the same on macOS and Windows. Camera RAW files carry none of it.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Dict, FrozenSet, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_HEIF_EXTS = (".heic", ".heif", ".hif")
_JPEG_EXTS = (".jpg", ".jpeg")

# Apple's names for the mattes, without the urn prefix and year.
_MATTES = {
    "portraiteffectsmatte": "person",
    "semantichairmatte": "hair",
    "semanticskinmatte": "skin",
    "semanticteethmatte": "teeth",
    "semanticglassesmatte": "glasses",
    "semanticskymatte": "sky",
}
# iPhones also store a matte for things that are not in the picture.
_MIN_COVERAGE = 0.0002

_index_lock = threading.Lock()
_index: "OrderedDict[tuple, Dict[str, tuple]]" = OrderedDict()
_INDEX_MAX = 32


def _file_key(path: str) -> Optional[tuple]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (path, st.st_mtime_ns, st.st_size)


def _matte_kind(name: str) -> Optional[str]:
    return _MATTES.get(str(name or "").rsplit(":", 1)[-1].strip().lower())


def _scan_heif(path: str) -> Dict[str, tuple]:
    import pillow_heif

    info = pillow_heif.open_heif(path).info
    found: Dict[str, tuple] = {}
    if info.get("depth_images"):
        found["depth"] = (0,)
    for urn, ids in (info.get("aux") or {}).items():
        kind = _matte_kind(urn)
        if kind and ids:
            found[kind] = (ids[0],)
    return found


def _xmp_value(xmp: str, name: str) -> str:
    m = re.search(rf"apdi:{name}(?:>|=\")([^<\"]+)", xmp)
    return m.group(1).strip() if m else ""


def _scan_jpeg(path: str) -> Dict[str, tuple]:
    from PIL import Image

    found: Dict[str, tuple] = {}
    with Image.open(path) as im:
        for i in range(1, min(int(getattr(im, "n_frames", 1)), 16)):
            im.seek(i)
            xmp = im.info.get("xmp") or b""
            if isinstance(xmp, bytes):
                xmp = xmp.decode("utf-8", "ignore")
            # A person matte says type "depth" and names itself in the subtype.
            matte = _matte_kind(_xmp_value(xmp, "AuxiliaryImageSubType")) or _matte_kind(
                _xmp_value(xmp, "AuxiliaryImageType")
            )
            kind = _xmp_value(xmp, "AuxiliaryImageType").lower()
            if matte:
                found.setdefault(matte, (i,))
            elif kind in ("depth", "disparity"):
                lo = _to_float(_xmp_value(xmp, "FloatMinValue"))
                hi = _to_float(_xmp_value(xmp, "FloatMaxValue"))
                found.setdefault("depth", (i, kind == "depth", lo, hi))
    return found


def _to_float(value) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _entries(path: str) -> Dict[str, tuple]:
    ext = os.path.splitext(path or "")[1].lower()
    if ext not in _HEIF_EXTS and ext not in _JPEG_EXTS:
        return {}
    key = _file_key(path)
    if key is None:
        return {}
    with _index_lock:
        if key in _index:
            _index.move_to_end(key)
            return _index[key]
    try:
        found = _scan_heif(path) if ext in _HEIF_EXTS else _scan_jpeg(path)
    except Exception:
        logger.debug("[AUXMAP] could not scan %s", path, exc_info=True)
        found = {}
    with _index_lock:
        _index[key] = found
        while len(_index) > _INDEX_MAX:
            _index.popitem(last=False)
    return found


def available(path: str) -> FrozenSet[str]:
    """Kinds stored in the file: depth, person, hair, skin, teeth, glasses, sky."""
    return frozenset(_entries(path))


def _nearness(raw: np.ndarray, is_distance: bool, lo, hi) -> Optional[np.ndarray]:
    """1.0 nearest, 0.0 farthest, evenly spaced in disparity."""
    d = raw.astype(np.float32) / 255.0
    if is_distance:
        if lo is not None and hi is not None and 0.0 < lo < hi:
            d = 1.0 / (lo + d * (hi - lo))
        else:
            d = 1.0 - d
    low, high = float(d.min()), float(d.max())
    if high - low < 1e-6:
        return None  # flat: nothing to grade by
    return (d - low) / (high - low)


def load(path: str, kind: str) -> Optional[np.ndarray]:
    """The stored map as float32 [0, 1], upright, at its own resolution."""
    entry = _entries(path).get(kind)
    if entry is None:
        return None
    try:
        if os.path.splitext(path)[1].lower() in _HEIF_EXTS:
            raw, meta, frame = _load_heif(path, kind, entry)
        else:
            raw, meta, frame = _load_jpeg(path, entry)
    except Exception:
        logger.debug("[AUXMAP] could not read %s from %s", kind, path, exc_info=True)
        return None
    if raw.ndim == 3:
        raw = raw[..., 0]
    h, w = raw.shape[:2]
    # A map in another shape than the photo cannot be laid over it.
    if min(h, w) < 16 or abs((w / h) / (frame[0] / frame[1]) - 1.0) > 0.03:
        return None
    if raw.dtype != np.uint8:
        raw = np.clip(raw.astype(np.float32) * (255.0 / max(1, np.iinfo(raw.dtype).max)), 0, 255)
    if kind == "depth":
        return _nearness(raw, *meta)
    out = raw.astype(np.float32) / 255.0
    if float((out > 0.5).mean()) < _MIN_COVERAGE:
        return None
    return out


def _load_heif(path: str, kind: str, entry: tuple) -> Tuple[np.ndarray, tuple, tuple]:
    import pillow_heif

    # pillow-heif turns the photo and its maps upright together. The arrays are
    # copied: the library frees the pixels with the image they came from, and
    # reading them after that crashed the app.
    photo = pillow_heif.open_heif(path)
    if kind != "depth":
        item = photo.get_aux_image(entry[0])
        return np.array(item, copy=True), (), photo.size
    item = photo.info["depth_images"][0]
    meta = item.info.get("metadata") or {}
    # Representation 2 stores distance; 0, 1 and 3 store disparity.
    is_distance = int(meta.get("representation_type", 1) or 0) == 2
    lo, hi = _to_float(meta.get("z_near")), _to_float(meta.get("z_far"))
    return np.array(item, copy=True), (is_distance, lo, hi), photo.size


def _load_jpeg(path: str, entry: tuple) -> Tuple[np.ndarray, tuple, tuple]:
    from PIL import Image

    turns = {
        2: (Image.Transpose.FLIP_LEFT_RIGHT,),
        3: (Image.Transpose.ROTATE_180,),
        4: (Image.Transpose.FLIP_TOP_BOTTOM,),
        5: (Image.Transpose.TRANSPOSE,),
        6: (Image.Transpose.ROTATE_270,),
        7: (Image.Transpose.TRANSVERSE,),
        8: (Image.Transpose.ROTATE_90,),
    }
    with Image.open(path) as im:
        orientation = int(im.getexif().get(0x0112, 1) or 1)
        frame = im.size
        im.seek(entry[0])
        item = im.convert("L")
    for op in turns.get(orientation, ()):
        item = item.transpose(op)
    if orientation in (5, 6, 7, 8):
        frame = (frame[1], frame[0])
    return np.asarray(item), entry[1:], frame


def place_in_frame(
    alpha: np.ndarray, base_hw: tuple, adj: dict | None, target_hw: tuple
) -> np.ndarray:
    """Give a map the photo's crop and straighten, at ``target_hw``.

    Done at a reduced size: the maps are far coarser than the photo.
    """
    import cv2

    from raw_transform import apply_geometry, has_geometry

    if has_geometry(adj):
        bh, bw = int(base_hw[0]), int(base_hw[1])
        scale = min(1.0, 2048.0 / max(bh, bw))
        size = (max(2, round(bw * scale)), max(2, round(bh * scale)))
        plane = cv2.resize(alpha, size, interpolation=cv2.INTER_LINEAR)
        alpha = apply_geometry(cv2.merge([plane] * 3), adj)[..., 0]
    th, tw = int(target_hw[0]), int(target_hw[1])
    if alpha.shape != (th, tw):
        shrink = alpha.shape[0] > th
        alpha = cv2.resize(
            alpha, (tw, th), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        )
    return np.clip(alpha, 0.0, 1.0).astype(np.float32, copy=False)
