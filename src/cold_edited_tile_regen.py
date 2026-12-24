"""Background cold-folder edited tile regeneration.

When a user opens a folder containing RAW photos with saved ``.xmp`` sidecars
from an earlier session (or Lightroom / an MCP agent) that have never been
opened in Adjust during this session, gallery tiles would otherwise show the
camera's unedited embedded JPEG.

This module scans the folder's image list cheaply on a background thread
(``os.path.isfile(resolve_xmp_path(p))`` takes ~0.05 ms per photo — zero RAW
opens for unedited photos), compares each non-default XMP sidecar's
``(mtime_ns, size)`` stamp against a lightweight persistent stamp file inside
the cache directory, and bakes only new/changed edited photos through the true
scene-linear half-size edit pipeline into the thumbnail + grid cache tiers.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_STAMP_LOCK = threading.Lock()
_STAMP_CACHE: Optional[Dict[str, List[int]]] = None
_STAMP_FILE_PATH: Optional[str] = None


def cold_edited_tiles_enabled() -> bool:
    """Enabled by default; set RAWVIEWER_COLD_EDITED_TILES=0 to disable."""
    return os.environ.get("RAWVIEWER_COLD_EDITED_TILES", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# "_2": tiles baked before Camera Match was applied here are too dark; bake them again.
_STAMP_NAME = "cold_edited_tile_stamps_2.json"


def _default_stamp_file() -> str:
    try:
        from image_cache import get_image_cache

        cache = get_image_cache()
        cdir = getattr(cache, "cache_dir", None)
        if cdir:
            return os.path.join(str(cdir), _STAMP_NAME)
    except Exception:
        pass
    home = os.path.expanduser("~")
    return os.path.join(home, ".rawviewer_cache", _STAMP_NAME)


def _norm_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path or ""))


def _xmp_stamp(xmp_path: str) -> Optional[Tuple[int, int]]:
    try:
        st = os.stat(xmp_path)
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def load_tile_stamps(stamp_file: Optional[str] = None) -> Dict[str, List[int]]:
    """Load persisted ``{norm_photo_path: [xmp_mtime_ns, xmp_size]}`` map."""
    global _STAMP_CACHE, _STAMP_FILE_PATH
    path = stamp_file or _default_stamp_file()
    with _STAMP_LOCK:
        if _STAMP_CACHE is not None and _STAMP_FILE_PATH == path:
            return dict(_STAMP_CACHE)
        data: Dict[str, List[int]] = {}
        try:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(v, list) and len(v) == 2:
                            data[str(k)] = [int(v[0]), int(v[1])]
        except Exception as exc:
            logger.debug("[COLD_TILES] Failed to read stamp file %s: %s", path, exc)
        _STAMP_CACHE = data
        _STAMP_FILE_PATH = path
        return dict(data)


def record_tile_stamp(
    photo_path: str,
    xmp_stamp: Tuple[int, int],
    *,
    stamp_file: Optional[str] = None,
) -> None:
    """Persist the baked XMP ``(mtime_ns, size)`` stamp for ``photo_path``."""
    global _STAMP_CACHE, _STAMP_FILE_PATH
    path = stamp_file or _default_stamp_file()
    key = _norm_key(photo_path)
    val = [int(xmp_stamp[0]), int(xmp_stamp[1])]
    with _STAMP_LOCK:
        if _STAMP_CACHE is None or _STAMP_FILE_PATH != path:
            _STAMP_CACHE = {}
            _STAMP_FILE_PATH = path
            if os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        raw = json.load(fh)
                    if isinstance(raw, dict):
                        _STAMP_CACHE = {
                            str(k): [int(v[0]), int(v[1])]
                            for k, v in raw.items()
                            if isinstance(v, list) and len(v) == 2
                        }
                except Exception:
                    pass
        _STAMP_CACHE[key] = val
        # Bound map size to keep startup reads sub-millisecond.
        if len(_STAMP_CACHE) > 25000:
            for old_k in list(_STAMP_CACHE.keys())[:5000]:
                _STAMP_CACHE.pop(old_k, None)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(_STAMP_CACHE, fh)
            os.replace(tmp, path)
        except OSError as exc:
            logger.debug("[COLD_TILES] Failed to save stamp file %s: %s", path, exc)


def find_stale_edited_photos(
    paths: Sequence[str],
    *,
    stamp_file: Optional[str] = None,
    require_raw: bool = False,
) -> List[Tuple[str, str, Tuple[int, int]]]:
    """Identify photos whose non-default XMP sidecar has not yet been baked into tiles.

    Fast path: only checks ``os.path.isfile(resolve_xmp_path(p))`` and ``os.stat``
    for the vast majority of unedited photos (~0.05 ms each), avoiding any RAW
    file opens unless a non-default XMP sidecar actually exists and changed.

    Returns ``[(photo_path, xmp_path, (mtime_ns, size)), ...]``.
    """
    from raw_adjustments import (
        is_default_adjustments_for_sidecar,
        load_adjustments_from_xmp,
        resolve_xmp_path,
    )

    if require_raw:
        from common_image_loader import is_raw_file
    else:
        is_raw_file = None

    stamps = load_tile_stamps(stamp_file)
    stale: List[Tuple[str, str, Tuple[int, int]]] = []

    for photo in paths or ():
        if not photo:
            continue
        if is_raw_file is not None and not is_raw_file(photo):
            continue
        xmp_path = resolve_xmp_path(photo)
        if not xmp_path or not os.path.isfile(xmp_path):
            continue
        stamp = _xmp_stamp(xmp_path)
        if stamp is None:
            continue
        prev = stamps.get(_norm_key(photo))
        if prev is not None and prev[0] == stamp[0] and prev[1] == stamp[1]:
            continue
        # Parse XMP XML only (no RAW open) to skip rating-only / default sidecars.
        try:
            adj = load_adjustments_from_xmp(xmp_path)
        except Exception:
            continue
        if is_default_adjustments_for_sidecar(adj):
            # Record stamp so we don't re-parse a rating-only sidecar next time.
            record_tile_stamp(photo, stamp, stamp_file=stamp_file)
            continue
        stale.append((photo, xmp_path, stamp))
    return stale


def bake_single_cold_edited_tile(
    photo_path: str,
    xmp_stamp: Optional[Tuple[int, int]] = None,
    *,
    cache=None,
    processor=None,
    stamp_file: Optional[str] = None,
) -> bool:
    """Render one photo's XMP edits into the thumbnail + grid caches.

    Uses the true scene-linear half-size RAW edit base so the gallery tile
    matches the Adjust panel identically (no 8-bit double-gamma drift).
    """
    import cv2

    from image_cache import disk_preview_max_edge, get_image_cache
    from raw_adjustments import load_adjustments_for_file
    from raw_edit_pipeline import linear_to_display_uint8, process_linear_edit_buffer
    from unified_image_processor import UnifiedImageProcessor

    try:
        if xmp_stamp is None:
            # Before the load, so a write landing mid-bake leaves the stamp
            # stale (re-baked later) instead of vouching for the old edit.
            from raw_adjustments import resolve_xmp_path

            st = os.stat(resolve_xmp_path(photo_path))
            xmp_stamp = (int(st.st_mtime_ns), int(st.st_size))
        adj = load_adjustments_for_file(photo_path)
        proc = processor if processor is not None else UnifiedImageProcessor()
        base = proc.decode_raw_edit_base(photo_path, use_full_resolution=False)
        if base is None:
            return False

        # Downscale edit base to disk_preview_max_edge BEFORE running the linear
        # tone/color pipeline so baking a cold folder stays super fast (~25-60ms/photo).
        thumb_cap = int(disk_preview_max_edge())
        bh, bw = base.shape[:2]
        if max(bh, bw) > thumb_cap:
            sc = float(thumb_cap) / float(max(bh, bw))
            base = cv2.resize(
                base,
                (max(1, int(round(bw * sc))), max(1, int(round(bh * sc)))),
                interpolation=cv2.INTER_AREA,
            )

        from camera_match import with_camera_match

        adj = with_camera_match(adj, photo_path)
        processed = process_linear_edit_buffer(base, adj, preview=True)
        rgb = np.ascontiguousarray(linear_to_display_uint8(processed, adj))

        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        jpeg = buf.tobytes() if ok else None

        target_cache = cache if cache is not None else get_image_cache()
        target_cache.put_thumbnail(photo_path, rgb, jpeg)

        grid_cap = 512
        gh, gw = rgb.shape[:2]
        if max(gh, gw) > grid_cap:
            sc = float(grid_cap) / float(max(gh, gw))
            grid = cv2.resize(
                rgb,
                (max(1, int(round(gw * sc))), max(1, int(round(gh * sc)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            grid = rgb
        ok_g, buf_g = cv2.imencode(
            ".jpg",
            cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )
        jpeg_g = buf_g.tobytes() if ok_g else None
        if hasattr(target_cache, "put_grid"):
            target_cache.put_grid(photo_path, grid, jpeg_g)

        record_tile_stamp(photo_path, xmp_stamp, stamp_file=stamp_file)
        return True
    except Exception as exc:
        logger.debug("[COLD_TILES] Failed to bake tile for %s: %s", photo_path, exc)
        return False


def regenerate_cold_edited_tiles(
    paths: Sequence[str],
    *,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_tile_ready: Optional[Callable[[str], None]] = None,
    cache=None,
    processor=None,
    stamp_file: Optional[str] = None,
    max_items: int = 200,
) -> int:
    """Scan ``paths`` and regenerate stale edited tiles in the background.

    Returns the number of tiles regenerated.
    """
    if not cold_edited_tiles_enabled() or not paths:
        return 0
    if cancel_check is not None and cancel_check():
        return 0

    stale = find_stale_edited_photos(paths, stamp_file=stamp_file)
    if not stale:
        return 0

    baked = 0
    t0 = time.monotonic()
    for photo_path, _xmp_path, stamp in stale[: max(1, int(max_items))]:
        if cancel_check is not None and cancel_check():
            break
        if bake_single_cold_edited_tile(
            photo_path,
            stamp,
            cache=cache,
            processor=processor,
            stamp_file=stamp_file,
        ):
            baked += 1
            if on_tile_ready is not None:
                try:
                    on_tile_ready(photo_path)
                except Exception:
                    pass
    if baked:
        logger.info(
            "[COLD_TILES] Regenerated %d/%d cold edited gallery tile(s) in %.2fs",
            baked,
            len(stale),
            time.monotonic() - t0,
        )
    return baked
