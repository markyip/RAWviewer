"""
統一圖像處理器 - 處理所有圖像類型（RAW、JPEG、PNG等）

這個模組實現了重構提案中的 UnifiedImageProcessor，提供統一的接口
來處理所有圖像類型，內置快取檢查和錯誤處理。
"""

import os
import sys
from buffer_pool import pooled
from rawpy_gil import rawpy_imread_warm
from collections import OrderedDict

import numpy as np
from typing import Optional, Dict, Any, Union, Tuple
from PyQt6.QtCore import QSize, QLoggingCategory
from PyQt6.QtGui import QPixmap, QImage
# Silence qt.imageformats warnings (e.g. missing TIFF tag warnings on RAW files)
QLoggingCategory.setFilterRules("qt.imageformats*=false")

import logging
logging.getLogger("exifread").setLevel(logging.ERROR)
# PIL Image, rawpy, and exifread will be imported lazily to avoid import delays

from image_cache import (
    disk_preview_max_edge,
    get_image_cache,
    memory_preview_max_edge,
)
from enhanced_raw_processor import (
    ThumbnailExtractor, 
    EXIFExtractor, 
    OptimizedRAWProcessor
)
from common_image_loader import (
    cv2_imread,
    array_matches_exif_display,
    image_covers_sensor_resolution,
    is_raw_file,
    load_pixmap_safe,
    use_full_embedded_raw_preview,
    use_libraw_consistent_preview_first,
)


def _verbose_orientation_logs() -> bool:
    return os.environ.get("RAWVIEWER_VERBOSE_ORIENTATION_LOGS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


# LibRaw cannot open some composite HDR DNGs; avoid repeated preview/decode attempts.
_LIBRAW_UNSUPPORTED_PATHS: set[str] = set()

# In-flight decode_raw_edit_base registry (module-level: workers build their
# own UnifiedImageProcessor instances, so instance state cannot dedup them).
import threading as _ebt  # noqa: E402

_EDIT_BASE_INFLIGHT: dict = {}
_EDIT_BASE_INFLIGHT_LOCK = _ebt.Lock()
# Half-size float32 edit-base LRU (reopen Adjust / revisit without re-unpack).
# Full-res export bases are NOT cached (too large). Cross-platform: keyed with
# normcase(abspath) + mtime_ns/size so Windows path case and file replaces work.
_EDIT_BASE_LRU: OrderedDict = OrderedDict()
_EDIT_BASE_LRU_LOCK = _ebt.Lock()
_EDIT_BASE_LRU_MAX = 2


def _edit_base_max_edge() -> int:
    """Optional long-edge cap for the working (non-export) edit base.

    Unset = LibRaw half-size only. RAM-tier overlay sets this on ≤16 GB so
    settle / masks / Auto Tone do not keep a 12 MP uint16/float working copy.
    Export still uses ``use_full_resolution=True`` and is never capped here.
    """
    raw = os.environ.get("RAWVIEWER_EDIT_BASE_MAX_EDGE", "").strip()
    if not raw:
        return 0
    try:
        return max(640, min(int(raw), 8000))
    except ValueError:
        return 0


def _edit_base_lru_max() -> int:
    raw = os.environ.get("RAWVIEWER_EDIT_BASE_LRU_MAX", "").strip()
    if raw:
        try:
            return max(1, min(int(raw), 6))
        except ValueError:
            pass
    return _EDIT_BASE_LRU_MAX


def cap_working_edit_base(img, *, use_full_resolution: bool = False):
    """Downsample a working edit base to ``RAWVIEWER_EDIT_BASE_MAX_EDGE``.

    Full-resolution export bases are returned unchanged.
    """
    if img is None or use_full_resolution or not hasattr(img, "shape"):
        return img
    max_edge = _edit_base_max_edge()
    if max_edge <= 0:
        return img
    try:
        h, w = int(img.shape[0]), int(img.shape[1])
        m = max(h, w)
        if m <= max_edge:
            return img
        import cv2

        scale = max_edge / float(m)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    except Exception:
        return img
# Unpacked-RAW stash. Module-level for the same reason the in-flight registry
# above is: workers build their own UnifiedImageProcessor, so instance state
# is thrown away with the worker.
def release_edit_base_cache() -> int:
    """Drop the half-size edit-base LRU. Returns bytes freed (approx).

    Called by the image cache's aggressive purge. This LRU holds up to two
    float32 half-size bases -- on a 45MP file that is ~135 MB each -- and was
    the one heavy cache the purge could not see, so a critical-pressure purge
    cleared everything else and left ~270 MB sitting here.
    """
    freed = 0
    with _EDIT_BASE_LRU_LOCK:
        for value in _EDIT_BASE_LRU.values():
            try:
                arr = value[0] if isinstance(value, tuple) else value
                freed += int(getattr(getattr(arr, "mosaic", arr), "nbytes", 0) or 0)
            except Exception:
                pass
        _EDIT_BASE_LRU.clear()
    return freed


def forget_edit_base(file_path: str) -> None:
    """Drop one photo's half-size edit base."""
    skip_key = os.path.normcase(os.path.abspath(file_path))
    with _EDIT_BASE_LRU_LOCK:
        for key in [k for k in _EDIT_BASE_LRU if k[0] == skip_key]:
            del _EDIT_BASE_LRU[key]


def trim_edit_base_lru(max_items: int = 1) -> int:
    """Cap the edit-base LRU (session memory-pressure backoff). Returns items kept."""
    keep = max(0, int(max_items))
    with _EDIT_BASE_LRU_LOCK:
        while len(_EDIT_BASE_LRU) > keep:
            _EDIT_BASE_LRU.popitem(last=False)
        return len(_EDIT_BASE_LRU)


_ENCODED16_TO_LINEAR = None


def _encoded_uint16_to_linear(img):
    """16-bit picture (display curve baked in) -> scene-linear float32.

    The exact inverse of the curve Adjust and export encode with, so an
    untouched photo comes back as the file. The 8-bit counterpart is
    ``raw_edit_pipeline._bt709_u8_to_linear_lut``. Interpolated, because the
    curve's steep toe skips codes and every one of them must stay distinct.
    """
    global _ENCODED16_TO_LINEAR
    if _ENCODED16_TO_LINEAR is None:
        from fast_raw_decode import gamma_curve16

        codes, first = np.unique(gamma_curve16(), return_index=True)
        last = np.append(first[1:], 65536) - 1
        lut = np.interp(np.arange(65536), codes, (first + last) * 0.5) / 65535.0
        lut[0], lut[65535] = 0.0, 1.0
        _ENCODED16_TO_LINEAR = lut.astype(np.float32)
    return _ENCODED16_TO_LINEAR[img]


_HEIF_EXTS = (".heic", ".heif", ".hif", ".avif")


def _decode_heif_edit_base(file_path: str):
    """HEIF/HEIC/AVIF via pillow-heif (OpenCV cannot read them).

    10/12-bit files stay deep (linear float32 [0, 1]); 8-bit stay uint8, matching the
    other raster bases. libheif applies the container's rotation/mirror
    (irot/imir), which is the picture's real orientation in HEIF, so the
    result is already upright.
    """
    try:
        import pillow_heif

        from color_profiles import is_hdr, picture_profile, to_srgb

        hf = pillow_heif.open_heif(file_path, convert_hdr_to_8bit=False)
        # Copy while ``hf`` is alive: np.asarray only wraps libheif's decoded
        # buffer, which is freed with ``hf``. For 8-bit RGB nothing below
        # copies, so the edit base pointed at freed memory -- read by luck on
        # macOS, an access violation on Windows (pillow-heif 1.4.0).
        arr = np.array(hf, copy=True)
        profile = picture_profile(hf)
        del hf
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[..., :3]
    if arr.dtype == np.uint8 and is_hdr(profile):
        arr = arr.astype(np.uint16) * 257  # the tone curve needs finer steps
    if arr.dtype == np.uint16:
        return _encoded_uint16_to_linear(to_srgb(arr, profile))
    return np.ascontiguousarray(to_srgb(arr.astype(np.uint8, copy=False), profile))


def _normalise_raster_edit_base(img, profile=None):
    """Coerce a decoded raster into the edit base contract.

    RGB, and either uint8 (8-bit sources, unchanged) or scene-linear float32
    in [0, 1] (anything deeper): the pipeline reads every float as linear.
    IMREAD_UNCHANGED gives back whatever the file holds -- grayscale, BGRA,
    16-bit, even float -- so the shapes and depths are reconciled here rather
    than downstream. ``profile`` is the file's colour profile, if not sRGB.
    """
    import cv2

    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        return None

    if profile and img.dtype in (np.uint8, np.uint16):
        from color_profiles import to_srgb

        img = to_srgb(img, profile)
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return _encoded_uint16_to_linear(img)
    if img.dtype in (np.float32, np.float64):
        # Already linear-ish float (OpenEXR, float TIFF): clip rather than
        # rescale, since the values are meaningful as they stand.
        return np.clip(img.astype(np.float32), 0.0, 1.0)
    # Anything else (int8/int32/...) is not a depth this app produces; fall
    # back to a plain 8-bit read rather than guessing a scale factor.
    return None


def _on_gui_thread() -> bool:
    """True when running on Qt's GUI thread.

    QPixmap, and the pixmap cache the GUI thread reads, are only safe there.
    Returns True if the question cannot be answered (no QApplication yet), so
    single-process scripts and tests behave as before.
    """
    try:
        from PyQt6.QtCore import QThread
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            return True
        return QThread.currentThread() is app.thread()
    except Exception:
        return True


# Full-res sidecar-applied buffers, shared across processor instances -- with
# the lock and the in-flight map that go WITH them. Hoisting the list alone
# left concurrent workers mutating one shared list under different locks (lost
# updates), and gave each worker its own empty in-flight map, so the
# coalescing that exists to stop two workers both running a ~2s full-res apply
# for the same file never once coalesced. The state and its guard have to move
# together.
_ADJUSTED_FULL_SLOTS: list = []
_ADJUSTED_FULL_LOCK = _ebt.Lock()
_ADJUSTED_INFLIGHT: dict = {}


def release_adjusted_full_cache() -> int:
    """Drop the full-res adjusted memo. Returns approximate bytes freed.

    Up to six sensor-resolution buffers; at 45MP that is well over a
    gigabyte, and it was invisible to the memory-pressure purge -- which
    cleared every other heavy cache and left this one whole.
    """
    freed = 0
    with _ADJUSTED_FULL_LOCK:
        for entry in _ADJUSTED_FULL_SLOTS:
            try:
                freed += int(getattr(entry[2], "nbytes", 0) or 0)
            except Exception:
                pass
        _ADJUSTED_FULL_SLOTS.clear()
    return freed


def release_unpacked_raw_cache() -> int:
    """Drop the unpacked-mosaic stash. Returns approximate bytes freed."""
    freed = 0
    with _UNPACKED_RAW_LOCK:
        for value in _UNPACKED_RAW_SLOTS.values():
            try:
                arr = value[0] if isinstance(value, tuple) else value
                freed += int(getattr(arr, "nbytes", 0) or 0)
            except Exception:
                pass
        _UNPACKED_RAW_SLOTS.clear()
    return freed

# Serialises the post-decode persist work. Each of these captures the FULL
# sensor buffer (hundreds of MB) in a closure and may re-apply the sidecar at
# full resolution, so fast navigation used to overlap several unbounded
# daemon threads, each holding its own buffer alive. One worker means at most
# one such buffer is pinned, and the generation checks inside the job still
# drop work whose file has moved on.
_PERSIST_POOL = None
_PERSIST_POOL_LOCK = _ebt.Lock()


def _persist_executor():
    global _PERSIST_POOL
    with _PERSIST_POOL_LOCK:
        if _PERSIST_POOL is None:
            from concurrent.futures import ThreadPoolExecutor

            _PERSIST_POOL = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rv-persist"
            )
        return _PERSIST_POOL


def _submit_persist(fn) -> None:
    """Queue background persist work; never raise into the decode path."""
    try:
        _persist_executor().submit(fn)
    except Exception:
        try:
            fn()
        except Exception:
            pass

_UNPACKED_RAW_LOCK = _ebt.Lock()
_UNPACKED_RAW_SLOTS: OrderedDict = OrderedDict()

# Generation tokens for deferred put_full / preview persist. MODULE-level:
# ImageLoadWorker builds a fresh UnifiedImageProcessor per task, so a
# per-instance gen map could never see another worker's newer decode of the
# same path. Persist jobs check "has the user moved on?" against THIS map;
# if worker B's decode of path X cannot bump the token worker A's in-flight
# job is watching, A's late write poisons the cache after B already put a
# fresher buffer. Same half-hoist failure as lock/list and inflight pairs.
_ASYNC_CACHE_GEN: OrderedDict = OrderedDict()
_ASYNC_CACHE_GEN_LOCK = _ebt.Lock()
_ASYNC_CACHE_GEN_MAX = 4096

_LIBRAW_UNSUPPORTED_MAX = 2048


def _edit_base_file_ident(file_path: str) -> tuple:
    try:
        st = os.stat(file_path)
        mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))
        return (int(mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def _unpack_stash_max_slots() -> int:
    """How many UnpackedRaw mosaics to keep for half→full / A↔B revisit.

    ~2 bytes/sensor-pixel each; default 3 covers current + two neighbors.
    Override with RAWVIEWER_UNPACK_STASH_SLOTS (1–8).
    """
    raw = os.environ.get("RAWVIEWER_UNPACK_STASH_SLOTS", "").strip()
    if raw:
        try:
            return max(1, min(8, int(raw)))
        except ValueError:
            pass
    return 3


def prune_libraw_unsupported_paths(
    *, clear_all: bool = False, max_keep: int = 512
) -> None:
    """Bound or clear the session-global LibRaw skip set (folder change)."""
    global _LIBRAW_UNSUPPORTED_PATHS
    if clear_all:
        _LIBRAW_UNSUPPORTED_PATHS.clear()
        return
    if len(_LIBRAW_UNSUPPORTED_PATHS) <= max_keep:
        return
    # Arbitrary surplus drop; next miss re-probes and re-adds if still bad.
    drop_n = len(_LIBRAW_UNSUPPORTED_PATHS) - max_keep
    for i, k in enumerate(list(_LIBRAW_UNSUPPORTED_PATHS)):
        if i >= drop_n:
            break
        _LIBRAW_UNSUPPORTED_PATHS.discard(k)


def _mark_libraw_unsupported(path_key: str) -> None:
    _LIBRAW_UNSUPPORTED_PATHS.add(path_key)
    if len(_LIBRAW_UNSUPPORTED_PATHS) > _LIBRAW_UNSUPPORTED_MAX:
        prune_libraw_unsupported_paths(max_keep=_LIBRAW_UNSUPPORTED_MAX // 2)


def decode_raw_file(file_path: str, params: Dict[str, Any]) -> np.ndarray:
    """
    Helper function for process pool to decode RAW files.
    Must be at top level for pickling.
    """
    import rawpy
    from enhanced_raw_processor import _rawpy_global_lock, _heavy_fallback_semaphore
    from raw_highlights import postprocess
    from rawpy_gil import warm_file_head

    warm_file_head(file_path)
    with _rawpy_global_lock:
        raw_ctx = rawpy.imread(file_path)
    with raw_ctx as raw:
        with _heavy_fallback_semaphore:
            return postprocess(raw, params, file_path)


class UnifiedImageProcessor:
    """統一的圖像處理器，處理所有圖像類型"""
    
    def __init__(self):
        self.cache = get_image_cache()
        self.thumbnail_extractor = ThumbnailExtractor()
        self.exif_extractor = EXIFExtractor()
        self.raw_processor = OptimizedRAWProcessor()
        # LibRaw unpack reuse (see fast_raw_decode.UnpackedRaw): the fit-view
        # half decode stashes its unpacked mosaic so the deferred full decode
        # of the same file skips the second unpack (the 100-900ms dominant
        # cost). Small LRU (~2 bytes/sensor-pixel per slot) so A↔B revisit
        # and neighbor prefetch do not immediately evict the current file.
        # Consumed by the full decode via _take_unpacked_raw.
        #
        # MODULE-level, not per instance. ImageLoadWorker is a one-shot
        # QRunnable that builds its own UnifiedImageProcessor, so an instance
        # stash was thrown away with the worker and every task re-unpacked
        # through LibRaw -- the LRU never once served a hit across tasks,
        # which is the only thing it exists for. Shared here, with the same
        # lock discipline.
        self._unpacked_raw_lock = _UNPACKED_RAW_LOCK
        self._unpacked_raw_slots = _UNPACKED_RAW_SLOTS
        # Sidecar-adjusted full-buffer memo: applying XMP adjustments to a
        # sensor-resolution buffer costs ~1.8-2.1s at 45MP even with the
        # row-band threading in raw_edit_pipeline.py, and _apply_sidecar_if_
        # needed used to re-run it on EVERY process_full_image() fetch of an
        # edited file (each zoom, revisit, repaint). Two slots (current +
        # previous file) keyed by (norm_path, adjustment fingerprint); the
        # fingerprint makes stale entries self-invalidating when the sidecar
        # changes. (This was briefly replaced with a no-op under the
        # assumption this build has no editing UI -- wrong: the Adjust panel,
        # Key_E shortcut, and XMP-saving are all still live in main.py, so
        # that no-op silently hid saved edits from the full-res view while
        # the live panel/preview tier still showed them. Restored.)
        self._adjusted_full_lock = _ADJUSTED_FULL_LOCK
        # Module-level, for the same reason the unpack stash and the in-flight
        # registry are: ImageLoadWorker is a one-shot QRunnable that builds its
        # own UnifiedImageProcessor, so an instance memo died with the worker
        # and an A-B-A revisit of an edited file never hit it -- re-paying a
        # multi-second full-res apply each time, which is the entire reason
        # this memo exists.
        self._adjusted_full_slots = _ADJUSTED_FULL_SLOTS
        # In-flight sidecar applies keyed (norm_path, adj_key): a second
        # thread asking for the same apply WAITS for the first instead of
        # recomputing -- overlapping duplicate applies of a 32MP buffer
        # measured as stacked 3.5s+7.2s entries in the same second.
        self._adjusted_inflight = _ADJUSTED_INFLIGHT
        # Async-persist gen tokens: module-level (see _ASYNC_CACHE_GEN).
        self._async_cache_lock = _ASYNC_CACHE_GEN_LOCK
        self._async_cache_gen = _ASYNC_CACHE_GEN

    def _bump_async_cache_gen(self, file_path: str) -> int:
        key = os.path.normcase(os.path.abspath(file_path or ""))
        with self._async_cache_lock:
            gen = int(self._async_cache_gen.get(key, 0)) + 1
            self._async_cache_gen[key] = gen
            self._async_cache_gen.move_to_end(key)
            while len(self._async_cache_gen) > _ASYNC_CACHE_GEN_MAX:
                self._async_cache_gen.popitem(last=False)
            return gen

    def _async_cache_gen_current(self, file_path: str) -> int:
        key = os.path.normcase(os.path.abspath(file_path or ""))
        with self._async_cache_lock:
            return int(self._async_cache_gen.get(key, 0))

    def _stash_unpacked_raw(self, file_path: str, unpacked) -> None:
        key = os.path.normcase(os.path.abspath(file_path))
        identity = getattr(unpacked, "source_identity", None)
        if identity is not None and identity != (key, *_edit_base_file_ident(file_path)):
            return
        max_slots = _unpack_stash_max_slots()
        with self._unpacked_raw_lock:
            if key in self._unpacked_raw_slots:
                del self._unpacked_raw_slots[key]
            self._unpacked_raw_slots[key] = unpacked
            # Also cap high-resolution mosaics regardless of the slot override.
            while (len(self._unpacked_raw_slots) > max_slots or
                   sum(getattr(getattr(u, "mosaic", None), "nbytes", 0)
                       for u in self._unpacked_raw_slots.values()) > 384 * 1024**2):
                self._unpacked_raw_slots.popitem(last=False)

    def _peek_unpacked_raw(self, file_path: str):
        """Return stashed unpack without consuming it (Adjust can share browse stash)."""
        return self._lookup_unpacked_raw(file_path, consume=False)

    def _take_unpacked_raw(self, file_path: str):
        return self._lookup_unpacked_raw(file_path, consume=True)

    def _lookup_unpacked_raw(self, file_path: str, *, consume: bool):
        key = os.path.normcase(os.path.abspath(file_path))
        with self._unpacked_raw_lock:
            unpacked = self._unpacked_raw_slots.get(key)
            if unpacked is not None:
                if consume:
                    self._unpacked_raw_slots.pop(key)
                else:
                    self._unpacked_raw_slots.move_to_end(key)
        identity = getattr(unpacked, "source_identity", None)
        if identity is not None and identity != (key, *_edit_base_file_ident(file_path)):
            with self._unpacked_raw_lock:
                if self._unpacked_raw_slots.get(key) is unpacked:
                    del self._unpacked_raw_slots[key]
            return None
        return unpacked

    @staticmethod
    def _adjustment_fingerprint(adj: dict, shape) -> tuple:
        """Fingerprint for the full-res adjusted memo and its peekers.

        Includes base-buffer shape so a half-size cache entry can never be
        served for a full-res request. Every non-numeric edit is folded in
        (hashed): a hand-picked key list lagged behind channel curves / heal /
        mask layers. Serials (mask alpha as base64 PNG) are hashed, not stored.
        """
        import hashlib as _hashlib

        numeric = []
        strings = _hashlib.sha1()
        for _k in sorted(adj.keys()):
            _v = adj[_k]
            if isinstance(_v, bool):
                strings.update(f"{_k}={int(_v)}\x00".encode())
            elif isinstance(_v, (int, float)):
                numeric.append((_k, round(float(_v), 4)))
            elif isinstance(_v, str):
                if _v:
                    strings.update(f"{_k}={_v}\x00".encode())
            elif _v is not None:
                # Live objects (MaskLayerStack under _mask_layers_obj): serialized
                # twin is already in the dict; identity notices a swap.
                strings.update(f"{_k}=obj{id(_v)}\x00".encode())
        return (tuple(numeric), strings.hexdigest(), shape)

    def _peek_adjusted_full(
        self, file_path: str, adj: dict, shape
    ) -> Optional[np.ndarray]:
        """Return a warm full-res adjusted buffer, or None. Non-blocking."""
        if adj is None or shape is None:
            return None
        norm = os.path.normcase(os.path.abspath(file_path or ""))
        adj_key = self._adjustment_fingerprint(adj, shape)
        with self._adjusted_full_lock:
            for n, k, buf in self._adjusted_full_slots:
                if n == norm and k == adj_key:
                    return buf
        return None

    def _apply_sidecar_if_needed(
        self,
        file_path: str,
        rgb_image: Optional[np.ndarray],
        *,
        force: bool = False,
    ) -> Optional[np.ndarray]:
        """Apply XMP sidecar adjustments on top of a base (unadjusted) RGB buffer.

        Memoized per (file, adjustment fingerprint, base buffer shape): see
        _adjusted_full_slots in __init__ for why.

        ``force=True`` skips the libraw-preview short-circuit so a deliberately
        downscaled interim buffer (progressive full apply) still gets edits.
        """
        if rgb_image is None:
            return None
        try:
            from raw_adjustments import is_array_already_adjusted

            if is_array_already_adjusted(rgb_image):
                return rgb_image
        except Exception:
            pass
        if not force:
            try:
                if self.cache.is_libraw_preview(file_path):
                    h, w = rgb_image.shape[:2]
                    from image_cache import memory_preview_max_edge
                    if max(h, w) <= memory_preview_max_edge():
                        return rgb_image
            except Exception:
                pass
        try:
            from gpu_gl_bridge import DeviceRgb

            if isinstance(rgb_image, DeviceRgb):
                # Editing still runs on host today; download only when needed.
                from raw_adjustments import (
                    is_default_adjustments,
                    load_adjustments_for_file,
                )

                adj = load_adjustments_for_file(file_path)
                if is_default_adjustments(adj):
                    return rgb_image
                rgb_image = rgb_image.to_numpy()
        except Exception:
            pass
        try:
            from raw_adjustments import (
                apply_adjustments_to_rgb,
                is_default_adjustments,
                load_adjustments_for_file,
            )

            adj = load_adjustments_for_file(file_path)
            if is_default_adjustments(adj):
                return rgb_image
            norm = os.path.normcase(os.path.abspath(file_path))
            adj_key = self._adjustment_fingerprint(adj, rgb_image.shape)
            import threading as _threading

            inflight_key = (norm, adj_key)
            mine = False
            while True:
                with self._adjusted_full_lock:
                    for n, k, buf in self._adjusted_full_slots:
                        if n == norm and k == adj_key:
                            return buf
                    waiter = self._adjusted_inflight.get(inflight_key)
                    if waiter is None:
                        self._adjusted_inflight[inflight_key] = _threading.Event()
                        mine = True
                if mine:
                    break
                # Another thread is computing this exact apply (same file,
                # same adjustments, same base shape): wait for it rather than
                # burning a second multi-second pass on a 32MP buffer.
                waiter.wait(timeout=60.0)
                # Loop: either the memo now has it, or the owner failed and we
                # become the owner on the next pass.

            try:
                import time as _time

                from perf_metrics import perf_mark

                _t0 = _time.perf_counter()
                src = rgb_image
                if getattr(src, "dtype", None) == np.uint16:
                    from fast_raw_decode import encoded_uint16_to_uint8

                    src = encoded_uint16_to_uint8(src)
                out = apply_adjustments_to_rgb(src, adj)
                perf_mark(
                    "sidecar_apply",
                    (_time.perf_counter() - _t0) * 1000.0,
                    file_path,
                    mp=rgb_image.shape[0] * rgb_image.shape[1] / 1e6,
                )
                with self._adjusted_full_lock:
                    # Keep one entry per file (the newest adj/shape) across up
                    # to 6 files: the previous 3-slot global list was evicted
                    # wholesale by neighbor prefetch, so revisits re-paid the
                    # full multi-second apply.
                    # In place: rebinding self._adjusted_full_slots would give
                    # this instance a private list again and unshare the memo.
                    kept = [
                        e for e in self._adjusted_full_slots if e[0] != norm
                    ][-5:]
                    kept.append((norm, adj_key, out))
                    self._adjusted_full_slots[:] = kept
                return out
            finally:
                with self._adjusted_full_lock:
                    ev = self._adjusted_inflight.pop(inflight_key, None)
                if ev is not None:
                    ev.set()
        except Exception:
            # Falling back to the UNADJUSTED image is a real answer to give a
            # caller, but it must not be a silent one: it looks identical to
            # "this photo has no edits", so a broken pipeline reads as a photo
            # the user never edited. Logged, and deliberately not cached --
            # caching the fallback would make one transient failure stick for
            # the rest of the session.
            import logging

            logging.getLogger(__name__).warning(
                "[EDIT] Sidecar apply failed for %s -- showing the unadjusted "
                "image. Edits are NOT lost; they are still in the sidecar.",
                os.path.basename(file_path or ""),
                exc_info=True,
            )
            return rgb_image

    def apply_sidecar_progressive(
        self,
        file_path: str,
        rgb_image: Optional[np.ndarray],
        *,
        cancel_check: Optional[Any] = None,
        on_interim: Optional[Any] = None,
    ) -> Optional[np.ndarray]:
        """Apply XMP edits with an optional preview-sized interim callback.

        For large bases (above ``memory_preview_max_edge``), downscale + apply
        first (~hundreds of ms) and invoke ``on_interim`` so the UI can paint
        demosaic-accurate edited pixels while the full-resolution apply
        (often 1–2s at 45MP) continues. Prefetch / default-adj callers should
        not use this — keep using ``_apply_sidecar_if_needed`` directly.

        Never writes adjusted pixels into ``full_image_cache`` (unadjusted
        base stays path-keyed; memo lives in ``_adjusted_full_slots``).
        Cross-platform: same path/normcase fingerprinting as the sync apply.
        """
        if rgb_image is None:
            return None

        def _cancelled() -> bool:
            try:
                return bool(cancel_check is not None and cancel_check())
            except Exception:
                return False

        try:
            from raw_adjustments import (
                is_default_adjustments,
                load_adjustments_for_file,
            )

            adj = load_adjustments_for_file(file_path)
            if is_default_adjustments(adj):
                return rgb_image
        except Exception:
            pass

        host = rgb_image
        try:
            from gpu_gl_bridge import DeviceRgb

            if isinstance(host, DeviceRgb):
                host = host.to_numpy()
        except Exception:
            pass

        if _cancelled():
            return None

        try:
            from image_cache import memory_preview_max_edge

            h, w = int(host.shape[0]), int(host.shape[1])
            cap = int(memory_preview_max_edge())
            if (
                on_interim is not None
                and cap > 0
                and max(h, w) > cap
            ):
                import cv2

                scale = cap / float(max(h, w))
                nw = max(1, int(round(w * scale)))
                nh = max(1, int(round(h * scale)))
                small = cv2.resize(host, (nw, nh), interpolation=cv2.INTER_AREA)
                if _cancelled():
                    return None
                interim = self._apply_sidecar_if_needed(
                    file_path, small, force=True
                )
                if interim is not None and not _cancelled():
                    try:
                        on_interim(interim)
                    except Exception:
                        logging.getLogger(__name__).debug(
                            "sidecar interim callback failed",
                            exc_info=True,
                        )
        except Exception:
            logging.getLogger(__name__).debug(
                "sidecar progressive interim failed",
                exc_info=True,
            )

        if _cancelled():
            return None
        return self._apply_sidecar_if_needed(file_path, host, force=True)

    def decode_raw_edit_base(
        self,
        file_path: str,
        use_full_resolution: bool = False,
        apply_lens_correction: bool = False,
        keep_extra: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Demosaic from RAW sensor data for the adjust panel.
        Returns 16-bit scene-linear RGB (never embedded JPEG; not cached for browse).
        Defaults to LibRaw half-size for responsive live editing.

        ``apply_lens_correction``: if True, undistort using a lensfun profile
        matched from this file's EXIF (see raw_lens_correction.py) -- applied
        once here, after orientation correction (so the Modifier sees the
        buffer's final width/height), not as a per-tick pipeline adjustment.

        ``keep_extra``: this is the next photo, decoded ahead. It may take the
        cache to three, so the photo just left stays ready to go back to.

        Always decodes in this process. LibRaw and the Rust code release the GIL,
        so the window stays smooth, while a helper process costs seconds to start
        and must send the whole picture back.
        """
        skip_key = os.path.normcase(os.path.abspath(file_path))
        # Half-size only: full-res export bases are too large to keep around.
        # Ident includes mtime/size so a replaced file on Windows/macOS
        # invalidates without relying on path alone.
        file_ident = _edit_base_file_ident(file_path)
        max_edge = 0 if use_full_resolution else _edit_base_max_edge()
        cache_key = (
            skip_key,
            bool(use_full_resolution),
            bool(apply_lens_correction),
            file_ident,
            int(max_edge),
        )
        if not use_full_resolution:
            with _EDIT_BASE_LRU_LOCK:
                cached = _EDIT_BASE_LRU.get(cache_key)
                if cached is not None:
                    _EDIT_BASE_LRU.move_to_end(cache_key)
                    return cached

        # Module-level in-flight dedup: concurrent identical requests (the
        # panel's base request racing a preview worker's, each on its OWN
        # UnifiedImageProcessor instance) share one decode instead of queueing
        # a redundant multi-hundred-ms unpack behind the global rawpy lock.
        dedup_key = (
            skip_key,
            bool(use_full_resolution),
            bool(apply_lens_correction),
            int(max_edge),
        )
        import threading as _threading

        mine = False
        while True:
            with _EDIT_BASE_INFLIGHT_LOCK:
                slot = _EDIT_BASE_INFLIGHT.get(dedup_key)
                if slot is None:
                    slot = {"event": _threading.Event(), "result": None, "done": False}
                    _EDIT_BASE_INFLIGHT[dedup_key] = slot
                    mine = True
            if mine:
                break
            slot["event"].wait(timeout=60.0)
            if not slot["done"]:
                # Owner still running past the wait timeout: keep waiting on
                # the same slot instead of becoming a duplicate second owner.
                continue
            if slot["result"] is not None:
                return slot["result"]
            # Owner failed: loop and try to become the owner.
            with _EDIT_BASE_INFLIGHT_LOCK:
                if _EDIT_BASE_INFLIGHT.get(dedup_key) is slot:
                    _EDIT_BASE_INFLIGHT.pop(dedup_key, None)
        try:
            result = self._decode_raw_edit_base_impl(
                file_path,
                skip_key,
                use_full_resolution=use_full_resolution,
                apply_lens_correction=apply_lens_correction,
            )
            if result is not None:
                # Fit the Camera Match curve here, on the decode worker, so
                # the Adjust panel / export only do a cache lookup.
                try:
                    from camera_match import ensure_curve

                    ensure_curve(file_path, result)
                except Exception:
                    pass
            if result is not None and not use_full_resolution:
                result = cap_working_edit_base(result)
                with _EDIT_BASE_LRU_LOCK:
                    _EDIT_BASE_LRU[cache_key] = result
                    _EDIT_BASE_LRU.move_to_end(cache_key)
                    limit = _edit_base_lru_max()
                    if keep_extra and limit > 1:
                        limit = max(3, limit)
                    while len(_EDIT_BASE_LRU) > limit:
                        _EDIT_BASE_LRU.popitem(last=False)
            slot["result"] = result
            return result
        finally:
            with _EDIT_BASE_INFLIGHT_LOCK:
                _EDIT_BASE_INFLIGHT.pop(dedup_key, None)
            slot["done"] = True
            slot["event"].set()

    @pooled
    def _decode_raw_edit_base_impl(
        self,
        file_path: str,
        skip_key: str,
        use_full_resolution: bool = False,
        apply_lens_correction: bool = False,
    ) -> Optional[np.ndarray]:
        from common_image_loader import dng_prefers_embedded_preview_first, is_raw_file
        from raw_tone_recovery import (
            edit_base_decode_params,
            linearize_reconstruct_edit_base,
        )

        try:
            # Linear DNGs this app wrote (noise stack / AI denoise): read the
            # 16-bit data directly with its BaselineExposure headroom, so the
            # result reopens exactly as it was saved. LibRaw would rescale it
            # to the data maximum and ignore BaselineExposure.
            try:
                from linear_dng import read_rawviewer_linear_dng

                own_dng = read_rawviewer_linear_dng(file_path, half_size=not use_full_resolution)
            except Exception:
                own_dng = None
            if own_dng is not None:
                return own_dng
            if not is_raw_file(file_path):
                try:
                    import cv2

                    # IMREAD_UNCHANGED, not IMREAD_COLOR: the latter forces
                    # 8-bit, so a 16-bit TIFF -- which is exactly what this
                    # app's own HDR merge, panorama and focus-stack export --
                    # reached the editor with 256 levels of the 65536 it had
                    # on disk. Push shadows on a merged HDR and it banded
                    # where the file would not have.
                    #
                    # The pipeline already accepts float32 [0,1]: that is what
                    # the RAW branch below returns. So >8-bit sources are
                    # normalised to float32 and travel the same high-precision
                    # path, while 8-bit files stay uint8 and cost nothing.
                    # Linear like the RAW branch, too: their display curve is
                    # taken off here, or Adjust would add it a second time.
                    if os.path.splitext(file_path)[1].lower() in _HEIF_EXTS:
                        heif = _decode_heif_edit_base(file_path)
                        # Upright already (libheif applies irot/imir): skip
                        # the EXIF rotation below, which would turn it twice.
                        if heif is None:
                            from common_image_loader import upright_rgb8

                            heif = upright_rgb8(file_path)  # AVIF, with Pillow's reader
                        return heif
                    raw_img = cv2_imread(file_path, cv2.IMREAD_UNCHANGED)
                    from color_profiles import file_profile
                    from common_image_loader import _turned, file_orientation, upright_rgb8

                    img = _normalise_raster_edit_base(raw_img, file_profile(file_path))
                    if img is None:
                        # Unreadable that way, or a depth this cannot place
                        # (int32, 16-bit CMYK, and so on). An 8-bit read, as in
                        # the viewer, is far better than refusing to open it.
                        return upright_rgb8(file_path)
                    # From the file: the cached EXIF says "upright" as soon as
                    # the gallery has stored a turned tile of this photo.
                    orient = file_orientation(file_path)
                    if orient != 1:
                        img = _turned(img, orient)
                    return np.ascontiguousarray(img)
                except Exception as exc:
                    logger.warning("Failed to decode raster edit base for %s: %s", file_path, exc)
                    return None

            exif_data = self.exif_extractor.extract_exif_data(file_path)
            half_size = not use_full_resolution
            # Reconstruct CFA highlights; browse brightness via
            # linearize_reconstruct_edit_base (no P-key exp_shift).
            edit_params = edit_base_decode_params(
                half_size=half_size, demosaic="AHD", for_file=file_path
            )

            rgb_image: Optional[np.ndarray] = None
            cam_mul_for_scale = None
            if skip_key not in _LIBRAW_UNSUPPORTED_PATHS:
                try:
                    import rawpy
                    from enhanced_raw_processor import (
                        _heavy_fallback_semaphore,
                        _rawpy_global_lock,
                    )
                    from fast_raw_decode import (
                        decode_half_from_unpacked,
                        params_supported_half,
                        try_fast_raw_decode,
                    )

                    # Prefer browse unpack stash (peek, don't consume) so
                    # opening Adjust skips a second unpack when possible.
                    # Reconstruct stays on the highlight rebuild; the clip/blend
                    # replica still rejects highlight mode 5.
                    stashed = self._peek_unpacked_raw(file_path)
                    if half_size:
                        if (
                            stashed is not None
                            and params_supported_half(edit_params, return_linear=True)
                        ):
                            try:
                                rgb_image = decode_half_from_unpacked(
                                    stashed, return_linear=True
                                )
                            except Exception as exc:
                                logging.getLogger(__name__).warning(
                                    "Half-size stash decode failed for %s: %s",
                                    os.path.basename(file_path),
                                    exc,
                                )
                                rgb_image = None
                    else:
                        # Full-res export / use_full_resolution bases: reuse
                        # the same mosaic and the existing GPU demosaic gate
                        # (CuPy / CUDA). Peek, don't take — browse still owns
                        # the stash for its 8-bit full-tier finish.
                        from edit_gpu_policy import (
                            finish_linear_edit_base_from_unpacked,
                        )

                        rgb_image = finish_linear_edit_base_from_unpacked(
                            stashed,
                            edit_params,
                        )

                    if rgb_image is None and stashed is not None:
                        from raw_highlights import postprocess_from_unpacked

                        decoded = {}
                        rgb_image = postprocess_from_unpacked(
                            stashed, edit_params, file_path, decoded
                        )
                        if rgb_image is not None:
                            cam_mul_for_scale = decoded.get("white_balance")

                    if rgb_image is None:
                        rgb_image = try_fast_raw_decode(
                            file_path,
                            edit_params,
                            rawpy_lock=_rawpy_global_lock,
                            return_linear=True,
                        )

                    if rgb_image is None:
                        from raw_highlights import postprocess
                        from rawpy_gil import warm_file_head

                        warm_file_head(file_path)
                        with _rawpy_global_lock:
                            raw_ctx = rawpy_imread_warm(file_path)
                        with raw_ctx as raw:
                            decoded: Dict[str, Any] = {}
                            with _heavy_fallback_semaphore:
                                rgb_image = postprocess(raw, edit_params, file_path, decoded)
                            # rawpy decodes the whole photo before it tells, so only
                            # ask when LibRaw has done that anyway.
                            cam_mul_for_scale = decoded.get("white_balance")
                            if cam_mul_for_scale is None:
                                cam_mul_for_scale = list(raw.camera_whitebalance or [])
                            elif len(cam_mul_for_scale) > 3 and cam_mul_for_scale[3] > 0:
                                # The scale goes by the lowest of all four.
                                r, g, b, g2 = cam_mul_for_scale
                                cam_mul_for_scale = [r, min(g, g2), b]
                    # Reconstruct shares Blend's max-normalized WB scale.
                    # Restore browse (min-normalized) midtones; values that
                    # hit the 16-bit ceiling become >1.0 headroom.
                    try:
                        from fast_raw_decode import get_corrected_camera_wb

                        mul = get_corrected_camera_wb(file_path) or cam_mul_for_scale
                        if mul is None and edit_params.get("user_wb"):
                            mul = edit_params.get("user_wb")
                        # The fast decode returns only pixels; read lightweight
                        # header WB once rather than triggering a 2nd AHD postprocess.
                        if mul is None and rgb_image is not None and rgb_image.dtype == np.uint16:
                            try:
                                from rawpy_gil import warm_file_head

                                warm_file_head(file_path)
                                with _rawpy_global_lock:
                                    raw_hdr = rawpy_imread_warm(file_path)
                                with raw_hdr as _rh:
                                    mul = list(_rh.camera_whitebalance or [])
                            except Exception as exc:
                                logging.getLogger(__name__).warning(
                                    "Could not read white balance for %s: %s",
                                    os.path.basename(file_path),
                                    exc,
                                )
                                mul = None
                    except Exception as exc:
                        logging.getLogger(__name__).warning(
                            "White balance lookup failed for %s: %s",
                            os.path.basename(file_path),
                            exc,
                        )
                        mul = cam_mul_for_scale
                    if rgb_image is not None and rgb_image.dtype == np.uint16:
                        measured = None
                        if int(edit_params.get("highlight_mode", 0) or 0) > 0:
                            from raw_tone_recovery import (
                                measure_reconstruct_browse_gain,
                                wb_multipliers_valid,
                            )

                            if not wb_multipliers_valid(mul):
                                try:
                                    measured = measure_reconstruct_browse_gain(
                                        file_path, edit_params, rgb_image
                                    )
                                except Exception as exc:
                                    logging.getLogger(__name__).warning(
                                        "Reconstruct browse gain failed for %s: %s",
                                        os.path.basename(file_path),
                                        exc,
                                    )
                                    measured = None
                        rgb_image = linearize_reconstruct_edit_base(
                            rgb_image, mul, gain=measured
                        )
                except Exception as libraw_err:
                    _unsup_cls = getattr(
                        sys.modules.get("rawpy"), "LibRawFileUnsupportedError", None
                    )
                    is_unsupported = (
                        (_unsup_cls is not None and isinstance(libraw_err, _unsup_cls))
                        or "unsupported" in str(libraw_err).lower()
                        or "not recognized" in str(libraw_err).lower()
                    )
                    if is_unsupported:
                        _mark_libraw_unsupported(skip_key)
                    logging.getLogger(__name__).warning(
                        "[EDIT] LibRaw linear decode failed for %s: %s",
                        os.path.basename(file_path),
                        libraw_err,
                    )
                    rgb_image = None

            if rgb_image is not None:
                if not exif_data or exif_data.get("orientation", 1) == 1:
                    exif_data = self.exif_extractor.extract_exif_data(file_path)
                orientation = exif_data.get("orientation", 1) if exif_data else 1
                if orientation != 1:
                    rgb_image = self._apply_orientation_correction(
                        rgb_image, orientation, exif_data
                    )
                if rgb_image is not None and not rgb_image.flags["C_CONTIGUOUS"]:
                    rgb_image = np.ascontiguousarray(rgb_image)
                if apply_lens_correction:
                    from raw_lens_correction import apply_lens_correction as _apply_lens_correction

                    rgb_image = _apply_lens_correction(rgb_image, exif_data)
                logging.getLogger(__name__).info(
                    "[EDIT] Linear edit base for %s (%dx%d, uint16=%s, half_size=%s)",
                    os.path.basename(file_path),
                    rgb_image.shape[1],
                    rgb_image.shape[0],
                    rgb_image.dtype == np.uint16,
                    half_size,
                )
                return rgb_image

            if dng_prefers_embedded_preview_first(file_path):
                # Browse uses embedded/TIFF frames; Adjust requires demosaic.
                logging.getLogger(__name__).warning(
                    "[EDIT] LibRaw unsupported for %s; no RAW demosaic base available",
                    os.path.basename(file_path),
                )
                return None

            # Nikon HE/HE* (and any other demosaic-failed NEF): no scene-linear
            # demosaic exists, so fall back to the embedded JPEG as the edit
            # base. It is 8-bit display-referred rather than scene-linear, so
            # white balance and highlight recovery have far less to work with
            # than on a real RAW base -- but every other adjustment (tone,
            # colour, masks, crop, detail) behaves exactly as it does on the
            # JPEG/TIFF editing path that already ships, and editing the
            # embedded JPEG beats the file being browse-only.
            if file_path.lower().endswith(".nef"):
                embedded = self._embedded_jpeg_edit_base(
                    file_path, use_full_resolution=use_full_resolution
                )
                if embedded is not None:
                    logging.getLogger(__name__).info(
                        "[EDIT] Embedded-JPEG edit base for %s (%dx%d, 8-bit) "
                        "-- no LibRaw demosaic available (HE/HE* or unsupported)",
                        os.path.basename(file_path),
                        embedded.shape[1],
                        embedded.shape[0],
                    )
                    return embedded
                logging.getLogger(__name__).warning(
                    "[EDIT] No demosaic base and no usable embedded JPEG for %s",
                    os.path.basename(file_path),
                )
                return None

            return None
        except Exception as e:
            logging.getLogger(__name__).error(
                "[EDIT] RAW edit base decode failed for %s: %s",
                os.path.basename(file_path),
                e,
                exc_info=True,
            )
            return None

    def lens_profile_available(self, file_path: str) -> bool:
        """
        Whether a lensfun profile matches this file's camera+lens -- gates
        whether the Adjust panel's lens-correction toggle is shown at all.
        Cheap on repeat calls: EXIF is SQLite-cached in extract_exif_data.
        """
        try:
            exif_data = self.exif_extractor.extract_exif_data(file_path)
            from raw_lens_correction import has_lens_profile

            return has_lens_profile(exif_data)
        except Exception:
            return False

    def _is_raw_file(self, file_path: str) -> bool:
        """檢查是否為 RAW 文件"""
        return is_raw_file(file_path)

    def _raw_thumbnail_extract_max_size(
        self,
        target_size: Optional[QSize],
        *,
        allow_heavy_fallback: bool,
    ) -> int:
        """Gallery grid uses disk tier (~512px); single-view CURRENT uses memory preview tier (~1920px)."""
        if target_size is not None:
            tw = int(target_size.width()) if target_size.width() > 0 else 512
            th = int(target_size.height()) if target_size.height() > 0 else 512
            return max(256, min(1024, tw, th))
        if allow_heavy_fallback:
            return memory_preview_max_edge()
        return disk_preview_max_edge()

    def _single_view_display_thumbnail(self, target_size: Optional[QSize], allow_heavy_fallback: bool) -> bool:
        return target_size is None and bool(allow_heavy_fallback)

    def _cached_preview_meets_display_tier(self, cached_thumb) -> bool:
        if cached_thumb is None:
            return False
        try:
            min_px = int(memory_preview_max_edge() * 0.85)
            if hasattr(cached_thumb, "shape"):
                return max(int(cached_thumb.shape[0]), int(cached_thumb.shape[1])) >= min_px
            if hasattr(cached_thumb, "width"):
                return max(int(cached_thumb.height()), int(cached_thumb.width())) >= min_px
        except Exception:
            pass
        return False

    def _cache_display_tier_result(
        self,
        file_path: str,
        thumbnail: np.ndarray,
        exif_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Memory-cache display-tier preview for preview-first warm opens only.

        Single ``put_preview`` copy (no duplicate thumbnail_cache write) so
        thumb+exif / full_pipeline cold paths are not penalized.
        """
        if thumbnail is None:
            return
        try:
            if self._cached_preview_meets_display_tier(
                self.cache.get_preview(file_path)
            ):
                return
            self.cache.put_preview(file_path, thumbnail)
        except Exception:
            pass
        if exif_data:
            try:
                cur = self.cache.get_exif(file_path)
                if cur is not None and not cur.get("minimal_preview_exif"):
                    return
                self.cache.put_exif(
                    file_path,
                    exif_data,
                    persist_disk=not bool(exif_data.get("minimal_preview_exif")),
                )
            except Exception:
                pass

    def cache_index_source_mipmap_tiers(
        self,
        file_path: str,
        thumbnail,
        *,
        exif_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Backfill preview/grid/thumbnail tiers so gallery/film strip/semantic share one decode.

        Thin wrapper over the shared ``publish_mipmap_tiers`` (common_image_loader.py) —
        kept as a method for call-site compatibility (image_load_manager.py). Unlike the
        old skip-if-any-tier-exists version, missing tiers are now backfilled
        independently (thumbnail-quality-tier PR-1: see docs/thumbnail-cache-unification-plan.md).
        """
        from common_image_loader import publish_mipmap_tiers

        publish_mipmap_tiers(
            file_path,
            thumbnail,
            exif_data=exif_data,
            cache=self.cache,
            source="gallery_or_single",
        )

    def _extract_raw_preview_before_full_exiftool(
        self,
        file_path: str,
        cached_exif: Optional[Dict[str, Any]],
        cached_thumb,
    ) -> Optional[Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]]:
        """Single rawpy open: embedded preview first, defer exiftool to a follow-up task."""
        if cached_exif is not None and self._cached_preview_meets_display_tier(cached_thumb):
            return cached_exif, cached_thumb
        import rawpy

        try:
            from enhanced_raw_processor import _rawpy_global_lock
            with _rawpy_global_lock:
                with rawpy_imread_warm(file_path) as raw:
                    max_size_val = self._raw_thumbnail_extract_max_size(
                        None, allow_heavy_fallback=True
                    )
                    thumb = cached_thumb
                    if not self._cached_preview_meets_display_tier(thumb):
                        thumb = self.thumbnail_extractor.extract_thumbnail_from_raw(
                            file_path,
                            max_size=max_size_val,
                            allow_scan_fallback=True,
                            raw_object=raw,
                        )
                    if thumb is None:
                        return None
                    exif = cached_exif
                    if exif is None or exif.get("minimal_preview_exif"):
                        exif = self.exif_extractor.build_minimal_raw_exif(file_path, raw)
                    if exif and exif.get("orientation", 1) != 1:
                        thumb = self._apply_orientation_correction(
                            thumb, exif["orientation"], exif
                        )
                    return exif, thumb
        except Exception:
            return None

    def ensure_display_tier_preview(
        self, file_path: str, thumbnail: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        """Upgrade sub-1400px worker thumbs to ~1920 embedded preview when possible."""
        if thumbnail is None or not self._is_raw_file(file_path):
            return thumbnail
        from common_image_loader import dng_prefers_embedded_preview_first
        is_pano_dng = dng_prefers_embedded_preview_first(file_path)
        try:
            min_px = 1024 if is_pano_dng else int(memory_preview_max_edge() * 0.85)
            if hasattr(thumbnail, "shape"):
                md = max(int(thumbnail.shape[0]), int(thumbnail.shape[1]))
            elif hasattr(thumbnail, "width"):
                md = max(int(thumbnail.width()), int(thumbnail.height()))
            else:
                return thumbnail
            if md >= min_px:
                return thumbnail
        except Exception:
            return thumbnail
        import logging

        logger = logging.getLogger(__name__)
        target = memory_preview_max_edge()
        try:
            from enhanced_raw_processor import extract_embedded_jpeg_by_scan

            scanned = extract_embedded_jpeg_by_scan(file_path, target)
            if scanned is not None:
                smd = max(int(scanned.shape[0]), int(scanned.shape[1]))
                if smd >= min_px:
                    # extract_embedded_jpeg_by_scan decodes the TIFF-IFD preview's raw
                    # pixels only -- the segment itself carries no orientation tag of
                    # its own (the container's main EXIF Orientation applies), so it
                    # must be applied here or this preview displays sideways/upside
                    # down whenever Orientation != 1.
                    try:
                        exif_data = self.cache.exif_cache.get(file_path)
                        if exif_data is None:
                            exif_data = self.exif_extractor.extract_exif_data(file_path)
                        orientation = (exif_data or {}).get("orientation", 1)
                        if orientation != 1:
                            scanned = self._apply_orientation_correction(
                                scanned, orientation, exif_data
                            )
                    except Exception:
                        pass
                    logger.info(
                        "[PREVIEW] Scan fallback raised preview to %dpx for %s",
                        smd,
                        os.path.basename(file_path),
                    )
                    return scanned
        except Exception:
            pass
        pair = self._extract_raw_preview_before_full_exiftool(file_path, None, None)
        if pair is not None and pair[1] is not None:
            thumb = pair[1]
            if hasattr(thumb, "shape"):
                smd = max(int(thumb.shape[0]), int(thumb.shape[1]))
                if smd >= min_px:
                    logger.info(
                        "[PREVIEW] Rawpy fallback raised preview to %dpx for %s",
                        smd,
                        os.path.basename(file_path),
                    )
                    return thumb
        half = self.try_half_size_display_preview(file_path)
        if half is not None:
            try:
                smd = max(int(half.shape[0]), int(half.shape[1]))
                if smd >= min_px:
                    logger.info(
                        "[PREVIEW] Half-size fallback raised preview to %dpx for %s",
                        smd,
                        os.path.basename(file_path),
                    )
                    return half
            except Exception:
                pass
        logger.warning(
            "[PREVIEW] Could not reach display tier (%dpx) for %s (stuck at %dpx)",
            min_px,
            os.path.basename(file_path),
            self._preview_buffer_max_dim(thumbnail),
        )
        return thumbnail

    def is_libraw_unsupported(self, file_path: str) -> bool:
        from common_image_loader import dng_prefers_embedded_preview_first
        if dng_prefers_embedded_preview_first(file_path):
            return True
        skip_key = os.path.normcase(os.path.abspath(file_path))
        return skip_key in _LIBRAW_UNSUPPORTED_PATHS

    @staticmethod
    def _preview_buffer_max_dim(buf) -> int:
        try:
            if hasattr(buf, "shape"):
                return max(int(buf.shape[0]), int(buf.shape[1]))
            if hasattr(buf, "width") and hasattr(buf, "height"):
                return max(int(buf.width()), int(buf.height()))
        except Exception:
            pass
        return 0

    def try_half_size_display_preview(self, file_path: str) -> Optional[np.ndarray]:
        """Fast LibRaw half-size decode when embedded JPEG tiers are unusable."""
        if not self._is_raw_file(file_path):
            return None
        import logging

        logger = logging.getLogger(__name__)
        target = memory_preview_max_edge()
        try:
            from enhanced_raw_processor import _rawpy_global_lock
            from fast_raw_decode import (
                decode_half_from_unpacked,
                params_supported_half,
                unpack_raw,
            )

            # Prefer the fast unpack path so a later full decode can reuse
            # the mosaic (same stash as fit-view half in _process_raw_image).
            # no_auto_bright=True is required by fast_raw_decode.params_supported_half.
            half_params = {
                "half_size": True,
                "use_camera_wb": True,
                "no_auto_bright": True,
                "output_bps": 8,
                "user_flip": 0,
            }
            rgb = None
            if params_supported_half(half_params):
                unpacked = unpack_raw(file_path, rawpy_lock=_rawpy_global_lock)
                if unpacked is not None:
                    try:
                        rgb = decode_half_from_unpacked(unpacked)
                    except Exception:
                        rgb = None
                    if rgb is not None:
                        self._stash_unpacked_raw(file_path, unpacked)
            if rgb is None:
                import rawpy
                from rawpy_gil import warm_file_head

                warm_file_head(file_path)
                with _rawpy_global_lock:
                    with rawpy_imread_warm(file_path) as raw:
                        rgb = raw.postprocess(
                            half_size=True,
                            use_camera_wb=True,
                            no_auto_bright=True,
                            output_bps=8,
                        )
            if rgb is None or rgb.size == 0:
                return None
            try:
                from raw_highlight_neutralize import neutralize_browse_highlights

                rgb = neutralize_browse_highlights(rgb)
            except Exception:
                pass
            from PIL import Image

            pil = Image.fromarray(rgb.astype("uint8"), "RGB")
            w, h = pil.size
            scale = min(target / max(w, h, 1), 1.0)
            if scale < 1.0:
                pil = pil.resize(
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    Image.Resampling.BILINEAR,
                )
            return np.array(pil)
        except Exception as exc:
            logger.debug(
                "Half-size display preview failed for %s: %s",
                os.path.basename(file_path),
                exc,
            )
            return None
    
    def process_thumbnail(self, file_path: str, allow_heavy_fallback: bool = True,
                          target_size: Optional[QSize] = None) -> Optional[np.ndarray]:
        """處理縮圖（統一接口）"""
        if self.cache.is_libraw_preview(file_path):
            prev = self.cache.get_preview(file_path)
            if prev is not None:
                from raw_adjustments import mark_array_as_already_adjusted
                # Downscale to target_size or grid size
                single_view_preview = self._single_view_display_thumbnail(
                    target_size, allow_heavy_fallback
                )
                if target_size is not None:
                    h, w = prev.shape[:2]
                    scale = min(target_size.width() / w, target_size.height() / h)
                    if scale < 1.0:
                        import cv2
                        prev = cv2.resize(
                            prev,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                elif not single_view_preview:
                    h, w = prev.shape[:2]
                    cap = 512
                    if max(h, w) > cap:
                        scale = cap / max(h, w)
                        import cv2
                        prev = cv2.resize(
                            prev,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                mark_array_as_already_adjusted(prev)
                return prev

        MAX_THUMB_DIM = 1024
        single_view_preview = self._single_view_display_thumbnail(
            target_size, allow_heavy_fallback
        )

        if not single_view_preview:
            grid = self.cache.get_grid(file_path)
            if grid is not None:
                return grid

        # 檢查快取
        cached = self.cache.get_thumbnail(file_path)
        if cached is not None:
            # Hard safety: never return an oversized "thumbnail" (e.g. RAW BITMAP thumb)
            try:
                if hasattr(cached, 'shape'):
                    h0, w0 = cached.shape[:2]
                    if max(h0, w0) > MAX_THUMB_DIM:
                        cached = None
            except Exception:
                cached = None

            if cached is not None and hasattr(cached, "shape"):
                # verify=True: feeds an orientation-match decision (worker thread).
                exif_data = self.cache.get_exif(file_path, verify=True)
                if exif_data is None:
                    exif_data = self.exif_extractor.extract_exif_data(file_path)
                if exif_data and not array_matches_exif_display(
                    cached.shape[1], cached.shape[0], exif_data
                ):
                    import logging

                    logging.getLogger(__name__).debug(
                        "Thumbnail orientation mismatch; re-extracting %s",
                        os.path.basename(file_path),
                    )
                    self.cache.thumbnail_cache.remove(file_path)
                    self.cache.disk_thumbnail_cache.remove(file_path)
                    cached = None

            if cached is not None:
                if single_view_preview and hasattr(cached, "shape"):
                    try:
                        if max(int(cached.shape[0]), int(cached.shape[1])) < int(
                            memory_preview_max_edge() * 0.85
                        ):
                            cached = None
                    except Exception:
                        pass
                elif hasattr(cached, "shape"):
                    try:
                        if max(int(cached.shape[0]), int(cached.shape[1])) < int(
                            disk_preview_max_edge() * 0.85
                        ):
                            cached = None
                    except Exception:
                        pass
                if cached is not None:
                    return cached

        # Gallery grid: disk tier (~512px). Single-view CURRENT: memory preview tier (~1920px).
        is_raw = self._is_raw_file(file_path)
        skip_key = os.path.normcase(os.path.abspath(file_path))
        if is_raw and skip_key in _LIBRAW_UNSUPPORTED_PATHS:
            return None
        if is_raw:
            max_size_val = self._raw_thumbnail_extract_max_size(
                target_size, allow_heavy_fallback=allow_heavy_fallback
            )
            thumbnail = self.thumbnail_extractor.extract_thumbnail_from_raw(
                file_path,
                max_size=max_size_val,
                allow_scan_fallback=allow_heavy_fallback,
            )
        else:
            thumbnail = self.thumbnail_extractor.extract_thumbnail_from_image(
                file_path,
                # A gallery tile is stored at the grid size; reading more than
                # that only to shrink it again was most of the cost.
                max_size=MAX_THUMB_DIM if single_view_preview else disk_preview_max_edge(),
                target_size=target_size
            )
        
        decoded_raw_thumbnail = False
        if thumbnail is None:
            if allow_heavy_fallback and is_raw:
                # Fallback: If no embedded thumbnail found, or it was rejected as too small,
                # do a fast half-size RAW decode to get a high-quality thumbnail.
                try:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.debug(f"No usable thumbnail for {file_path}, falling back to fast RAW decode")
                    
                    # Prefer the shared unpack stash so a later fit/full decode
                    # can reuse the mosaic. Fall back to rawpy if the fast path
                    # cannot handle this file.
                    thumbnail = None
                    try:
                        from enhanced_raw_processor import _rawpy_global_lock
                        from fast_raw_decode import (
                            decode_half_from_unpacked,
                            params_supported_half,
                            unpack_raw,
                        )

                        half_params = {
                            "half_size": True,
                            "use_camera_wb": True,
                            "no_auto_bright": True,
                            "output_bps": 8,
                            "user_flip": 0,
                        }
                        if params_supported_half(half_params):
                            unpacked = unpack_raw(
                                file_path, rawpy_lock=_rawpy_global_lock
                            )
                            if unpacked is not None:
                                thumbnail = decode_half_from_unpacked(unpacked)
                                if thumbnail is not None:
                                    decoded_raw_thumbnail = True
                                    self._stash_unpacked_raw(file_path, unpacked)
                    except Exception:
                        thumbnail = None
                    if thumbnail is None:
                        params = self.raw_processor.get_optimized_processing_params(file_path, None)
                        params['half_size'] = True
                        params['user_flip'] = 0 # Handle orientation manually

                        import rawpy
                        from enhanced_raw_processor import _rawpy_global_lock, _heavy_fallback_semaphore
                        with _rawpy_global_lock:
                            raw_ctx = rawpy_imread_warm(file_path)
                        with raw_ctx as raw:
                            with _heavy_fallback_semaphore:
                                thumbnail = raw.postprocess(**params)
                        if thumbnail is not None:
                            decoded_raw_thumbnail = True
                except Exception as e:
                    import logging
                    logger = logging.getLogger(__name__)
                    _mark_libraw_unsupported(skip_key)
                    logger.warning(f"Heavy thumbnail fallback failed for {file_path}: {e}")
                    return None
            else:
                return None

        # Non-RAW reader path can return QImage directly.
        from_qimage_autotransform = False
        if isinstance(thumbnail, QImage):
            from enhanced_raw_processor import _qimage_to_rgb_array

            from_qimage_autotransform = True
            rgb = _qimage_to_rgb_array(thumbnail)
            if rgb is None:
                return None
            thumbnail = rgb

        # For RAW or fallback paths that return np.ndarray:
        # 獲取 EXIF 數據以獲取 orientation (verify=True: rotates pixels; worker thread)
        exif_data = self.cache.get_exif(file_path, verify=True)
        if exif_data is None or exif_data.get("minimal_preview_exif"):
            if single_view_preview and self._is_raw_file(file_path):
                try:
                    import rawpy

                    from enhanced_raw_processor import _rawpy_global_lock
                    with _rawpy_global_lock:
                        with rawpy_imread_warm(file_path) as raw:
                            exif_data = self.exif_extractor.build_minimal_raw_exif(
                                file_path, raw
                            )
                except Exception:
                    exif_data = None
            else:
                exif_data = None
        if exif_data is None:
            exif_data = self.exif_extractor.extract_exif_data(file_path)
        decoder_baked_exif = from_qimage_autotransform or (
            not is_raw and thumbnail is not None
        )
        if decoder_baked_exif and exif_data:
            from common_image_loader import mark_exif_pixels_display_oriented

            exif_data = mark_exif_pixels_display_oriented(exif_data)
            self.cache.put_exif(file_path, exif_data, persist_disk=False)
        orientation = exif_data.get('orientation', 1) if exif_data else 1
        if orientation != 1 and not decoder_baked_exif:
            thumbnail = self._apply_orientation_correction(thumbnail, orientation, exif_data)
        if exif_data and exif_data.get("minimal_preview_exif"):
            self.cache.put_exif(file_path, exif_data, persist_disk=False)
        
        # Apply XMP adjustments if they exist and are not default
        try:
            from raw_adjustments import (
                load_adjustments_for_file,
                is_default_adjustments,
                apply_adjustments_to_rgb,
                sidecar_adjustments_enabled,
            )
            if sidecar_adjustments_enabled() and thumbnail is not None:
                adj = load_adjustments_for_file(file_path)
                if adj and not is_default_adjustments(adj):
                    if not isinstance(thumbnail, np.ndarray):
                        if isinstance(thumbnail, QImage):
                            from_qimage_autotransform = True
                            from enhanced_raw_processor import _qimage_to_rgb_array
                            rgb = _qimage_to_rgb_array(thumbnail)
                            if rgb is not None:
                                thumbnail = rgb
                    if isinstance(thumbnail, np.ndarray):
                        thumbnail = apply_adjustments_to_rgb(thumbnail, adj)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Failed to apply sidecar adjustments to thumbnail for {file_path}: {e}"
            )
        
        try:
            from PIL import Image
            import io
            
            if not isinstance(thumbnail, np.ndarray):
                return thumbnail
                
            if thumbnail.dtype != np.uint8:
                thumbnail = thumbnail.astype(np.uint8)

            if decoded_raw_thumbnail:
                try:
                    from raw_highlight_neutralize import neutralize_browse_highlights

                    thumbnail = neutralize_browse_highlights(thumbnail)
                except Exception:
                    pass
            
            if len(thumbnail.shape) == 2:
                pil_img = Image.fromarray(thumbnail, 'L').convert('RGB')
            elif len(thumbnail.shape) == 3:
                pil_img = Image.fromarray(thumbnail, 'RGB')
            else:
                return thumbnail

            # --- Structured Mipmap (Multi-Scale) Caching Pipeline ---
            w, h = pil_img.size

            from common_image_loader import encode_tile_bytes

            preview_pil = None
            grid_pil = None
            thumb_pil = None

            if single_view_preview:
                pv_max = memory_preview_max_edge()
                if w <= pv_max and h <= pv_max:
                    preview_pil = pil_img
                else:
                    scale_1 = min(pv_max / w, pv_max / h)
                    new_w1 = max(1, int(w * scale_1))
                    new_h1 = max(1, int(h * scale_1))
                    preview_pil = pil_img.resize(
                        (new_w1, new_h1), Image.Resampling.HAMMING
                    )
                self.cache.put_preview(file_path, np.array(preview_pil))

            grid_max = disk_preview_max_edge()
            if w <= grid_max and h <= grid_max:
                grid_pil = pil_img
            else:
                scale_2 = min(grid_max / w, grid_max / h)
                new_w2 = max(1, int(w * scale_2))
                new_h2 = max(1, int(h * scale_2))
                grid_pil = pil_img.resize((new_w2, new_h2), Image.Resampling.HAMMING)

            self.cache.put_grid(
                file_path, np.array(grid_pil), encode_tile_bytes(grid_pil)
            )

            if w <= 256 and h <= 256:
                thumb_pil = pil_img
            else:
                scale_3 = min(256 / w, 256 / h)
                new_w3 = max(1, int(w * scale_3))
                new_h3 = max(1, int(h * scale_3))
                thumb_pil = pil_img.resize((new_w3, new_h3), Image.Resampling.HAMMING)

            thumb_np = np.array(thumb_pil)
            self.cache.put_thumbnail(
                file_path, thumb_np, encode_tile_bytes(thumb_pil)
            )

            # Single-view: return screen-preview tier; gallery/preload: return grid tier.
            if single_view_preview:
                return np.array(preview_pil)
            return np.array(grid_pil)
            
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Error processing structured mipmaps with PIL: {e}")
            self.cache.put_thumbnail(file_path, thumbnail)
            return thumbnail

    
    def process_full_image(self, file_path: str, 
                          use_full_resolution: bool = False,
                          executor: Optional[Any] = None,
                          apply_sidecar_adjustments: Optional[bool] = None) -> Optional[Union[np.ndarray, QPixmap]]:
        """處理完整圖像（統一接口）"""
        if apply_sidecar_adjustments is None:
            from raw_adjustments import sidecar_adjustments_enabled

            apply_sidecar_adjustments = sidecar_adjustments_enabled()
        # 檢查快取
        # CRITICAL: For RAW files, only check full_image cache, not pixmap cache
        # This ensures RAW files always go through proper processing with orientation correction
        is_raw = self._is_raw_file(file_path)
        
        if use_full_resolution:
            cached_image = self.cache.get_full_image(file_path)
            if cached_image is not None:
                # Orientation verification for cache hit -- use cached EXIF;
                # re-extracting on every worker hit was adding avoidable delay.
                exif_data = self.cache.get_exif(file_path, verify=False)
                if exif_data is None:
                    exif_data = self.exif_extractor.extract_exif_data(file_path)
                orientation = exif_data.get('orientation', 1) if exif_data else 1
                
                if hasattr(cached_image, 'shape'):
                    h, w = cached_image.shape[:2]

                    # Check for orientation mismatch (Portrait metadata but Landscape cached image)
                    if orientation in (6, 8) and w > h:
                        if _verbose_orientation_logs():
                            # print(f"[ORIENTATION] UnifiedImageProcessor: Cached full_image for {os.path.basename(file_path)} is UNROTATED (stale). Re-processing.")
                            pass
                        cached_image = None

                    # RAW files: a prior half-size decode must never satisfy a
                    # full-resolution request. Half tiles go to preview/grid
                    # only (see _process_raw_image); if a stale half buffer
                    # somehow remains under this key, reject it here.
                    if cached_image is not None and is_raw:
                        if not image_covers_sensor_resolution(w, h, exif_data):
                            if _verbose_orientation_logs():
                                pass
                            cached_image = None

                    # An embedded-JPEG stand-in (see _try_full_embedded_raw_
                    # preview) can reach/exceed sensor resolution in pixel
                    # count while still not being the app's own RAW-decoded
                    # pixels -- by dimensions alone it is indistinguishable
                    # from a true decode, which previously made this cache
                    # hit permanently short-circuit every subsequent
                    # use_full_resolution=True request (idle-decode-after-nav
                    # -pause, zoom-to-actual, ...) with the JPEG forever,
                    # never reaching the real fast_raw_decode/rawpy pipeline
                    # below. Reject it here exactly once so the request falls
                    # through to _process_raw_image, which (via the same
                    # full_image_is_embedded_jpeg flag) knows this is a
                    # repeat ask and skips its own JPEG shortcut to produce
                    # the true decode instead.
                    if cached_image is not None and is_raw:
                        if self.cache.full_image_is_embedded_jpeg(file_path):
                            cached_image = None

                    if cached_image is not None:
                        if _verbose_orientation_logs():
                            # print(f"[ORIENTATION] Using VALID cached full_image for {os.path.basename(file_path)}. Shape: {w}x{h}")
                            pass
                        if apply_sidecar_adjustments:
                            return self._apply_sidecar_if_needed(file_path, cached_image)
                        return cached_image
                else:
                    return cached_image

        
        # Only check pixmap cache for non-RAW files
        if not is_raw:
            cached_pixmap = self.cache.get_pixmap(file_path)
            if cached_pixmap is not None:
                # A full-resolution request must not be satisfied by a
                # preview-sized cache entry. The fit view caches a
                # memory_preview_max_edge()-capped pixmap under the same key;
                # returning it here unconditionally meant zooming into any
                # image larger than the preview cap (e.g. a 32888x8470
                # panorama cached at 2304px) re-delivered the small preview
                # forever -- instant "Pixmap ready" events, never an on-screen
                # upgrade, blur at 100%.
                if not use_full_resolution or self._pixmap_covers_file_resolution(
                    file_path, cached_pixmap
                ):
                    return cached_pixmap
        else:
            # For RAW files, don't use cached pixmap - always process fresh
            if _verbose_orientation_logs():
                # print(f"[ORIENTATION] RAW file {os.path.basename(file_path)} - skipping pixmap cache, will process as RAW")
                pass
        
        # 處理圖像
        if is_raw:
            base = self._process_raw_image(file_path, use_full_resolution, executor=executor)
            if apply_sidecar_adjustments:
                return self._apply_sidecar_if_needed(file_path, base)
            return base
        else:
            return self._process_regular_image(
                file_path, use_full_resolution=use_full_resolution
            )
    
    def _pixmap_covers_file_resolution(self, file_path: str, pixmap) -> bool:
        """True when ``pixmap`` is at (or near) the file's native resolution.

        Native size comes from a header-only QImageReader probe (~ms, no pixel
        decode). Dimensions are compared sorted so an EXIF-rotated pixmap
        (swapped w/h) still matches. Unknown native size accepts the cache
        (never force a redecode on a file we cannot even probe), and a pixmap
        already at the loader's own safety cap (_regular_image_max_edge) is
        accepted too -- it is the largest this app will ever produce for the
        file, so rejecting it would just re-run an expensive decode into the
        same result.
        """
        try:
            from common_image_loader import pixmap_covers_requested_edge

            return pixmap_covers_requested_edge(file_path, pixmap, 0)
        except Exception:
            return True

    def _try_full_embedded_raw_preview(
        self, file_path: str, exif_data: Optional[Dict[str, Any]]
    ) -> Optional[np.ndarray]:
        """
        Return oriented embedded JPEG when it covers sensor resolution; cache as preview + full.
        """
        if not use_full_embedded_raw_preview():
            return None

        for cached in (
            self.cache.get_full_image(file_path),
            self.cache.get_preview(file_path),
        ):
            if cached is not None:
                h, w = cached.shape[:2]
                if image_covers_sensor_resolution(w, h, exif_data):
                    return cached

        embedded = self.thumbnail_extractor.extract_embedded_native_preview(file_path)
        if embedded is None:
            return None

        h, w = embedded.shape[:2]
        if not image_covers_sensor_resolution(w, h, exif_data):
            return None

        orientation = exif_data.get("orientation", 1) if exif_data else 1
        if orientation != 1:
            embedded = self._apply_orientation_correction(embedded, orientation, exif_data)

        self.cache.put_full_image(file_path, embedded)
        self.cache.mark_full_image_source(file_path, is_embedded_jpeg=True)

        # The downsampled "preview tier" cache entry isn't needed for this
        # call's return value (the caller wants the full-res array right
        # now) -- computing it (a PIL HAMMING resize of the full embedded
        # JPEG, ~200ms for a 60MP source) was previously blocking the
        # return, adding that entire cost to time-to-first-pixel for no
        # benefit. Populate it in the background instead; LRUCache.put is
        # thread-safe, and this only ever produces a lower-priority cache
        # entry nothing is blocked waiting on.
        def _populate_preview_tier_async(arr: np.ndarray = embedded) -> None:
            try:
                preview_tier = self._preview_tier_from_embedded(arr)
                self.cache.put_preview(file_path, preview_tier)
            except Exception:
                pass

        import concurrent.futures
        
        # Lazy initialization of module-level executor to prevent unbounded thread churn
        global _preview_executor
        if '_preview_executor' not in globals():
            _preview_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="preview-tier")
            
        _preview_executor.submit(_populate_preview_tier_async, embedded)

        import logging

        logging.getLogger(__name__).info(
            "[PREVIEW] Using full-resolution embedded JPEG for %s (%dx%d)",
            os.path.basename(file_path),
            embedded.shape[1],
            embedded.shape[0],
        )
        return embedded

    @staticmethod
    def _preview_tier_from_embedded(embedded: np.ndarray) -> np.ndarray:
        """Store a memory-budget preview tier separately from the sensor-sized buffer."""
        max_edge = memory_preview_max_edge()
        h, w = embedded.shape[:2]
        if max(h, w) <= max_edge:
            return embedded
        scale = max_edge / float(max(h, w))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        try:
            from PIL import Image

            pil = Image.fromarray(embedded)
            pil = pil.resize((new_w, new_h), Image.Resampling.HAMMING)
            return np.asarray(pil)
        except Exception:
            return embedded

    def _process_raw_image(self, file_path: str, 
                          use_full_resolution: bool = False,
                          executor: Optional[Any] = None) -> Optional[np.ndarray]:
        """處理 RAW 圖像"""
        libraw_first = use_libraw_consistent_preview_first(file_path)
        skip_key = os.path.normcase(os.path.abspath(file_path))
        from common_image_loader import dng_prefers_embedded_preview_first
        if dng_prefers_embedded_preview_first(file_path):
            _mark_libraw_unsupported(skip_key)
        if skip_key in _LIBRAW_UNSUPPORTED_PATHS:
            cached = self.cache.get_preview(file_path)
            if cached is None:
                cached = self.cache.get_full_image(file_path)
            if cached is not None:
                cached_dim = max(cached.shape[0], cached.shape[1]) if hasattr(cached, "shape") else 0
                if cached_dim >= 1024:
                    return cached
            exif_data = self.exif_extractor.extract_exif_data(file_path)

            # Full-resolution request: prefer sensor-covering embeds / PIL TIFF.
            # Fit-view request: still must extract a displayable embed -- LibRaw
            # can never demosaic these files. Returning None here was a regression
            # for HE/HE* NEF: a stages={'full'} fit-view task (e.g. after
            # quality_on_screen or RAW-mode consistent-fit) emitted a false
            # "unsupported or corrupt" error when the in-memory cache had been
            # evicted by gallery preload, even though the embedded JPEG decodes
            # fine on the next paint.
            if use_full_resolution:
                # First try decoding the full image via PIL TIFF reader (useful for linear/composite DNG panoramas)
                try:
                    from PIL import Image
                    with Image.open(file_path) as im:
                        best_w = best_h = 0
                        best_idx = -1
                        n_frames = getattr(im, "n_frames", 1)
                        for idx in range(n_frames):
                            im.seek(idx)
                            w, h = im.size
                            if w * h > best_w * best_h:
                                best_w, best_h = w, h
                                best_idx = idx
                        if best_idx >= 0 and best_w >= 1024:
                            im.seek(best_idx)
                            rgb_im = im.convert("RGB")
                            full_pixels = np.array(rgb_im)
                            orientation = exif_data.get("orientation", 1) if exif_data else 1
                            if orientation != 1:
                                full_pixels = self._apply_orientation_correction(
                                    full_pixels, orientation, exif_data
                                )
                            self.cache.put_full_image(file_path, full_pixels)
                            self.cache.mark_full_image_source(file_path, is_embedded_jpeg=False)
                            self.cache.put_preview(file_path, full_pixels)
                            import logging
                            logging.getLogger(__name__).info(
                                "[FULL_RES] Successfully loaded full resolution DNG panorama via PIL TIFF reader: %dx%d",
                                best_w, best_h
                            )
                            return full_pixels
                except Exception as pil_e:
                    import logging
                    logging.getLogger(__name__).warning(
                        "[FULL_RES] PIL TIFF decode fallback failed/unsupported for %s: %s",
                        os.path.basename(file_path), pil_e
                    )

                full_embedded = self._try_full_embedded_raw_preview(file_path, exif_data)
                if full_embedded is not None:
                    return full_embedded

            # If that didn't work (due to resolution coverage reject or workflow toggle),
            # extract the largest native preview since LibRaw can't demosaic this file anyway.
            #
            # NOTE: deliberately NOT marked via mark_full_image_source here.
            # This whole branch is reached only for skip_key already in
            # _LIBRAW_UNSUPPORTED_PATHS (X-Trans, NEF HE, corrupt/composite
            # DNG, ...) -- the embedded preview is the permanent, only
            # available "full" tier for these files; there is no true
            # decode to ever upgrade to, so tagging it as an embedded-JPEG
            # stand-in would just make the idle-decode-after-nav-pause
            # timer re-queue a pointless (if cheap, cache-hit) background
            # request forever with nothing to gain.
            native_preview = self.thumbnail_extractor.extract_embedded_native_preview(file_path)
            if native_preview is not None:
                orientation = exif_data.get("orientation", 1) if exif_data else 1
                if orientation != 1:
                    native_preview = self._apply_orientation_correction(
                        native_preview, orientation, exif_data
                    )
                self.cache.put_preview(file_path, native_preview)
                if use_full_resolution:
                    self.cache.put_full_image(file_path, native_preview)
                return native_preview

            mem_max = memory_preview_max_edge()
            preview = self.thumbnail_extractor.extract_preview_from_raw(
                file_path, max_size=mem_max
            )
            if preview is not None:
                orientation = (
                    exif_data.get("orientation", 1) if exif_data else 1
                )
                if orientation != 1:
                    preview = self._apply_orientation_correction(
                        preview, orientation, exif_data
                    )
                self.cache.put_preview(file_path, preview)
                return preview
            try:
                from enhanced_raw_processor import extract_embedded_jpeg_by_scan

                scanned = extract_embedded_jpeg_by_scan(file_path, mem_max)
                if scanned is not None:
                    orientation = (
                        exif_data.get("orientation", 1) if exif_data else 1
                    )
                    if orientation != 1:
                        scanned = self._apply_orientation_correction(
                            scanned, orientation, exif_data
                        )
                    self.cache.put_preview(file_path, scanned)
                    return scanned
            except Exception:
                pass
            return None
        try:
            # 獲取 EXIF 數據（用於處理參數）
            exif_data = self.exif_extractor.extract_exif_data(file_path)

            # 處理文件大小以決定處理策略
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            use_fast_processing = file_size_mb > 20 and not use_full_resolution

            # Full-resolution path only: accept sensor-covering embedded JPEG.
            # For fit-view / non-full, skip (would pin 30–60MP arrays in RAM).
            #
            # Only take the embedded-JPEG shortcut the FIRST time this file's
            # full tier is requested. A repeat use_full_resolution=True
            # request for a file whose full_image is already an embedded-JPEG
            # stand-in (full_image_is_embedded_jpeg) means the caller
            # deliberately wants the true pixels now -- but ONLY in the RAW
            # (libraw_first) workflow. In the non-RAW / embedded-JPEG workflow
            # that stand-in *is* the intended full image; demosaicing on
            # zoom/idle made non-RAW browsing look like LibRaw and feel slow.
            if use_full_resolution:
                if not self.cache.full_image_is_embedded_jpeg(file_path):
                    full_embedded = self._try_full_embedded_raw_preview(file_path, exif_data)
                    if full_embedded is not None:
                        return full_embedded
                elif not libraw_first:
                    cached_full = self.cache.get_full_image(file_path)
                    if cached_full is not None:
                        return cached_full
                    full_embedded = self._try_full_embedded_raw_preview(file_path, exif_data)
                    if full_embedded is not None:
                        return full_embedded
            else:
                # Prefer preview-max-edge embedded/scanned JPEG before demosaic.
                mem_max = memory_preview_max_edge()
                cached_preview = self.cache.get_preview(file_path)
                if cached_preview is not None:
                    return cached_preview
                if not libraw_first:
                    preview = self.thumbnail_extractor.extract_preview_from_raw(
                        file_path, max_size=mem_max
                    )
                    if preview is not None:
                        h, w = preview.shape[:2]
                        fit_min = max(1024, int(mem_max * 0.75))
                        if max(h, w) >= fit_min:
                            orientation = (
                                exif_data.get("orientation", 1) if exif_data else 1
                            )
                            if orientation != 1:
                                preview = self._apply_orientation_correction(
                                    preview, orientation, exif_data
                                )
                            self.cache.put_preview(file_path, preview)
                            return preview
                    try:
                        from enhanced_raw_processor import extract_embedded_jpeg_by_scan

                        scanned = extract_embedded_jpeg_by_scan(file_path, mem_max)
                        if scanned is not None:
                            orientation = (
                                exif_data.get("orientation", 1) if exif_data else 1
                            )
                            if orientation != 1:
                                scanned = self._apply_orientation_correction(
                                    scanned, orientation, exif_data
                                )
                            self.cache.put_preview(file_path, scanned)
                            return scanned
                    except Exception:
                        pass
            
            # 處理 RAW 文件
            # Check if we should use Preview (embedded JPEG) instead of processing RAW
            if not use_full_resolution and not libraw_first:
               if skip_key in _LIBRAW_UNSUPPORTED_PATHS:
                   return self.cache.get_preview(file_path)
               # Remaining demosaic fallthrough when embed was too small / missing.
               if _verbose_orientation_logs():
                   print("[PREVIEW] Preview extraction failed, falling back to RAW processing")

            # 獲取處理器參數
            params = self.raw_processor.get_optimized_processing_params(
                file_path, exif_data
            )
            
            # 根據需求調整參數
            if use_fast_processing:
                params['half_size'] = True

            # LibRaw-first: first fit view uses same pipeline as zoom (half-res decode is faster than full demosaic)
            if libraw_first and not use_full_resolution:
                params['half_size'] = True
            
            if use_full_resolution:
                params['half_size'] = False
                params['output_bps'] = 8  # 8-bit 足夠顯示
            
            # CRITICAL: Force rawpy to ignore EXIF orientation
            params['user_flip'] = 0
            
            # Fast full-res decode: LibRaw unpack + cv2 SIMD pixel math with
            # exact LibRaw color parity (see src/fast_raw_decode.py; gate:
            # scripts/test/fast_raw_decode_parity_gate.py). 1.4-1.7x faster than
            # the rawpy LINEAR path below with better demosaic quality (EA
            # vs bilinear). Returns None for unsupported sensors (X-Trans,
            # ...) or mismatched params -- everything below is the unchanged
            # fallback. RAWVIEWER_FAST_RAW_DECODE=0 disables.
            rgb_image = None

            def _load_task_cancelled() -> bool:
                try:
                    from image_load_manager import worker_thread_local

                    t = getattr(worker_thread_local, "task", None)
                    return bool(t is not None and t.is_cancelled())
                except Exception:
                    return False

            if use_full_resolution or params.get('half_size'):
                from enhanced_raw_processor import _rawpy_global_lock as _fast_lock
                from fast_raw_decode import (
                    DecodeCancelled,
                    decode_half_from_unpacked,
                    finish_full_decode,
                    params_supported,
                    params_supported_half,
                    prefer_gpu_decode_enabled,
                    try_fast_raw_decode,
                    unpack_raw,
                )

                try:
                    if use_full_resolution:
                        # Reuse the unpack stashed by this file's fit-view
                        # half decode (if any): skips the second LibRaw
                        # unpack, leaving only demosaic + color math.
                        unpacked = self._take_unpacked_raw(file_path)
                        if unpacked is not None and params_supported(params):
                            import logging

                            logging.getLogger(__name__).info(
                                "[FAST_RAW] full tier from stashed unpack: %s",
                                os.path.basename(file_path),
                            )
                            try:
                                rgb_image = finish_full_decode(
                                    unpacked,
                                    cancel_check=_load_task_cancelled,
                                    prefer_gpu=False,
                                    return_encoded16=True,
                                )
                            except DecodeCancelled:
                                raise
                            except Exception as e:
                                # finish_full_decode() has no internal
                                # safety net (unlike try_fast_raw_decode
                                # below) -- a demosaic/matrix failure on the
                                # stashed unpack (e.g. an odd-dimension or
                                # unusual-CFA sensor that unpack_raw's own
                                # checks let through) must not propagate and
                                # abort the whole decode with nothing
                                # displayed; fall through to try_fast_raw_
                                # decode / rawpy below instead.
                                logging.getLogger(__name__).warning(
                                    "[FAST_RAW] finish_full_decode failed for %s, "
                                    "falling back: %s",
                                    os.path.basename(file_path),
                                    e,
                                )
                                rgb_image = None
                        if rgb_image is None:
                            rgb_image = try_fast_raw_decode(
                                file_path,
                                params,
                                rawpy_lock=_fast_lock,
                                cancel_check=_load_task_cancelled,
                                return_encoded16=True,
                            )
                    elif params_supported_half(params):
                        # Fit-view half tier via the fast pixel path so the
                        # unpack can be stashed for the deferred full decode.
                        # Marginal cost over rawpy half_size is ~0 (both are
                        # unpack-bound); any failure falls through to the
                        # unchanged rawpy half decode below.
                        unpacked = unpack_raw(file_path, rawpy_lock=_fast_lock)
                        if unpacked is not None:
                            try:
                                rgb_image = decode_half_from_unpacked(
                                    unpacked,
                                    cancel_check=_load_task_cancelled,
                                    return_encoded16=True,
                                )
                            except DecodeCancelled:
                                raise
                            except Exception as e:
                                # Same rationale as finish_full_decode above:
                                # decode_half_from_unpacked() has no internal
                                # safety net either. Leave rgb_image None so
                                # the unchanged rawpy half decode below runs.
                                import logging

                                logging.getLogger(__name__).warning(
                                    "[FAST_RAW] decode_half_from_unpacked failed "
                                    "for %s, falling back: %s",
                                    os.path.basename(file_path),
                                    e,
                                )
                                rgb_image = None
                            if rgb_image is not None:
                                self._stash_unpacked_raw(file_path, unpacked)
                            elif unpacked is not None:
                                # Decode failed but unpack succeeded — keep
                                # mosaic for a later full-tier finish.
                                self._stash_unpacked_raw(file_path, unpacked)
                except DecodeCancelled:
                    # The owning prefetch task was cancelled (e.g. user
                    # navigated); abort the whole decode instead of falling
                    # back to a slower rawpy decode nobody wants anymore.
                    import logging

                    logging.getLogger(__name__).info(
                        "[FAST_RAW] decode aborted mid-flight (task cancelled): %s",
                        os.path.basename(file_path),
                    )
                    return None

            # 處理 RAW - 使用 Process Pool 繞過 GIL
            if rgb_image is None and executor:
                if _load_task_cancelled():
                    return None
                try:
                    import concurrent.futures

                    pool_params = dict(params)
                    pool_params["output_bps"] = 16
                    future = executor.submit(decode_raw_file, file_path, pool_params)
                    while True:
                        if _load_task_cancelled():
                            future.cancel()
                            return None
                        try:
                            rgb_image = future.result(timeout=0.05)
                            break
                        except concurrent.futures.TimeoutError:
                            continue
                except Exception as pool_err:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.warning(
                        f"[PROCESS_POOL] Process pool decode failed for {os.path.basename(file_path)}: {pool_err}. "
                        "Falling back to in-process RAW decode."
                    )
            
            if rgb_image is None:
                if _load_task_cancelled():
                    return None
                import rawpy
                import time as _time
                from enhanced_raw_processor import _rawpy_global_lock, _heavy_fallback_semaphore
                # Keep the rawpy fallback consistent with the fast path's
                # embedded-JPEG WB sanity correction (misparsed as-shot WB on
                # bodies newer than the bundled LibRaw, e.g. EOS R6 Mark III).
                try:
                    from fast_raw_decode import get_corrected_camera_wb

                    _corrected_wb = get_corrected_camera_wb(file_path)
                    if _corrected_wb:
                        params = dict(params)
                        params['use_camera_wb'] = False
                        params['user_wb'] = list(_corrected_wb)
                except Exception:
                    pass
                _t_dec = _time.perf_counter()
                with _rawpy_global_lock:
                    if _load_task_cancelled():
                        return None
                    raw_ctx = rawpy_imread_warm(file_path)
                with raw_ctx as raw:
                    if _load_task_cancelled():
                        return None
                    with _heavy_fallback_semaphore:
                        if _load_task_cancelled():
                            return None
                        rawpy_params = dict(params)
                        rawpy_params["output_bps"] = 16
                        rgb_image = raw.postprocess(**rawpy_params)
                from perf_metrics import perf_mark

                perf_mark(
                    "decode_rawpy",
                    (_time.perf_counter() - _t_dec) * 1000.0,
                    file_path,
                    tier="full" if use_full_resolution else "half",
                )

            if rgb_image is not None and isinstance(rgb_image, np.ndarray):
                try:
                    from raw_highlight_neutralize import neutralize_browse_highlights

                    rgb_image = neutralize_browse_highlights(
                        rgb_image, encoded=rgb_image.dtype == np.uint16
                    )
                except Exception:
                    pass
            
            # 應用方向校正 - 確保使用最新的 EXIFExtractor 邏輯
            if not exif_data or exif_data.get('orientation', 1) == 1:
                # Last-minute check: if we think it's 1, try a deep extraction just in case
                exif_data = self.exif_extractor.extract_exif_data(file_path)
            
            orientation = exif_data.get('orientation', 1) if exif_data else 1
            if os.environ.get("RAWVIEWER_VERBOSE_ORIENTATION_LOGS") == "1":
                # print(f"[ORIENTATION] UnifiedImageProcessor (RAW): {os.path.basename(file_path)} final_orientation={orientation}")
                pass
                
            if orientation != 1 and rgb_image is not None:
                try:
                    from gpu_gl_bridge import DeviceRgb, apply_orientation_device_rgb

                    if isinstance(rgb_image, DeviceRgb):
                        rgb_image = apply_orientation_device_rgb(rgb_image, orientation)
                    else:
                        rgb_image = self._apply_orientation_correction(
                            rgb_image, orientation, exif_data
                        )
                        # rot90/flip often yield non-contiguous views; compact
                        # once here so put_full_image(copy=False) does not pay
                        # a second full-frame copy.
                        if use_full_resolution and hasattr(rgb_image, "flags"):
                            rgb_image = np.ascontiguousarray(rgb_image)
                except Exception:
                    try:
                        from gpu_gl_bridge import DeviceRgb as _DR

                        host = (
                            rgb_image.to_numpy()
                            if isinstance(rgb_image, _DR)
                            else rgb_image
                        )
                        rgb_image = self._apply_orientation_correction(
                            host, orientation, exif_data
                        )
                    except Exception:
                        pass

            # Cache unadjusted base; sidecar is applied in process_full_image().
            # Half-size fit decodes must NOT enter full_image_cache (pollutes
            # the sensor-res tier and forces a useless multi-hundred-MB copy);
            # LibRaw half still persists via put_preview below.
            if rgb_image is not None:
                # One generation for this decode's deferred put_full / preview
                # persist so a later decode of the same path can invalidate both.
                cache_gen = self._bump_async_cache_gen(file_path)
                try:
                    from gpu_gl_bridge import DeviceRgb

                    if use_full_resolution:
                        if isinstance(rgb_image, DeviceRgb):
                            # Defer host D2H so CUDA-GL display can paint first.
                            import threading

                            def _cache_device_host(
                                dev=rgb_image, fp=file_path, expected=cache_gen
                            ):
                                try:
                                    if self._async_cache_gen_current(fp) != expected:
                                        return
                                    host = dev.to_numpy()
                                    if self._async_cache_gen_current(fp) != expected:
                                        return
                                    self.cache.put_full_image(fp, host, copy=False)
                                    self.cache.mark_full_image_source(
                                        fp, is_embedded_jpeg=False
                                    )
                                except Exception:
                                    pass

                            _submit_persist(_cache_device_host)
                            host = None
                        else:
                            self.cache.put_full_image(
                                file_path, rgb_image, copy=False
                            )
                            self.cache.mark_full_image_source(
                                file_path, is_embedded_jpeg=False
                            )
                            host = rgb_image
                    else:
                        host = (
                            None
                            if isinstance(rgb_image, DeviceRgb)
                            else rgb_image
                        )
                except Exception:
                    host = rgb_image if hasattr(rgb_image, "shape") else None
                    if (
                        use_full_resolution
                        and host is not None
                        and not hasattr(host, "tensor")
                    ):
                        try:
                            self.cache.put_full_image(file_path, host, copy=False)
                            self.cache.mark_full_image_source(
                                file_path, is_embedded_jpeg=False
                            )
                        except Exception:
                            pass
                if libraw_first:
                    # RAW workflow: persist a LibRaw-rendered display tier
                    # (memory + disk JPEG). Every pre-decode tier is embedded-
                    # JPEG-colored, so without this a revisit whose full
                    # buffer was evicted repaints camera-JPEG colors and then
                    # visibly shifts when the fresh LibRaw render lands. With
                    # it, revisits paint consistent colors from the first
                    # frame. Workflow toggles already purge these caches, so
                    # embedded mode is unaffected.
                    #
                    # Hybrid bake of browse-edits (when enabled):
                    #   1) Warm full-res adjusted memo → resize+encode only
                    #      (UI already paid the multi-second apply).
                    #   2) Memo miss → resize FIRST, then apply at preview
                    #      scale (never a second full-res apply just for a
                    #      2304px JPEG; spatial tools run at preview scale).
                    # Default (no browse-edits): persist the unadjusted base.

                    def _persist_libraw_preview(
                        rgb=rgb_image, fp=file_path, expected=cache_gen
                    ):
                        try:
                            if self._async_cache_gen_current(fp) != expected:
                                return
                            import cv2
                            from gpu_gl_bridge import DeviceRgb as _DR

                            if isinstance(rgb, _DR):
                                rgb = rgb.to_numpy()
                            if rgb is None:
                                return
                            if getattr(rgb, "dtype", None) == np.uint16:
                                from fast_raw_decode import encoded_uint16_to_uint8

                                rgb = encoded_uint16_to_uint8(rgb)
                            if self._async_cache_gen_current(fp) != expected:
                                return

                            from raw_adjustments import (
                                load_adjustments_for_file,
                                apply_adjustments_to_rgb,
                                is_default_adjustments,
                                sidecar_adjustments_enabled,
                            )

                            source = rgb
                            already_preview_sized = False
                            if sidecar_adjustments_enabled():
                                adj = load_adjustments_for_file(fp)
                                if adj and not is_default_adjustments(adj):
                                    memo = self._peek_adjusted_full(
                                        fp, adj, rgb.shape
                                    )
                                    if memo is not None:
                                        # Path 1: warm memo — no re-apply.
                                        source = memo
                                    else:
                                        # Path 2: miss — downscale then apply.
                                        h0, w0 = rgb.shape[:2]
                                        cap0 = memory_preview_max_edge()
                                        if max(h0, w0) > cap0:
                                            sc0 = cap0 / max(h0, w0)
                                            small = cv2.resize(
                                                rgb,
                                                (
                                                    max(1, int(w0 * sc0)),
                                                    max(1, int(h0 * sc0)),
                                                ),
                                                interpolation=cv2.INTER_AREA,
                                            )
                                        else:
                                            small = rgb
                                        if (
                                            self._async_cache_gen_current(fp)
                                            != expected
                                        ):
                                            return
                                        source = apply_adjustments_to_rgb(
                                            small, adj
                                        )
                                        already_preview_sized = True
                            if self._async_cache_gen_current(fp) != expected:
                                return
                            if already_preview_sized:
                                prev = source
                            else:
                                h, w = source.shape[:2]
                                cap = memory_preview_max_edge()
                                if max(h, w) > cap:
                                    sc = cap / max(h, w)
                                    prev = cv2.resize(
                                        source,
                                        (
                                            max(1, int(w * sc)),
                                            max(1, int(h * sc)),
                                        ),
                                        interpolation=cv2.INTER_AREA,
                                    )
                                else:
                                    prev = source
                            if self._async_cache_gen_current(fp) != expected:
                                return
                            ok, buf = cv2.imencode(
                                ".jpg",
                                cv2.cvtColor(prev, cv2.COLOR_RGB2BGR),
                                [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                            )
                            if self._async_cache_gen_current(fp) != expected:
                                return
                            self.cache.put_preview(
                                fp,
                                prev,
                                jpeg_data=buf.tobytes() if ok else None,
                                libraw_rendered=True,
                            )
                        except Exception:
                            pass

                    _submit_persist(_persist_libraw_preview)

            return rgb_image
                
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            
            is_unsupported = "unsupported" in str(e).lower() or "not recognized" in str(e).lower()
            if is_unsupported:
                _mark_libraw_unsupported(skip_key)
                logger.warning(
                    f"RAW file unsupported by LibRaw (e.g., composite DNG): {os.path.basename(file_path)}. Error: {e}"
                )
            else:
                logger.error(f"Error processing RAW image {file_path}: {e}", exc_info=True)

            # LibRaw failed entirely; try byte-scan for embedded JPEG (already used in thumbnail
            # path, but preview may have been skipped or a different limit may help).
            # NOTE: deliberately not marked via mark_full_image_source (see the
            # matching note on the _LIBRAW_UNSUPPORTED_PATHS branch above) --
            # LibRaw failed here, so a retry will predictably fail the same
            # way; there is no true decode to ever upgrade to.
            try:
                from enhanced_raw_processor import extract_embedded_jpeg_by_scan
                lim = 8192 if use_full_resolution else memory_preview_max_edge()
                scanned = extract_embedded_jpeg_by_scan(file_path, lim)
                if scanned is not None:
                    exif_data = self.exif_extractor.extract_exif_data(file_path)
                    orientation = exif_data.get("orientation", 1) if exif_data else 1
                    if orientation != 1:
                        scanned = self._apply_orientation_correction(
                            scanned, orientation, exif_data
                        )
                    self.cache.put_preview(file_path, scanned)
                    if use_full_resolution:
                        self.cache.put_full_image(file_path, scanned)
                    return scanned
            except Exception:
                pass
            return None
    
    def _process_regular_image(
        self, file_path: str, use_full_resolution: bool = False
    ) -> Optional[QPixmap]:
        """處理常規圖像（JPEG/PNG/WebP）"""
        try:
            from image_cache import memory_preview_max_edge

            max_edge = 0 if use_full_resolution else memory_preview_max_edge()

            # QPixmap is GUI-thread-only in Qt. This runs on an ImageLoadWorker
            # for every non-RAW file, so off the GUI thread it returns a
            # QImage instead and the conversion happens once the buffer has
            # been delivered. The pixmap cache is skipped there too: the GUI
            # thread reads it, and populating it from a worker was the second
            # half of the same problem.
            if not _on_gui_thread():
                from common_image_loader import load_qimage_safe

                qimg = load_qimage_safe(file_path, max_edge=max_edge)
                if qimg is not None and not qimg.isNull():
                    return qimg
                # Nothing safe to return from here; the caller treats None as
                # "no full-res buffer", which it already handles.
                return None

            pixmap = load_pixmap_safe(file_path, max_edge=max_edge)
            if not pixmap.isNull():
                self.cache.put_pixmap(file_path, pixmap)
                return pixmap
            return None
                
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"Error processing regular image {file_path}: {e}", exc_info=True)
            return None
    
    def process_exif(self, file_path: str) -> Optional[Dict[str, Any]]:
        """處理 EXIF 數據（統一接口）"""
        return self.exif_extractor.extract_exif_data(file_path)

    def process_metadata_and_thumbnail(self, file_path: str, allow_heavy_fallback: bool = True,
                                      target_size: Optional[QSize] = None) -> Tuple[Optional[Dict[str, Any]], Optional[np.ndarray]]:
        """
        COMBINED OPTIMIZATION: Extract both metadata and thumbnail in a single pass.
        This is crucial for RAW files to avoid opening the large file twice.
        """
        if self.cache.is_libraw_preview(file_path):
            cached_exif = self.cache.get_exif(file_path, verify=True)
            prev = self.cache.get_preview(file_path)
            if prev is not None:
                from raw_adjustments import mark_array_as_already_adjusted
                if target_size is not None:
                    h, w = prev.shape[:2]
                    scale = min(target_size.width() / w, target_size.height() / h)
                    if scale < 1.0:
                        import cv2
                        prev = cv2.resize(
                            prev,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                mark_array_as_already_adjusted(prev)
                return cached_exif, prev

        is_raw = self._is_raw_file(file_path)
        
        if not is_raw:
            # For non-RAW, standard sequential calls are fine as they use different backends
            exif = self.process_exif(file_path)
            thumb = self.process_thumbnail(file_path, allow_heavy_fallback, target_size)
            return exif, thumb

        # Gallery tiles: try cache + embedded JPEG without parsing the full RAW container.
        # verify=True: this record feeds preview extraction/orientation (worker thread).
        cached_exif = self.cache.get_exif(file_path, verify=True)
        cached_thumb = self.cache.get_thumbnail(file_path)
        if cached_thumb is None and target_size is None:
            cached_thumb = self.cache.get_preview(file_path)

        if cached_thumb is not None and target_size is None and allow_heavy_fallback:
            try:
                if hasattr(cached_thumb, "shape"):
                    if max(int(cached_thumb.shape[0]), int(cached_thumb.shape[1])) < int(
                        memory_preview_max_edge() * 0.85
                    ):
                        cached_thumb = None
                elif hasattr(cached_thumb, "width"):
                    if max(int(cached_thumb.height()), int(cached_thumb.width())) < int(
                        memory_preview_max_edge() * 0.85
                    ):
                        cached_thumb = None
            except Exception:
                pass

        if cached_thumb is not None and target_size is None:
            try:
                min_px = int(memory_preview_max_edge() * 0.85)
                if hasattr(cached_thumb, "shape"):
                    if max(int(cached_thumb.shape[0]), int(cached_thumb.shape[1])) < min_px:
                        cached_thumb = None
                elif hasattr(cached_thumb, "width"):
                    if max(int(cached_thumb.height()), int(cached_thumb.width())) < min_px:
                        cached_thumb = None
            except Exception:
                pass

        if cached_exif is not None and cached_thumb is not None:
            if not cached_exif.get("minimal_preview_exif") and self._cached_preview_meets_display_tier(
                cached_thumb
            ):
                return cached_exif, cached_thumb

        if allow_heavy_fallback and target_size is None:
            fast_pair = self._extract_raw_preview_before_full_exiftool(
                file_path, cached_exif, cached_thumb
            )
            if fast_pair is not None:
                return fast_pair

        exif = cached_exif or self.exif_extractor.extract_exif_data(file_path)
        thumb = cached_thumb
        if thumb is None:
            max_dim = self._raw_thumbnail_extract_max_size(
                target_size, allow_heavy_fallback=allow_heavy_fallback
            )
            thumb = self.thumbnail_extractor.extract_thumbnail_from_raw(
                file_path,
                max_size=max_dim,
                allow_scan_fallback=True,
                raw_object=None,
            )
            if thumb is not None and exif:
                orientation = exif.get("orientation", 1)
                if orientation != 1:
                    thumb = self._apply_orientation_correction(
                        thumb, orientation, exif
                    )
        if thumb is not None and exif is not None:
            return exif, thumb

        # RAW Path: Open once, extract both
        import rawpy
        try:
            from enhanced_raw_processor import _rawpy_global_lock
            with _rawpy_global_lock:
                with rawpy_imread_warm(file_path) as raw:
                    # 1. Extract EXIF (verified with rawpy sensor sizes)
                    exif = self.exif_extractor.extract_exif_data(file_path, raw_object=raw)
                
                    # 2. Extract Thumbnail
                    max_size_val = self._raw_thumbnail_extract_max_size(
                        target_size, allow_heavy_fallback=allow_heavy_fallback
                    )
                    thumb = self.thumbnail_extractor.extract_thumbnail_from_raw(
                        file_path,
                        max_size=max_size_val,
                        allow_scan_fallback=allow_heavy_fallback,
                        raw_object=raw
                    )
                
                    # Apply orientation to thumbnail if needed
                    if thumb is not None and exif:
                        orientation = exif.get('orientation', 1)
                        if orientation != 1:
                            thumb = self._apply_orientation_correction(thumb, orientation, exif)
                
                    return exif, thumb
        except Exception:
            # Fallback to sequential if single-pass fails
            exif = self.process_exif(file_path)
            thumb = self.process_thumbnail(file_path, allow_heavy_fallback, target_size)
            return exif, thumb
    
    def _embedded_jpeg_edit_base(
        self, file_path: str, *, use_full_resolution: bool
    ) -> Optional[np.ndarray]:
        """Largest embedded preview as an 8-bit RGB edit base, or None.

        Used when LibRaw cannot demosaic. Extracts directly via byte-scan so
        live Adjust stays responsive and never re-enters process_full_image.
        """
        try:
            from enhanced_raw_processor import extract_embedded_jpeg_by_scan

            # 0 = largest embed (export); 2048 = live-Adjust budget.
            max_size = 0 if use_full_resolution else 2048
            img = extract_embedded_jpeg_by_scan(file_path, max_size)
            if img is None:
                return None
            img = np.asarray(img)
            if img.ndim != 3 or img.shape[2] < 3:
                return None
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            img = np.ascontiguousarray(img[..., :3])

            try:
                exif_data = self.exif_extractor.extract_exif_data(file_path)
                orientation = (exif_data or {}).get("orientation", 1)
                if orientation != 1:
                    img = self._apply_orientation_correction(
                        img, orientation, exif_data
                    )
            except Exception:
                pass
            return img
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Embedded-JPEG edit base failed for %s: %s", file_path, exc
            )
            return None

    def _apply_orientation_correction(
        self,
        image_array: np.ndarray,
        orientation: int,
        exif_data: Dict[str, Any] = None
    ) -> np.ndarray:
        """Apply container EXIF orientation (delegates to common_image_loader)."""
        from common_image_loader import apply_container_orientation_to_array

        return apply_container_orientation_to_array(
            image_array, orientation, exif_data
        )
