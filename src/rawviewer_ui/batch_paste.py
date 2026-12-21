"""Off-thread half of pasting edit settings onto a gallery selection.

Reading a photo's current edits is the slow part (its as-shot white balance
comes from the RAW header), so that and the merge run here. The sidecar WRITE
stays on the UI thread, in the slot: it has to be paired with
``_mark_self_xmp_write`` before the folder watcher looks, or the app reports
its own paste as somebody else's edit.
"""

from __future__ import annotations

import logging
import os
from typing import Callable, List

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

logger = logging.getLogger(__name__)


def sidecar_signature(photo_path: str):
    from raw_adjustments import resolve_xmp_path

    try:
        st = os.stat(resolve_xmp_path(photo_path))
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def load_and_merge(photo_path: str, clip: dict) -> tuple:
    """(edits before, edits after, sidecar signature the load was based on)."""
    from edit_settings import merge_settings
    from raw_adjustments import RECOVERY_BASELINE_KEY, load_adjustments_for_file

    sig = sidecar_signature(photo_path)
    before = dict(load_adjustments_for_file(photo_path) or {})
    after = merge_settings(before, clip)
    # Session-only panel state; sidecars do not store it.
    after.pop(RECOVERY_BASELINE_KEY, None)
    return before, after, sig


class BatchPasteSignals(QObject):
    # generation, path, before, after, sidecar signature
    loaded = pyqtSignal(int, str, object, object, object)
    failed = pyqtSignal(int, str, str)
    finished = pyqtSignal(int)


class BatchPasteWorker(QRunnable):
    def __init__(self, gen: int, paths: List[str], clip: dict, signals: BatchPasteSignals):
        super().__init__()
        self._gen, self._paths, self._clip, self._signals = gen, list(paths), dict(clip), signals

    def run(self) -> None:
        try:
            for path in self._paths:
                try:
                    if not os.path.isfile(path):
                        raise FileNotFoundError("file is gone")
                    before, after, sig = load_and_merge(path, self._clip)
                except Exception as exc:
                    logger.warning("Paste settings: could not read %s: %s", path, exc)
                    self._signals.failed.emit(self._gen, path, str(exc))
                    continue
                self._signals.loaded.emit(self._gen, path, before, after, sig)
            self._signals.finished.emit(self._gen)
        except RuntimeError:
            pass  # window closed while running


class TileBakeSignals(QObject):
    ready = pyqtSignal(str)


class TileBakeWorker(QRunnable):
    """Re-render edited gallery tiles one after another, never in parallel."""

    def __init__(self, paths: List[str], signals: TileBakeSignals, cancelled: Callable[[], bool]):
        super().__init__()
        self._paths, self._signals, self._cancelled = list(paths), signals, cancelled

    def run(self) -> None:
        from cold_edited_tile_regen import bake_single_cold_edited_tile

        for path in self._paths:
            if self._cancelled():
                return
            try:
                bake_single_cold_edited_tile(path)
            except Exception:
                logger.debug("tile bake failed for %s", path, exc_info=True)
            try:
                self._signals.ready.emit(path)
            except RuntimeError:
                return
