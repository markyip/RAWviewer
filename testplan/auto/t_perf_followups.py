"""Regression coverage for the December performance review."""
import itertools
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import duplicate_finder as dup
import fast_raw_decode as raw
import rawviewer_core_bridge as bridge


class PerformanceTests(unittest.TestCase):
    def test_burst_bridge(self):
        sec = "2026:01:01 00:00:00"
        paths = ["A.jpg", "B.jpg", "C.jpg"]
        for bridge_time in ("", sec):
            times = dict(zip(paths, [sec + ".1", bridge_time, sec + ".2"]))
            for order in itertools.permutations(paths):
                hashes = {p: (1, 1., np.zeros(4)) for p in order}
                with patch.object(dup, "find_identical", return_value=[]), \
                        patch.object(dup, "compute_phashes", return_value=hashes), \
                        patch.object(dup, "_capture_time", side_effect=times.get):
                    groups = dup.find_duplicates(order)
                self.assertFalse(any(g.kind == dup.KIND_VISUAL and
                                     {"A.jpg", "C.jpg"} <= set(g.paths) for g in groups))

    def test_distance_and_embedding_tiles(self):
        v = np.array([0, 2**64 - 1, 0, 7], np.uint64)
        np.testing.assert_array_equal(dup._hamming_rows(v, 0), [64, 0, 3])
        m = np.eye(514, dtype=np.float32)
        m[512] = m[0]
        m[513] = 0.98 * m[0] + 0.2 * m[1]
        vectors = {str(i): row for i, row in enumerate(m)}
        with patch.object(dup, "find_identical", return_value=[]):
            groups = dup.find_duplicates(list(vectors), visual=False, embeddings=vectors,
                                         similar_cosine=0.95)
        self.assertEqual([g.paths for g in groups], [["0", "512", "513"]])
        self.assertAlmostEqual(groups[0].score, 1.)

    def test_shared_unpack_and_replacement(self):
        from unified_image_processor import UnifiedImageProcessor
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.CR3"
            p.write_bytes(b"first")
            joined = threading.Event()

            class ProbeFuture(raw.Future):
                def result(self, timeout=None):
                    joined.set()
                    return super().result(timeout)

            def decode(*args):
                self.assertTrue(joined.wait(5))
                return SimpleNamespace(mosaic=np.zeros((2, 2), np.uint16))

            with patch.object(raw, "Future", ProbeFuture), \
                    patch.object(raw, "_unpack_raw_impl", side_effect=decode) as impl, \
                    ThreadPoolExecutor(2) as pool:
                a, b = [pool.submit(raw.unpack_raw, str(p)) for _ in range(2)]
                self.assertIs(a.result(), b.result())
                impl.assert_called_once()
            proc = UnifiedImageProcessor.__new__(UnifiedImageProcessor)
            from collections import OrderedDict
            proc._unpacked_raw_slots = OrderedDict()
            proc._unpacked_raw_lock = threading.Lock()
            proc._stash_unpacked_raw(str(p), a.result())
            self.assertIs(proc._peek_unpacked_raw(str(p)), a.result())
            p.write_bytes(b"replacement")
            self.assertIsNone(proc._take_unpacked_raw(str(p)))

    def test_cache_failed_publication(self):
        from image_cache import PersistentThumbnailCache
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentThumbnailCache(tmp)
            p = Path(tmp) / "source"
            p.write_bytes(b"first")
            self.assertTrue(cache.put(str(p), b"old"))
            with patch("image_cache.os.replace", side_effect=OSError):
                self.assertFalse(cache.put(str(p), b"new"))
            self.assertEqual(cache.get(str(p)), b"old")
            p.write_bytes(b"replacement")
            self.assertIsNone(cache.get(str(p)))
            cache.close()

    def test_pending_thumbnail_replacement_and_retry(self):
        from image_cache import PersistentThumbnailCache
        with tempfile.TemporaryDirectory() as tmp:
            cache = PersistentThumbnailCache(tmp)
            cache._batch_flush_sec = 60
            p = Path(tmp) / "source"
            p.write_bytes(b"A")
            mtime = p.stat().st_mtime_ns
            cache.put(str(p), b"preview-A")
            cache.flush()
            p.write_bytes(b"BB")
            cache.put(str(p), b"preview-B")
            p.write_bytes(b"A")
            os.utime(p, ns=(mtime, mtime))
            self.assertEqual(cache.get(str(p)), b"preview-A")
            cache.put(str(p), b"latest")
            with patch.object(cache, "_get_connection", side_effect=OSError("busy")), \
                    self.assertLogs("image_cache", level="WARNING"):
                cache.flush()
            self.assertIsNotNone(cache._flush_timer)
            cache.flush()
            self.assertEqual(cache.get(str(p)), b"latest")
            self.assertEqual(len(list(Path(cache.cache_dir).glob("*.jpg"))), 1)
            cache.put(str(p), b"pending")
            cache.remove(str(p))
            cache.flush()
            self.assertIsNone(cache.get(str(p)))
            self.assertFalse(list(Path(cache.cache_dir).iterdir()))
            cache.close()

    def test_lut_request_identity_and_priority(self):
        from collections import OrderedDict
        from PyQt6.QtCore import QRect
        from rawviewer_ui import adjust_panel as panel
        from raw_lut import lut_preview_cache_key, LUT_PREVIEW_AMOUNT
        from unittest.mock import Mock

        class Host:
            widget = panel.ImageAdjustPanelWidget
            _apply_cached_lut_thumbs = widget._apply_cached_lut_thumbs
            _lut_thumb_image_token = widget._lut_thumb_image_token
            _schedule_lut_thumbs = widget._schedule_lut_thumbs
            _lut_thumb_space = widget._lut_thumb_space
            _lut_thumb_token = 0
            _lut_thumb_signals = Mock()
            _lut_active_name = "selected"
            _looks_list = Mock()
            _lut_thumb_cache = OrderedDict()
            _lut_thumb_stamps = {}
            _lut_thumb_rows = {}

        h = Host()
        h._looks_list.viewport().rect.return_value = QRect(0, 0, 50, 50)
        for name in ("hidden", "visible", "selected", "cached"):
            row = h._lut_thumb_rows[name] = Mock()
            row.geometry.return_value = QRect(0, 5 if name == "visible" else 100, 10, 10)
        h.widget.set_lut_preview_source(h, "A", "a.jpg", 1)
        key = lut_preview_cache_key(h._lut_thumb_image_token(), "cached",
                                    LUT_PREVIEW_AMOUNT, h._lut_thumb_space()) + (None,)
        h._lut_thumb_cache[key] = "existing"
        with patch.object(panel, "QThreadPool") as pool:
            h.widget._start_lut_thumb_worker(h)
            worker = pool.globalInstance().start.call_args.args[0]
        self.assertEqual(worker.lut_names, ["selected", "visible", "hidden"])
        h.widget.set_lut_preview_source(h, "B", "b.jpg", 2)
        self.assertTrue(worker.is_cancelled())
        with patch.object(panel, "_u8_rgb_to_pixmap") as convert:
            h.widget._on_lut_thumbs_ready(h, worker.token, {"visible": "A"})
            convert.assert_not_called()

    def test_concurrent_band_limits(self):
        import cv2
        from raw_adjustments import banded_opencv, run_bands
        before = cv2.getNumThreads()
        entered = threading.Event()
        leave = threading.Event()

        def hold():
            with banded_opencv():
                entered.set()
                self.assertTrue(leave.wait(5))

        with ThreadPoolExecutor(1) as pool:
            with banded_opencv():
                task = pool.submit(hold)
                self.assertTrue(entered.wait(5))
            try:
                self.assertEqual(cv2.getNumThreads(), 1)
                self.assertEqual(run_bands(bridge._effective_threads, [0, 8]), [1, 1])
                with self.assertRaises(ZeroDivisionError):
                    run_bands(lambda i: 1 / i, [0, 1])
            finally:
                leave.set()
            task.result()
        self.assertEqual(cv2.getNumThreads(), before)

    def test_preview_budget_and_guide(self):
        import raw_edit_pipeline as pipe
        import raw_effects
        image = np.random.default_rng(3).random((128, 192, 3), dtype=np.float32)
        cache = pipe.PreviewStageCache(budget_mb=1)
        adj = dict(Dehaze=30, Saturation=22, Sharpness=30, PostCropVignetteAmount=-15)
        with patch.object(raw_effects, "compute_dehaze_guide",
                          wraps=raw_effects.compute_dehaze_guide) as guide:
            pipe.render_adjust_preview_uint8(image, adj, cache)
            adj["Dehaze"] = -20
            pipe.render_adjust_preview_uint8(image, adj, cache)
            self.assertEqual(guide.call_count, 1)
            adj["Saturation"] = 30
            actual = pipe.render_adjust_preview_uint8(image, adj, cache)
            self.assertEqual(guide.call_count, 2)
        expected = pipe.render_adjust_preview_uint8(image, adj, pipe.PreviewStageCache())
        np.testing.assert_array_equal(actual, expected)
        buffers = [
            x for x in list(cache.stage_out.values()) + list(cache.guide)
            if x is not cache.base_ref
        ]
        self.assertLessEqual(sum({id(x): x.nbytes for x in buffers}.values()), 1024**2)
        cache.trim("critical")
        self.assertIsNone(cache.guide)

    def test_spool_failures(self):
        import noise_stacking as ns
        with patch.object(ns.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(OSError, "temporary disk space"):
                ns.FrameSpool(1024)
        store = ns.FrameSpool(1024)
        frames = np.ones((16, 16, 3), np.float32)
        try:
            mapped = store.store(frames, np.float16)
            np.testing.assert_array_equal(mapped, frames)
            with self.assertRaises(InterruptedError):
                store.store(frames, np.float32, unittest.mock.Mock(side_effect=InterruptedError))
        finally:
            store.close()
        self.assertFalse(Path(store.folder.name).exists())

    def test_latest_display_request_wins(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtCore import QObject, pyqtSignal
        from PyQt6.QtWidgets import QApplication
        import main

        app = QApplication.instance() or QApplication([])
        viewer = main.RAWImageViewer
        started = []

        class Host(QObject):
            _start_display_numpy_pixmap_worker = viewer._start_display_numpy_pixmap_worker
            _cancel_display_pixmap_converter = viewer._cancel_display_pixmap_converter
            _on_display_numpy_pixmap_ready = viewer._on_display_numpy_pixmap_ready
            _display_conversion_finished = viewer._display_conversion_finished

            def _should_use_raw_edr_display(self, path):
                return False

        class Worker(QObject):
            finished = pyqtSignal()
            pixmap_ready = pyqtSignal(str, object)

            def __init__(self, path, image, cache):
                super().__init__()
                self.image = image

            def start(self):
                started.append(self)

            def isFinished(self):
                return False

            def stop_processing(self):
                pass

            def quit(self):
                pass

        host = Host()
        with patch.object(main, "PixmapConverter", Worker):
            for i, path in enumerate(("A", "B", "C", "A")):
                host._single_view_display_generation = i
                host.current_file_path = path
                host._start_display_numpy_pixmap_worker(path, i, width=10, height=10, is_half_size=False)
        self.assertEqual(len(started), 2)
        started[0].finished.emit()
        self.assertEqual([w.image for w in started], [0, 1, 3])
        # Simulate delivery of an old queued result for the same path.
        started[0].pixmap_ready.connect(host._on_display_numpy_pixmap_ready)
        started[0].pixmap_ready.emit("A", None)
        self.assertIs(host._display_pixmap_converter, started[-1])
        started[-1].pixmap_ready.emit("A", None)
        self.assertIsNone(host._display_pixmap_converter)
        for w in started[1:]:
            w.finished.emit()
        self.assertFalse(host._live_display_pixmap_converters)

    def test_native_parity(self):
        import raw_pv2012 as pv
        if not bridge.rust_core_available():
            self.skipTest("Rust disabled or unavailable")
        rng = np.random.default_rng(14)
        rgb = rng.random((513, 517, 3), dtype=np.float32) * 3
        y0 = rng.random(rgb.shape[:2], dtype=np.float32) ** 4
        y1 = rng.random(y0.shape, dtype=np.float32)
        with patch.dict(os.environ, RAWVIEWER_RUST_CORE="0"):
            expected, ratios = pv._tone_ratio(rgb, y0, y1, True)
        for keep in (True, False):
            out, ratio = bridge.rust_tone_ratio(rgb, y0, y1, pv._RATIO_EPS,
                                               pv._MIN_TONE_RATIO, pv._MAX_TONE_RATIO,
                                               keep_ratio=keep)
            np.testing.assert_allclose(out, expected, rtol=2e-6, atol=1e-6)
            if keep:
                np.testing.assert_allclose(ratio, ratios, rtol=2e-6)
            else:
                self.assertIsNone(ratio)
        low = rgb * .5
        actual = bridge.rust_chroma_blend(rgb, low, y0, y1, y0, y1)
        damp = 1 - y0 * (.6 * (1 - y1)) * y1
        np.testing.assert_allclose(actual, y0[..., None] + low + (rgb - low) * damp[..., None])
        acc, sums = rgb.copy(), y0.copy()
        self.assertTrue(bridge.rust_stack_accumulate(acc, sums, low, y1))
        np.testing.assert_allclose(acc, rgb + low * y1[..., None])
        np.testing.assert_array_equal(sums, y0 + y1)
        self.assertFalse(bridge.rust_stack_accumulate(acc, sums, acc, y1))
        self.assertFalse(bridge.rust_stack_accumulate(acc, sums, low, y1[:, ::-1]))

    def test_oriented_array_is_packed(self):
        from common_image_loader import apply_container_orientation_to_array

        src = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
        out = apply_container_orientation_to_array(src, 8)
        self.assertEqual(out.shape, (4, 2, 3))
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out, np.ascontiguousarray(np.rot90(src, 1)))

    def test_linear_float_reuses_nonnegative_base(self):
        import raw_edit_pipeline as pipe

        base = np.linspace(0.0, 1.2, 48, dtype=np.float32).reshape(4, 4, 3)
        out = pipe._linear_float_from_buffer(base)
        self.assertIs(out, base)
        neg = base.copy()
        neg[0, 0, 0] = -0.2
        clipped = pipe._linear_float_from_buffer(neg)
        self.assertGreaterEqual(float(clipped.min()), 0.0)
        self.assertIsNot(clipped, neg)

    def test_preview_encode_cache_reuses_identical_tick(self):
        import raw_edit_pipeline as pipe
        from raw_adjustments import DEFAULT_ADJUSTMENTS

        image = np.random.default_rng(11).random((48, 64, 3), dtype=np.float32)
        cache = pipe.PreviewStageCache()
        adj = dict(DEFAULT_ADJUSTMENTS)
        first = pipe.render_adjust_preview_uint8(image, adj, cache, settle_fast=True)
        second = pipe.render_adjust_preview_uint8(image, adj, cache, settle_fast=True)
        self.assertIs(first, second)
        fresh = pipe.render_adjust_preview_uint8(
            image, adj, pipe.PreviewStageCache(), settle_fast=True
        )
        np.testing.assert_array_equal(first, fresh)

    def test_encode_cache_does_not_evict_tone_stage(self):
        import raw_edit_pipeline as pipe
        from raw_adjustments import DEFAULT_ADJUSTMENTS

        image = np.random.default_rng(12).random((96, 128, 3), dtype=np.float32)
        # One float32 RGB frame plus a little headroom: enough for tone, not
        # for tone plus the uint8 preview. Encode must yield, not the stage.
        cache = pipe.PreviewStageCache(budget_mb=1)
        cache.budget_bytes = image.nbytes + 1024
        adj = dict(DEFAULT_ADJUSTMENTS)
        adj["Sharpness"] = 40
        pipe.render_adjust_preview_uint8(image, adj, cache, settle_fast=True)
        pipe.render_adjust_preview_uint8(image, adj, cache, settle_fast=True)
        # Encode is stored after the display-stage trim, so trim again to
        # apply the budget to the retained preview.
        cache.trim()
        self.assertIn("tone", cache.stage_out)
        self.assertIsNone(cache.encode_out)

    def test_saved_edits_mark_prevents_second_apply(self):
        import os
        from raw_adjustments import (
            apply_saved_edits_for_display,
            is_array_already_adjusted,
        )

        os.environ["RAWVIEWER_EDITED_PREVIEWS"] = "1"
        arr = np.full((8, 8, 3), 90, dtype=np.uint8)
        # No sidecar: still a no-op, and the input stays unmarked.
        out = apply_saved_edits_for_display("/tmp/no-such-raw.ARW", arr)
        self.assertIs(out, arr)
        self.assertFalse(is_array_already_adjusted(arr))


if __name__ == "__main__":
    unittest.main()
