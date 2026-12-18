"""Tests for latest LibRaw (0.22.x / 202611) runtime optimizations."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))


class TestLibRawOptimizations(unittest.TestCase):
    def test_runtime_info_and_capabilities(self):
        from rawpy_gil import libraw_runtime_info, reset_libraw_runtime_info_cache

        reset_libraw_runtime_info_cache()
        info = libraw_runtime_info()
        self.assertTrue(info["version"], f"Expected runtime version string, got {info}")
        self.assertTrue(info["lib_path"], f"Expected resolved libraw path, got {info}")
        # Both macOS OpenMP (build_libraw_openmp.sh) and Windows rawpy wheels
        # must expose X3FTOOLS | RPI6BY9 | ZLIB | JPEG (0xf0).
        self.assertTrue(info["has_zlib"], f"Missing ZLIB/DNG deflate capability: {info}")
        self.assertTrue(info["has_jpeg"], f"Missing JPEG/lossy DNG capability: {info}")
        self.assertTrue(info["has_x3ftools"], f"Missing X3FTOOLS capability: {info}")
        self.assertTrue(info["has_rpi6by9"], f"Missing 6BY9RPI capability: {info}")

    def test_nikon_he_files_route_directly_to_libraw(self):
        import inspect
        import enhanced_raw_processor as erp
        import image_load_manager as ilm
        import unified_image_processor as uip

        self.assertFalse(hasattr(erp, "_detect_nef_he_compression"))
        self.assertFalse(hasattr(ilm, "_HE_PREVIEW_ONLY_CACHE"))
        src = inspect.getsource(uip.UnifiedImageProcessor._process_raw_image)
        self.assertNotIn("_detect_nef_he_compression", src)
        self.assertNotIn("nef_he_compressed", src)

    def test_fast_raw_decode_gates_actual_unpack_under_lock(self):
        """warm_file_head must run outside rawpy_lock; raw_image_visible (unpack) inside."""
        import fast_raw_decode as frd

        events: list[str] = []

        class _TrackingLock:
            def __init__(self):
                self.held = False

            def __enter__(self):
                self.held = True
                events.append("lock_enter")
                return self

            def __exit__(self, *_exc):
                self.held = False
                events.append("lock_exit")

        lock = _TrackingLock()

        class _FakeRaw:
            num_colors = 3
            raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)
            raw_colors_visible = np.array([[0, 1], [3, 2]], dtype=np.uint8)
            black_level_per_channel = [512, 512, 512, 512]
            white_level = 16383
            camera_whitebalance = [2.0, 1.0, 1.5, 1.0]
            rgb_xyz_matrix = np.array(
                [
                    [0.6, -0.1, -0.05],
                    [-0.3, 1.1, 0.2],
                    [-0.05, 0.15, 0.65],
                    [0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                events.append("raw_close")

            @property
            def raw_image_visible(self):
                events.append(f"unpack_held={lock.held}")
                return np.full((8, 8), 1000, dtype=np.uint16)

            def extract_thumb(self):
                raise RuntimeError("no thumb")

        def _fake_warm(_path):
            events.append(f"warm_held={lock.held}")

        with (
            mock.patch("rawpy_gil.warm_file_head", side_effect=_fake_warm),
            mock.patch("rawpy.imread", return_value=_FakeRaw()),
            mock.patch.object(frd, "wb_sanity_enabled", return_value=False),
        ):
            res = frd._unpack_raw_impl("/tmp/fake.arw", rawpy_lock=lock)

        self.assertIsNotNone(res)
        self.assertIn("warm_held=False", events)
        self.assertIn("unpack_held=True", events)
        self.assertLess(events.index("warm_held=False"), events.index("lock_enter"))
        self.assertLess(events.index("unpack_held=True"), events.index("lock_exit"))

    def test_pool_worker_omp_capping(self):
        from libraw_pool_worker import (
            init_pool_worker_omp,
            recommended_pool_worker_omp_threads,
        )

        # 16 cores with 15 process-pool workers must NOT spawn 15x8=120 OMP threads
        self.assertEqual(recommended_pool_worker_omp_threads(15, cpu_count=16), 1)
        self.assertEqual(recommended_pool_worker_omp_threads(4, cpu_count=16), 4)
        self.assertEqual(recommended_pool_worker_omp_threads(2, cpu_count=16), 4)
        self.assertEqual(recommended_pool_worker_omp_threads(3, cpu_count=8), 2)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RAWVIEWER_OMP_USER_SET", None)
            os.environ.pop("RAWVIEWER_POOL_OMP_THREADS", None)
            os.environ["OMP_NUM_THREADS"] = "8"
            chosen = init_pool_worker_omp(16)
            self.assertEqual(chosen, int(os.environ["OMP_NUM_THREADS"]))
            self.assertLessEqual(chosen, 4)

        # Explicit user OMP_NUM_THREADS is preserved
        with mock.patch.dict(
            os.environ,
            {"OMP_NUM_THREADS": "6", "RAWVIEWER_OMP_USER_SET": "1"},
            clear=False,
        ):
            os.environ.pop("RAWVIEWER_POOL_OMP_THREADS", None)
            self.assertEqual(init_pool_worker_omp(16), 6)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "6")

    def test_libraw_runtime_stamp_includes_capabilities(self):
        from image_cache import libraw_runtime_stamp

        stamp = libraw_runtime_stamp()
        self.assertIn(":0x", stamp, f"Expected capability hex in stamp: {stamp}")
        self.assertIn("|", stamp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
