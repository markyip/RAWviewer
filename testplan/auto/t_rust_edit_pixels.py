"""Compare the optional scene-linear Rust kernels to the Python reference paths."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import linear_dng as dng
import raw_chroma_denoise as nr
import raw_depth_blur as blur
import raw_mask_layers as masks
import raw_pv2012 as pv
import rawviewer_core_bridge as core


class EditPixels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not core.rust_core_available():
            raise unittest.SkipTest("Rust core not built or disabled")
        rng = np.random.default_rng(21)
        cls.rgb = rng.random((321, 457, 3), dtype=np.float32) * 1.3 - 0.05
        cls.weight = rng.random(cls.rgb.shape[:2], dtype=np.float32)
        cls.rgb.flags.writeable = False

    def compare(self, name, fn, tolerance=0.0):
        with patch.dict(os.environ, RAWVIEWER_RUST_CORE="0"):
            expected = fn()
        for limit in (1, 3):
            with core.rust_thread_limit(limit):
                actual = fn()
            for a, b in zip(actual if isinstance(actual, tuple) else (actual,),
                            expected if isinstance(expected, tuple) else (expected,)):
                if tolerance:
                    np.testing.assert_allclose(a, b, atol=tolerance, rtol=1e-6, err_msg=name)
                else:
                    np.testing.assert_array_equal(a, b, err_msg=name)

    def test_depth(self):
        sigma = self.weight * 12
        sigma[0, :3] = [0, 6, 12]
        self.assertIsNotNone(core.rust_depth_gather([self.rgb, self.rgb], sigma, 12))
        for preview in (False, True):
            self.compare("depth", lambda: blur.apply_variable_blur(self.rgb, sigma, preview=preview), 1e-6)
        self.assertIsNone(core.rust_depth_gather([self.rgb], sigma, 12))
        self.assertIsNone(core.rust_depth_gather([self.rgb, self.rgb], sigma[:-1], 12))

    def test_regional_exposure(self):
        y = pv._luminance(self.rgb)
        self.assertIsNotNone(core.rust_regional_gain(
            self.rgb, y, y, 1, -1, (.012, .22), (.38, .98)))
        for shadows, highlights in ((100, 0), (0, -100), (-55, 75), (100, -100)):
            self.compare("gain", lambda: pv.apply_regional_linear_exposure(
                self.rgb, shadows, highlights, shadow_mask_lum=self.weight), 1e-6)
        self.compare("local mask", lambda: pv.apply_regional_linear_exposure(
            self.rgb, 80, -35, fast=True), 1e-6)

    def test_mask_crops(self):
        base = self.rgb[:, 5:-7]
        adjusted = (base * 1.4).copy()
        alpha = np.pad(self.weight * 1.4 - .2, ((0, 0), (0, 3)))[:, 5:-10]
        for clip in (True, False):
            self.assertIsNotNone(core.rust_mask_blend(base, adjusted, alpha, clip=clip))
            self.compare("mask", lambda: masks._blend_mask_region(base, adjusted, alpha, clip=clip))
        self.assertIsNone(core.rust_mask_blend(base[::-1], adjusted, alpha, clip=False))
        self.assertIsNone(core.rust_mask_blend(base, adjusted, alpha[:-1], clip=False))

    def test_denoise(self):
        y, u, v = core.rust_nr_split(self.rgb)
        self.assertIsNotNone(core.rust_nr_merge(y, u, v))
        self.assertIsNotNone(core.rust_nr_merge(y, u, v, coarse=(u, v, self.weight), strength=.7))
        self.assertIsNone(core.rust_nr_merge(y, u, v, coarse=(u, v, y[:-1])))
        for method in (0, 1):
            for preview in (True, False):
                for op in (nr.apply_chroma_denoise, nr.apply_luma_denoise):
                    self.compare(op.__name__, lambda: op(
                        self.rgb, method=method, strength=.8, preview=preview), 1e-5)

    def test_dng_thresholds_and_special_values(self):
        self.assertIsNotNone(core.rust_linear_dng(self.rgb, 4))
        self.compare("DNG", lambda: dng._quantize_linear_dng(self.rgb))
        for peak in (0., 1., 2., 4., 8., 16., 32.):
            for value in (peak, np.nextafter(np.float32(peak), np.float32(np.inf))):
                data = np.array([[[np.nan, np.inf, -np.inf], [-2., 0., value]]], np.float32)
                self.compare("DNG boundary", lambda: dng._quantize_linear_dng(data))

    def test_older_library(self):
        with patch.object(core, "get_rust_core", return_value=object()):
            self.assertIsNone(core.rust_linear_dng(self.rgb, 4))
            self.assertIsNone(core.rust_nr_split(self.rgb))
            self.assertIsNone(core.rust_nr_merge(self.weight, self.weight, self.weight))
            self.assertIsNone(core.rust_mask_blend(self.rgb, self.rgb, self.weight, clip=False))
            self.assertIsNone(core.rust_depth_gather([self.rgb, self.rgb], self.weight, 1.))
            self.assertIsNone(core.rust_regional_gain(
                self.rgb, self.weight, self.weight, 1, 1, (0., 1.), (0., 1.)))


if __name__ == "__main__":
    unittest.main()
