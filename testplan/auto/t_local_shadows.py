"""Shadows lifts a dark REGION evenly, keeping its texture (local mask).

A dark textured region next to a bright one: at Shadows +100 the region's
texture amplitude must grow ~in proportion to its lift (contrast kept),
whereas a per-pixel mask lifts the darker texels more and flattens it. The
bright side must stay put (edge separates regions: no halo lift).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

import raw_pv2012 as P  # noqa: E402

h, w = 400, 800
rng = np.random.default_rng(1)
img = np.full((h, w, 3), 0.5, np.float32)
dark = 0.05 * (1.0 + 0.6 * np.sin(np.arange(w // 2) / 3.0))[None, :] * np.ones((h, 1))
img[:, : w // 2] = dark[..., None]


def texture_ratio(out):
    y = P._luminance(out)[:, 40 : w // 2 - 40]
    y0 = P._luminance(img)[:, 40 : w // 2 - 40]
    # relative texture (std/mean) after vs before
    return float((y.std() / y.mean()) / (y0.std() / y0.mean()))


res = {}
for flag in ("0", "1"):
    os.environ["RAWVIEWER_LOCAL_SHADOWS"] = flag
    out, gain = P.apply_regional_linear_exposure(img, 100.0, 0.0)
    res[flag] = texture_ratio(out)
    lift = float(P._luminance(out)[:, : w // 2].mean() / P._luminance(img)[:, : w // 2].mean())
    bright = float(P._luminance(out)[:, w // 2 + 40 :].mean())
    assert lift > 1.8, f"shadows must still lift (x{lift:.2f})"
    assert abs(bright - 0.5) < 0.02, f"bright side moved to {bright:.3f}"
print("  ratios", res)
assert res["1"] > 0.85, f"local mask kept {res['1']:.2f} of relative texture"
assert res["1"] > res["0"] + 0.1, res
print(f"  OK   relative texture kept: local {res['1']:.2f} vs per-pixel {res['0']:.2f}; bright side unchanged")
print("ALL LOCAL SHADOWS TESTS PASSED")

# Banded export == single pass (the mask's radius reaches far past the old
# 16-24 px band overlap; the overlap must grow with it).
import raw_edit_pipeline as EP  # noqa: E402
from raw_adjustments import DEFAULT_ADJUSTMENTS  # noqa: E402

os.environ["RAWVIEWER_LOCAL_SHADOWS"] = "1"
H2, W2 = 1500, 1000
yy, xx = np.mgrid[:H2, :W2]
scene = (0.004 + 0.3 * (xx > W2 // 2) + 0.01 * (1 + np.sin(xx / 5.0) * np.cos(yy / 7.0))).astype(np.float32)
scene = np.repeat(scene[..., None], 3, axis=2) * np.array([1.0, 0.95, 0.9], np.float32)
adj = dict(DEFAULT_ADJUSTMENTS)
adj["Shadows2012"] = 80.0
single = EP._process_linear_edit_tail(scene.copy(), adj, preview=False, chroma_denoise=False)
banded = EP._process_linear_edit_buffer_banded(scene.copy(), adj, 6, preview=False, chroma_denoise=False)
diff = float(np.abs(single - banded).max())
assert diff < 1e-4, f"banded export differs from single pass by {diff}"
print(f"  OK   banded export == single pass (max diff {diff:.2e})")
print("ALL LOCAL SHADOWS TESTS PASSED (incl. banding)")
