"""Fujifilm X-Trans at full size in Rust, and LibRaw's automatic white balance."""

import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import raw_highlights as H  # noqa: E402
import rust_mask_kernels as K  # noqa: E402

FAILED = False


def check(name, ok, detail=""):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


if K._fn("rv_xtrans_full_u16") is None:
    print("SKIP  Rust core not built")
    sys.exit(0)

rng = np.random.default_rng(4)
LAB = np.eye(3, dtype=np.float32)
FILTER = np.array([[1, 1, 0, 1, 1, 2], [1, 1, 2, 1, 1, 0], [2, 0, 1, 0, 2, 1],
                   [1, 1, 2, 1, 1, 0], [1, 1, 0, 1, 1, 2], [0, 2, 1, 2, 0, 1]])

for shift in range(6):  # the picture may start anywhere in the pattern
    f = np.roll(FILTER, (shift, shift // 2), (0, 1))
    for h, w in ((640, 1130), (65, 530), (507, 64)):
        seen = np.tile(f, (h // 6 + 1, w // 6 + 1))[:h, :w]
        mosaic = rng.integers(0, 9000, (h, w + 5), dtype=np.uint16)[:, 3 : 3 + w]
        out = K.xtrans_to_camera(mosaic, f, 100, [2.0, 3.0, 4.0], LAB)
        want = np.minimum(np.maximum(mosaic.astype(int) - 100, 0) * np.array([2, 3, 4])[seen], 65535)
        own = np.take_along_axis(out, seen[..., None], 2)[..., 0]
        if not np.array_equal(own, want):
            check(f"start {shift}, {w}x{h}: every measured sample is kept", False)
        flat = K.xtrans_to_camera(np.full((h, w), 1100, np.uint16), f, 100, [1.0, 2.0, 3.0], LAB)
        if not (flat[1:-1, 1:-1] == [1000, 2000, 3000]).all():  # corners can lack a colour, as LibRaw's do
            check(f"start {shift}, {w}x{h}: a flat picture stays flat", False)
check("samples kept and flat stays flat, for 6 starts and 3 sizes", not FAILED)

y, x = np.mgrid[0:600, 0:700]
scene = np.dstack([9000 + 4000 * np.sin(x / 40 + k) * np.cos(y / 55) for k in (0, 0.1, 0.2)])
mosaic = np.take_along_axis(scene, np.tile(FILTER, (100, 117))[:, :700, None], 2)[..., 0].astype(np.uint16)
out = K.xtrans_to_camera(mosaic, FILTER, 0, [1.0, 1.0, 1.0], LAB)
check("a smooth scene comes back", np.abs(out[8:-8, 8:-8] - scene[8:-8, 8:-8]).max() < 40)
real = K._effective_threads
K._effective_threads = lambda n: 1
try:
    check("one thread gives the same picture", np.array_equal(out, K.xtrans_to_camera(mosaic, FILTER, 0, [1.0] * 3, LAB)))
finally:
    K._effective_threads = real
check("a Bayer pattern is refused", K.xtrans_to_camera(mosaic, np.tile([[0, 1], [1, 2]], (3, 3)), 0, [1.0] * 3, LAB) is None)
check("a tiny picture is refused", K.xtrans_to_camera(mosaic[:40, :40], FILTER, 0, [1.0] * 3, LAB) is None)
check("a zero multiplier is refused", K.xtrans_to_camera(mosaic, FILTER, 0, [1.0, 0.0, 1.0], LAB) is None)

# ---- White balance from the picture: 8x8 blocks, none with a blown sample
h, w = 203, 335
mosaic = rng.integers(60, 4000, (h, w), dtype=np.uint16)
mosaic[40:60, 40:90] = 16383
p, black = np.array([[0, 1], [3, 2]]), np.array([64, 60, 66, 61])
chan = np.tile(p, (h // 2 + 1, w // 2 + 1))[:h, :w]
total, count = np.zeros(4), np.zeros(4)
for by in range(0, h, 8):
    for bx in range(0, w, 8):
        v, c = mosaic[by : by + 8, bx : bx + 8].astype(int), chan[by : by + 8, bx : bx + 8]
        if v.max() <= 16383 - 25:
            for k in range(4):
                total[k] += np.maximum(v[c == k] - black[k], 0).sum()
                count[k] += (c == k).sum()
got = K.bayer_auto_white(mosaic, p, black, 16383)
check("automatic white balance equals the sum done by hand", np.allclose(got, count / total, rtol=1e-6), str(got))
check("a picture blown everywhere has none", K.bayer_auto_white(np.full((64, 64), 16383, np.uint16), p, black, 16383) is None)

# ---- Real photos, where the sample folders exist
import rawpy  # noqa: E402

folder = os.path.dirname(ROOT)
found = sorted(glob.glob(os.path.join(folder, "XTrans_Sample", "**", "*.[rR][aA][fF]"), recursive=True))
found = sorted(found, key=os.path.getsize)[:1] + sorted(glob.glob(os.path.join(folder, "DNG_Sample", "**", "*.dng"), recursive=True))[:2]
if not found:
    print("SKIP  no sample photos")
for f in found:
    k = dict(use_camera_wb=True, use_auto_wb=False, output_bps=16, gamma=(1, 1), no_auto_bright=True, bright=1.0,
             user_flip=0, half_size=False, highlight_mode=5, demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD)
    used = {}
    with rawpy.imread(f) as raw:
        fast = H.postprocess(raw, k, f, used)
    with rawpy.imread(f) as raw:
        slow = raw.postprocess(**k)
    part = float((np.abs(fast.astype(np.int32) - slow) > 655).any(2).mean())
    check(f"{os.path.basename(f)}: LibRaw's picture", bool(used) and fast.shape == slow.shape and part < 1e-4, f"{part:.4%} {used}")
sys.exit(FAILED)
