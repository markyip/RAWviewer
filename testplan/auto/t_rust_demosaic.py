"""Bayer mosaic to camera colours in Rust: the same picture as LibRaw's."""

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


if K._fn("rv_bayer_ahd_u16") is None:
    print("SKIP  Rust core not built")
    sys.exit(0)

rng = np.random.default_rng(11)
LAB = np.eye(3, dtype=np.float32)
PATTERNS = {"RGGB": [[0, 1], [3, 2]], "BGGR": [[2, 3], [1, 0]], "GRBG": [[1, 0], [2, 3]], "GBRG": [[3, 2], [0, 1]]}
black, scale = np.array([64, 60, 66, 61]), np.array([4.1, 2.2, 3.3, 2.2], np.float32)


def half_by_hand(mosaic, pattern):
    h, w = mosaic.shape
    chan = np.tile(pattern, (h // 2 + 1, w // 2 + 1))[:h, :w]
    v = np.maximum(mosaic.astype(np.int32) - black[chan], 0).astype(np.float32) * scale[chan]
    v = np.pad(np.minimum(v.astype(np.int32), 65535), ((0, h % 2), (0, w % 2)))
    at = {int(pattern[y, x]): v[y::2, x::2] for y in (0, 1) for x in (0, 1)}
    return np.dstack([at[0], (at[1] + at[3]) >> 1, at[2]])


for name, p in PATTERNS.items():
    p = np.array(p)
    for h, w in ((64, 96), (201, 333)):
        wide = rng.integers(0, 16384, (h + 5, w + 9), dtype=np.uint16)
        mosaic = wide[3 : 3 + h, 4 : 4 + w]  # a crop, as rawpy hands it over
        got = K.bayer_to_camera(mosaic, p, black, scale)
        check(f"{name} {w}x{h}: half size equals the sum done by hand", np.array_equal(got, half_by_hand(mosaic, p)))
        peaks = K.bayer_max(mosaic)
        want = [[mosaic[y::2, x::2].max() for x in (0, 1)] for y in (0, 1)]
        check(f"{name} {w}x{h}: brightest samples", np.array_equal(peaks, want), str(peaks))
        full = K.bayer_to_camera(mosaic, p, black, scale, LAB)
        chan = np.tile(p, (h // 2 + 1, w // 2 + 1))[:h, :w]
        own = np.take_along_axis(full, np.where(chan == 3, 1, chan)[..., None], 2)[..., 0]
        v = np.maximum(mosaic.astype(np.int32) - black[chan], 0).astype(np.float32) * scale[chan]
        check(f"{name} {w}x{h}: full size keeps every measured sample", np.array_equal(own, np.minimum(v.astype(int), 65535)))

p = np.array(PATTERNS["RGGB"])
flat = np.full((420, 610), 1000, np.uint16)
even = K.bayer_to_camera(flat, p, np.zeros(4), np.full(4, 2.0), LAB)
check("a flat picture stays flat across tiles and borders", (even == 2000).all())
real = K._effective_threads
noisy = rng.integers(0, 9000, (431, 617), dtype=np.uint16)
many = K.bayer_to_camera(noisy, p, black, scale, LAB)
K._effective_threads = lambda n: 1
try:
    check("one thread gives the same picture", np.array_equal(many, K.bayer_to_camera(noisy, p, black, scale, LAB)))
finally:
    K._effective_threads = real

check("a pattern that is not Bayer is refused", K.bayer_to_camera(noisy, [[0, 0], [1, 2]], black, scale) is None)
check("greens side by side are refused", K.bayer_to_camera(noisy, [[1, 3], [0, 2]], black, scale) is None)
check("a tiny picture is refused", K.bayer_to_camera(noisy[:8, :8], p, black, scale) is None)
check("a zero multiplier is refused", K.bayer_to_camera(noisy, p, black, scale * [1, 1, 0, 1]) is None)
check("every other column is refused", K.bayer_to_camera(noisy[:, ::2], p, black, scale) is None)

# Real photos, where the sample folders exist: one per camera folder.
import rawpy  # noqa: E402

from rawpy_gil import read_white_balance  # noqa: E402

photos = {}
for folder in ("Canon_Sample", "Nikon_Sample", "Sony_Sample"):
    for f in sorted(glob.glob(os.path.join(os.path.dirname(ROOT), folder, "**", "*"), recursive=True)):
        if f.lower().endswith(H._MOSAIC_FORMATS):
            photos.setdefault(os.path.basename(f)[:4], f)
if not photos:
    print("SKIP  no sample photos")
used = 0
for f in list(photos.values())[:8]:
    for half in (True, False):
        k = dict(use_camera_wb=True, use_auto_wb=False, output_bps=16, gamma=(1, 1), no_auto_bright=True, bright=1.0,
                 user_flip=0, half_size=half, highlight_mode=rawpy.HighlightMode.Ignore,
                 output_color=rawpy.ColorSpace.raw, demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD)
        with rawpy.imread(f) as raw:
            if np.shape(raw.raw_pattern) != (2, 2):
                continue
            got = H._camera_picture(raw, k, read_white_balance(f)[0], f)
            want = raw.postprocess(**k)
        used += 1

        class Counting:  # rawpy's object, counting how often LibRaw processes the photo
            calls = 0

            def __init__(self, raw):
                self.raw = raw

            def __getattr__(self, name):
                if name == "postprocess":
                    Counting.calls += 1
                return getattr(self.raw, name)

        edit = {**k, "highlight_mode": 5}
        del edit["output_color"]
        with rawpy.imread(f) as raw:
            fast = H.postprocess(Counting(raw), edit, f)
        with rawpy.imread(f) as raw:
            slow = raw.postprocess(**edit)
        check(f"{os.path.basename(f)} {'half' if half else 'full'}: LibRaw is not asked to process it", Counting.calls == 0)
        off = np.abs(fast.astype(np.int32) - slow) > 4
        check(f"{os.path.basename(f)} {'half' if half else 'full'}: the finished edit picture is LibRaw's",
              fast.shape == slow.shape and float(off.any(2).mean()) < 3e-4, f"{off.any(2).mean():.5%}")
        part = 1.0 if got is None or got.shape != want.shape else float((got != want).any(2).mean())
        check(f"{os.path.basename(f)} {'half' if half else 'full'}: LibRaw's picture", part <= (0 if half else 2e-4), f"{part:.5%} differ")
if photos:
    check("the Rust path ran on real photos", used > 0)
sys.exit(FAILED)
