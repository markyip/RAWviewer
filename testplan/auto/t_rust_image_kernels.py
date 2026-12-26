"""Shrink, clamp and saturation kernels, the shared work queue, and the
preview's encode cache.

The kernels must agree with the OpenCV / NumPy code they replace, and the
cached preview must equal a fresh render even after buffers were evicted.
"""

import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2
import numpy as np

import raw_edit_pipeline as P
import rust_mask_kernels as K
from raw_adjustments import DEFAULT_ADJUSTMENTS
from rawviewer_core_bridge import get_rust_core, rust_thread_limit

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


lib = get_rust_core()
if lib is None:
    print("SKIP: Rust library not built")
    sys.exit(0)
for symbol in ("rv_shrink_area_f32", "rv_floor_zero_f32"):
    check(f"library has {symbol}", getattr(lib, symbol, None) is not None)

rng = np.random.default_rng(5)

# ------------------------------------------------------------------ shrink
worst = 0.0
for ch in (1, 3):
    for h, w, dh, dw in (
        (854, 1280, 213, 320), (1367, 2051, 320, 480), (37, 53, 36, 53), (37, 53, 1, 1),
        (101, 97, 13, 50), (8, 8, 8, 8), (3, 1000, 2, 7), (600, 900, 300, 450),
    ):
        a = rng.random((h, w, 3) if ch == 3 else (h, w), dtype=np.float32) * 2 - 0.3
        want = cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA)
        got = K.shrink_area(a, (dw, dh))
        if got.shape != want.shape:
            check(f"shrink shape {a.shape}", False, f"{got.shape} != {want.shape}")
            continue
        worst = max(worst, float(np.abs(got - want).max()))
check("shrink matches OpenCV", worst < 2e-6, f"max {worst:.2e}")

strided = rng.random((80, 60, 3), dtype=np.float32)[::2]
check("a strided image takes the OpenCV path",
      np.array_equal(K.shrink_area(strided, (20, 10)),
                     cv2.resize(strided, (20, 10), interpolation=cv2.INTER_AREA)))
a = rng.random((40, 60), dtype=np.float32)
check("enlarging takes the OpenCV path",
      np.array_equal(K.shrink_area(a, (90, 80)),
                     cv2.resize(a, (90, 80), interpolation=cv2.INTER_AREA)))

# ------------------------------------------------------------------- clamp
a = rng.random((700, 501, 3), dtype=np.float32) - 0.5
a[3, 4, 1] = np.nan
want = np.maximum(a, 0.0)
got = K.floor_zero(a)
check("clamp is in place and matches NumPy",
      got is a and np.array_equal(a, want, equal_nan=True))
frozen = np.ones((80, 80), np.float32)
frozen.flags.writeable = False
try:
    K.floor_zero(frozen)
    check("a read-only image is refused", False)
except ValueError:
    check("a read-only image is refused", True)

# -------------------------------------------------------------- saturation
img = rng.random((301, 517, 3), dtype=np.float32) * 1.2 - 0.1
img[0, :4] = [[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5], [1, 0, 0]]
worst = 0.0
for sat, vib in ((10, 20), (-100, 0), (100, 100), (-60, 80), (0, -100)):
    adj = {"Saturation": float(sat), "Vibrance": float(vib)}
    rust = P._apply_saturation_vibrance(img, adj)
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    try:
        plain = P._apply_saturation_vibrance(img, adj)
    finally:
        del os.environ["RAWVIEWER_RUST_CORE"]
    worst = max(worst, float(np.abs(rust - plain).max()))
check("saturation matches the NumPy path", worst < 1e-4, f"max {worst:.2e}")

# -------------------------------------------------------------- work queue
big = rng.random((1200, 1600, 3), dtype=np.float32)
want = K.shrink_area(big, (333, 211))
with rust_thread_limit(1):
    check("one thread and many give the same pixels",
          np.array_equal(K.shrink_area(big, (333, 211)), want))
bad = []


def hammer():
    for _ in range(25):
        if not np.array_equal(K.shrink_area(big, (333, 211)), want):
            bad.append(1)


threads = [threading.Thread(target=hammer) for _ in range(6)]
for t in threads:
    t.start()
for t in threads:
    t.join()
check("six callers at once stay correct", not bad)

# ------------------------------------------------------------ encode cache
# The same display buffer can be rewritten in place. The three formerly
# sampled pixels stay put; only a generation bump keeps the preview honest.
base = np.full((900, 1350, 3), 0.2, np.float32) + rng.random((900, 1350, 1), dtype=np.float32) * 0.05
stage, display = P.process_linear_edit_buffer_staged, P._apply_display_stage_staged
step = [0]
held = base.copy()


def moving_patch(_img, _merged, cache):
    held[100 + step[0] * 20: 120 + step[0] * 20, 100:300] = 0.9
    cache.display_generation = int(getattr(cache, "display_generation", 0)) + 1
    return held


P.process_linear_edit_buffer_staged = lambda b, *_a, **_k: b
P._apply_display_stage_staged = moving_patch
try:
    cache = P.PreviewStageCache()
    stale = 0
    for step[0] in range(20):
        out = P.render_adjust_preview_uint8(base, dict(DEFAULT_ADJUSTMENTS), cache)
        stale += int(out[105 + step[0] * 20, 150].min()) < 200
finally:
    P.process_linear_edit_buffer_staged, P._apply_display_stage_staged = stage, display
check("a new picture is never answered from the cache", stale == 0, f"{stale} of 20 outdated")

cache = P.PreviewStageCache()
adj = dict(DEFAULT_ADJUSTMENTS, Saturation=10.0)
first = P.render_adjust_preview_uint8(base, adj, cache)
check("an unchanged picture still is", P.render_adjust_preview_uint8(base, adj, cache) is first)

if FAILURES:
    print(f"\n{len(FAILURES)} FAILED")
    sys.exit(1)
print("\nAll passed")
