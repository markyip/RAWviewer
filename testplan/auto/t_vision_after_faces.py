"""Apple Vision subject masks keep working after face analysis has run.

Face analysis imports the Vision framework package, after which PyObjC
returns ``(result, error)`` tuples from ``*_error_`` calls for the rest of
the process. apple_vision_masks assumed the bare form and returned None,
so every later Subject mask silently fell back to CPU BiRefNet (~10 s
instead of ~0.1 s). macOS 14+ only; skipped elsewhere.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

if sys.platform != "darwin":
    print("SKIP  macOS only")
    sys.exit(0)

import apple_vision_masks as V  # noqa: E402

if not V.is_available():
    print("SKIP  Apple Vision subject masks unavailable (macOS < 14)")
    sys.exit(0)

import raw_ai_masks as M  # noqa: E402

# A simple synthetic subject: a bright disc on a dark textured background.
h, w = 600, 900
yy, xx = np.mgrid[:h, :w]
rng = np.random.default_rng(0)
img = (30 + 20 * rng.random((h, w))).astype(np.float32)
img[(yy - 300) ** 2 + (xx - 450) ** 2 < 150 ** 2] = 220
rgb = np.repeat(img[..., None], 3, axis=2).astype(np.uint8)

before = V.segment_subject_vision(rgb, (h, w))
import Vision  # noqa: E402,F401  -- what face analysis does: loads bridge metadata

after = V.segment_subject_vision(rgb, (h, w))
if before is None:
    print("SKIP  Vision found no subject in the synthetic image")
    sys.exit(0)
assert after is not None, "Vision subject mask lost after Vision metadata loaded"
assert np.abs(after.astype(np.float32) - before.astype(np.float32)).mean() < 0.02
t = time.perf_counter()
M.segment_subject(rgb, (h, w), focus_xy=(450.0, 300.0))
dt = time.perf_counter() - t
assert "subject" not in M._SESSIONS, "fell back to BiRefNet"
print(f"  OK   Vision subject mask unchanged after Vision import ({dt:.2f}s, no BiRefNet)")
print("ALL VISION-AFTER-FACES TESTS PASSED")
