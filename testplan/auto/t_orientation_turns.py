"""Turning a picture upright: every EXIF orientation, every pixel type."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

import common_image_loader as L
from raw_tone_recovery import linearize_reconstruct_edit_base

failures = 0


def check(name, ok):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name)
    failures += not ok


# What each orientation means, one output pixel at a time: (row, column) of
# the stored picture shown at (y, x), for stored height h and width w.
SHOWN = {
    2: lambda y, x, h, w: (y, w - 1 - x), 3: lambda y, x, h, w: (h - 1 - y, w - 1 - x),
    4: lambda y, x, h, w: (h - 1 - y, x), 5: lambda y, x, h, w: (x, y),
    6: lambda y, x, h, w: (h - 1 - x, y), 7: lambda y, x, h, w: (h - 1 - x, w - 1 - y),
    8: lambda y, x, h, w: (x, w - 1 - y),
}
rng = np.random.default_rng(1)
for o, where in SHOWN.items():
    ok = True
    for dtype in (np.uint8, np.uint16, np.float32, np.float64):
        for shape in ((31, 47, 3), (31, 47), (31, 47, 4), (31, 47, 1), (1, 5, 3)):
            a = rng.integers(0, 250, shape).astype(dtype)
            h, w = shape[:2]
            size = (w, h) if o >= 5 else (h, w)
            y, x = np.mgrid[: size[0], : size[1]]
            want = a[where(y, x, h, w)]
            for given in (a, np.repeat(a, 2, 0)[::2]):
                got = L._turned(given, o)
                ok &= got.dtype == a.dtype and got.flags.c_contiguous and np.array_equal(got, want)
                ok &= not np.shares_memory(got, given)
    check(f"orientation {o}", ok)
a = rng.integers(0, 65535, (40, 60, 3)).astype(np.uint16)
before = a.astype(np.float32) * (1.74 / 65535.0)
got = linearize_reconstruct_edit_base(a, None, gain=1.74)
check("floating point conversion is unchanged", got.dtype == np.float32 and np.array_equal(got, before))
print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
