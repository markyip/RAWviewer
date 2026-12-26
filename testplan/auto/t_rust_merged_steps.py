"""Merged or shared-out picture steps give the same bytes as the ones they replace."""

import itertools
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

import common_image_loader as loader  # noqa: E402
import raw_detail_enhance as detail  # noqa: E402
import rust_mask_kernels as rk  # noqa: E402

FAILED = False


def check(name, ok, info=""):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name, "" if ok else info)


if rk._fn("rv_detail_step_f32") is None:
    print("SKIP  Rust core not built")
    sys.exit(0)

rng = np.random.default_rng(5)

# ---- Sharpness, Texture and Clarity in one go
merged, used = detail._sharp_texture_clarity, 0


def counted(*args):
    global used
    out = merged(*args)
    used += out is not None
    return out


for h, w in ((40, 61), (331, 402)):
    coarse = rng.random((h // 4 + 1, w // 4 + 1, 3)).astype(np.float32) * 1.4 - 0.1
    picture = np.repeat(np.repeat(coarse, 4, 0), 4, 1)[:h, :w].copy() + rng.random((h, w, 3)).astype(np.float32) * 0.05
    picture[3, 4] = np.nan
    before, wrong = picture.copy(), []
    for sharp, texture, clarity, fringe in itertools.product((0, 40, 150), (0, 12, -60), (0, 15, -80), (0, 30)):
        sliders = {"Sharpness": sharp, "Texture": texture, "Clarity2012": clarity, "Defringe": fringe}
        detail._sharp_texture_clarity = counted
        got = detail.apply_detail_enhancements(picture, sliders, long_edge=6000 if sharp else None)
        detail._sharp_texture_clarity = lambda *_: None
        want = detail.apply_detail_enhancements(picture, sliders, long_edge=6000 if sharp else None)
        if not np.array_equal(got, want, equal_nan=True):
            wrong.append(tuple(sliders.values()))
    check(f"{w}x{h}: 54 slider settings, the same as one step after the other", not wrong, str(wrong))
    check(f"{w}x{h}: the picture handed in is left alone", np.array_equal(picture, before, equal_nan=True))
detail._sharp_texture_clarity = merged
check("the merged version ran for every pair of sliders", used == 2 * 2 * 20, str(used))

# ---- Turning and mirroring
wrong = []
for shape in ((1, 9), (9, 1), (33, 32), (37, 53), (401, 303)):
    for kind in (np.uint8, np.uint16, np.float32):
        picture = (rng.random((*shape, 3)) * 250).astype(kind)
        for mirror, turns in itertools.product((False, True), range(4)):
            got = rk.turn_picture(picture, mirror, turns)
            want = np.rot90(np.fliplr(picture) if mirror else picture, turns)
            if got is None or not got.flags.c_contiguous or not np.array_equal(got, want):
                wrong.append((shape, kind.__name__, mirror, turns))
check("turns and mirrors: every pixel in its place", not wrong, str(wrong[:5]))
large = rng.integers(0, 65536, (1100, 1000, 3)).astype(np.uint16)
orders = {2: np.fliplr(large), 3: np.rot90(large, 2), 4: np.flipud(large), 5: large.transpose(1, 0, 2),
          6: np.rot90(large, 3), 7: np.rot90(np.fliplr(large), 3), 8: np.rot90(large)}
check("every EXIF orientation of a large picture", all(np.array_equal(loader._turned(large, o), p) for o, p in orders.items()))
check("other layouts are left to OpenCV", rk.turn_picture(large[:, :, 0], False, 1) is None
      and rk.turn_picture(large[:, ::2], False, 1) is None)

# ---- 16-bit values to float
for gain in (1.0 / 65535, 1.7 / 65535, 3.1):
    got, want = rk.scale_u16(large, gain), np.multiply(large, np.float32(gain), dtype=np.float32)
    check(f"scaled by {gain:.3g}: the same bits", got.dtype == np.float32 and np.array_equal(got.view("u4"), want.view("u4")))
check("a view with gaps works too", np.array_equal(rk.scale_u16(large[:, ::2], 2.0), large[:, ::2] * np.float32(2.0)))

sys.exit(FAILED)
