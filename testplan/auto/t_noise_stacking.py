"""Multi-frame noise stacking with heat-noise handling (synthetic frames).

- 8 shifted noisy frames -> noise drops ~sqrt(8) (>2.3x) vs one frame;
- a moving object in one frame is rejected by the sigma clip;
- hot pixels (fixed sensor position) are removed via an auto-detected dark
  frame, and via the hot-pixel map when there is no dark frame.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from noise_stacking import detect_dark_frames, noise_stack  # noqa: E402

rng = np.random.default_rng(7)
H, W = 300, 400
yy, xx = np.mgrid[: H + 40, : W + 40]
scene = (0.25 + 0.15 * np.sin(xx / 9.0) * np.cos(yy / 13.0) + 0.1 * ((xx // 40 + yy // 40) % 2)).astype(np.float32)
scene = np.repeat(scene[..., None], 3, axis=2) * np.array([1.0, 0.9, 0.8], np.float32)
hot = [(50, 60), (120, 300), (250, 33)]


def frame(dx, dy, sigma=0.03, with_hot=True):
    f = scene[20 + dy : 20 + dy + H, 20 + dx : 20 + dx + W].copy()
    f += rng.normal(0, sigma, f.shape).astype(np.float32)
    if with_hot:
        for y, x in hot:
            f[y, x] = 0.9
    return np.clip(f, 0, None)


shifts = [(0, 0), (3, -2), (-4, 1), (2, 5), (-1, -3), (5, 2), (-3, -4), (1, 3)]
frames = [frame(dx, dy) for dx, dy in shifts]
frames[3][100:140, 150:190] = 0.95  # a "car" in one frame only
truth = scene[20 : 20 + H, 20 : 20 + W]

res = noise_stack(frames, align=True)
assert res.success, res.error_message
inner = (slice(20, H - 20), slice(20, W - 20))
noise_one = float(np.std((frames[0] - truth)[inner]))
noise_stack_ = float(np.std((res.image - truth)[inner]))
assert noise_one / noise_stack_ > 2.3, (noise_one, noise_stack_)
assert abs(float(res.image[120, 170, 1]) - float(truth[120, 170, 1])) < 0.05, "mover rejected"
for y, x in hot:
    assert res.image[y, x, 1] < 0.6, f"hot pixel at {(y, x)} survived: {res.image[y, x]}"
print(f"  OK   8 frames: noise {noise_one:.4f} -> {noise_stack_:.4f} (x{noise_one / noise_stack_:.1f}); mover rejected; hot px map {res.hot_pixels}")

# A subject that moves in EVERY frame must come out as the reference pose
# (sharp), not a ghosted blend of all poses.
mov = [f.copy() for f in frames[:6]]
for k, f in enumerate(mov):
    f[180:230, 40 + 30 * k : 80 + 30 * k] = 0.9
res3 = noise_stack(mov, align=True)
assert res3.success
patch_ref = mov[0][185:225, 45:75, 1]
patch_out = res3.image[185:225, 45:75, 1]
assert abs(float(patch_out.mean()) - float(patch_ref.mean())) < 0.05, (patch_out.mean(), patch_ref.mean())
ghost = res3.image[185:225, 45 + 90 : 75 + 90, 1]  # where pose 3 was, not in ref
assert float(ghost.mean()) < 0.6, f"ghost of a later pose: {ghost.mean():.2f}"
print(f"  OK   moving subject keeps the reference pose (no ghosts); mean frames used {res3.mean_frames}")

# Tripod + dark frame: hot pixels do not move, dark frame subtracts them.
tripod = [frame(0, 0) for _ in range(4)]
dark = np.clip(rng.normal(0.0005, 0.0005, (H, W, 3)), 0, None).astype(np.float32)
for y, x in hot:
    dark[y, x] = 0.9 - float(truth[y, x, 1])
assert detect_dark_frames(tripod + [dark]) == [4]
res2 = noise_stack(tripod + [dark], align=False, remove_hot_pixels=False)
assert res2.success and res2.dark_frames == 1
for y, x in hot:
    assert abs(float(res2.image[y, x, 1]) - float(truth[y, x, 1])) < 0.1, res2.image[y, x]
print("  OK   dark frame auto-detected and subtracted")

# Grey (2-D) and RGBA frames stack as RGB; an empty noise sample (frame
# with no valid overlap) gives a flat table instead of IndexError.
import noise_stacking as _NS  # noqa: E402

gray = [frame(0, 0, with_hot=False)[..., 1] for _ in range(3)]
rg = noise_stack(gray, align=False)
assert rg.success and rg.image.shape == (H, W, 3), (rg.success, getattr(rg.image, "shape", None), rg.error_message)
rgba = [np.dstack([f, np.ones((H, W, 1), np.float32)]) for f in (frame(0, 0, with_hot=False) for _ in range(3))]
ra = noise_stack(rgba, align=False)
assert ra.success and ra.image.shape == (H, W, 3), (ra.success, ra.error_message)
tbl = _NS._noise_table(np.array([], np.float32), np.array([], np.float32))
assert len(tbl[0]) == 2 and float(tbl[1][0]) > 0
print("  OK   grey / RGBA frames stack; empty noise sample does not crash")

bad = noise_stack([frames[0]])
assert not bad.success and "two" in bad.error_message
print("ALL NOISE STACKING TESTS PASSED")
