"""Merging RAW photos into a DNG: HDR in linear light, focus stacks with their highlights."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import raw_stitching as R  # noqa: E402
from focus_stacking import focus_stack  # noqa: E402

rng = np.random.default_rng(4)
H, W = 420, 640
base = np.zeros((H, W, 3), np.float32)
for size, amount in ((6, 0.5), (40, 0.3), (160, 0.2)):
    base += cv2.resize(rng.random((size, size * 3 // 2, 3), dtype=np.float32), (W, H)) * amount

x = np.concatenate([np.geomspace(1e-6, 4.0, 30000), [0.0, 4.0]]).astype(np.float32)[None, :, None].repeat(3, axis=2)
back = R.from_extended_display(R.to_extended_display(x))
assert np.max(np.abs(back - x) / (x + 1e-3)) < 4e-3, "the round trip must keep shadows and highlights"
shown = R.to_display_referred(x).astype(int)
assert np.abs(np.minimum(R.to_extended_display(x).astype(int) * 2, 65535) - shown).max() <= 8
print("PASS frames keep two stops above white")

scene = base * np.geomspace(0.01, 12.0, W, dtype=np.float32)[None, :, None]


def shoot(ev, spot=None, tint=1.0):
    light = scene.copy()
    if spot is not None:
        light[180:240, spot:spot + 60] = (0.04, 0.01, 0.005)
    light = light * 2.0 ** ev * np.float32([tint, 1.0, 1.0])
    light += rng.normal(size=light.shape).astype(np.float32) * np.sqrt(light / 8000 + 1e-7)
    return R.to_extended_display(np.clip(light, 0, 1))


def error(img, where):
    return float(np.sqrt(np.mean(((img - scene)[where] / scene[where]) ** 2)))


frames = [shoot(ev, tint=1 + 0.03 * i) for i, ev in enumerate((-4, -2, 0, 2, 4))]
steps = []
merged = R.merge_hdr_linear(frames, progress=steps.append) / np.float32([1.06, 1, 1])
middle = R.from_extended_display(frames[2]) / np.float32([1.06, 1, 1])
level = scene.max(axis=-1)
dark, mid, bright = level < 0.01, (level > 0.05) & (level < 0.6), level > 1.5
assert error(merged, dark) < 0.5 * error(middle, dark), "shadows must be cleaner than one photo's"
assert error(merged, bright) < 0.3 * error(middle, bright), "highlights must come back"
assert abs(np.median((merged / scene)[mid]) - 1) < 0.01, "must open as bright as the middle photo"
assert steps == sorted(steps) and steps[-1] == 1.0
print("PASS HDR: range of the bracket, brightness of the middle photo")

ghosted = [shoot(ev, spot={3: 40, 4: 140}.get(i)) for i, ev in enumerate((-4, -2, 0, 2, 4))]
spots = np.zeros((H, W), bool)
for at in (40, 140):  # a passer-by in the brighter photos must not show
    spots[190:230, at + 10:at + 50] = True
clean, ghosts = (error(R.merge_hdr_linear(ghosted, deghost=d), spots) for d in (True, False))
assert clean < 0.15 < ghosts, (clean, ghosts)
lamp = np.full((200, 200, 3), 0.05, np.float32)
lamp[60:140, 60:140] = 1.3  # blown in every photo, and elsewhere in the first one
away = np.full((200, 200, 3), 0.05, np.float32)
away[10:50, 60:140] = 1.3
shots = [R.to_extended_display(f) for f in (away * 0.9, lamp, lamp * 1.1)]
assert R.merge_hdr_linear(shots)[70:130, 70:130].min() > 0.9, "a blown area must not take a darker photo's background"
left_out = R.merge_hdr_linear(frames, image_weights=[1, 1, 1, 0, 0])
assert np.array_equal(left_out, R.merge_hdr_linear(frames[:3]))
try:
    R.merge_hdr_linear([np.zeros((64, 64, 3), np.uint16), frames[0][:64, :64]])
except ValueError:
    pass
else:
    raise AssertionError("photos with nothing in common must be refused")
print("PASS HDR: moving objects, photos left out, photos that cannot match")

sharp = np.clip(base * np.geomspace(0.3, 3.5, W, dtype=np.float32)[None, :, None], 0, 3.9)
soft = cv2.GaussianBlur(sharp, (0, 0), 4)
stack = []
for i in range(3):
    im = soft.copy()
    im[i * H // 3:(i + 1) * H // 3] = sharp[i * H // 3:(i + 1) * H // 3]
    stack.append(im)
still = dict(align=False, local_align=False)
usual = focus_stack([R.to_display_referred(f) for f in stack], **still)
wide = focus_stack([R.to_extended_display(f) for f in stack], white=R.EXTENDED_WHITE, **still)
assert usual.success and wide.success
linear = R.from_extended_display(wide.image)
assert sharp.max() > 1.5 and linear.max() > 0.9 * sharp.max(), "highlights above white were lost"
assert wide.image.shape == usual.image.shape
apart = np.abs(R.to_display_referred(linear).astype(int) - usual.image)[usual.image.max(axis=-1) < 60000]
assert np.percentile(apart, 99) < 650, "the DNG must show the same stack as the TIFF"
print("PASS focus stack: same picture, highlights kept")

white = [np.maximum(R.to_display_referred(f), 0) for f in stack]
for f in white:
    f[:, 300:] = 65535  # a product photo's blown background
done = focus_stack(white, align=False, local_align=False, auto_crop=False).image
assert done[:, 330:].min() > 64000 and done[:, :280].max(axis=-1).min() > 1000, "white background turned black"
print("PASS focus stack: a pure white background stays white")
