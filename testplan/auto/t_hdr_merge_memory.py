"""HDR merge in strips: same picture as in one piece, from memory or from disk."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import raw_stitching as R  # noqa: E402
from noise_stacking import FrameSpool  # noqa: E402

rng = np.random.default_rng(4)
H, W = 1301, 500  # taller than several strips, not a multiple of 32
base = cv2.resize(rng.random((H // 20, W // 20, 3), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
base = np.clip(base + 0.1 * rng.random((H, W, 3), dtype=np.float32), 0, 1)
frames = []
for i, ev in enumerate((0.3, 0.7, 1.3, 2.4)):
    im = base.copy()
    cv2.circle(im, (150 + 25 * i, 700), 60, (0.7, 0.2, 0.1), -1)  # moves across a strip edge
    frames.append((np.clip(im * ev, 0, 1) * 65535 + 0.5).astype(np.uint16))
before = [f.copy() for f in frames]


def merge(rows, deghost, src=None, **kw):
    R._HDR_FUSE_ROWS = rows
    return R.merge_hdr_exposure_fusion(
        list(src or frames), highlight_weight=1.4, shadow_weight=0.7, deghost=deghost, **kw
    )


for deghost in (False, True):
    whole, whole_maps = merge(100000, deghost, return_weight_maps=True)
    strips, maps = merge(256, deghost, return_weight_maps=True)
    assert np.array_equal(whole, strips), ("strips must join exactly", deghost)
    assert all(np.array_equal(a, b) for a, b in zip(whole_maps, maps)), deghost
    spool = FrameSpool(1)
    try:
        shares = []
        disk = merge(256, deghost, [spool.store(f, f.dtype) for f in frames], consume=True,
                     keep=lambda im: spool.store(im, im.dtype), progress=shares.append)
        assert np.array_equal(whole, disk), ("from disk", deghost)
        assert shares == sorted(shares) and abs(shares[-1] - 1.0) < 1e-9, shares
        assert not deghost or len(spool.frames) > len(frames), "motion correction never ran"
    finally:
        spool.close()
assert all(np.array_equal(a, b) for a, b in zip(frames, before)), "the caller's frames changed"
print("PASS strips, disk and one piece give the same picture")

shaken = [np.roll(f, (3 * i, -4 * i), axis=(0, 1)) for i, f in enumerate(frames)]
plain, ok1 = R.align_hdr_images(list(shaken))
spool = FrameSpool(1)
try:
    eaten, ok2 = R.align_hdr_images(list(shaken), consume=True, keep=lambda im: spool.store(im, im.dtype))
    assert ok1 and ok2 and all(np.array_equal(a, b) for a, b in zip(plain, eaten))
finally:
    spool.close()
print("PASS aligning from disk gives the same frames")


# ---- focus stacks and HDR panoramas: from memory, consumed, or from disk
from focus_stacking import focus_stack, fuse_prepared_stack, prepare_focus_stack  # noqa: E402

sharp = (np.clip(base, 0, 1) * 65535).astype(np.uint16)
soft = cv2.GaussianBlur(sharp, (0, 0), 4)
stack = []
for i in range(3):
    im = soft.copy()
    im[i * H // 3:(i + 1) * H // 3] = sharp[i * H // 3:(i + 1) * H // 3]
    stack.append(np.roll(im, i, axis=1))
opts = dict(frame_weights=[1.0, 0.9, 1.0], focus_points=[(0.5, 0.2, 0.1, 2)])
kept = [f.copy() for f in stack]
plain = focus_stack(stack, **opts)
assert plain.success and all(np.array_equal(a, b) for a, b in zip(stack, kept)), "frames changed"
stored = fuse_prepared_stack(prepare_focus_stack(list(stack)), **opts)
assert np.array_equal(plain.image, stored), "the tuning preview and the merge must agree"
spool = FrameSpool(1)
try:
    disk = focus_stack([spool.store(f, f.dtype) for f in stack], consume=True, max_workers=1,
                       keep=lambda im: spool.store(im, im.dtype), **opts)
    assert disk.success and np.array_equal(plain.image, disk.image)
    assert len(spool.frames) > len(stack), "aligned frames were not stored"
finally:
    spool.close()
print("PASS focus stack: memory, preview and disk give the same picture")

wide = cv2.resize(rng.random((60, 160, 3), dtype=np.float32), (1280, 480))
wide = np.clip(0.6 * wide + 0.4 * cv2.resize(rng.random((160, 420, 3), dtype=np.float32), (1280, 480)), 0, 1)
pano = [(np.clip(wide[:, x:x + 800] * ev, 0, 1) * 65535).astype(np.uint16) for x in (0, 480) for ev in (0.6, 1.2)]
names = [f"/x/{i}.jpg" for i in range(4)]
cv2.setRNGSeed(7)  # OpenCV's stitcher picks random points: same seed, same panorama
plain = R.merge_hdr_panorama(list(pano), names, group_size=2, deghost=True)
assert plain.success, plain.error_message
spool = FrameSpool(1)
try:
    given = [spool.store(f, f.dtype) for f in pano]
    cv2.setRNGSeed(7)
    disk = R.merge_hdr_panorama(given, names, group_size=2, deghost=True, consume=True,
                                keep=lambda im: spool.store(im, im.dtype), max_workers=1)
    assert disk.success and np.array_equal(plain.image, disk.image) and not given
finally:
    spool.close()
print("PASS HDR panorama: memory and disk give the same picture")

for mode in ("hdr", "hdr_panorama", "focus_stack", "noise_stack", "panorama"):
    photos, work = R.merge_memory_bytes(mode, 9, 4688, 7028)
    assert 1e9 < work < 9e9 and photos >= 0, (mode, photos, work)
    print(f"  {mode}: 9 x 33 MP, {(photos + work) / 1e9:.1f} GB, or {work / 1e9:.1f} GB with the photos on disk")
