"""Rebuilding blown highlights in Rust: the same picture as LibRaw's mode 5.

Checks the kernel against a plain version of the method, then real RAWs
against LibRaw itself when RAWVIEWER_SAMPLE_DIRS (":"-separated) is set.
"""
import glob
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
# LibRaw's threaded half-size X-Trans decode differs from run to run.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import cv2
import numpy as np

import rust_mask_kernels as K
from rawviewer_core_bridge import get_rust_core, rust_thread_limit

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


if get_rust_core() is None:
    print("SKIP: Rust library not built")
    sys.exit(0)
check("library has the kernel", K.rebuild_highlights_ready())


def plain(px, clip, key, cell, matrix, mode):
    """The method, a whole grid at a time."""
    f32 = np.float32
    px = px.astype(np.int64)
    h, w = px.shape[:2]
    gh, gw = h // cell, w // cell
    grow = f32(2.0 ** (4 - mode))
    done = px.copy()
    key_px = px[..., key]
    for c in range(3):
        if c == key or not gh or not gw:
            continue
        chan = px[..., c]
        sure = (chan // int(clip[c]) == 1) & (key_px > 24000)
        blocks = lambda a: a[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).swapaxes(1, 2)  # noqa: E731
        ok = blocks(sure).all((2, 3))
        ratio = blocks(chan).sum((2, 3)).astype(f32) / np.maximum(blocks(key_px).sum((2, 3)), 1).astype(f32)
        grid = np.where(ok, ratio, f32(0))
        for _ in range(int(32 / grow)):
            wide = np.pad(grid, 1)
            total, count = np.zeros((gh, gw), f32), np.zeros((gh, gw), np.int64)
            for dy, dx, weight in ((-1, -1, 1), (-1, 0, 2), (-1, 1, 1), (0, 1, 2),
                                   (1, 1, 1), (1, 0, 2), (1, -1, 1), (0, -1, 2)):
                near = wide[1 + dy: 1 + dy + gh, 1 + dx: 1 + dx + gw]
                total += f32(weight) * near
                count += weight * (near > 0)
            new = (grid == 0) & (count > 3)
            if not new.any():
                break
            grid = np.where(new, (total + grow) / (count.astype(f32) + grow), grid)
        grid = np.where(grid == 0, f32(1), grid)
        full = np.repeat(np.repeat(grid, cell, 0), cell, 1)
        part = done[: gh * cell, : gw * cell, c]
        raised = np.minimum((key_px[: gh * cell, : gw * cell].astype(f32) * full).astype(np.int64), 65535)
        blown = part // int(clip[c]) > 1
        part[blown] = np.maximum(part, raised)[blown]
    out = done.astype(f32)
    r, g, b = out[..., 0], out[..., 1], out[..., 2]
    m = matrix.astype(f32)
    mixed = np.stack([m[i, 0] * r + m[i, 1] * g + m[i, 2] * b for i in range(3)], -1)
    return np.clip(mixed, 0, 65535).astype(np.uint16)


rng = np.random.default_rng(3)
matrix = np.float32([[1.7, -0.5, -0.2], [-0.2, 1.5, -0.3], [0.0, -0.6, 1.6]])
touched = 0
for h, w, cell, mode in ((400, 600, 2, 5), (403, 601, 4, 5), (90, 70, 2, 3), (90, 70, 4, 9), (3, 3, 4, 5), (1, 9, 2, 5)):
    light = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), max(1.0, min(h, w) / 12))
    light = (light - light.min()) / max(float(np.ptp(light)), 1e-6)
    gain = np.float32([0.95, 0.6, 1.0])
    px = np.minimum(light[..., None] * np.float32([1.1, 1.3, 1.0]) * 90000 * gain, 65535 * gain).astype(np.uint16)
    clip = (np.float32(32000) * gain).astype(np.uint32)
    native = K.rebuild_highlights(px, clip, 2, cell, matrix, mode)
    want = plain(px, clip, 2, cell, matrix, mode)
    touched += int((want != plain(px, np.uint32([65535] * 3), 2, cell, matrix, mode)).any(-1).sum())
    diff = np.abs(native.astype(int) - want).max()
    check(f"{h}x{w}, cell {cell}, mode {mode}", diff <= 1, f"off by {diff}")
    with rust_thread_limit(1):
        check("  one thread gives the same", np.array_equal(native, K.rebuild_highlights(px, clip, 2, cell, matrix, mode)))
check("the made-up pictures really had blown areas", touched > 1000, touched)
good = np.zeros((8, 8, 3), np.uint16)
check("wrong input is refused", K.rebuild_highlights(good.astype(np.float32), clip, 2, 2, matrix, 5) is None
      and K.rebuild_highlights(good[:, ::2], clip, 2, 2, matrix, 5) is None
      and K.rebuild_highlights(good, np.uint32([0, 1, 1]), 2, 2, matrix, 5) is None
      and K.rebuild_highlights(good, clip, 2, 2, matrix, 1) is None)

# Olympus ORF and Hasselblad 3FR files bring a colour matrix that LibRaw does not use.
import raw_highlights as H

table = np.float32([[0.75, -0.2, -0.05], [-0.35, 1.2, 0.17], [-0.05, 0.16, 0.65], [0, 0, 0]])
brought = np.float32([[1.48, -0.36, -0.12, 0], [-0.19, 1.39, -0.2, 0], [0.01, -0.3, 1.29, 0]])
photo = types.SimpleNamespace(rgb_xyz_matrix=table, color_matrix=brought)
plain_photo = types.SimpleNamespace(rgb_xyz_matrix=table, color_matrix=np.zeros((3, 4), np.float32))
for pick in (H._camera_matrix, H._lab_matrix):
    usual = pick(plain_photo, "a.orf")
    check(f"{pick.__name__}: only a DNG's own matrix is used",
          all(np.array_equal(pick(photo, name), usual) for name in ("a.ORF", "a.3fr", "a.nef", "a.arw", "a.raf"))
          and not np.allclose(pick(photo, "a.DNG"), usual, atol=0.01)
          and np.array_equal(pick(plain_photo, "a.dng"), usual))
check("a DNG's own matrix is used as it is", np.array_equal(H._camera_matrix(photo, "a.dng"), brought[:, :3]))

# Real photos against LibRaw.
folders = [d for d in os.environ.get("RAWVIEWER_SAMPLE_DIRS", "").split(os.pathsep) if d]
if folders:
    # LibRaw's threads race on X-Trans, so two of its own pictures differ; one thread repeats.
    os.environ["OMP_NUM_THREADS"] = "1"
    import rawpy

    from raw_tone_recovery import edit_base_decode_params, recovery_decode_params

    def readable(path):
        try:
            with rawpy.imread(path) as raw:
                return raw.raw_image is not None
        except rawpy.LibRawError:  # a kind this LibRaw cannot decode, such as Nikon HE
            return False

    for folder in folders:
        found = sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True))
        for path in [next((f for f in found if f.lower().endswith(kind) and readable(f)), None)
                     for kind in (".cr3", ".nef", ".arw", ".raf", ".dng", ".orf", ".3fr", ".rw2")]:
            if path is None:
                continue
            for name, params in (("edit", edit_base_decode_params(half_size=True, demosaic="AHD", for_file=path)),
                                 ("recovery", recovery_decode_params(half_size=True, for_file=path))):
                with rawpy.imread(path) as raw:
                    want = raw.postprocess(**params)
                with rawpy.imread(path) as raw:
                    got = H.postprocess(raw, params, path)
                off = np.abs(got.astype(int) - want)
                check(f"{os.path.basename(path)} {name}: as LibRaw", off.max() <= 3, f"off by {off.max()}")
else:
    print("SKIP: real photos (set RAWVIEWER_SAMPLE_DIRS)")

print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
