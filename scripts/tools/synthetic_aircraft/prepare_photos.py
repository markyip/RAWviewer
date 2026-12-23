"""Turn real photos into separate training and verification sets of cutouts.

    PYTHONPATH=src pixi run python scripts/tools/synthetic_aircraft/prepare_photos.py \\
        --photos <dir> --out <dir>

``--photos`` holds one subfolder per class. Each photo goes through the same
subject isolation as in the app. Writes:

    <out>/training/<class>/        may be mixed with renders
    <out>/verification/<class>/    real photos only; never train on these

Near-duplicates, and files named ``<photo>__<n>`` cut from one photo, always land
in the same set. Otherwise the test would partly measure memory.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def difference_hash(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (gray[:, 1:] > gray[:, :-1]).ravel()


def group_related(names: list, hashes: np.ndarray, max_bits: int = 6) -> np.ndarray:
    """Same group number for near-duplicates and for cutouts of the same photo."""
    group = np.arange(len(names))
    source = np.array([n.split("__")[0] for n in names])
    for i in range(len(names)):
        rest = slice(i + 1, None)
        close = (hashes[rest] != hashes[i]).sum(1) <= max_bits
        for j in np.where(close | (source[rest] == source[i]))[0] + i + 1:
            group[group == group[j]] = group[i]
    return group


def choose_verification(labels: np.ndarray, groups: np.ndarray, share: float, seed: int = 0):
    """Boolean mask of the verification items: whole groups, about ``share`` per class."""
    rng = np.random.default_rng(seed)
    held = np.zeros(len(labels), bool)
    for c in np.unique(labels):
        mine = labels == c
        want = round(mine.sum() * share)
        for g in rng.permutation(np.unique(groups[mine])):
            if held[mine].sum() >= want:
                break
            held |= groups == g
    return held


def main() -> None:
    import custom_models
    from custom_models import _extract_subject_crop

    mattes: list = []  # the matte behind the latest cutout, so it is computed only once
    subject_alpha = custom_models._subject_alpha

    def remember_matte(rgb):
        mattes.append(subject_alpha(rgb))
        return mattes[-1]

    custom_models._subject_alpha = remember_matte

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--photos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verification-share", type=float, default=0.35)
    ap.add_argument("--splits", type=int, default=1,
                    help="make this many different splits, in <out>/split0, <out>/split1, ...")
    ap.add_argument("--min-side", type=int, default=100, help="skip smaller cutouts (long side)")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"{args.out} is not empty. Mixing with an older split could leak photos.")

    cutouts, names, classes, hashes, skipped = [], [], [], [], 0
    for folder in sorted(p for p in args.photos.iterdir() if p.is_dir()):
        for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS):
            with Image.open(path) as opened:
                photo = ImageOps.exif_transpose(opened).convert("RGB")
            mattes.clear()
            cut = _extract_subject_crop(photo)
            found = cut is not None and max(cut.size) >= args.min_side
            if found and cut.size == photo.size:
                # Either the subject fills the photo, or none was found.
                alpha = mattes[0] if mattes else None
                found = alpha is not None and (alpha > 0.2).mean() > 0.05
            if not found:
                skipped += 1
                continue
            cutouts.append(cut)
            names.append(path.stem)
            classes.append(folder.name)
            hashes.append(difference_hash(np.asarray(cut)))
    if not cutouts:
        ap.error("no usable photos found")

    labels = np.array(classes)
    groups = group_related(names, np.array(hashes))
    for n in range(args.splits):
        out = args.out / f"split{n}" if args.splits > 1 else args.out
        held = choose_verification(labels, groups, args.verification_share, seed=n)
        assert not set(groups[held]) & set(groups[~held])
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "split.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["set", "class", "photo", "group"])
            for cut, name, cls, group, h in zip(cutouts, names, classes, groups, held):
                part = "verification" if h else "training"
                (out / part / cls).mkdir(parents=True, exist_ok=True)
                cut.save(out / part / cls / f"{name}.png")
                writer.writerow([part, cls, name, group])
        print(out)
        for c in sorted(set(classes)):
            mine = labels == c
            print(f"  {c}: {(~held & mine).sum()} training, {(held & mine).sum()} verification")
    print(f"skipped {skipped} (no clear subject, or too small)")


if __name__ == "__main__":
    main()
