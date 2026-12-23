"""Do 3D renders help? Train on photos only, then on photos plus renders.

    python compare_training.py --data <dir> --renders <dir> --per-class 10 all

``--data`` is the output of prepare_photos.py: training/ and verification/. Models
are scored only on verification/, which holds real photos that neither arm trains
on. Both arms use the same photos, starting weights and number of training steps,
so only the renders differ.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SIDE = 256  # stored size; training crops are cut from this
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


LABELS = {"photos": "photos only", "mixed": "photos + renders", "renders": "renders only",
          "closeups": "+ close-ups"}


def load_folder(root: Path, classes: list):
    images, labels = [], []
    for label, name in enumerate(classes):
        files = sorted(p for p in (root / name).iterdir() if p.suffix.lower() in (".png", ".jpg"))
        for path in files:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA)  # stretch, as in the app
            images.append(img[..., ::-1].transpose(2, 0, 1).copy())
            labels.append(label)
    return torch.from_numpy(np.stack(images)), torch.tensor(labels)


def augment(x: torch.Tensor, size: int) -> torch.Tensor:
    """Random crop, small rotation, flip and color change on a batch in [0, 1]."""
    n, dev = len(x), x.device
    scale = torch.empty(n, device=dev).uniform_(0.75, 1.05)
    angle = torch.empty(n, device=dev).uniform_(-0.2, 0.2)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    shift = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - scale).clamp(min=0)[:, None]
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = scale * angle.cos() * flip, -scale * angle.sin()
    theta[:, 1, 0], theta[:, 1, 1] = scale * angle.sin() * flip, scale * angle.cos()
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, (n, 3, size, size), align_corners=False)
    x = 1 - F.grid_sample(1 - x, grid, align_corners=False)  # new corners are white
    gain = torch.empty(n, 3, 1, 1, device=dev).uniform_(0.9, 1.1)
    gain *= torch.empty(n, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    # The background stays white, as it always is in the app.
    subject = ((1 - x.amin(1, keepdim=True)) * 20).clamp(0, 1)
    return (x * (1 + (gain - 1) * subject)).clamp(0, 1)


def build_model(name: str, classes: int) -> nn.Module:
    if name == "tiny":  # untrained; only checks that the script runs
        return nn.Sequential(
            nn.Conv2d(3, 16, 5, 4), nn.ReLU(), nn.Conv2d(16, 32, 3, 2), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, classes),
        )
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, classes)
    return model


def train_and_test(args, dev, photos, verification, renders, train_idx, seed, arm):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y = photos
    vx, vy = verification
    rx, ry = renders
    classes = int(y.max()) + 1
    model = build_model(args.model, classes).to(dev)
    if args.freeze and hasattr(model, "features"):  # edges and textures need no retraining
        model.features[: args.freeze].requires_grad_(False)
    head = list(model.parameters())[-2:]
    body = [p for p in list(model.parameters())[:-2] if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=0.05
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, [args.lr, args.lr * 10], total_steps=args.steps, pct_start=0.15
    )
    mean, std = MEAN.to(dev), STD.to(dev)
    by_class = [train_idx[y[train_idx].numpy() == c] for c in range(classes)]
    renders_by_class = [np.where(ry.numpy() == c)[0] for c in range(classes)]

    def pick(pools, n):  # classes in equal shares
        return np.array([rng.choice(pools[c]) for c in rng.permutation(np.arange(n) % classes)])

    model.train()
    for m in model.modules():  # keep pretrained statistics: batches mix photos and renders
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    for _ in range(args.steps):
        n_render = {"photos": 0, "mixed": args.batch // 2, "closeups": args.batch // 2, "renders": args.batch}[arm]
        parts = []
        if n_render < args.batch:
            i = pick(by_class, args.batch - n_render)
            parts.append((x[i], y[i]))
        if n_render:
            j = pick(renders_by_class, n_render)
            parts.append((rx[j], ry[j]))
        bx, by = (torch.cat(t) for t in zip(*parts))
        bx = (augment(bx.to(dev).float() / 255, args.size) - mean) / std
        loss = F.cross_entropy(model(bx), by.to(dev), label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(vx), 64):
            b = vx[k : k + 64].to(dev).float() / 255
            b = F.interpolate(b, size=args.size, mode="bilinear", antialias=True)
            out.append(model((b - mean) / std).argmax(1).cpu())
    matrix = np.zeros((classes, classes), int)
    np.add.at(matrix, (vy.numpy(), torch.cat(out).numpy()), 1)
    return matrix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--renders", type=Path, required=True)
    ap.add_argument("--per-class", nargs="+", default=["10", "all"], help="training photos")
    ap.add_argument("--closeups", type=Path,
                    help="compare photos + renders with and without these part close-ups,\n"
                         "which replace a quarter of the renders")
    ap.add_argument("--renders-only", action="store_true",
                    help="train on renders alone, instead of comparing the two arms")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--freeze", type=int, default=4, help="leave this many early blocks unchanged")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--model", choices=("efficientnet_b0", "tiny"), default="efficientnet_b0")
    ap.add_argument("--out", type=Path, help="write the results as JSON")
    args = ap.parse_args()

    train_dir, verify_dir = args.data / "training", args.data / "verification"
    classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    shared = {p.name for p in train_dir.rglob("*.png")} & {p.name for p in verify_dir.rglob("*.png")}
    if shared:
        ap.error(f"{len(shared)} photos are in both training/ and verification/")
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    x, y = load_folder(train_dir, classes)
    vx, vy = load_folder(verify_dir, classes)
    rx, ry = load_folder(args.renders, classes)
    for c, name in enumerate(classes):
        counts = [(t == c).sum() for t in (y, ry, vy)]
        print(f"{name}: {counts[0]} training photos, {counts[1]} renders, {counts[2]} verification photos")

    pools = dict.fromkeys(LABELS, (rx, ry))
    if args.closeups:
        cx, cy = load_folder(args.closeups, classes)
        rng = np.random.default_rng(0)
        keep, add = [], []
        for c in range(len(classes)):
            whole, part = (rng.permutation(np.where(t.numpy() == c)[0]) for t in (ry, cy))
            n = min(len(whole) // 4, len(part))
            keep.append(whole[: len(whole) - n])
            add.append(part[:n])
            print(f"{classes[c]}: {n} close-ups replace {n} of {len(whole)} renders")
        keep, add = np.concatenate(keep), np.concatenate(add)
        pools["closeups"] = (torch.cat([rx[keep], cx[add]]), torch.cat([ry[keep], cy[add]]))
    if args.renders_only:
        arms = ("renders",)
    elif args.closeups:
        arms = ("mixed", "closeups")
    else:
        arms = ("photos", "mixed")

    results = []
    for amount in args.per_class:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            rng = np.random.default_rng(100 + seed)
            chosen = np.arange(len(y))
            if amount != "all":
                per = [rng.permutation(np.where(y.numpy() == c)[0])[: int(amount)]
                       for c in range(len(classes))]
                chosen = np.concatenate(per)
            for arm in arms:
                start = time.time()
                matrix = train_and_test(
                    args, dev, (x, y), (vx, vy), pools[arm], chosen, seed, arm
                )
                recall = matrix.diagonal() / matrix.sum(1)
                results.append({"per_class": amount, "seed": seed, "arm": arm,
                                "accuracy": float(recall.mean()), "matrix": matrix.tolist()})
                print(f"{amount:>4} photos/class, seed {seed}, "
                      f"{LABELS[arm]:<16}: "
                      f"{recall.mean():.1%}  ({time.time() - start:.0f} s)", flush=True)

    print("\nAverage over classes, mean of all seeds (rows = true class, columns = predicted)")
    for amount in args.per_class:
        for arm in LABELS:
            runs = [r for r in results if r["per_class"] == amount and r["arm"] == arm]
            if runs:
                total = sum(np.array(r["matrix"]) for r in runs)
                mean = np.mean([r["accuracy"] for r in runs])
                print(f"{amount:>4} photos/class, {LABELS[arm]:<16}: {mean:.1%}  {total.tolist()}")
    if args.out:
        args.out.write_text(json.dumps({"classes": classes, "results": results}, indent=1))


if __name__ == "__main__":
    main()
