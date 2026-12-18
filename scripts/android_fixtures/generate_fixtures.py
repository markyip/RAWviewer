#!/usr/bin/env python3
"""Generate golden fixtures for the Android RAWviewer edit-engine port.

Phase 0 of the Android rewrite plan: "reuse the editing algorithms" is
unverifiable without a numeric cross-platform reference, so this script
decodes real RAW files exactly the way the Android JNI/LibRaw boundary will
(linear output, no auto-bright, no gamma, sRGB-primaries matrix, as-shot WB
baked in at decode time) and runs the real desktop adjustment pipeline
(process_linear_edit_buffer -> apply_pv2012_tone_rgb) over a fixed matrix of
adjustment presets, saving input/output buffer pairs + a manifest.

Scope: only the MVP sections that have a REAL desktop rendering
implementation are covered -- Light (Exposure/Contrast/Highlights/Shadows/
Whites/Blacks), WB (Temperature/Tint), Saturation/Vibrance, and the single
luminance tone curve (`_tone_curve_pv2012`). Per-channel R/G/B tone curves
are deliberately excluded: `TONE_CURVE_RED/GREEN/BLUE_KEY` are wired for XMP
round-trip in the desktop app (raw_adjustments.py) and exposed in its UI
(adjust_panel.py's R/G/B curve selector) but are NEVER applied in the actual
render path (raw_pv2012.py / raw_edit_pipeline.py only call
apply_tone_curve_perceptual with the single luminance key) -- there is no
desktop ground truth to fix for that piece. The Android port designs
per-channel curves fresh; see the Android rewrite plan for that decision.

Usage (from repo root, inside the pixi env):
  pixi run python3 scripts/android_fixtures/generate_fixtures.py <raw_dir> <out_dir> [--limit N]

<raw_dir> should contain real camera RAW files supplied by whoever runs this
(none are bundled in this repo). Every file with a recognized RAW extension
(see raw_file_extensions.RAW_FILE_EXTENSIONS) is used; ideally include a
handful of different cameras/sensor types since the pipeline's masked/
guided-filter steps are luminance-distribution-dependent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402
import rawpy  # noqa: E402
from PIL import Image  # noqa: E402

from raw_adjustments import DEFAULT_ADJUSTMENTS  # noqa: E402
from raw_edit_pipeline import (  # noqa: E402
    linear_to_display_uint8,
    process_linear_edit_buffer,
)
from raw_file_extensions import RAW_FILE_EXTENSIONS  # noqa: E402
from raw_tone_curve import TONE_CURVE_SERIAL_KEY, serialize_tone_curve_points  # noqa: E402

# Decode params mirroring the Android JNI decode boundary design (plan §2):
# linear output, no auto-bright, gamma left at (1,1) so tone/gamma stay
# Kotlin/GPU-side, sRGB-primaries color matrix, as-shot camera WB baked in.
# half_size matches the preview-tier decode Android renders live from; a
# full-resolution export-parity pass is a Phase 5 concern, not Phase 0.
DECODE_KWARGS = dict(
    output_bps=16,
    no_auto_bright=True,
    gamma=(1.0, 1.0),
    output_color=rawpy.ColorSpace.sRGB,
    use_camera_wb=True,
    half_size=True,
)

_MILD_S_CURVE = serialize_tone_curve_points(
    [(0.0, 0.0), (64.0, 50.0), (128.0, 128.0), (192.0, 205.0), (255.0, 255.0)]
)

# (name, adjustment overrides applied on top of DEFAULT_ADJUSTMENTS). Covers
# each MVP slider in isolation plus a couple of realistic combinations and
# edge cases (extreme values, combined shadows+blacks) called out in the
# plan's fixture-tolerance spec (§7).
PRESETS: list[tuple[str, dict[str, float | str]]] = [
    ("identity", {}),
    ("exposure_plus2", {"Exposure2012": 2.0}),
    ("exposure_minus2", {"Exposure2012": -2.0}),
    ("exposure_max", {"Exposure2012": 5.0}),
    ("exposure_min", {"Exposure2012": -5.0}),
    ("contrast_plus50", {"Contrast2012": 50.0}),
    ("contrast_minus50", {"Contrast2012": -50.0}),
    ("contrast_max", {"Contrast2012": 100.0}),
    ("highlights_minus100", {"Highlights2012": -100.0}),
    ("highlights_plus100", {"Highlights2012": 100.0}),
    ("shadows_plus100", {"Shadows2012": 100.0}),
    ("shadows_minus100", {"Shadows2012": -100.0}),
    ("whites_plus50", {"Whites2012": 50.0}),
    ("blacks_minus50", {"Blacks2012": -50.0}),
    (
        "shadows_blacks_combined",
        {"Shadows2012": 60.0, "Blacks2012": -30.0, "Whites2012": 20.0},
    ),
    ("temperature_warm", {"Temperature": 8000.0}),
    ("temperature_cool", {"Temperature": 3000.0}),
    ("tint_plus", {"Tint": 80.0}),
    ("tint_minus", {"Tint": -80.0}),
    ("saturation_plus50", {"Saturation": 50.0}),
    ("saturation_minus50", {"Saturation": -50.0}),
    ("vibrance_plus60", {"Vibrance": 60.0}),
    ("tone_curve_mild_s", {TONE_CURVE_SERIAL_KEY: _MILD_S_CURVE}),
    (
        "realistic_combo",
        {
            "Exposure2012": 0.35,
            "Contrast2012": 12.0,
            "Highlights2012": -25.0,
            "Shadows2012": 30.0,
            "Whites2012": 8.0,
            "Blacks2012": -6.0,
            "Temperature": 6200.0,
            "Tint": 5.0,
            "Vibrance": 15.0,
            TONE_CURVE_SERIAL_KEY: _MILD_S_CURVE,
        },
    ),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_raw_files(raw_dir: Path) -> list[Path]:
    out = []
    for p in sorted(raw_dir.iterdir()):
        if p.is_file() and p.suffix.lower().lstrip(".") in RAW_FILE_EXTENSIONS:
            out.append(p)
    return out


def _decode_scene_linear(path: Path) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(**DECODE_KWARGS)
    return rgb16.astype(np.float32) / 65535.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="Max RAW files to process")
    args = ap.parse_args()

    raw_files = _find_raw_files(args.raw_dir)
    if args.limit:
        raw_files = raw_files[: args.limit]
    if not raw_files:
        print(f"No RAW files found in {args.raw_dir} (checked extensions: RAW_FILE_EXTENSIONS)")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "decode_kwargs": {
            k: (str(v) if not isinstance(v, (int, float, bool)) else v)
            for k, v in DECODE_KWARGS.items()
        },
        "notes": (
            "Per-channel R/G/B tone curves excluded -- no working desktop "
            "render implementation exists to port (see module docstring). "
            "Fixtures decoded at half_size, matching the preview-tier decode; "
            "full-resolution export parity is a separate Phase 5 fixture pass."
        ),
        "presets": [name for name, _ in PRESETS],
        "fixtures": [],
    }

    for raw_path in raw_files:
        stem = raw_path.stem
        print(f"Decoding {raw_path.name} ...")
        try:
            linear_in = _decode_scene_linear(raw_path)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP (decode failed): {exc}")
            traceback.print_exc()
            continue

        in_path = args.out_dir / f"{stem}__linear_in.npy"
        np.save(in_path, linear_in)

        for preset_name, overrides in PRESETS:
            adj = dict(DEFAULT_ADJUSTMENTS)
            adj.update(overrides)

            linear_out = process_linear_edit_buffer(linear_in.copy(), adj, preview=False)
            display_u8 = linear_to_display_uint8(linear_out, adj)

            out_stem = f"{stem}__{preset_name}"
            out_path = args.out_dir / f"{out_stem}__linear_out.npy"
            png_path = args.out_dir / f"{out_stem}__display_srgb8.png"
            np.save(out_path, linear_out.astype(np.float32))
            Image.fromarray(display_u8).save(png_path)

            manifest["fixtures"].append(
                {
                    "source_file": raw_path.name,
                    "source_sha256": _sha256(raw_path),
                    "preset": preset_name,
                    "adjustment_overrides": {
                        k: v for k, v in overrides.items() if k != TONE_CURVE_SERIAL_KEY
                    }
                    | ({"tone_curve_points": overrides[TONE_CURVE_SERIAL_KEY]} if TONE_CURVE_SERIAL_KEY in overrides else {}),
                    "linear_in": in_path.name,
                    "linear_out": out_path.name,
                    "display_preview": png_path.name,
                    "linear_in_shape": list(linear_in.shape),
                    "linear_out_shape": list(linear_out.shape),
                }
            )
            print(f"  {preset_name}: wrote {out_stem}__linear_out.npy")

    manifest_path = args.out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {len(manifest['fixtures'])} fixtures from {len(raw_files)} RAW file(s)")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
