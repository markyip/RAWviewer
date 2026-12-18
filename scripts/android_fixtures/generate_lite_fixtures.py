#!/usr/bin/env python3
"""Generate golden fixtures for the Android edit-engine's "lite" preview
tier specifically (plan sec. 4's `preview_lite=True` -- pure per-pixel math,
no guided-filter/chroma-damp passes), which is what Phase 3 ports first.

Unlike generate_fixtures.py (Phase 0, full-quality tier, .npy output), this
script:
  - Replicates the exact lite-tier sequence by calling the same private
    pipeline functions process_linear_edit_buffer would, but with
    apply_pv2012_tone_rgb(preview_lite=True) instead of the full path:
    WB/tint -> exposure -> apply_pv2012_tone_rgb(preview_lite=True) ->
    clip -> tone-map-clip-to-display -> saturation/vibrance -> dcraw BT.709
    gamma encode. This is the exact sequence core-edit-engine's Kotlin CPU
    reference (Phase 3) reproduces.
  - Writes raw float32 binary (.bin, row-major HxWx3, native byte order)
    instead of .npy, so the JVM-side test can read it with a plain
    ByteBuffer/FloatBuffer and no numpy-format parser.
  - Saves the display-linear buffer BEFORE gamma encoding (the precise
    ground truth for numeric comparison) as well as the final 8-bit
    gamma-encoded PNG (visual sanity only).

Usage (from repo root, inside the pixi env):
  pixi run python3 scripts/android_fixtures/generate_lite_fixtures.py <raw_dir> <out_dir> [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import traceback
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402
import rawpy  # noqa: E402
from PIL import Image  # noqa: E402

from fast_raw_decode import gamma_curve16  # noqa: E402
from raw_adjustments import DEFAULT_ADJUSTMENTS  # noqa: E402
from raw_edit_pipeline import (  # noqa: E402
    _apply_saturation_vibrance,
    _apply_wb_tint,
    _tone_map_clip_display,
)
from raw_file_extensions import RAW_FILE_EXTENSIONS  # noqa: E402
from raw_pv2012 import apply_pv2012_tone_rgb  # noqa: E402
from raw_tone_curve import TONE_CURVE_SERIAL_KEY, serialize_tone_curve_points  # noqa: E402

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

# Same preset matrix as generate_fixtures.py (Phase 0), for direct
# lite-vs-full comparability of the same adjustment values.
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
    return sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower().lstrip(".") in RAW_FILE_EXTENSIONS
    )


def _decode_scene_linear(path: Path, max_dim: int) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(**DECODE_KWARGS)
    linear = rgb16.astype(np.float32) / 65535.0
    # Downsampled for fixture-file size, not photometric fidelity: this is
    # ground truth for ALGORITHM correctness (does the Kotlin port compute
    # the same per-pixel/mask math), not a quality benchmark, so a small
    # image with real tonal variation is exactly as useful as a full-res one
    # here and orders of magnitude smaller on disk (24 presets x several
    # files at full half-size decode would run into GB territory).
    h, w = linear.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        import cv2

        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        linear = cv2.resize(linear, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return linear


def _write_f32(path: Path, arr: np.ndarray) -> None:
    arr = np.ascontiguousarray(arr.astype(np.float32))
    with open(path, "wb") as f:
        f.write(arr.tobytes())


def lite_pipeline(linear_in: np.ndarray, adj: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (display_pretone_f32, encoded_srgb8) for the lite preview tier.

    Mirrors process_linear_edit_buffer's WB -> exposure -> PV2012 order and
    _apply_display_stage's tone-map -> sat/vib order, minus the stages this
    MVP doesn't cover (dodge/burn, denoise, HSL, detail) -- see the Android
    rewrite plan's MVP scope.
    """
    merged = dict(DEFAULT_ADJUSTMENTS)
    merged.update(adj or {})

    img = linear_in.astype(np.float32).copy()
    img = _apply_wb_tint(img, merged)

    exp_val = float(merged.get("Exposure2012", 0.0))
    if abs(exp_val) > 1e-4:
        img = img * (2.0 ** exp_val)

    img = apply_pv2012_tone_rgb(img, merged, preview_lite=True)
    img = np.clip(img, 0.0, None)

    display = _tone_map_clip_display(img)
    display = _apply_saturation_vibrance(display, merged)
    display = np.clip(display, 0.0, 1.0).astype(np.float32)

    gamma16 = gamma_curve16()
    u16 = np.clip(display * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    encoded16 = gamma16[u16]
    encoded8 = (encoded16 >> 8).astype(np.uint8)
    return display, encoded8


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-dim", type=int, default=256, help="Downsample decoded RAW to this max edge (disk-size control, not fidelity -- see _decode_scene_linear)")
    args = ap.parse_args()

    raw_files = _find_raw_files(args.raw_dir)
    if args.limit:
        raw_files = raw_files[: args.limit]
    if not raw_files:
        print(f"No RAW files found in {args.raw_dir}")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "tier": "lite",
        "decode_kwargs": {
            k: (str(v) if not isinstance(v, (int, float, bool)) else v)
            for k, v in DECODE_KWARGS.items()
        },
        "notes": (
            "display_pretone.bin is float32 row-major HxWx3, native byte "
            "order, values in [0,1] display-linear (after tone-map + sat/"
            "vib, BEFORE the dcraw BT.709 gamma encode) -- the precise "
            "ground truth for the Kotlin CPU reference to match. "
            "display_srgb8.png is the same buffer after gamma encoding, "
            "for visual sanity only."
        ),
        "presets": [name for name, _ in PRESETS],
        "fixtures": [],
    }

    for raw_path in raw_files:
        stem = raw_path.stem
        print(f"Decoding {raw_path.name} ...")
        try:
            linear_in = _decode_scene_linear(raw_path, args.max_dim)
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP (decode failed): {exc}")
            traceback.print_exc()
            continue

        h, w = linear_in.shape[:2]
        # Dimensions embedded in the filename (not just the manifest) so the
        # JVM-side test can read them without a JSON parser -- Android's
        # org.json is a build-time stub that throws in plain (non-Robolectric)
        # unit tests, and pulling in a real JSON library for this one file
        # isn't worth it when the filename can just be self-describing.
        dims = f"{w}x{h}"
        linear_in_path = args.out_dir / f"{stem}__linear_in__{dims}.bin"
        _write_f32(linear_in_path, linear_in)

        for preset_name, overrides in PRESETS:
            display, encoded8 = lite_pipeline(linear_in, overrides)

            out_stem = f"{stem}__{preset_name}"
            bin_path = args.out_dir / f"{out_stem}__display_pretone__{dims}.bin"
            png_path = args.out_dir / f"{out_stem}__display_srgb8.png"
            _write_f32(bin_path, display)
            Image.fromarray(encoded8).save(png_path)

            manifest["fixtures"].append(
                {
                    "source_file": raw_path.name,
                    "source_sha256": _sha256(raw_path),
                    "preset": preset_name,
                    "adjustment_overrides": {
                        k: v for k, v in overrides.items() if k != TONE_CURVE_SERIAL_KEY
                    }
                    | ({"tone_curve_points": overrides[TONE_CURVE_SERIAL_KEY]} if TONE_CURVE_SERIAL_KEY in overrides else {}),
                    "width": w,
                    "height": h,
                    "linear_in_bin": linear_in_path.name,
                    "display_pretone_bin": bin_path.name,
                    "display_srgb8_png": png_path.name,
                }
            )
            print(f"  {preset_name}: wrote {out_stem}__display_pretone.bin ({w}x{h})")

    manifest_path = args.out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote {len(manifest['fixtures'])} fixtures from {len(raw_files)} RAW file(s)")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
