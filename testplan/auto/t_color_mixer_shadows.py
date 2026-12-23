#!/usr/bin/env python3
"""Color Mixer: no black patches in shadows, no hard edges, Rust equals NumPy.

Luminance used to take away a fixed amount of light, and any trace of colour counted as
fully inside a band. A dark grey wall under "Blue luminance -14" broke up into pure black
patches along the noise.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import raw_hsl
    from raw_hsl import HSL_COLOR_NAMES, _hsv_to_rgb, apply_hsl_adjustments, _rgb_to_hsv

    def hsv(h, s, v):
        h, s, v = np.broadcast_arrays(*(np.asarray(x, np.float32) for x in (h, s, v)))
        return _hsv_to_rgb(np.atleast_2d(h), np.atleast_2d(s), np.atleast_2d(v))

    kinds = ("Hue", "Saturation", "Luminance")
    os.environ["RAWVIEWER_RUST_CORE"] = "0"

    # Dark, almost grey, noisy: the wall in the photo that showed the fault.
    rng = np.random.default_rng(1)
    wall = (0.02 + 0.003 * rng.standard_normal((128, 128, 3))).clip(0.004, 1).astype(np.float32)
    for amount in (-14.08, -100.0):
        out = apply_hsl_adjustments(wall, {"LuminanceAdjustmentBlue": amount})
        check(f"dark grey is not cut to black at Blue luminance {amount}", out.max(2).min() > 0.0)
    out = apply_hsl_adjustments(wall, {"LuminanceAdjustmentBlue": -14.08})
    kept = (out.max(2) / wall.max(2)).min()
    check("no pixel loses more than the slider asks for (14%)", kept > 0.86, f"{kept:.3f}")

    # Small steps in hue or saturation must give small steps in the result.
    hue = np.linspace(0, 360, 7201)
    sat = np.linspace(0, 1, 4001)
    for kind in kinds:
        for amount in (-100.0, 100.0):
            adj = {f"{kind}AdjustmentBlue": amount, f"{kind}AdjustmentRed": -amount}
            for name, ramp in (("hue", hsv(hue, 0.6, 0.4)), ("saturation", hsv(220.0, sat, 0.4))):
                step = np.abs(np.diff(apply_hsl_adjustments(ramp, adj), axis=1)).max()
                check(f"{kind} {amount:+.0f}: smooth along {name}", step < 0.004, f"{step:.4f}")

    # Every band: full strength at its own colour, nothing at the neighbours'.
    centers = raw_hsl._HSL_CENTERS
    for i, color in enumerate(HSL_COLOR_NAMES):
        out = apply_hsl_adjustments(hsv(centers, 0.6, 0.4), {f"LuminanceAdjustment{color}": -100.0})
        got = _rgb_to_hsv(out)[2][0] / 0.4
        want = np.ones(8)
        want[i] = 2.0**-1.5
        check(f"{color} moves only its own colour", np.abs(got - want).max() < 1e-3, str(got.round(3)))

    # The same amount on all eight bands treats every hue alike.
    out = apply_hsl_adjustments(hsv(hue, 0.6, 0.4), {f"LuminanceAdjustment{c}": -50.0 for c in HSL_COLOR_NAMES})
    v = _rgb_to_hsv(out)[2]
    check("all bands together leave no dips between colours", np.ptp(v) < 1e-3, f"{np.ptp(v):.5f}")

    # Brightening keeps bright areas apart instead of clipping them.
    v = _rgb_to_hsv(apply_hsl_adjustments(hsv(220.0, 0.6, np.linspace(0.5, 1, 50)), {"LuminanceAdjustmentBlue": 100.0}))[2][0]
    check("Blue luminance +100 does not clip bright blue", (np.diff(v) > 0).all() and v.max() <= 1.0)

    # The fast path gives the same picture.
    from rawviewer_core_bridge import rust_color_mixer_f32

    img = np.concatenate([rng.random((64, 128, 3)).astype(np.float32), wall[:64]])
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    check("the built Rust core has the mixer",
          rust_color_mixer_f32(img, raw_hsl._active_bands({"HueAdjustmentRed": 5}), 0.15) is not None)
    for n in range(12):
        adj = {f"{k}Adjustment{c}": float(rng.uniform(-100, 100)) for k in kinds for c in HSL_COLOR_NAMES if rng.random() < 0.5}
        a = apply_hsl_adjustments(img, adj)
        os.environ["RAWVIEWER_RUST_CORE"] = "0"
        b = apply_hsl_adjustments(img, adj)
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        if np.abs(a - b).max() > 5e-4:
            check(f"Rust equals NumPy, set {n}", False, f"{np.abs(a - b).max():.2e}")
            break
    else:
        check("Rust equals NumPy", True)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
