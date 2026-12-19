"""Tests & benchmark for video-codec-inspired motion-compensated HDR deghosting."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np

from raw_stitching import _motion_compensate_hdr_bracket, merge_hdr_exposure_fusion


def _make_textured_bg(h: int, w: int) -> np.ndarray:
    """Mid-tone richly textured static background in linear scene brightness."""
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 0.25 + 0.12 * np.sin(xx * 0.05) * np.cos(yy * 0.05)
    grid = 0.06 * (((xx.astype(np.int32) // 24) + (yy.astype(np.int32) // 24)) % 2)
    noise = cv2.GaussianBlur(rng.normal(0, 0.025, (h, w)).astype(np.float32), (0, 0), 1.5)
    luma = np.clip(base + grid + noise, 0.08, 0.55)
    rgb = np.stack([luma * 1.05, luma * 0.98, luma * 0.90], axis=-1)
    return rgb.astype(np.float32)


def _draw_moving_subject(scene: np.ndarray, cx: int, cy: int, rad: int = 38) -> None:
    """Place a textured subject whose center highlights clip in 0 EV but survive in -2 EV."""
    h, w = scene.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - float(cx)
    dy = yy - float(cy)
    dist = np.hypot(dx, dy)
    inside = dist <= float(rad)
    # Strong outer rim texture (unclipped in 0 EV so motion estimation locks cleanly)
    # + bright striped highlight core (clipped at >1.0 in 0 EV, detailed in -2 EV).
    stripes = 0.5 + 0.5 * np.sin(dx * 0.45 + dy * 0.25)
    rim = (dist >= rad * 0.55) & inside
    core = dist < rad * 0.55
    # Outer rim: midtone warm textured body (0.35..0.65)
    scene[rim, 0] = 0.40 + 0.25 * stripes[rim]
    scene[rim, 1] = 0.28 + 0.18 * stripes[rim]
    scene[rim, 2] = 0.20 + 0.12 * stripes[rim]
    # Bright core: 1.1..2.4 scene radiance -> clips to 1.0 in 0 EV, crisp stripes in -2 EV (x0.25)!
    scene[core, 0] = 1.20 + 1.10 * stripes[core]
    scene[core, 1] = 1.15 + 1.00 * stripes[core]
    scene[core, 2] = 1.05 + 0.90 * stripes[core]


def test_static_scene_is_bit_identical() -> None:
    h, w = 256, 320
    bg = _make_textured_bg(h, w)
    _draw_moving_subject(bg, 160, 128, rad=34)

    dark = np.clip(bg * 0.30, 0.0, 1.0)
    mid = np.clip(bg * 1.00, 0.0, 1.0)
    bright = np.clip(bg * 2.40, 0.0, 1.0)

    # Direct helper check: static scene skips warping (conf is None)
    ref_g = 0.299 * mid[:, :, 0] + 0.587 * mid[:, :, 1] + 0.114 * mid[:, :, 2]
    dark_g = 0.299 * dark[:, :, 0] + 0.587 * dark[:, :, 1] + 0.114 * dark[:, :, 2]
    comp, conf = _motion_compensate_hdr_bracket(mid, ref_g, dark, dark_g)
    assert conf is None, "Static scene should skip remapping (conf=None)"
    assert np.array_equal(comp, dark)

    out_mc = merge_hdr_exposure_fusion(
        [(dark * 255).astype(np.uint8), (mid * 255).astype(np.uint8), (bright * 255).astype(np.uint8)],
        deghost=True,
        motion_compensate=True,
    )
    out_plain = merge_hdr_exposure_fusion(
        [(dark * 255).astype(np.uint8), (mid * 255).astype(np.uint8), (bright * 255).astype(np.uint8)],
        deghost=True,
        motion_compensate=False,
    )
    assert np.array_equal(out_mc, out_plain), "Static HDR output drifted under motion_compensate"
    print("  PASS  static scene skips remapping and matches bit-identically")


def test_moving_subject_recovers_highlights_without_ghosting() -> None:
    h, w = 320, 420
    bg_only = _make_textured_bg(h, w)

    # Ground truth: stationary HDR with subject at x=210 (zero motion).
    s_gt = bg_only.copy()
    _draw_moving_subject(s_gt, 210, 160, rad=42)
    gt_hdr = merge_hdr_exposure_fusion(
        [
            (np.clip(s_gt * 0.28, 0.0, 1.0) * 255.0).astype(np.uint8),
            (np.clip(s_gt * 1.00, 0.0, 1.0) * 255.0).astype(np.uint8),
            (np.clip(s_gt * 2.50, 0.0, 1.0) * 255.0).astype(np.uint8),
        ],
        deghost=False,
    )

    # Subject moves +14 px per bracket (-2 EV at x=196, 0 EV ref at x=210, +2 EV at x=224).
    s_dark = bg_only.copy()
    _draw_moving_subject(s_dark, 196, 160, rad=42)
    s_mid = bg_only.copy()
    _draw_moving_subject(s_mid, 210, 160, rad=42)
    s_bright = bg_only.copy()
    _draw_moving_subject(s_bright, 224, 160, rad=42)

    b_dark = (np.clip(s_dark * 0.28, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_mid = (np.clip(s_mid * 1.00, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_bright = (np.clip(s_bright * 2.50, 0.0, 1.0) * 255.0).astype(np.uint8)

    out_mc = merge_hdr_exposure_fusion(
        [b_dark, b_mid, b_bright], deghost=True, motion_compensate=True
    )
    out_rej = merge_hdr_exposure_fusion(
        [b_dark, b_mid, b_bright], deghost=True, motion_compensate=False
    )

    core_ref = b_mid[146:174, 196:224].astype(np.float32)
    assert float(core_ref.std()) < 1.0, "fixture check: 0 EV core must be blown out"

    # Compare against ground-truth zero-motion HDR at x=210.
    gt_f = gt_hdr.astype(np.float32)
    mc_f = out_mc.astype(np.float32)
    rej_f = out_rej.astype(np.float32)

    subj_mae_mc = float(np.abs(mc_f[115:205, 165:255] - gt_f[115:205, 165:255]).mean())
    subj_mae_rej = float(np.abs(rej_f[115:205, 165:255] - gt_f[115:205, 165:255]).mean())
    core_mae_mc = float(np.abs(mc_f[146:174, 196:224] - gt_f[146:174, 196:224]).mean())
    core_mae_rej = float(np.abs(rej_f[146:174, 196:224] - gt_f[146:174, 196:224]).mean())
    trail_mae_mc = float(np.abs(mc_f[145:175, 155:166] - gt_f[145:175, 155:166]).mean())

    assert subj_mae_mc < subj_mae_rej * 0.6, (
        f"MC did not beat rejection-only on moving subject: {subj_mae_mc:.1f} vs {subj_mae_rej:.1f}"
    )
    assert core_mae_mc < core_mae_rej * 0.35 and core_mae_mc < 8.0, (
        f"MC did not accurately recover clipped moving core: {core_mae_mc:.1f} vs {core_mae_rej:.1f}"
    )
    assert trail_mae_mc < 6.0, f"Ghost leaked into trailing background: MAE={trail_mae_mc:.1f}"

    print(
        f"  PASS  moving subject HDR accuracy vs ground truth: "
        f"subject MAE {subj_mae_rej:.1f} -> {subj_mae_mc:.1f}, "
        f"clipped core MAE {core_mae_rej:.1f} -> {core_mae_mc:.1f}, "
        f"trailing bg MAE={trail_mae_mc:.1f}"
    )


def test_disappearing_object_falls_back_cleanly() -> None:
    """An object present ONLY in the bright frame (unmatched occlusion) must be rejected."""
    h, w = 256, 320
    bg = _make_textured_bg(h, w)

    s_dark = bg.copy()
    s_mid = bg.copy()
    s_bright = bg.copy()
    # Sudden intruder only in +2 EV bracket
    s_bright[90:150, 120:180] = np.array([0.85, 0.05, 0.05], dtype=np.float32)

    b_dark = (np.clip(s_dark * 0.35, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_mid = (np.clip(s_mid * 1.00, 0.0, 1.0) * 255.0).astype(np.uint8)
    b_bright = (np.clip(s_bright * 2.20, 0.0, 1.0) * 255.0).astype(np.uint8)

    out_mc = merge_hdr_exposure_fusion(
        [b_dark, b_mid, b_bright], deghost=True, motion_compensate=True
    )
    out_noghost = merge_hdr_exposure_fusion(
        [b_dark, b_mid, b_bright], deghost=False
    )

    patch_mc = out_mc[100:140, 130:170].astype(np.float32)
    patch_no = out_noghost[100:140, 130:170].astype(np.float32)
    # Redness (R - G) should be heavily suppressed by MC + occlusion fallback vs no-deghost.
    red_mc = float((patch_mc[:, :, 0] - patch_mc[:, :, 1]).mean())
    red_no = float((patch_no[:, :, 0] - patch_no[:, :, 1]).mean())
    assert red_mc < red_no * 0.35 and red_mc < 20.0, (
        f"Intruder object not suppressed: red_mc={red_mc:.1f}, red_no={red_no:.1f}"
    )
    print(f"  PASS  unmatched intruder rejected cleanly (red bias {red_no:.1f} -> {red_mc:.1f})")


def test_benchmark_4mp_latency() -> None:
    h, w = 1600, 2400
    bg = _make_textured_bg(h, w)
    s_dark = bg.copy()
    _draw_moving_subject(s_dark, 1170, 800, rad=160)
    s_mid = bg.copy()
    _draw_moving_subject(s_mid, 1200, 800, rad=160)
    s_bright = bg.copy()
    _draw_moving_subject(s_bright, 1230, 800, rad=160)

    dark = np.clip(s_dark * 0.30, 0.0, 1.0)
    mid = np.clip(s_mid * 1.00, 0.0, 1.0)
    ref_g = 0.299 * mid[:, :, 0] + 0.587 * mid[:, :, 1] + 0.114 * mid[:, :, 2]
    dark_g = 0.299 * dark[:, :, 0] + 0.587 * dark[:, :, 1] + 0.114 * dark[:, :, 2]

    t0 = time.perf_counter()
    comp, conf = _motion_compensate_hdr_bracket(mid, ref_g, dark, dark_g)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert conf is not None
    assert comp.shape == dark.shape
    print(f"  PASS  4 MP (2400x1600) single-bracket DIS motion compensation: {dt_ms:.1f} ms")


def main() -> int:
    test_static_scene_is_bit_identical()
    test_moving_subject_recovers_highlights_without_ghosting()
    test_disappearing_object_falls_back_cleanly()
    test_benchmark_4mp_latency()
    print("\nALL 4 HDR MOTION-COMPENSATED DEGHOSTING CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
