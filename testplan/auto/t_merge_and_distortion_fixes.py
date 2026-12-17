"""Regression tests for distortion correction, focus stacking, HDR, panorama, and HDR panorama fixes."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1. Distortion correction & lensfunpy matching
# ---------------------------------------------------------------------------

def test_lens_profile_key_optional_aperture() -> None:
    from raw_lens_correction import lens_profile_key_from_exif

    key = lens_profile_key_from_exif(
        {
            "camera_make": "Nikon Corporation",
            "camera_model": "NIKON Z 6_2",
            "focal_length": "50.0 mm",
            "exif_data": {
                "EXIF LensModel": "NIKKOR Z 50mm f/1.8 S",
            },
            # aperture deliberately omitted (manual / adapted lens)
        }
    )
    assert key is not None, "Missing aperture should fall back to default 4.0"
    assert abs(key["aperture"] - 4.0) < 1e-6

    # Still None when focal length is missing
    assert (
        lens_profile_key_from_exif(
            {
                "camera_make": "Nikon Corporation",
                "camera_model": "NIKON Z 6_2",
                "exif_data": {
                    "EXIF LensModel": "NIKKOR Z 50mm f/1.8 S",
                },
            }
        )
        is None
    )


def test_lensfun_matching_cross_maker_and_remap() -> None:
    from raw_lens_correction import (
        apply_lens_correction,
        get_lens_profile_name,
        has_lens_profile,
    )

    try:
        import lensfunpy  # noqa: F401
    except ImportError:
        return

    cases = [
        {
            "camera_make": "Nikon Corporation",
            "camera_model": "NIKON Z 8",
            "focal_length": "24.0 mm",
            "aperture": "f/2.8",
            "exif_data": {
                "EXIF LensMake": "Nikon",
                "EXIF LensModel": "NIKKOR Z 24-70mm f/2.8 S",
            },
        },
        {
            "camera_make": "Nikon Corporation",
            "camera_model": "NIKON Z 6_2",
            "focal_length": "50.0 mm",
            "exif_data": {
                "EXIF LensModel": "NIKKOR Z 50mm f/1.8 S",
            },
        },
        {
            "camera_make": "OM Digital Solutions",
            "camera_model": "OM-1",
            "focal_length": "12.0 mm",
            "aperture": "f/2.8",
            "exif_data": {
                "EXIF LensMake": "OLYMPUS",
                "EXIF LensModel": "M.Zuiko Digital ED 12-40mm F2.8 PRO",
            },
        },
        {
            "camera_make": "SONY",
            "camera_model": "ILCE-7M4",
            "focal_length": "35.0 mm",
            "exif_data": {
                "EXIF LensModel": "FE 35mm F1.4 GM",
            },
        },
    ]

    # Constant non-black 16-bit image: BORDER_REPLICATE must produce zero black border pixels.
    img_u16 = np.full((240, 360, 3), 30000, dtype=np.uint16)
    img_f32 = np.full((240, 360, 3), 0.5, dtype=np.float32)

    for exif in cases:
        assert has_lens_profile(exif), f"Expected lensfun match for {exif}"
        assert get_lens_profile_name(exif), f"Expected profile name for {exif}"

        out_u16 = apply_lens_correction(img_u16, exif)
        assert out_u16 is not None and out_u16 is not img_u16
        assert out_u16.dtype == np.uint16 and out_u16.shape == img_u16.shape
        assert int(out_u16.min()) > 20000, f"Black border artifact on {exif}: min={out_u16.min()}"

        out_f32 = apply_lens_correction(img_f32, exif)
        assert out_f32 is not None and out_f32 is not img_f32
        assert out_f32.dtype == np.float32 and out_f32.shape == img_f32.shape
        assert float(out_f32.min()) > 0.35


def test_raw_transform_distortion_1d_broadcast_and_cubic() -> None:
    from raw_transform import _apply_distortion, _distortion_valid_scale

    # Draw off-center lines on a non-black background and apply +/- radial k.
    img = np.full((200, 300, 3), 0.5, dtype=np.float32)
    img[35:45, :] = 0.9
    img[:, 45:55] = 0.9

    # Barrel (k < 0): keeps full shape
    out_barrel_full = _apply_distortion(img, -0.20, preview=False)
    out_barrel_prev = _apply_distortion(img, -0.20, preview=True)
    assert out_barrel_full.shape == img.shape and out_barrel_full.dtype == np.float32
    assert out_barrel_prev.shape == img.shape and out_barrel_prev.dtype == np.float32
    assert float(out_barrel_full.min()) >= 0.40, f"Unexpected dark border: {out_barrel_full.min()}"
    assert float(np.mean(np.abs(out_barrel_full - img))) > 0.005

    # Pincushion (k > 0): auto-crops to valid scale, no invented pixels
    out_pin = _apply_distortion(img, 0.20, preview=False)
    scale = _distortion_valid_scale(0.20)
    assert out_pin.dtype == np.float32
    assert out_pin.shape[0] == int(round(200 * scale))
    assert out_pin.shape[1] == int(round(300 * scale))
    assert float(out_pin.min()) >= 0.40

    # uint16 input preservation
    u16 = (img * 65535.0).astype(np.uint16)
    out_u16 = _apply_distortion(u16, -0.15, preview=False)
    assert out_u16.dtype == np.uint16 and out_u16.shape == u16.shape


# ---------------------------------------------------------------------------
# 2. Focus stacking fixes
# ---------------------------------------------------------------------------

def test_guided_filter_preserves_edges_without_ximgproc() -> None:
    from focus_stacking import guided_filter_gray

    h, w = 160, 240
    # Crisp vertical step edge at x = w // 2 in both guide and weight map.
    guide = np.zeros((h, w), dtype=np.float32)
    guide[:, w // 2 :] = 1.0
    src = guide.copy()
    # Add small noise to src to verify smoothing on flat regions.
    rng = np.random.default_rng(11)
    src_noisy = np.clip(src + rng.normal(0.0, 0.03, src.shape).astype(np.float32), 0.0, 1.0)

    gf = guided_filter_gray(guide, src_noisy, radius=10, eps=1e-3)
    gb = cv2.GaussianBlur(src_noisy, (21, 21), 0)

    # Edge gradient right across the step must stay much sharper under guided filter.
    gf_step = float(np.mean(gf[:, w // 2 + 1] - gf[:, w // 2 - 1]))
    gb_step = float(np.mean(gb[:, w // 2 + 1] - gb[:, w // 2 - 1]))
    assert gf_step > 0.90, f"Guided filter blurred edge too much: step={gf_step:.3f}"
    assert gf_step > gb_step * 2.5, f"Guided filter did not beat Gaussian: {gf_step:.3f} vs {gb_step:.3f}"


def test_focus_stack_middle_frame_reference() -> None:
    from focus_stacking import align_focus_stack

    rng = np.random.default_rng(7)
    h, w = 180, 240
    mid = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 1.0)

    def warp(img, scale, tx, ty):
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        m[0, 2] += tx
        m[1, 2] += ty
        return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)

    f0 = warp(mid, 0.98, -3.0, -2.0)
    f2 = warp(mid, 1.02, 3.0, 2.0)

    aligned, _warnings = align_focus_stack([f0, mid, f2])
    # Middle frame (index 1) must be the exact unmodified reference frame.
    assert np.array_equal(aligned[1], mid), "3-frame stack should use middle frame (index 1) as reference"
    # Outer frames should move closer to mid.
    e0_before = float(np.mean(np.abs(f0.astype(np.float32) - mid.astype(np.float32))))
    e0_after = float(np.mean(np.abs(aligned[0].astype(np.float32) - mid.astype(np.float32))))
    e2_before = float(np.mean(np.abs(f2.astype(np.float32) - mid.astype(np.float32))))
    e2_after = float(np.mean(np.abs(aligned[2].astype(np.float32) - mid.astype(np.float32))))
    assert e0_after < e0_before * 0.5, f"Frame 0 did not align to mid: {e0_before:.2f} -> {e0_after:.2f}"
    assert e2_after < e2_before * 0.5, f"Frame 2 did not align to mid: {e2_before:.2f} -> {e2_after:.2f}"


def test_focus_stack_16bit_dark_sharpness_and_rounding() -> None:
    from focus_stacking import _sharpness_map_from_float, focus_stack

    # Sub-8-bit values (0..180 out of 65535 all quantize to 0 in uint8 >> 8!).
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 4 + yy // 4) % 2) * 180).astype(np.uint16)
    sharp_dark = np.stack([checker, checker, checker], axis=-1)
    blur_dark = np.full((h, w, 3), 90, dtype=np.uint16)

    s_sharp = _sharpness_map_from_float(sharp_dark.astype(np.float32) / 65535.0)
    s_blur = _sharpness_map_from_float(blur_dark.astype(np.float32) / 65535.0)
    assert float(s_sharp.mean()) > 10.0 * (float(s_blur.mean()) + 1e-9), (
        f"Float32 sharpness map failed on dark 16-bit texture: {s_sharp.mean()} vs {s_blur.mean()}"
    )

    # Constant 16-bit value must round-trip cleanly without off-by-one truncation.
    const_val = 12345
    c_img = np.full((64, 64, 3), const_val, dtype=np.uint16)
    res = focus_stack([c_img, c_img.copy()], align=False, local_align=False, auto_crop=False)
    assert res.success and res.image is not None
    assert int(np.median(res.image)) == const_val, (
        f"Expected unbiased rounding to {const_val}, got {int(np.median(res.image))}"
    )


# ---------------------------------------------------------------------------
# 3. HDR merge fixes (scene-luma lobes, rotation alignment, deghosting)
# ---------------------------------------------------------------------------

def test_hdr_global_lobe_direction_and_no_shadow_inversion() -> None:
    from raw_stitching import merge_hdr_exposure_fusion

    h, w = 120, 240
    # Left half: scene shadow (low luminance); Right half: scene highlight (high luminance).
    scene = np.empty((h, w, 3), dtype=np.float32)
    scene[:, : w // 2] = 0.20
    scene[:, w // 2 :] = 0.80

    dark = np.clip(scene * 0.85, 0.0, 1.0)
    mid = scene.copy()
    bright = np.clip(scene * 1.25, 0.0, 1.0)
    frames = [(f * 65535.0).astype(np.uint16) for f in (dark, mid, bright)]

    neutral, w_neu = merge_hdr_exposure_fusion(
        frames, highlight_weight=1.0, shadow_weight=1.0, midtone_weight=1.0, return_weight_maps=True
    )
    hl_up, w_hl = merge_hdr_exposure_fusion(
        frames, highlight_weight=2.0, shadow_weight=1.0, midtone_weight=1.0, return_weight_maps=True
    )
    sh_up, w_sh = merge_hdr_exposure_fusion(
        frames, highlight_weight=1.0, shadow_weight=2.0, midtone_weight=1.0, return_weight_maps=True
    )

    # Raising highlight_weight must increase dark frame share in scene highlights...
    hl_dark_neu = float(w_neu[0][:, w // 2 :].mean())
    hl_dark_up = float(w_hl[0][:, w // 2 :].mean())
    assert hl_dark_up > hl_dark_neu + 0.02, (
        f"highlight_weight=2.0 should boost dark frame in scene highlights: {hl_dark_neu:.3f} -> {hl_dark_up:.3f}"
    )
    # ...and must NOT significantly boost dark frame in scene shadows.
    sh_dark_neu = float(w_neu[0][:, : w // 2].mean())
    sh_dark_up = float(w_hl[0][:, : w // 2].mean())
    assert sh_dark_up <= sh_dark_neu + 0.02, (
        f"highlight_weight=2.0 leaked into scene shadows: {sh_dark_neu:.3f} -> {sh_dark_up:.3f}"
    )

    # Raising shadow_weight must increase bright frame share in scene shadows...
    sh_bright_neu = float(w_neu[2][:, : w // 2].mean())
    sh_bright_up = float(w_sh[2][:, : w // 2].mean())
    assert sh_bright_up > sh_bright_neu + 0.02, (
        f"shadow_weight=2.0 should boost bright frame in scene shadows: {sh_bright_neu:.3f} -> {sh_bright_up:.3f}"
    )
    # ...and must NOT boost bright frame in scene highlights.
    hl_bright_neu = float(w_neu[2][:, w // 2 :].mean())
    hl_bright_up = float(w_sh[2][:, w // 2 :].mean())
    assert hl_bright_up <= hl_bright_neu + 0.02, (
        f"shadow_weight=2.0 leaked into scene highlights: {hl_bright_neu:.3f} -> {hl_bright_up:.3f}"
    )


def test_hdr_align_handles_small_rotation() -> None:
    from raw_stitching import align_hdr_images

    rng = np.random.default_rng(42)
    h, w = 240, 320
    # Rich textured synthetic scene across tonal range
    base = cv2.GaussianBlur((rng.random((h, w, 3)) * 220 + 20).astype(np.uint8), (0, 0), 1.5)
    dark = np.clip(base.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    bright = np.clip(base.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)

    # Apply 1.5° roll + (4, -3) px shift to dark and -1.5° roll + (-3, 2) px shift to bright.
    m_dark = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 1.5, 1.0)
    m_dark[0, 2] += 4.0
    m_dark[1, 2] -= 3.0
    dark_rot = cv2.warpAffine(dark, m_dark, (w, h), borderMode=cv2.BORDER_REFLECT)

    m_bright = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -1.5, 1.0)
    m_bright[0, 2] -= 3.0
    m_bright[1, 2] += 2.0
    bright_rot = cv2.warpAffine(bright, m_bright, (w, h), borderMode=cv2.BORDER_REFLECT)

    def norm_mae(a, b):
        # Compare zero-mean unit-std patches in interior
        s = (slice(30, -30), slice(30, -30))
        ga = cv2.cvtColor(a[s], cv2.COLOR_RGB2GRAY).astype(np.float32)
        gb = cv2.cvtColor(b[s], cv2.COLOR_RGB2GRAY).astype(np.float32)
        ga = (ga - ga.mean()) / (ga.std() + 1e-6)
        gb = (gb - gb.mean()) / (gb.std() + 1e-6)
        return float(np.mean(np.abs(ga - gb)))

    before_d = norm_mae(dark_rot, base)
    aligned, ok = align_hdr_images([dark_rot, base, bright_rot], refine_rotation=True)
    assert ok
    after_d = norm_mae(aligned[0], aligned[1])
    assert after_d < before_d * 0.5, (
        f"HDR rotation alignment did not meaningfully reduce roll error: {before_d:.3f} -> {after_d:.3f}"
    )


def test_hdr_deghost_suppresses_moving_object() -> None:
    from raw_stitching import merge_hdr_exposure_fusion

    h, w = 160, 200
    # Smooth gradient midtone scene
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    scene = np.stack(
        [
            0.35 + 0.25 * (xx / w),
            0.35 + 0.25 * (yy / h),
            0.40 * np.ones_like(xx),
        ],
        axis=-1,
    )
    dark = np.clip(scene * 0.6, 0.0, 1.0)
    mid = scene.copy()
    bright = np.clip(scene * 1.4, 0.0, 1.0)

    # Inject a moving colored subject ONLY in the dark frame at [50:110, 70:130]
    # (worst-case HDR ghost: well-exposed & saturated!) plus a dark coat at
    # [115:145, 70:130] (gray=0.02).
    dark_moving = dark.copy()
    dark_moving[50:110, 70:130] = np.array([0.75, 0.45, 0.25], dtype=np.float32)
    dark_moving[115:145, 70:130] = np.array([0.02, 0.02, 0.02], dtype=np.float32)

    frames = [(f * 65535.0).astype(np.uint16) for f in (dark_moving, mid, bright)]
    no_dg = merge_hdr_exposure_fusion(frames, deghost=False).astype(np.float32) / 65535.0
    with_dg = merge_hdr_exposure_fusion(frames, deghost=True).astype(np.float32) / 65535.0
    clean = merge_hdr_exposure_fusion(
        [(f * 65535.0).astype(np.uint16) for f in (dark, mid, bright)], deghost=False
    ).astype(np.float32) / 65535.0

    # Inside the moving object box, deghosted output should be much closer to clean reference
    box = (slice(55, 105), slice(75, 125))
    err_no_dg = float(np.mean(np.abs(no_dg[box] - clean[box])))
    err_with_dg = float(np.mean(np.abs(with_dg[box] - clean[box])))
    assert err_with_dg < err_no_dg * 0.45, (
        f"Deghosting did not suppress moving ghost: err {err_no_dg:.4f} -> {err_with_dg:.4f}"
    )

    # Dark-coat moving box must also be reduced (not exempted by gray < 0.04)
    coat = (slice(118, 142), slice(75, 125))
    coat_no_dg = float(np.mean(np.abs(no_dg[coat] - clean[coat])))
    coat_with_dg = float(np.mean(np.abs(with_dg[coat] - clean[coat])))
    assert coat_with_dg <= coat_no_dg, (
        f"Dark-coat moving ghost worsened: {coat_no_dg:.4f} -> {coat_with_dg:.4f}"
    )

    # Static border pixels should remain nearly identical
    static_diff = float(np.mean(np.abs(with_dg[:30, :30] - no_dg[:30, :30])))
    assert static_diff < 0.02, f"Deghosting distorted static region: diff={static_diff:.4f}"


# ---------------------------------------------------------------------------
# 4. Panorama & HDR Panorama fixes
# ---------------------------------------------------------------------------

def test_crop_panorama_borders_removes_mid_edge_notches() -> None:
    from raw_stitching import crop_panorama_borders

    h, w = 200, 320
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    # Concave black notches in the middle of top and bottom edges — NOT touching any corner!
    img[0:25, 120:200] = 0
    img[175:200, 120:200] = 0
    # Interior black subject (must NOT be mistaken for exterior border).
    img[90:110, 150:170] = 0

    cropped = crop_panorama_borders(img)
    # Top and bottom notches should be trimmed away.
    assert cropped.shape[0] <= 155, f"Top/bottom mid-edge notches not cropped: shape={cropped.shape}"
    # Interior black box should still be preserved inside the crop!
    assert cropped.shape[0] >= 120 and cropped.shape[1] >= 280
    assert int(cropped.min()) == 0, "Interior black pixel was unexpectedly lost"
    # Perimeter edges of cropped output must have no exterior black notches.
    assert int(cropped[0, :].min()) > 0 and int(cropped[-1, :].min()) > 0


def _make_synthetic_pano_canvas(h: int = 360, w: int = 720, seed: int = 19) -> np.ndarray:
    """Rich multi-scale textured canvas so OpenCV SIFT/ORB finds abundant features."""
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 120, dtype=np.uint8)
    # Add overlapping colored shapes + fine noise texture
    for _ in range(180):
        cx = int(rng.integers(10, w - 10))
        cy = int(rng.integers(10, h - 10))
        rad = int(rng.integers(6, 26))
        color = tuple(int(c) for c in rng.integers(30, 235, size=3))
        if rng.random() < 0.5:
            cv2.circle(canvas, (cx, cy), rad, color, -1)
        else:
            cv2.rectangle(canvas, (cx - rad, cy - rad), (cx + rad, cy + rad), color, -1)
    noise = rng.integers(-15, 16, size=canvas.shape, dtype=np.int16)
    return np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def test_panorama_projections_and_hdr_pano_harmonization() -> None:
    from raw_stitching import (
        _harmonize_panel_exposures,
        merge_hdr_panorama,
        stitch_panorama,
    )

    canvas = _make_synthetic_pano_canvas()
    # Two overlapping panels (50% overlap)
    p1 = canvas[:, :480].copy()
    p2 = canvas[:, 240:].copy()

    for proj in ("spherical", "cylindrical", "planar"):
        res = stitch_panorama([p1, p2], auto_crop=True, projection=proj)
        assert res.success and res.image is not None, f"Projection {proj!r} failed: {res.error_message}"
        assert res.image.shape[1] > p1.shape[1] * 1.15, (
            f"Projection {proj!r} output too narrow: {res.image.shape}"
        )

    # Exposure harmonization reduces step between a darker panel and brighter panel
    dark_panel = (p1.astype(np.float32) * 0.85).astype(np.uint8)
    bright_panel = np.clip(p2.astype(np.float32) * 1.15, 0, 255).astype(np.uint8)
    gap_before = abs(float(bright_panel.mean()) - float(dark_panel.mean()))
    harm = _harmonize_panel_exposures([dark_panel, bright_panel])
    gap_after = abs(float(harm[1].mean()) - float(harm[0].mean()))
    assert gap_after < gap_before * 0.6, (
        f"Panel exposure harmonization did not reduce step: {gap_before:.2f} -> {gap_after:.2f}"
    )

    # Full HDR Panorama end-to-end (2 panels x 2 exposures) with projection + deghost
    b1_dark = np.clip(p1.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    b1_bright = np.clip(p1.astype(np.float32) * 1.30, 0, 255).astype(np.uint8)
    b2_dark = np.clip(p2.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
    b2_bright = np.clip(p2.astype(np.float32) * 1.30, 0, 255).astype(np.uint8)

    hdr_pano = merge_hdr_panorama(
        [b1_dark, b1_bright, b2_dark, b2_bright],
        ["p1_a.jpg", "p1_b.jpg", "p2_a.jpg", "p2_b.jpg"],
        group_size=2,
        auto_crop=True,
        align=False,
        projection="planar",
        deghost=True,
    )
    assert hdr_pano.success and hdr_pano.image is not None, (
        f"HDR panorama failed: {hdr_pano.error_message}"
    )
    assert hdr_pano.image.shape[1] > p1.shape[1] * 1.15


# ---------------------------------------------------------------------------
# 5. Merge Dialog UI controls (projection & deghost)
# ---------------------------------------------------------------------------

def test_merge_dialog_projection_and_deghost_controls() -> None:
    from PyQt6.QtWidgets import QApplication
    from rawviewer_ui.hdr_panorama_dialog import HDRPanoramaDialog

    app = QApplication.instance() or QApplication([])
    _ = app

    # Prevent background proxy decode from running on dummy paths during unit test
    orig_start = HDRPanoramaDialog._start_proxy_load
    HDRPanoramaDialog._start_proxy_load = lambda self: None
    try:
        dlg_pano = HDRPanoramaDialog(["/tmp/a.jpg", "/tmp/b.jpg"], mode="panorama")
        assert dlg_pano.get_projection() == "spherical"
        dlg_pano.projection_combo.setCurrentIndex(1)
        assert dlg_pano.get_projection() == "cylindrical"
        dlg_pano.projection_combo.setCurrentIndex(2)
        assert dlg_pano.get_projection() == "planar"
        assert dlg_pano.should_deghost() is False
        dlg_pano.close()

        dlg_hdr = HDRPanoramaDialog(["/tmp/a.jpg", "/tmp/b.jpg"], mode="hdr")
        assert dlg_hdr.should_deghost() is True
        dlg_hdr.deghost_cb.setChecked(False)
        assert dlg_hdr.should_deghost() is False
        assert dlg_hdr.get_projection() == "spherical"
        dlg_hdr.close()

        dlg_hp = HDRPanoramaDialog(
            ["/tmp/a.jpg", "/tmp/b.jpg", "/tmp/c.jpg", "/tmp/d.jpg"],
            mode="hdr_panorama",
        )
        assert dlg_hp.should_deghost() is True
        assert dlg_hp.get_projection() == "spherical"
        dlg_hp.projection_combo.setCurrentIndex(1)
        assert dlg_hp.get_projection() == "cylindrical"
        dlg_hp.close()
    finally:
        HDRPanoramaDialog._start_proxy_load = orig_start


def main() -> int:
    tests = [
        test_lens_profile_key_optional_aperture,
        test_lensfun_matching_cross_maker_and_remap,
        test_raw_transform_distortion_1d_broadcast_and_cubic,
        test_guided_filter_preserves_edges_without_ximgproc,
        test_focus_stack_middle_frame_reference,
        test_focus_stack_16bit_dark_sharpness_and_rounding,
        test_hdr_global_lobe_direction_and_no_shadow_inversion,
        test_hdr_align_handles_small_rotation,
        test_hdr_deghost_suppresses_moving_object,
        test_crop_panorama_borders_removes_mid_edge_notches,
        test_panorama_projections_and_hdr_pano_harmonization,
        test_merge_dialog_projection_and_deghost_controls,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print("\nPASS t_merge_and_distortion_fixes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
