"""Parity and regression tests for Tier 2 fused Rust edit kernels and bugfixes.

Verifies that every fused Rust kernel in `rawviewer_core` matches its Python/NumPy
fallback within float32 tolerance (or bit-exact for integer LUT / BT.709 encode),
and exercises the mask layer cache + group bbox fixes and Midpoint=0.0 handling.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import rawviewer_core_bridge as rcb
from fast_raw_decode import _gamma_lut8
from raw_edit_pipeline import (
    _apply_display_color_adjustments,
    _apply_saturation_vibrance,
    _quantize_linear16,
)
from raw_effects import apply_vignette
from raw_hsl import apply_hsl_adjustments
from raw_lut import CubeLUT, apply_cube_lut
from raw_mask_layers import (
    MaskLayer,
    MaskLayerStack,
    apply_mask_layers,
)
from raw_tone_curve import (
    TONE_CURVE_BLUE_KEY,
    TONE_CURVE_RED_KEY,
    apply_channel_curves_encoded,
    serialize_tone_curve_points,
)


def test_rust_kernels_parity() -> None:
    assert rcb.rust_core_available(), "rawviewer_core native library must be built"

    rng = np.random.default_rng(1234)
    img = rng.random((256, 384, 3), dtype=np.float32)

    # 1. 3D Cube LUT
    lut_size = 17
    g = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    bb, gg, rr = np.meshgrid(g, g, g, indexing="ij")
    lut_data = np.stack(
        [
            np.clip(rr * 0.92 + 0.04, 0.0, 1.0),
            np.clip(gg**1.08, 0.0, 1.0),
            np.clip(bb * 0.95 + 0.02, 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    lut = CubeLUT(
        title="parity",
        size=lut_size,
        data=lut_data,
        domain_min=np.zeros(3, dtype=np.float32),
        domain_max=np.ones(3, dtype=np.float32),
    )
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    r_lut = apply_cube_lut(img, lut, 75.0)
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    p_lut = apply_cube_lut(img, lut, 75.0)
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    assert float(np.max(np.abs(r_lut - p_lut))) < 1e-5

    # 2 & 3. Channel tone curves (uint8 and uint16)
    adj_curve = {
        TONE_CURVE_RED_KEY: serialize_tone_curve_points([(0, 8), (128, 142), (255, 250)]),
        TONE_CURVE_BLUE_KEY: serialize_tone_curve_points([(0, 0), (128, 116), (255, 255)]),
    }
    u8 = (img * 255).astype(np.uint8)
    u16 = (img * 65535).astype(np.uint16)
    r_u8 = apply_channel_curves_encoded(u8, adj_curve, 255.0)
    r_u16 = apply_channel_curves_encoded(u16, adj_curve, 65535.0)
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    p_u8 = apply_channel_curves_encoded(u8, adj_curve, 255.0)
    p_u16 = apply_channel_curves_encoded(u16, adj_curve, 65535.0)
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    assert not np.array_equal(r_u8, u8), "Red/Blue curve must actually modify pixels"
    assert np.array_equal(r_u8, p_u8)
    assert np.array_equal(r_u16, p_u16)

    # 4. Vignette (darken & lighten, including banded y_range)
    for amt in (-60.0, 50.0):
        r_v = apply_vignette(img, amt, 0.0, y_range=(40, 296), total_h=500)
        os.environ["RAWVIEWER_RUST_CORE"] = "0"
        p_v = apply_vignette(img, amt, 0.0, y_range=(40, 296), total_h=500)
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        assert float(np.max(np.abs(r_v - p_v))) < 1e-5

    # 5. HSL
    adj_hsl = {
        "HueAdjustmentRed": 20.0,
        "SaturationAdjustmentBlue": -30.0,
        "LuminanceAdjustmentGreen": 25.0,
        "HueAdjustmentOrange": -15.0,
        "SaturationAdjustmentYellow": 40.0,
    }
    r_h = apply_hsl_adjustments(img, adj_hsl)
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    p_h = apply_hsl_adjustments(img, adj_hsl)
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    assert float(np.max(np.abs(r_h - p_h))) < 5e-4
    assert float(np.mean(np.abs(r_h - p_h))) < 1e-5

    # 6. Saturation / Vibrance
    adj_sv = {"Saturation": 25.0, "Vibrance": 35.0}
    r_sv = _apply_saturation_vibrance(img, adj_sv)
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    p_sv = _apply_saturation_vibrance(img, adj_sv)
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    assert float(np.max(np.abs(r_sv - p_sv))) < 5e-4

    # 7. BT.709 uint8 encode
    glut8 = _gamma_lut8()
    r_e8 = rcb.rust_encode_bt709_u8(img, glut8)
    p_e8 = np.ascontiguousarray(glut8[_quantize_linear16(img)])
    assert r_e8 is not None and np.array_equal(r_e8, p_e8)

    # 8. Dehaze (+ and -)
    from raw_effects import apply_dehaze

    for amt in (45.0, -35.0):
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        r_d = apply_dehaze(img, amt, preview=True)
        os.environ["RAWVIEWER_RUST_CORE"] = "0"
        p_d = apply_dehaze(img, amt, preview=True)
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        assert float(np.max(np.abs(r_d - p_d))) < 1e-4

    # 9. Detail enhance (Sharpness, Clarity2012, Defringe)
    from raw_detail_enhance import apply_clarity2012, apply_defringe, apply_sharpness

    for fn, val in ((apply_sharpness, 70.0), (apply_clarity2012, 35.0), (apply_defringe, 60.0)):
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        r_det = fn(img, val)
        os.environ["RAWVIEWER_RUST_CORE"] = "0"
        p_det = fn(img, val)
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
        assert float(np.max(np.abs(r_det - p_det))) < 1e-4


def test_vignette_midpoint_zero_honoured() -> None:
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    out_0 = _apply_display_color_adjustments(
        img, {"PostCropVignetteAmount": -80.0, "PostCropVignetteMidpoint": 0.0}
    )
    out_50 = _apply_display_color_adjustments(
        img, {"PostCropVignetteAmount": -80.0, "PostCropVignetteMidpoint": 50.0}
    )
    # Midpoint=0 reaches much closer to the center than Midpoint=50.
    assert float(out_0[16, 16, 0]) < float(out_50[16, 16, 0]) - 0.05


def test_mask_composite_cache_hits_on_numpy_array() -> None:
    """Verify MaskLayerStack._composite_cache actually hits for np.ndarray (no weakref TypeError)."""
    img = np.full((64, 64, 3), 0.3, dtype=np.float32)
    alpha = np.full((64, 64), 0.75, dtype=np.float32)
    layer = MaskLayer(name="L1", kind="brush", alpha=alpha, adjustments={"Exposure2012": 1.0})
    stack = MaskLayerStack(layers=[layer])

    out1 = apply_mask_layers(img, stack)
    assert stack._composite_cache is not None, "Full composite cache entry should be populated"
    out2 = apply_mask_layers(img, stack)
    assert out2 is out1, "Second call with identical img & stack must hit cache"

    # Mutating pixel data in-place must invalidate the fingerprint.
    img[0, 0, 0] = 0.9
    out3 = apply_mask_layers(img, stack)
    assert out3 is not out1 and not np.array_equal(out1, out3)


def test_preview_stage_cache_split() -> None:
    """Dragging Vignette must not invalidate Dehaze/SatVib; mask edits must not invalidate geom_warp."""
    from raw_edit_pipeline import (
        PreviewStageCache,
        _apply_display_stage_staged,
        process_linear_edit_buffer_staged,
    )

    rng = np.random.default_rng(9)
    lin = rng.random((128, 128, 3), dtype=np.float32)
    cache = PreviewStageCache()

    adj1 = {
        "Exposure2012": 0.2,
        "Saturation": 15.0,
        "Dehaze": 25.0,
        "PostCropVignetteAmount": -20.0,
    }
    p1 = process_linear_edit_buffer_staged(lin, adj1, cache, preview=True, preview_lite=True)
    _apply_display_stage_staged(p1, adj1, cache)
    dehaze_buf_1 = cache.stage_out["dehaze"]
    sat_buf_1 = cache.stage_out["sat_vib"]
    warp_buf_1 = cache.stage_out["geom_warp"]

    # Change ONLY Vignette -> sat_vib and dehaze cached outputs must be reused by identity.
    adj2 = dict(adj1, PostCropVignetteAmount=-50.0)
    _apply_display_stage_staged(p1, adj2, cache)
    assert cache.stage_out["sat_vib"] is sat_buf_1
    assert cache.stage_out["dehaze"] is dehaze_buf_1

    # Add a mask layer -> geom_warp cached output must still be reused by identity.
    layer = MaskLayer(
        name="M1",
        kind="brush",
        alpha=np.full((128, 128), 0.5, dtype=np.float32),
        adjustments={"Exposure2012": 0.5},
    )
    adj3 = dict(adj1, _mask_layers_obj=MaskLayerStack(layers=[layer]))
    process_linear_edit_buffer_staged(lin, adj3, cache, preview=True, preview_lite=True)
    assert cache.stage_out["geom_warp"] is warp_buf_1


def test_batched_disk_cache_commits() -> None:
    """PersistentThumbnailCache serves pending writes immediately and persists on flush()."""
    import tempfile
    from image_cache import PersistentThumbnailCache

    with tempfile.TemporaryDirectory() as tmp:
        src_file = os.path.join(tmp, "sample.jpg")
        with open(src_file, "wb") as f:
            f.write(b"fake-source-bytes-12345")
        cache = PersistentThumbnailCache(cache_dir=os.path.join(tmp, "cache"))
        assert cache.put(src_file, b"\xff\xd8\xff\xd9")
        assert cache.has_valid(src_file)
        assert cache.get(src_file) == b"\xff\xd8\xff\xd9"
        cache.flush()
        cache2 = PersistentThumbnailCache(cache_dir=os.path.join(tmp, "cache"))
        assert cache2.get(src_file) == b"\xff\xd8\xff\xd9"


def test_noise_stack_disk_spooling() -> None:
    """Disk-backed spooling matches in-RAM noise stack and leaves no temp files."""
    from noise_stacking import noise_stack

    rng = np.random.default_rng(77)
    yy, xx = np.mgrid[0:240, 0:320]
    scene = (
        0.25
        + 0.15 * np.sin(xx / 9.0) * np.cos(yy / 13.0)
        + 0.1 * ((xx // 40 + yy // 40) % 2)
    ).astype(np.float32)
    base = np.repeat(scene[..., None], 3, axis=2) * np.array([1.0, 0.9, 0.8], np.float32)
    frames = [
        np.clip(base + rng.normal(0.0, 0.02, base.shape).astype(np.float32), 0.0, 1.0)
        for _ in range(3)
    ]

    os.environ["RAWVIEWER_NOISE_STACK_SPOOL_MB"] = "512"
    r_ram = noise_stack(frames, align=False, refine_flow=False, remove_hot_pixels=False)
    os.environ["RAWVIEWER_NOISE_STACK_SPOOL_MB"] = "0"
    try:
        r_disk = noise_stack(frames, align=False, refine_flow=False, remove_hot_pixels=False)
    finally:
        os.environ.pop("RAWVIEWER_NOISE_STACK_SPOOL_MB", None)

    assert r_ram.success and r_disk.success
    assert float(np.max(np.abs(r_ram.image - r_disk.image))) < 1e-6


if __name__ == "__main__":
    test_rust_kernels_parity()
    test_vignette_midpoint_zero_honoured()
    test_mask_composite_cache_hits_on_numpy_array()
    test_preview_stage_cache_split()
    test_batched_disk_cache_commits()
    test_noise_stack_disk_spooling()
    print("PASS: t_rust_edit_kernels.py")
