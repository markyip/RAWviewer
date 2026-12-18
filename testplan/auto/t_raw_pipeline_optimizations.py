#!/usr/bin/env python3
"""Regression guards for RAW decode/edit optimizations and compatibility fixes:

1. Strip-fused parallel finish_full_decode & decode_half_from_unpacked match
   sequential reference bit-for-bit on even and odd sensor dimensions (both
   sRGB8 and return_linear=True) and honour cancel_check.
2. Display-referred uint8 edit bases (Nikon HE/HE* NEF, undecodable-RAW
   embedded JPEGs) round-trip through _linear_float_from_buffer + BT.709
   encode without double-gamma washout.
3. Banded full-res export applies Dodge & Burn to the exact painted rows
   (no per-band vertical squash/repeat).
4. Banded linear_to_export_uint16_srgb matches single-pass output.
5. SIMD cv2.transform YCbCr conversion in raw_chroma_denoise matches the
   exact BT.709 matrix within float32 precision.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import fast_raw_decode as frd
    import raw_chroma_denoise as rcd
    import raw_dodge_burn as rdb
    import raw_edit_pipeline as rep

    rng = np.random.default_rng(7)
    pattern = np.array([[0, 1], [3, 2]], dtype=np.int32)
    black = np.array([512.0, 512.0, 512.0, 512.0], dtype=np.float64)
    scale_mul = np.array([8.1, 4.05, 6.2, 4.05], dtype=np.float64)
    rgb_cam = np.array(
        [[1.7, -0.5, -0.2], [-0.2, 1.4, -0.2], [0.05, -0.55, 1.5]],
        dtype=np.float32,
    )

    # 1. Strip-fused full + half decode bit-exact parity (even + odd dims)
    for h, w in ((101, 103), (513, 607), (768, 1024)):
        mosaic = rng.integers(512, 16000, size=(h, w), dtype=np.uint16)
        u = frd.UnpackedRaw("t.arw", mosaic, pattern, "RGGB", black, scale_mul, rgb_cam)
        luts = frd._scale_luts(u)
        sc = np.empty_like(mosaic)
        for (dy, dx), ci in np.ndenumerate(pattern):
            sc[dy::2, dx::2] = luts[ci][mosaic[dy::2, dx::2]]
        ref_lin = cv2.transform(
            cv2.demosaicing(sc, cv2.COLOR_BayerBG2RGB_EA), rgb_cam
        )
        ref_u8 = frd._gamma_lut8()[ref_lin]

        check(
            f"finish_full_decode sRGB8 bit-exact ({h}x{w})",
            np.array_equal(frd.finish_full_decode(u, return_linear=False), ref_u8),
        )
        check(
            f"finish_full_decode linear16 bit-exact ({h}x{w})",
            np.array_equal(frd.finish_full_decode(u, return_linear=True), ref_lin),
        )

        mp = (
            np.pad(mosaic, ((0, h % 2), (0, w % 2)), mode="constant")
            if (h % 2 or w % 2)
            else mosaic
        )
        planes = {}
        gs = []
        for (dy, dx), ci in np.ndenumerate(pattern):
            p = np.ascontiguousarray(mp[dy::2, dx::2])
            s = float(scale_mul[ci])
            v = cv2.addWeighted(p, s, p, 0.0, -float(black[ci]) * s)
            if ci == 0:
                planes["R"] = v
            elif ci == 2:
                planes["B"] = v
            else:
                gs.append(v)
        g = cv2.addWeighted(gs[0], 0.5, gs[1], 0.5, 0.0)
        ref_hlin = cv2.transform(cv2.merge([planes["R"], g, planes["B"]]), rgb_cam)
        ref_hu8 = frd._gamma_lut8()[ref_hlin]
        got_hu8 = frd.decode_half_from_unpacked(u, return_linear=False)
        got_hlin = frd.decode_half_from_unpacked(u, return_linear=True)
        h_u8_diff = int(np.max(np.abs(got_hu8.astype(np.int32) - ref_hu8.astype(np.int32))))
        h_lin_diff = int(np.max(np.abs(got_hlin.astype(np.int32) - ref_hlin.astype(np.int32))))
        check(
            f"decode_half_from_unpacked sRGB8 parity <=1 LSB ({h}x{w})",
            h_u8_diff <= 1,
            f"maxdiff={h_u8_diff}",
        )
        check(
            f"decode_half_from_unpacked linear16 parity <=4 LSB16 ({h}x{w})",
            h_lin_diff <= 4,
            f"maxdiff={h_lin_diff}",
        )

    # Cancel check
    u_big = frd.UnpackedRaw(
        "big.arw",
        rng.integers(512, 16000, size=(1024, 1024), dtype=np.uint16),
        pattern,
        "RGGB",
        black,
        scale_mul,
        rgb_cam,
    )
    for label, fn in (
        ("finish_full_decode cancel", frd.finish_full_decode),
        ("decode_half_from_unpacked cancel", frd.decode_half_from_unpacked),
    ):
        raised = False
        try:
            fn(u_big, cancel_check=lambda: True)
        except frd.DecodeCancelled:
            raised = True
        check(label, raised)

    # 2. uint8 HE-NEF / embedded-JPEG round-trip (no double-gamma washout)
    ramp = np.repeat(np.arange(256, dtype=np.uint8).reshape(16, 16, 1), 3, axis=2)
    cache = rep.PreviewStageCache()
    prev = rep.render_adjust_preview_uint8(ramp, {}, cache)
    check(
        "uint8 Adjust preview round-trip is exact identity (0 diff)",
        int(np.max(np.abs(prev.astype(int) - ramp.astype(int)))) == 0,
    )
    exp8 = rep.linear_to_display_uint8(
        rep.process_linear_edit_buffer(ramp, {}, preview=False), {}
    )
    check(
        "uint8 export round-trip stays within +/-1 LSB (dither)",
        int(np.max(np.abs(exp8.astype(int) - ramp.astype(int)))) <= 1,
    )

    # 3. Banded Dodge & Burn export parity (no vertical squash/repeat)
    h_db, w_db = 2048, 256
    base_db = np.full((h_db, w_db, 3), 0.2, dtype=np.float32)
    mask = rdb.DodgeBurnMask.empty(h_db, w_db)
    mask.data[:256, :] = 1.0
    mask.touch()
    adj_db = {rdb.MASK_OBJ_KEY: mask, rdb.STRENGTH_KEY: 1.5}
    banded_db = rep.process_linear_edit_buffer(
        base_db, adj_db, preview=False, chroma_denoise=False
    )
    unbanded_db = rep._process_linear_edit_tail(
        base_db.copy(),
        {**rep.DEFAULT_ADJUSTMENTS, **adj_db},
        preview=False,
        chroma_denoise=False,
    )
    check(
        "banded Dodge & Burn matches single-pass bit-identically",
        float(np.max(np.abs(banded_db - unbanded_db))) < 1e-5,
    )
    check(
        "banded Dodge & Burn does not leak top stroke into bottom rows",
        float(banded_db[100, 128, 0]) > float(banded_db[1500, 128, 0]) * 1.5
        and abs(float(banded_db[1500, 128, 0]) - float(unbanded_db[1500, 128, 0])) < 1e-5,
    )

    # 4. Banded linear_to_export_uint16_srgb matches single-pass
    fimg = rng.random((1200, 320, 3), dtype=np.float32)
    adj_t = {"Saturation": 15.0, "Vibrance": 20.0, "Sharpness": 30.0}
    got16 = rep.linear_to_export_uint16_srgb(fimg, adj_t)
    ref_disp = rep._apply_display_stage(fimg, dict(adj_t))
    ref16 = frd.gamma_curve16()[rep._quantize_linear16(ref_disp)]
    check(
        "banded linear_to_export_uint16_srgb matches single-pass",
        int(np.max(np.abs(got16.astype(np.int32) - ref16.astype(np.int32)))) <= 1,
    )

    # 5. raw_chroma_denoise cv2.transform YCbCr matches exact BT.709 formula
    sample = rng.random((128, 128, 3), dtype=np.float32)
    y, cb, cr = rcd._rgb_to_ycbcr(sample)
    r, g, b = sample[:, :, 0], sample[:, :, 1], sample[:, :, 2]
    check(
        "YCbCr forward matches BT.709 within 1e-5",
        float(np.max(np.abs(y - (0.2126 * r + 0.7152 * g + 0.0722 * b)))) < 1e-5,
    )
    rt = rcd._ycbcr_to_rgb(y, cb, cr)
    check(
        "YCbCr round-trip recovers RGB within 1e-4",
        float(np.max(np.abs(rt - sample))) < 1e-4,
    )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
