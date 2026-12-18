#!/usr/bin/env python3
"""Regression guards for the hybrid Rust core and new culling/ingest features:

1. Hybrid Rust core (`rawviewer_core_bridge`): loads compiled cdylib and matches
   Python/OpenCV fallback on scale, gamma, half-decode, dithered encode, and LUTs.
2. True RAW Sensor Histogram (`raw_sensor_histogram` + `ImageHistogramWidget`).
3. Focus Peaking overlay (`focus_peaking`).
4. Quick ±1 EV exposure-check preview (`quick_ev_preview`).
5. Burst Sharpness Auto-Rank (`burst_sharpness`).
6. Verified Memory-Card Ingest (`card_ingest`).
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    import burst_sharpness as bs
    import card_ingest as ci
    import fast_raw_decode as frd
    import focus_peaking as fp
    import quick_ev_preview as qev
    import raw_edit_pipeline as rep
    import raw_sensor_histogram as rsh
    import rawviewer_core_bridge as rcb

    rng = np.random.default_rng(123)
    pattern = np.array([[0, 1], [3, 2]], dtype=np.int32)
    black = np.array([512.0, 512.0, 512.0, 512.0], dtype=np.float64)
    scale_mul = np.array([8.1, 4.05, 6.2, 4.05], dtype=np.float64)
    rgb_cam = np.array(
        [[1.7, -0.5, -0.2], [-0.2, 1.4, -0.2], [0.05, -0.55, 1.5]],
        dtype=np.float32,
    )

    # 1. Hybrid Rust core availability & parity
    has_rust = rcb.rust_core_available()
    check("hybrid Rust core loaded", has_rust)
    if has_rust:
        mosaic = rng.integers(512, 16000, size=(513, 607), dtype=np.uint16)
        u = frd.UnpackedRaw("r.arw", mosaic, pattern, "RGGB", black, scale_mul, rgb_cam, white=16383.0)
        luts = frd._scale_luts(u)
        sc_rs = rcb.rust_scale_bayer_u16(mosaic, pattern, luts)
        sc_py = np.empty_like(mosaic)
        for (dy, dx), c in np.ndenumerate(pattern):
            sc_py[dy::2, dx::2] = luts[c][mosaic[dy::2, dx::2]]
        check("Rust scale_bayer_u16 bit-exact vs Python", np.array_equal(sc_rs, sc_py))

        glut = frd._gamma_lut8()
        srgb16 = rng.integers(0, 65536, size=(256, 256, 3), dtype=np.uint16)
        g_rs = rcb.rust_gamma_u16_to_u8(srgb16, glut)
        check("Rust gamma_u16_to_u8 bit-exact vs Python", np.array_equal(g_rs, glut[srgb16]))

        fimg = rng.random((256, 256, 3), dtype=np.float32)
        c16 = frd.gamma_curve16()
        t256 = rep._dither_tile_256()
        e8_rs = rcb.rust_encode_dithered_u8(fimg, c16, t256)
        e8_py = rep._encode_dithered_uint8_rows(fimg, 0)
        check("Rust encode_dithered_u8 bit-exact vs Python", np.array_equal(e8_rs, e8_py))

        e16_rs = rcb.rust_encode_bt709_u16(fimg, c16)
        e16_py = c16[rep._quantize_linear16(fimg)]
        check("Rust encode_bt709_u16 bit-exact vs Python", np.array_equal(e16_rs, e16_py))

    # 2. True RAW Sensor Histogram
    sat_mosaic = np.full((128, 128), 16380, dtype=np.uint16)
    h_sat = rsh.compute_raw_sensor_histogram(sat_mosaic, pattern, black, 16383.0)
    check(
        "RAW sensor histogram detects ~100% clipped highlights",
        h_sat is not None and h_sat.r_hi_pct > 99.0 and h_sat.g_hi_pct > 99.0 and h_sat.b_hi_pct > 99.0,
    )
    mid_mosaic = np.full((128, 128), 4000, dtype=np.uint16)
    h_mid = rsh.compute_raw_sensor_histogram(mid_mosaic, pattern, black, 16383.0)
    check(
        "RAW sensor histogram reports 0% clip on midtone mosaic",
        h_mid is not None and h_mid.max_hi_pct == 0.0 and h_mid.max_lo_pct == 0.0,
    )

    from PyQt6.QtWidgets import QApplication
    from image_histogram import ImageHistogramWidget

    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    hw = ImageHistogramWidget()
    hw.set_raw_sensor_histogram(h_mid)
    check("histogram widget toggles into RAW mode", hw.toggle_raw_histogram_mode() is True)
    check("histogram widget toggles back to display mode", hw.toggle_raw_histogram_mode() is False)

    # 3. Focus Peaking overlay
    flat = np.full((128, 128, 3), 120, dtype=np.uint8)
    pk_flat = fp.compute_focus_peaking_rgba(flat)
    check("focus peaking produces zero alpha on flat image", pk_flat is not None and int(pk_flat[:, :, 3].max()) == 0)

    edge_img = np.zeros((128, 128, 3), dtype=np.uint8)
    edge_img[:, 64:, :] = 240
    pk_edge = fp.compute_focus_peaking_rgba(edge_img)
    check(
        "focus peaking highlights sharp edge in cyan",
        pk_edge is not None and int(pk_edge[:, 63:65, 3].max()) > 100 and int(pk_edge[:, 10, 3].max()) == 0,
    )

    # 4. Quick ±1 EV preview
    mid = np.full((64, 64, 3), 128, dtype=np.uint8)
    up = qev.apply_quick_ev_u8(mid, 1.0)
    dn = qev.apply_quick_ev_u8(mid, -1.0)
    z0 = qev.apply_quick_ev_u8(mid, 0.0)
    check("quick +1 EV brightens mid-gray", int(up[0, 0, 0]) > 155, str(int(up[0, 0, 0])))
    check("quick -1 EV darkens mid-gray", int(dn[0, 0, 0]) < 105, str(int(dn[0, 0, 0])))
    check("quick 0 EV is identity", z0 is mid)

    # 5. Burst Sharpness Auto-Rank
    sharp = np.zeros((256, 256, 3), dtype=np.uint8)
    sharp[::4, ::4, :] = 255
    blurry = cv2.GaussianBlur(sharp, (15, 15), 4.0)
    imgs = {"/b/blurry.arw": blurry, "/b/sharp.arw": sharp}
    best, scores = bs.pick_sharpest_burst_cover(
        ["/b/blurry.arw", "/b/sharp.arw"], lambda p: imgs[p]
    )
    check(
        "burst sharpness picks crisp frame over blurred frame",
        best == "/b/sharp.arw" and scores["/b/sharp.arw"] > scores["/b/blurry.arw"] * 3.0,
        str(scores),
    )

    # 6. Verified Memory-Card Ingest (SHA-256 + duplicate skip + XMP sidecar)
    with tempfile.TemporaryDirectory() as td:
        card = os.path.join(td, "DCIM", "100MSDCF")
        dst = os.path.join(td, "Ingested")
        os.makedirs(card, exist_ok=True)
        raw_src = os.path.join(card, "DSC0001.ARW")
        xmp_src = os.path.join(card, "DSC0001.xmp")
        with open(raw_src, "wb") as fh:
            fh.write(b"raw-camera-payload" * 512)
        with open(xmp_src, "w", encoding="utf-8") as fh:
            fh.write("<x:xmpmeta/>")

        s1 = ci.ingest_card_folder(os.path.join(td, "DCIM"), dst, verify_sha256=True)
        check(
            "card ingest copies + SHA-256 verifies 1 RAW and XMP",
            s1.copied == 1 and s1.failed == 0 and len(s1.dest_folders) == 1
            and os.path.isfile(os.path.join(s1.dest_folders[0], "DSC0001.ARW"))
            and os.path.isfile(os.path.join(s1.dest_folders[0], "DSC0001.xmp")),
            str(s1),
        )
        # Second run skips verified existing file
        s2 = ci.ingest_card_folder(os.path.join(td, "DCIM"), dst, verify_sha256=True)
        check(
            "repeat card ingest skips already-verified duplicate",
            s2.copied == 0 and s2.skipped_existing == 1 and s2.failed == 0,
            str(s2),
        )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
