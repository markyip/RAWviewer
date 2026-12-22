#!/usr/bin/env python3
"""Texture, Grain, Color Grading, Point Color -- and that no slider is forgotten."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok and str(detail) else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import cv2
    import numpy as np

    import edit_settings as es
    import raw_adjustments as ra
    import raw_color_grade as cg
    import raw_edit_pipeline as rp
    import raw_effects as fx

    D = ra.DEFAULT_ADJUSTMENTS

    # -- every slider reaches the preview cache, copying and the sidecar -----
    staged = set(rp._PRE_TONE_KEYS + rp._TONE_KEYS + rp._COLOR_KEYS + rp._DETAIL_KEYS + rp._GRAIN_KEYS)
    elsewhere = {"LensCorrectionEnabled", "CameraMatch", "CreativeLUTAmount", "DenoiseDetail"}
    check("every setting invalidates the preview", not set(D) - staged - elsewhere,
          sorted(set(D) - staged - elsewhere))
    grouped = {k for _g, _l, keys in es.SETTING_GROUPS for k in keys}
    check("every setting can be copied", not set(D) - grouped - es.NEVER_COPIED,
          sorted(set(D) - grouped - es.NEVER_COPIED))
    tmp = tempfile.mkdtemp()
    adj = dict(D)
    for i, (k, v) in enumerate(sorted(D.items())):
        if k not in ("CropLeft", "CropRight", "CropTop", "CropBottom", "DenoiseMethod",
                     "CreativeLUTAmount", "CameraMatch"):
            adj[k] = v + 1 + i % 7
    p = os.path.join(tmp, "a.xmp")
    ra.write_xmp_adjustments(p, adj)
    back = ra.load_adjustments_from_xmp(p)
    bad = {k: (adj[k], back.get(k)) for k in D if abs(adj[k] - float(back.get(k, -99))) > 0.006}
    check("every setting survives saving", not bad, bad)
    text = open(p).read()
    check("Lightroom's names are used", all(f"crs:{k}=" in text for k in
          ("Texture", "GrainAmount", "SplitToningShadowHue", "ColorGradeMidtoneSat", "ColorGradeBlending")))
    check("Point Color is kept to ourselves", "rv:PointColor1Hue=" in text and "crs:PointColor" not in text)
    ra.write_xmp_adjustments(p, dict(D))
    check("a reset removes them all", not os.path.exists(p))
    with open(p, "w") as f:
        f.write('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Texture="20"><crs:PointColors>'
                '<rdf:Seq><rdf:li>1,2,3</rdf:li></rdf:Seq></crs:PointColors></rdf:Description></rdf:RDF></x:xmpmeta>')
    ra.write_xmp_adjustments(p, {**D, cg.point_key(0, "Range"): 40.0})
    check("Lightroom's own Point Color is left alone", "<rdf:li>1,2,3</rdf:li>" in open(p).read())

    # -- pixels --------------------------------------------------------------
    rng = np.random.default_rng(3)
    h, w = 1400, 2100
    img = np.empty((h, w, 3), np.float32)
    img[..., 0] = np.linspace(0.0, 1.0, w)
    img[..., 1] = np.linspace(0.0, 1.0, h)[:, None]
    img[..., 2] = 0.3
    img = np.clip(img + rng.normal(0, 0.02, img.shape).astype(np.float32), 0, 1)

    def grade(**kw):
        return {**D, **kw}

    pt = {cg.point_key(0, "Hue"): 0.0, cg.point_key(0, "Sat"): 80.0, cg.point_key(0, "Val"): 80.0,
          cg.point_key(0, "HueShift"): 60.0, cg.point_key(0, "LumShift"): -40.0, cg.point_key(0, "Range"): 60.0}
    cases = {
        "Texture": grade(Texture=70.0),
        "Grain": grade(GrainAmount=60.0),
        "Color Grading": grade(SplitToningShadowHue=220.0, SplitToningShadowSaturation=60.0,
                               ColorGradeHighlightLum=-30.0, SplitToningHighlightHue=40.0,
                               SplitToningHighlightSaturation=40.0),
        "Point Color": grade(**pt),
        "all of them": grade(Texture=40.0, GrainAmount=40.0, ColorGradeGlobalHue=30.0, ColorGradeGlobalSat=30.0, **pt),
    }
    for name, a in cases.items():
        before = img.copy()
        one = rp._apply_display_stage(img, a)
        many = rp._apply_display_stage_banded(img, a, 6)
        check(f"{name}: changes the picture", float(np.abs(one - rp._apply_display_stage(img, D)).max()) > 0.01)
        check(f"{name}: no seams when split into bands", float(np.abs(one - many).max()) < 2e-4,
              float(np.abs(one - many).max()))
        cache = rp.PreviewStageCache()
        prev = rp.render_adjust_preview_uint16(img, a, cache)
        out = rp.linear_to_export_uint16_srgb(rp.process_linear_edit_buffer(img, a, chroma_denoise=False), a)
        d = np.abs(prev.astype(int) - out.astype(int)).max()
        check(f"{name}: preview equals export", d == 0, d)
        check(f"{name}: the source is not modified", np.array_equal(before, img))
        again = rp.render_adjust_preview_uint16(img, D, cache)
        check(f"{name}: turning it off restores the preview",
              np.array_equal(again, rp.render_adjust_preview_uint16(img, D, rp.PreviewStageCache())))

    def flat(v):
        return np.full((64, 64, 3), v, np.float32)

    a = grade(SplitToningShadowHue=240.0, SplitToningShadowSaturation=80.0)
    dark, light = cg.apply_color_grade(flat(0.02), a)[0, 0], cg.apply_color_grade(flat(0.9), a)[0, 0]
    check("a shadow tint lands in the shadows", dark[2] > dark[0] * 1.3, dark)
    check("not in the highlights", abs(light[2] - light[0]) < 0.02, light)
    check("without changing brightness", abs(dark @ (0.2126, 0.7152, 0.0722) - 0.02) < 0.004, dark)
    check("black stays black", float(cg.apply_color_grade(flat(0.0), a).max()) == 0.0)
    up = cg.apply_color_grade(flat(0.8), grade(ColorGradeHighlightLum=50.0))[0, 0, 0]
    check("highlight luminance brightens highlights", up > 0.9, up)
    lo = cg.apply_color_grade(flat(0.2), {**a, "SplitToningBalance": 100.0})[0, 0]
    hi = cg.apply_color_grade(flat(0.2), {**a, "SplitToningBalance": -100.0})[0, 0]
    check("balance to the left widens the shadows", hi[2] - hi[0] > lo[2] - lo[0], (lo, hi))

    patch = np.zeros((1, 3, 3), np.float32)
    patch[0] = [[0.8, 0.15, 0.15], [0.15, 0.7, 0.2], [0.4, 0.4, 0.4]]
    s = cg.sample_to_slot(patch[0, 0])
    b = {**D, **{cg.point_key(0, k): v for k, v in s.items()}, cg.point_key(0, "Range"): 40.0,
         cg.point_key(0, "SatShift"): -100.0}
    out = cg.apply_point_colors(patch, b)
    check("the picked colour changes", float(np.ptp(out[0, 0])) < 0.05, out[0, 0])
    check("other colours and grey do not", np.array_equal(out[0, 1:], patch[0, 1:]), out[0])

    big = np.full((900, 1500, 3), 0.25, np.float32)
    g1, g2 = fx.apply_grain(big, 60), fx.apply_grain(big, 60)
    check("grain is repeatable", np.array_equal(g1, g2))
    check("grain does not brighten the picture", abs(float(g1.mean()) - 0.25) < 0.003, float(g1.mean()))
    full = np.full((1800, 3000, 3), 0.25, np.float32)
    small = cv2.resize(fx.apply_grain(full, 60), (1500, 900), interpolation=cv2.INTER_AREA)
    r = float(small.std()) / float(g1.std())
    check("a smaller preview shows grain of the same strength", 0.75 < r < 1.3, r)

    blobs = cv2.GaussianBlur(rng.normal(0, 1, (900, 1500)).astype(np.float32), (0, 0), 1.0)
    blobs = np.repeat((0.3 + 0.12 * blobs)[..., None], 3, 2).clip(0.01, 1)
    import raw_detail_enhance as de

    check("Texture raises detail", de.apply_texture(blobs, 80).std() > blobs.std() * 1.15)
    check("negative Texture softens it", de.apply_texture(blobs, -80).std() < blobs.std() * 0.85)
    step = np.full((200, 1500, 3), 0.1, np.float32)
    step[:, 750:] = 0.8
    check("a hard edge gets no strong halo", float(de.apply_texture(step, 100).max()) < 0.8 * 1.25,
          float(de.apply_texture(step, 100).max()))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
