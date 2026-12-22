"""Color Grading, Point Color, Grain and Texture: Rust matches Python.

Each effect runs with RAWVIEWER_RUST_CORE=1 and =0 on odd sizes, values below
0 and above 1, NaN, greys and pure hues, wide-stride views (Python path) and
inside row bands. Color Grading, Grain and Texture may differ by float
rounding only; Point Color also by OpenCV's own HSV rounding. Checks that the
Rust path is the one taken, so a missing symbol cannot pass.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def both(fn):
    out = []
    for flag in ("1", "0"):
        os.environ["RAWVIEWER_RUST_CORE"] = flag
        try:
            out.append(fn())
        finally:
            os.environ["RAWVIEWER_RUST_CORE"] = "1"
    return out


def same(name, fn, img, tol):
    before = img.copy()
    a, b = both(lambda: fn(img))
    ok = a.shape == b.shape and a.dtype == b.dtype == np.float32
    ok = ok and np.array_equal(np.isnan(a), np.isnan(b))
    d = float(np.nanmax(np.abs(a.astype(np.float64) - b))) if ok else float("inf")
    check(name, ok and d <= tol, f"max diff {d:.2e}")
    if not np.array_equal(before, img, equal_nan=True):
        check(name + " leaves its input alone", False)


def point(slot, hue, sat, val, reach, dh=0.0, ds=0.0, dl=0.0):
    from raw_color_grade import POINT_FIELDS, point_key

    return dict(zip((point_key(slot, f) for f in POINT_FIELDS), (hue, sat, val, dh, ds, dl, reach)))


def main() -> int:
    import raw_adjustments as ra
    import rust_mask_kernels as K
    from raw_color_grade import apply_color_grade, apply_point_colors
    from raw_detail_enhance import apply_texture
    from raw_effects import apply_grain

    if K.get_rust_core() is None:
        print("SKIP: Rust core not built (bash scripts/build_rust_core.sh)")
        return 0
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    rng = np.random.default_rng(11)

    f3 = rng.random((9, 11, 3), dtype=np.float32)
    f = f3[..., 0].copy()
    slot = [10.0, 0.5, 0.5, 1.0, 34.0, 0.4, 0.5, 5.0, 0.1, 0.1]
    check("color_grade uses Rust", K.color_grade(f3, np.ones(16, np.float32), np.zeros((16, 3), np.float32)) is not None)
    check("point_colors uses Rust", K.point_colors(f3, [slot]) is not None)
    check("grain uses Rust", K.grain(f3, np.zeros((16, 16), np.float32), 0, 0.1) is not None)
    check("texture uses Rust", K.texture_inplace(f3.copy(), f, f, 0.4, 1.8))
    check("wrong shapes are refused",
          K.color_grade(f3, np.ones(16, np.float32), np.zeros((15, 3), np.float32)) is None
          and K.color_grade(f, np.ones(16, np.float32), np.zeros((16, 3), np.float32)) is None
          and K.point_colors(f3, [slot[:9]]) is None
          and K.grain(f3, np.zeros((16, 15), np.float32), 0, 0.1) is None
          and not K.texture_inplace(f3.copy(), f[:-1], f, 0.4, 1.8))

    # The app's functions take that path too: with the wrappers' results marked,
    # the marks must come out the other end.
    seen = []
    real = {n: getattr(K, n) for n in ("color_grade", "point_colors", "grain", "texture_inplace")}
    grade = {"SplitToningShadowHue": 220.0, "SplitToningShadowSaturation": 40.0,
             "ColorGradeHighlightLum": 10.0, "ColorGradeMidtoneHue": 30.0,
             "ColorGradeMidtoneSat": 25.0, "SplitToningBalance": 20.0}
    try:
        for n, g in real.items():
            def spy(*a, _n=n, _g=g, **k):
                r = _g(*a, **k)
                if r is not None and r is not False:
                    seen.append(_n)
                return r
            setattr(K, n, spy)
        apply_color_grade(f3, grade)
        apply_point_colors(f3, point(0, 30, 50, 50, 50, dh=20))
        apply_grain(f3, 40.0)
        apply_texture(f3, 40.0)
    finally:
        for n, g in real.items():
            setattr(K, n, g)
    check("the app's functions use Rust", sorted(seen) == sorted(real), str(seen))

    ramp = np.linspace(0, 1, 361, dtype=np.float32)
    h6 = np.repeat((ramp * 6)[:, None], 9, 1)
    hues = np.stack([np.clip(np.abs((h6 + o) % 6 - 3) - 1, 0, 1) for o in (0, 4, 2)], -1)
    hues = np.ascontiguousarray(hues * np.linspace(0.02, 1, 9, dtype=np.float32)[None, :, None], np.float32)
    images = {
        "1x1": rng.random((1, 1, 3), dtype=np.float32),
        "7x13": rng.random((7, 13, 3), dtype=np.float32),
        "below 0 and above 1": rng.random((401, 643, 3), dtype=np.float32) * 3.0 - 0.5,
        "threaded": rng.random((1201, 1603, 3), dtype=np.float32) ** 2,
        "greys": np.repeat(np.linspace(0, 1.2, 20000, dtype=np.float32).reshape(100, 200, 1), 3, 2),
        "every hue": hues,
        "black": np.zeros((33, 35, 3), np.float32),
        "strided": rng.random((317, 902, 3), dtype=np.float32)[:, ::2],
        "wider than the grain tile": rng.random((40, 2500, 3), dtype=np.float32),
    }
    grades = {
        "all regions": grade,
        "negative, hard blend": {"ColorGradeShadowLum": -100.0, "ColorGradeGlobalSat": 100.0,
                                 "ColorGradeGlobalHue": 359.0, "ColorGradeBlending": 0.0},
    }
    points = {
        "one": point(0, 210, 50, 50, 50, dh=30, dl=20),
        "wraps past red": point(0, 2, 90, 60, 100, dh=-100, ds=-60),
        "grey sample": point(1, 0, 2, 50, 10, ds=100, dl=-100),
        "four": point(0, 210, 50, 50, 50, dh=30) | point(1, 30, 60, 70, 80, ds=100)
        | point(2, 120, 90, 40, 5, dl=100) | point(3, 300, 20, 90, 100, dh=-100, dl=-50),
    }
    for iname, img in images.items():
        for n, adj in grades.items():
            same(f"grade {n}: {iname}", lambda x: apply_color_grade(x, adj), img, 1e-6)
        for n, adj in points.items():
            same(f"point {n}: {iname}", lambda x: apply_point_colors(x, adj), img, 2e-4)
        for args in ((40.0,), (100.0, 0.0, 100.0), (15.0, 100.0, 0.0)):
            same(f"grain {args}: {iname}", lambda x: apply_grain(x, *args), img, 1e-6)
        for amount in (40.0, 100.0, -100.0):
            same(f"texture {amount}: {iname}", lambda x: apply_texture(x, amount), img, 2e-6)

    # A pixel no point reaches must come through bit for bit, headroom included.
    hdr = images["below 0 and above 1"]
    out = apply_point_colors(hdr, point(0, 120, 100, 100, 1, dl=100))
    kept = np.all(out == hdr, axis=-1)
    check("untouched pixels stay bit-exact", kept.mean() > 0.9 and bool((hdr[kept] > 1).any()))

    # One bad pixel must not spread or stop the photo. (Texture's blur spreads
    # it in both versions, so it is left out.)
    bad = rng.random((31, 37, 3), dtype=np.float32)
    bad[5, 6, 1] = np.nan
    for n, fn in (("point", lambda: apply_point_colors(bad, points["four"])),
                  ("grade", lambda: apply_color_grade(bad, grade)),
                  ("grain", lambda: apply_grain(bad, 40.0))):
        good = np.isfinite(fn()).all(axis=-1)
        check(f"{n}: a NaN pixel stays alone", good.sum() >= 31 * 37 - 1)

    # Row bands give the same picture as one pass (grain's rows must line up).
    img = images["threaded"]
    h = img.shape[0]
    bands = [(y, min(h, y + 301)) for y in range(0, h, 301)]
    for n, whole, part in (
        ("grain", lambda: apply_grain(img, 50.0),
         lambda b: apply_grain(img[b[0]:b[1]], 50.0, y_range=b, total_h=h)),
        ("point", lambda: apply_point_colors(img, points["four"]),
         lambda b: apply_point_colors(img[b[0]:b[1]], points["four"])),
        ("grade", lambda: apply_color_grade(img, grade),
         lambda b: apply_color_grade(img[b[0]:b[1]], grade)),
    ):
        check(f"{n} in bands equals one pass", np.array_equal(np.concatenate(ra.run_bands(part, bands)), whole()))

    # The Color Mixer shares the HSV helper: reds on either side of hue 0.
    from raw_hsl import apply_hsl_adjustments

    reds = np.zeros((64, 64, 3), np.float32)
    reds[..., 0] = 0.8
    reds[..., 1] = np.linspace(0, 0.2, 4096, dtype=np.float32).reshape(64, 64)
    for key in ("HueAdjustmentRed", "HueAdjustmentOrange"):
        for v in np.linspace(-100, 100, 41):
            a, b = both(lambda: apply_hsl_adjustments(reds, {key: float(v)}))
            if np.abs(a - b).max() > 1e-3:
                check(f"Color Mixer reds {key} {v}", False, f"max diff {np.abs(a - b).max():.2e}")
                break
        else:
            check(f"Color Mixer reds, {key}", True)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
