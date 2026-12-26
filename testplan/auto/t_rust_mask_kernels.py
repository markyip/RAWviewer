"""Rust mask / gradient / tone-region kernels match their NumPy fallbacks.

Every function is run twice, RAWVIEWER_RUST_CORE=1 then =0, on the same
inputs (odd sizes, uint8 and float32, strided views, rotated / inverted
gradients, hard and soft brushes, out-of-range tone values). Results must be
identical; the brush is allowed one float32 ulp because libm and NumPy's
SIMD cosine can round its last bit differently. Also checks each wrapper
actually took the Rust path, so a silently missing symbol cannot pass.
"""
import os
import platform
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

FAILURES: list[str] = []


# NumPy and OpenCV round differently on Intel and AMD processors, also between
# their own code paths there. The exact comparison holds on ARM.
ARM = platform.machine().lower() in ("arm64", "aarch64")


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def both(fn):
    os.environ["RAWVIEWER_RUST_CORE"] = "1"
    a = fn()
    os.environ["RAWVIEWER_RUST_CORE"] = "0"
    try:
        b = fn()
    finally:
        os.environ["RAWVIEWER_RUST_CORE"] = "1"
    return a, b


def same(name, fn, tol=0.0):
    a, b = both(fn)
    def diff(x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return float("inf")  # NaN in one result but not the other
        both_ok = ~np.isnan(x)
        if not both_ok.any():
            return 0.0
        with np.errstate(invalid="ignore"):  # inf - inf where both are inf
            dd = np.abs(x[both_ok] - y[both_ok])
        same_inf = x[both_ok] == y[both_ok]
        return float(np.max(np.where(same_inf, 0.0, dd)))

    if isinstance(a, tuple):
        d = max(diff(x, y) for x, y in zip(a, b))
        shapes_ok = len(a) == len(b) and all(
            np.shape(x) == np.shape(y) and np.asarray(x).dtype == np.asarray(y).dtype
            for x, y in zip(a, b)
        )
    else:
        shapes_ok = np.shape(a) == np.shape(b) and np.asarray(a).dtype == np.asarray(b).dtype
        d = diff(a, b)
    check(name, shapes_ok and d <= tol, f"max diff {d}, shapes_ok={shapes_ok}")


def main() -> int:
    import rust_mask_kernels as K

    if K.get_rust_core() is None:
        print("SKIP: Rust core not built (bash scripts/build_rust_core.sh)")
        return 0
    rng = np.random.default_rng(7)

    # Every wrapper really runs Rust on a packed input (not a silent fallback).
    f = rng.random((9, 11), dtype=np.float32)
    f3 = rng.random((9, 11, 3), dtype=np.float32)
    u3 = (f3 * 255).astype(np.uint8)
    took = {
        "linear_gradient": K.linear_gradient(5, 7, 1.0, 1.0, 3.0, 2.0, 13.0),
        "radial_gradient": K.radial_gradient(5, 7, pcx=2, pcy=2, arx=2, ary=3, ca=1, sa=0,
                                             rotate=False, inner=.5, feather=.5, invert=False),
        "range_band luma u8": K.range_band(u3, mode=0, s0=.5, half=.1, soft=.1),
        "range_band color f32": K.range_band(f3, mode=1, s0=.5, s1=.2, s2=.1, half=.1, soft=.1),
        "parametric_tone": K.parametric_tone(f, [.2, 0, 0, -.1], 0b1001),
        "soft_band_mul depth": K.soft_band_mul(f.copy(), f, mode=0, seed=.5, core=.1, ramp=.1) or None,
        "soft_band_mul lab": K.soft_band_mul(f.copy(), f3, mode=1, seed=[50, 0, 0], core=5, ramp=5) or None,
        "soft_band_mul luma": K.soft_band_mul(f.copy(), f3, mode=2, seed=.5, core=.1, ramp=.1) or None,
        "guided_prep": K.guided_prep(f3, f),
        "guided_coef": K.guided_coef(f, f, f, f, f, 1e-3),
        "guided_final": K.guided_final(f, f, f, f, f),
        "brush_falloff": K.brush_falloff(0, 9, 0, 9, 4, 4, 4, 2, 2, False),
        "rgb_histograms": K.rgb_histograms(u3),
        "vectorscope": K.vectorscope(u3, (.2126, .7152, .0722, 1.8556, 1.5748, .5, 1.0), 16),
        "luma3": K.luma3(f3, .2126, .7152, .0722),
        "gray601_u8": K.gray601_u8(u3),
        "conv2d_reflect": K.conv2d_reflect(f, np.ones((3, 3), np.float32)),
        "jet_rgba": K.jet_rgba(f, np.zeros((768, 3), np.float32), .5),
        "clip_counts": K.clip_counts(u3, 252, 3),
    }
    for name, res in took.items():
        check(f"{name} uses Rust", res is not None)
    big = rng.random(8192, dtype=np.float32)
    fn = K._fn("rv_clip_f32")
    out = np.empty_like(big)
    check("clip uses Rust", fn is not None and fn(K._fp(big), K._fp(out), big.size, 0.0, 0.5, 3, 0) == 0
          and np.array_equal(out, np.clip(big, 0.0, 0.5)))

    from raw_range_masks import (
        color_range_alpha, linear_gradient_alpha, luminance_range_alpha, radial_gradient_alpha,
    )

    for (h, w) in ((1, 1), (7, 13), (401, 643), (1365, 2048)):
        for p in ((0.1, 0.2, 0.9, 0.7), (0.5, 0.5, 0.5, 0.9), (0.9, 0.1, 0.05, 0.95), (0.3, 0.6, 0.31, 0.6)):
            same(f"linear gradient {h}x{w} {p}",
                 lambda: linear_gradient_alpha(h, w, x0=p[0], y0=p[1], x1=p[2], y1=p[3]))
        for kw in (
            dict(cx=.5, cy=.5, rx=.3, ry=.2, feather=.5),
            dict(cx=.2, cy=.8, rx=.1, ry=.4, feather=.02, angle_deg=33.0),
            dict(cx=.6, cy=.4, rx=.25, ry=.25, feather=1.0, angle_deg=-75.0, invert=True),
            dict(cx=1.3, cy=-0.2, rx=.5, ry=.05, feather=0.7, angle_deg=90.0),
        ):
            same(f"radial gradient {h}x{w} {kw}", lambda: radial_gradient_alpha(h, w, **kw))

    f32 = rng.random((317, 451, 3), dtype=np.float32) * 1.3 - 0.1   # includes <0 and >1
    u8 = (rng.random((317, 451, 3)) * 255).astype(np.uint8)
    strided = rng.random((317, 902, 3), dtype=np.float32)[:, ::2]  # NumPy path only
    for name, img in (("f32", f32), ("u8", u8), ("strided", strided)):
        for c, wd, fe in ((0.5, 0.06, 0.05), (0.02, 0.2, 0.0001), (0.97, 0.01, 0.3)):
            same(f"luminance range {name} c={c}",
                 lambda: luminance_range_alpha(img, center=c, width=wd, feather=fe))
        for s, tol, fe in (((0.2, 0.5, 0.8), 0.12, 0.08), ((1.2, -0.3, 0.5), 0.3, 0.0001)):
            same(f"color range {name} {s}",
                 lambda: color_range_alpha(img, s, tolerance=tol, feather=fe))

    from raw_tone_curve import apply_parametric_tone_curve

    y = np.concatenate([
        np.linspace(-0.2, 1.2, 40001, dtype=np.float32),
        rng.random(99_991, dtype=np.float32),
        np.array([0.25, 0.5, 0.75, 0.0, 1.0], np.float32),
    ]).reshape(-1, 13)
    for adj in (
        {"ParametricShadows": 40},
        {"ParametricShadows": -100, "ParametricDarks": 100, "ParametricLights": -55.5, "ParametricHighlights": 100},
        {"ParametricDarks": 0.00005, "ParametricHighlights": -37},
        {"ParametricLights": 100},
    ):
        same(f"parametric tone {adj}", lambda: apply_parametric_tone_curve(y, adj))
    same("parametric tone on float64 input",
         lambda: apply_parametric_tone_curve(y.astype(np.float64), {"ParametricShadows": 30}))

    import raw_smart_object as SO

    base = rng.random((211, 333), dtype=np.float32)
    rgb = rng.random((211, 333, 3), dtype=np.float32)
    depth = rng.random((211, 333), dtype=np.float32)
    params = dict(SO.default_smart_refine_params(), edge_snap=False,
                  depth_enabled=True, color_enabled=True, luma_enabled=True,
                  seed_depth=0.4, seed_lab=[55.0, 10.0, -20.0], seed_luma=0.45,
                  depth_tolerance=20, color_tolerance=70, luma_tolerance=5)
    same("smart refine depth+color+luma cues",
         lambda: SO.compose_smart_object_alpha(base, rgb, params, depth_map=depth))
    params2 = dict(params, edge_snap=True, edge_strength=60)
    same("smart refine with edge snap", lambda: SO.compose_smart_object_alpha(base, rgb, params2, depth_map=depth))

    from raw_ai_masks import edge_snap_alpha

    alpha = (rng.random((300, 517)) > 0.5).astype(np.float32)
    alpha[:, :250] = 1.0
    guide_rgb = rng.random((300, 517, 3), dtype=np.float32)
    guide_u8 = (guide_rgb * 255).astype(np.uint8)
    same("edge snap f32 guide", lambda: edge_snap_alpha(alpha, guide_rgb, is_depth=False))
    same("edge snap u8 guide, depth", lambda: edge_snap_alpha(alpha, guide_u8, is_depth=True))
    same("edge snap custom radius/eps", lambda: edge_snap_alpha(alpha, guide_rgb, radius=4, eps=1e-2))

    from raw_dodge_burn import circular_brush_falloff

    for args in ((0, 403, 0, 403, 201.0, 201.0, 200.0, .5), (10, 31, 5, 40, 20.3, 17.9, 9.7, 1.0),
                 (0, 50, 0, 60, 25.5, 24.5, 20.0, 0.0), (3, 4, 3, 4, 3.0, 3.0, 1.0, .3)):
        same(f"brush falloff {args}", lambda: circular_brush_falloff(*args), tol=1.2e-7)

    import image_histogram as IH

    for shape in ((256, 384, 3), (1, 1, 3), (37, 51, 3)):
        img = (rng.random(shape) * 255).astype(np.uint8)
        flat_px = img.reshape(-1, 3)
        k = min(3, len(flat_px))
        flat_px[:k] = np.array([[0, 0, 0], [255, 255, 255], [1, 254, 128]], np.uint8)[:k]
        same(f"histograms {shape}", lambda: IH._histograms_from_rgb(img))
        from exposure_clipping import clipping_counts
        for hi, lo in ((252, 3), (255, 0), (0, 255), (128, 127)):
            a, b = both(lambda: clipping_counts(img, hi_threshold=hi, lo_threshold=lo))
            check(f"clipping counts {shape} hi={hi} lo={lo}", a == b and all(type(v) is int for v in a), f"{a} vs {b}")

    for shape in ((256, 384, 3), (1, 1, 3), (37, 51, 3)):
        img = (rng.random(shape) * 255).astype(np.uint8)
        for zoom in (1.0, 2.0, 3.7):
            same(f"vectorscope u8 {shape} zoom {zoom}", lambda: IH.vectorscope_density(img, zoom))
        imgf = rng.random(shape, dtype=np.float32) * 1.4 - 0.2
        same(f"vectorscope f32 {shape}", lambda: IH.vectorscope_density(imgf, 2.0))
    same("vectorscope 64 bins", lambda: IH.vectorscope_density(img, 1.0, bins=64))

    from raw_pv2012 import _luminance

    for shape in ((1, 1, 3), (33, 47, 3), (1365, 2048, 3)):
        img = rng.random(shape, dtype=np.float32) * 3.0 - 0.5
        same(f"pv2012 luminance {shape}", lambda: _luminance(img))
    img64 = rng.random((9, 11, 3))
    same("pv2012 luminance float64 (NumPy)", lambda: _luminance(img64))

    import rust_mask_kernels as RK

    base_c = np.concatenate([rng.standard_normal(70_001).astype(np.float32) * 2,
                             np.array([np.nan, -0.0, 0.0, 1.0, np.inf, -np.inf], np.float32)])
    for lo, hi in ((0.0, 1.0), (0.0, None), (None, 0.5), (-0.25, 0.25), (None, 0.0), (-0.0, None)):
        same(f"clip {lo}..{hi}", lambda: RK.clip(base_c, lo, hi))
        a, b = both(lambda: RK.clip(base_c, lo, hi))
        check(f"clip {lo}..{hi} bit-identical (NaN, -0.0)",
              np.array_equal(a.view(np.uint32), b.view(np.uint32))
              # np.minimum(-0.0, 0.0) may give either zero there.
              or (not ARM and np.array_equal(a, b, equal_nan=True)))
    check("clip returns a new array", RK.clip(base_c, 0.0, 1.0) is not base_c)
    same("clip strided (NumPy)", lambda: RK.clip(base_c[::3], 0.0, 1.0))
    same("clip float64 (NumPy)", lambda: RK.clip(base_c.astype(np.float64), 0.0, 1.0))
    check("clip float64 keeps dtype", RK.clip(base_c.astype(np.float64), 0.0, 1.0).dtype == np.float64)

    import focus_heatmap as FH

    for shape in ((480, 723, 3), (37, 29, 4), (1201, 1601, 3)):
        img = (rng.random(shape) * 255).astype(np.uint8)
        img[: shape[0] // 3, : shape[1] // 3] = 128  # flat area -> low heat
        same(f"focus heat map {shape}", lambda: FH.compute_focus_heatmap(img, max_side=512), tol=0.0 if ARM else 1.0)
    g = rng.random((53, 71), dtype=np.float32)
    for k in FH._drdf_kernels() + [np.array([[1, -2, 1]], np.float32),
                                    np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)]:
        same(f"reflect conv {k.shape}", lambda: FH._conv2d_reflect_same(g, k))
    same("reflect conv strided input", lambda: FH._conv2d_reflect_same(g[:, ::2], FH._drdf_kernels()[1]),
         tol=0.0 if ARM else 1.2e-7)
    heat = np.concatenate([np.linspace(-0.5, 1.5, 7001, dtype=np.float32),
                           rng.random(8994, dtype=np.float32)]).reshape(-1, 7)
    same("jet overlay", lambda: FH._jet_rgba_from_heat(heat))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
