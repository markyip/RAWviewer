"""Edge-preserving blur and edge strength: Rust against the OpenCV code it replaces."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2
import numpy as np

import raw_chroma_denoise as D
import raw_pv2012 as V
import rust_mask_kernels as K
from rawviewer_core_bridge import get_rust_core, rust_thread_limit

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


lib = get_rust_core()
if lib is None:
    print("SKIP: Rust library not built")
    sys.exit(0)
for symbol in ("rv_guided_self_f32", "rv_edge_weight_f32", "rv_chroma_damp_f32", "rv_ramp_f32"):
    check(f"library has {symbol}", getattr(lib, symbol, None) is not None)


def with_opencv(fn, *args, **kw):
    kept = D.guided_self, D.edge_weight
    D.guided_self = D.edge_weight = lambda *a: None
    try:
        return fn(*args, **kw)
    finally:
        D.guided_self, D.edge_weight = kept


rng = np.random.default_rng(6)
blur = edge = 0.0
same_split = True
# Also images smaller than the window, and single rows and columns.
for h, w in ((854, 1280), (611, 977), (37, 53), (5, 300), (300, 5), (1, 40), (40, 1), (1, 1), (2, 2)):
    noise = rng.random((h, w), dtype=np.float32)
    a = (cv2.GaussianBlur(noise, (0, 0), 3) * 3 + noise * 0.05).astype(np.float32)
    for r, eps in ((1, 0.01), (2, 0.0005), (10, 0.003)):
        native = K.guided_self(a, r, eps)
        blur = max(blur, float(np.abs(native - with_opencv(D.apply_guided_filter, a, a, r, eps)).max()))
        with rust_thread_limit(1):
            same_split &= np.array_equal(native, K.guided_self(a, r, eps))
    native = K.edge_weight(a, 0.03)
    edge = max(edge, float(np.abs(native - with_opencv(D._luma_edge_weight, a, soft=0.03)).max()))
    with rust_thread_limit(1):
        same_split &= np.array_equal(native, K.edge_weight(a, 0.03))
check("the blur matches OpenCV", blur < 2e-6, blur)
check("the edge strength matches OpenCV", edge < 1e-4, edge)
check("one thread or many: the same pixels", same_split)

a = rng.random((64, 48), dtype=np.float32)
for name, bad in (("rows skipped", a[::2]), ("float64", a.astype(np.float64)), ("three channels", np.dstack([a] * 3))):
    check(f"{name}: left to OpenCV", K.guided_self(bad, 2, 0.01) is None and K.edge_weight(bad, 0.03) is None)
check("no window: left alone", K.guided_self(a, 0, 0.01) is None)
flat = np.full((90, 70), 0.25, np.float32)
check("a flat picture stays flat", np.allclose(K.guided_self(flat, 10, 0.003), 0.25, atol=1e-6) and not K.edge_weight(flat, 0.03).any())
a[10, 10] = np.nan
out = K.edge_weight(a, 0.03)
check("a broken pixel stays local in the edges", np.isnan(out).sum() <= 9)

# The colour damping after a shadow lift: one pass against the step-by-step code.
worst, same_split = 0.0, True
for h, w in ((854, 1280), (611, 977), (37, 53), (3, 200), (5, 5), (2, 2), (1, 9)):
    rgb = rng.random((h, w, 3), dtype=np.float32) * 1.5 - 0.1
    luma = (rgb @ np.float32([0.2126, 0.7152, 0.0722])).astype(np.float32)
    region, lift = (rng.random((h, w), dtype=np.float32) for _ in range(2))
    args = dict(luma_2d=luma, region_weight=region, lift_frac=lift)
    calls = []
    fused = V.chroma_damp
    V.chroma_damp = lambda *a: calls.append(1) or fused(*a)
    native = V._damp_chroma_after_lift(rgb, **args)
    with rust_thread_limit(1):
        same_split &= np.array_equal(native, V._damp_chroma_after_lift(rgb, **args))
    V.chroma_damp = lambda *a: None
    plain = V._damp_chroma_after_lift(rgb, **args)
    V.chroma_damp = fused
    worst = max(worst, float(np.abs(native - plain).max()))
    same_split &= fused(rgb, luma, luma, region, lift, rgb[:, :, :2]) is None
check("colour damping matches the step-by-step code", worst < 2e-6, worst)
check("colour damping: threads agree, wrong shapes refused", same_split and calls)

# The ramp: bit for bit the NumPy expression, NaN included.
x = rng.random((200, 300), dtype=np.float32) * 3 - 1
x[3, 4], x[5, 6] = np.nan, np.inf
ready = K._fn
for args in ((0.012, 0.208, {"smooth": True, "invert": True}), (0.38, 0.6, {"smooth": True}),
             (0.25, -0.25, {"smooth": True}), (1.0, 3.0, {})):
    native = K.ramp(x, args[0], args[1], **args[2])
    K._fn = lambda name: None
    plain = K.ramp(x, args[0], args[1], **args[2])
    K._fn = ready
    check(f"ramp {args} equals NumPy", native.dtype == np.float32 and np.array_equal(native, plain, equal_nan=True))

print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
