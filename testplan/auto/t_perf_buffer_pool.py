"""Buffer reuse (Windows), the waiting helper threads and the fused tone steps.

The pool must never change a picture, must stay within its limit, and must
give its memory back; the fused steps must equal their NumPy formulas.
"""
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import buffer_pool as bp
import raw_edit_pipeline as pipe
import rust_mask_kernels as rk
from raw_adjustments import DEFAULT_ADJUSTMENTS
from rawviewer_core_bridge import get_rust_core

FAILED = []


def check(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({note})" if note else ""), flush=True)
    if not ok:
        FAILED.append(name)


rng = np.random.default_rng(7)
LOOK = {**DEFAULT_ADJUSTMENTS, "Exposure2012": 0.4, "Contrast2012": 15, "Highlights2012": -45, "Shadows2012": 40,
        "Whites2012": 10, "Blacks2012": -10, "Clarity2012": 15, "Sharpness": 40, "Dehaze": 8, "Vibrance": 20,
        "ColorNoiseReduction": 25}
PICTURE = (rng.random((700, 1000, 3), dtype=np.float32) ** 3).astype(np.float32)


def render(**kw):
    return pipe.render_adjust_preview_uint16(PICTURE, LOOK, pipe.PreviewStageCache(), **kw)


def old_core(lib):
    return lib is None or not hasattr(lib, "rv_tone_points_f32")


# --- fused steps against their formulas (Rust when built, NumPy otherwise)
a = (rng.random((301, 407), dtype=np.float32) * 1.6 - 0.3).astype(np.float32)
b = (rng.random((301, 407), dtype=np.float32) * 3.0).astype(np.float32)
c = rng.random((301, 407), dtype=np.float32)
a[0, :4] = (0.0, -0.0, 1.0, np.nan)
b[1, :3] = (0.0, 1e-6, 1e-7)
same = lambda x, y: x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)  # noqa: E731
f = np.float32
with np.errstate(all="ignore"):
    check("multiply", same(rk.multiply(a, b), a * b))
    check("divide_where", same(rk.divide_where(a, b, 1e-6), np.where(b > 1e-6, a / b, a)))
    check("floor_add", same(rk.floor_add(a, 1e-4), np.clip(a, 0.0, None) + f(1e-4)))
    check("multiply_add", same(rk.multiply_add(a, b.copy(), c), a * b + c))
    check("any_above", rk.any_above(c, 0.999) == bool(np.any(c > 0.999)) and not rk.any_above(c, 2.0))
    for factor, black, span in ((1.2, 0.02, 0.9), (1.2, 0.0, 0.0), (1.0, -0.1, 1.1), (1.0, 0.0, 0.0)):
        want = a.copy()
        if factor != 1.0:
            want = (want - 0.5) * factor + 0.5
        if span:
            want = np.clip((want - black) / span, 0.0, 1.0)
        got = rk.tone_points(a, factor, black, span)
        if got is None:
            check("tone_points falls back only without the library", old_core(get_rust_core()))
        else:
            check(f"tone_points {factor} {black} {span}", same(got, np.clip(want, 0.0, 1.0)))
rgb = np.dstack([a, b, c]).astype(np.float32)
rgb[~np.isfinite(rgb)] = 0.5
y0, y1 = np.abs(c) + f(1e-3), np.abs(b)
two_step = pipe._fast_clip(__import__("raw_pv2012")._tone_ratio(rgb, y0, y1, False)[0], 0.0, None)
work = rgb.copy()
if rk.tone_scale_inplace(work, y0, y1, 0.005, 0.25, 8.0):
    check("tone_scale_inplace", np.array_equal(work, two_step))

# --- strided input must take the NumPy path, not read the wrong pixels
check("strided plane", same(rk.multiply(a[:, ::2], b[:, ::2]), a[:, ::2] * b[:, ::2]))

# --- the base is never written to, and later frames do not reach earlier ones
before = PICTURE.copy()
first = render(settle_fast=True)
kept = first.copy()
for _ in range(3):
    render(settle_fast=True)
check("base unchanged", np.array_equal(before, PICTURE))
check("earlier frame unchanged", np.array_equal(first, kept))

# --- NumPy's own allocator is back afterwards, also after an error
handler = np._core.multiarray.get_handler_name
normal = handler()
try:
    with bp.pooled_arrays():
        raise KeyError
except KeyError:
    pass
check("allocator restored", handler() == normal)

ON = bool(bp._load())
print("pool in use:", ON)
if sys.platform != "win32":
    check("pool is Windows only", not ON)
if ON:
    with bp.pooled_arrays():
        check("allocator name", handler() == "rawviewer_pool")
        with bp.pooled_arrays():
            pass
        check("nested blocks", handler() == "rawviewer_pool")
        big = np.empty((1000, 1000), np.float32)
        big[:] = 3.0
        view = big[10:20]
        del big
        z = np.empty((1000, 1000), np.float32)
        z[:] = 9.0
        check("a view keeps its memory", float(view.min()) == 3.0 == float(view.max()))
        del z, view
        check("zeros are zero on a reused block", not np.zeros((1000, 1000), np.float32).any())
        grown = np.arange(200000, dtype=np.int64)
        grown.resize(400000, refcheck=False)
        check("resize keeps the data", np.array_equal(grown[:200000], np.arange(200000)) and not grown[200000:].any())
        check("aligned", np.empty(100000, np.float32).ctypes.data % 64 == 0)
        empty = np.empty((0, 3))
        del empty, grown
    # Same picture with and without the pool.
    kinds = ({"preview_lite": True}, {"settle_fast": True}, {})
    pooled = [render(**k) for k in kinds] + [pipe.linear_to_display_uint8(pipe.process_linear_edit_buffer(PICTURE, LOOK), LOOK)]
    state, bp._state = bp._state, False
    try:
        plain = [render(**k) for k in kinds] + [pipe.linear_to_display_uint8(pipe.process_linear_edit_buffer(PICTURE, LOOK), LOOK)]
    finally:
        bp._state = state
    check("same pictures without the pool", all(np.array_equal(x, y) for x, y in zip(pooled, plain)))

    cache = pipe.PreviewStageCache()
    looks = [{**LOOK, "Exposure2012": 0.1 * i} for i in range(8)]
    for look in looks[:4]:
        pipe.render_adjust_preview_uint16(PICTURE, look, cache)
    s0 = bp.stats()
    for look in looks[4:]:
        pipe.render_adjust_preview_uint16(PICTURE, look, cache)
    s1 = bp.stats()
    fresh, reused = s1["fresh"] - s0["fresh"], s1["reused"] - s0["reused"]
    check("blocks are reused", reused > 10 * max(1, fresh), f"{reused} reused, {fresh} new")
    check("idle blocks within the limit", s1["idle_bytes"] <= bp._limit_bytes())

    # Several threads at once, each comparing with its own first picture.
    wrong = []

    def worker():
        mine = pipe.PreviewStageCache()
        for i in range(6):
            pick = i % 2
            if not np.array_equal(pipe.render_adjust_preview_uint16(PICTURE, looks[pick], mine), expected[pick]):
                wrong.append(i)

    expected = [pipe.render_adjust_preview_uint16(PICTURE, look, pipe.PreviewStageCache()) for look in looks[:2]]
    threads = [threading.Thread(target=worker) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    check("five threads at once", not wrong, f"{len(wrong)} wrong")

    check("something is waiting for reuse", bp.stats()["idle_bytes"] > 0)
    cache.reset()  # what closing Adjust does
    end = time.time() + 5
    while bp.stats()["idle_bytes"] and time.time() < end:
        time.sleep(0.02)
    check("closing Adjust gives the memory back", bp.stats()["idle_bytes"] == 0)

    def fill():
        with bp.pooled_arrays():
            blocks = [np.ones((2048, 2048), np.float32) for _ in range(8)]
        del blocks

    fill()
    bp.apply_pressure("critical")
    check("critical pressure empties the pool", bp.stats()["idle_bytes"] == 0)
    fill()
    check("and it stays empty", bp.stats()["idle_bytes"] == 0)
    bp.apply_pressure("none")
    bp._state[0].rv_pool_configure(64 << 20, 100)
    fill()
    check("limit holds", 0 < bp.stats()["idle_bytes"] <= 64 << 20)
    end = time.time() + 5
    while bp.stats()["idle_bytes"] and time.time() < end:
        time.sleep(0.02)
    check("unused blocks go back by themselves", bp.stats()["idle_bytes"] == 0)
    bp.apply_pressure("none")

print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
sys.stdout.flush()
sys.exit(1 if FAILED else 0)
