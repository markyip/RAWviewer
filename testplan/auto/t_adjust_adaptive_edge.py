"""Live-drag preview edge adapts to the measured tick time.

1280px looked sharp but a tone-slider tick measured ~197ms there (~48ms at
640), far over the 80ms slider throttle. The edge now settles between the
floor and the ceiling so ticks land near the budget.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

import main as M  # noqa: E402

nxt = M._next_fast_preview_edge


def test_shrinks_when_slow_and_respects_floor():
    e = nxt(1280, 197.0, ceiling=1280, floor=640, budget_ms=70.0)
    assert 640 <= e < 1280 and e % 64 == 0, e
    assert nxt(640, 400.0, ceiling=1280, floor=640, budget_ms=70.0) == 640


def test_grows_when_fast_but_not_past_ceiling():
    e = nxt(640, 20.0, ceiling=1280, floor=640, budget_ms=70.0)
    assert 640 < e <= 800, e  # at most 1.25x per step
    assert nxt(1280, 5.0, ceiling=1280, floor=640, budget_ms=70.0) == 1280


def test_hysteresis_band_holds():
    for tick in (40.0, 70.0, 85.0):
        assert nxt(1024, tick, ceiling=1280, floor=640, budget_ms=70.0) == 1024, tick


def test_converges():
    # Cost model: 197ms at 1280, scaling with pixel count.
    e = 1280
    for _ in range(10):
        e = nxt(e, 197.0 * (e / 1280.0) ** 2, ceiling=1280, floor=640, budget_ms=70.0)
    tick = 197.0 * (e / 1280.0) ** 2
    assert 35.0 <= tick <= 87.5, (e, tick)


def test_make_fast_base_honours_target():
    base = np.zeros((4000, 6000, 3), dtype=np.uint16)
    assert max(M._make_fast_preview_base(base, 768).shape[:2]) == 768
    assert max(M._make_fast_preview_base(base, 9999).shape[:2]) == M._adjust_fast_preview_max_edge()
    assert max(M._make_fast_preview_base(base).shape[:2]) == M._adjust_fast_preview_max_edge()


def test_edge_only_changes_between_drags_and_skips_cold_ticks():
    """Simulated drags: tone slider (slow) then a staged slider (fast).

    The base must never be swapped by a lite tick (only by the settle render
    that ends a drag), and the cold first tick after a swap is not sampled,
    so the edge cannot oscillate within or across drags.
    """
    import time as _t
    import types

    class Cache:
        resets = 0

        def reset(self):
            Cache.resets += 1

    v = types.SimpleNamespace()
    for name in ("_adapt_fast_preview_edge", "_apply_pending_fast_preview_edge"):
        setattr(v, name, types.MethodType(getattr(M.RAWImageViewer, name), v))
    full = np.zeros((4000, 6000, 3), dtype=np.uint16)
    v._adjust_preview_base_rgb = full
    v._adjust_preview_base_rgb_fast = M._make_fast_preview_base(full)
    v._adjust_preview_stage_cache_fast = Cache()
    v._adjust_fast_skip_sample = True
    v._adjust_fast_tick_ema = None
    v._adjust_fast_pending_edge = None
    v._adjust_preview_submit_t = {}
    v._adjust_preview_submitted_lite = {}
    gen = [0]

    def tick(ms, lite=True):
        gen[0] += 1
        g = gen[0]
        v._adjust_preview_submitted_lite[g] = lite
        v._adjust_preview_submit_t[g] = _t.perf_counter() - ms / 1000.0
        v._adapt_fast_preview_edge(g)

    edge = lambda: max(v._adjust_preview_base_rgb_fast.shape[:2])
    cost = lambda e, at1280: at1280 * (e / 1280.0) ** 2

    ceiling = M._ADJUST_FAST_PREVIEW_MAX_EDGE
    assert edge() == ceiling
    tick(900.0)  # cold first tick: ignored
    for _ in range(12):  # Exposure drag: ~197ms at 1280
        tick(cost(edge(), 197.0))
        assert edge() == ceiling, "lite ticks must never swap the base"
    tick(300.0, lite=False)  # release -> settle lands -> apply
    assert edge() == 1024, edge()  # floor
    assert Cache.resets == 1
    tick(cost(1280, 197.0))  # cold first tick after the swap: ignored
    for _ in range(12):  # Clarity drag: staged, ~20ms at 1024
        tick(20.0)
    assert edge() == 1024
    tick(300.0, lite=False)
    assert edge() == 1280, edge()  # grew back one 1.25x step
    tick(300.0, lite=False)  # a second settle with nothing pending: no-op
    assert edge() == 1280 and Cache.resets == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("  OK  ", name)
    print("ALL ADAPTIVE EDGE TESTS PASSED")
