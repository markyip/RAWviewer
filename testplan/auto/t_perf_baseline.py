#!/usr/bin/env python3
"""Perf regression: decode-stage benchmarks vs per-machine stored baseline.

First run (or --rebaseline) writes testplan/baselines/perf_baseline.json.
Later runs fail when any metric's min-of-3 regresses more than TOLERANCE.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

GOLDEN = os.environ.get("RAWVIEWER_TEST_ASSETS", "/tmp/RAW_Sample/1G9A0419.CR3")
if os.path.isdir(GOLDEN):  # other suites take RAWVIEWER_TEST_ASSETS as a folder
    GOLDEN = os.path.join(GOLDEN, "1G9A0419.CR3")
BASELINE = os.path.join(os.path.dirname(__file__), "..", "baselines", "perf_baseline.json")
TOLERANCE = 1.25  # fail if slower than baseline * 1.25


def _peak_rss_mb() -> float:
    try:
        import resource

        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux reports KiB.
        return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
    except Exception:
        try:
            import psutil

            return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
        except Exception:
            return 0.0


def bench_stats(fn, n=5) -> tuple[float, float, float]:
    """Return (min_ms, median_ms, p95_ms) across ``n`` runs."""
    samples = []
    for _ in range(max(1, int(n))):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    mid = len(samples) // 2
    med = (
        samples[mid]
        if len(samples) % 2 == 1
        else 0.5 * (samples[mid - 1] + samples[mid])
    )
    p95_idx = min(len(samples) - 1, int(0.95 * (len(samples) - 1) + 0.9999))
    return samples[0], med, samples[p95_idx]


def bench(fn, n=3) -> float:
    return bench_stats(fn, n=n)[0]


def main() -> int:
    if not os.path.isfile(GOLDEN):
        print("SKIP  golden RAW not available on this machine")
        return 0

    os.environ.setdefault("RAWVIEWER_WB_SANITY", "0")
    os.environ.setdefault("RAWVIEWER_PERF", "0")
    import numpy as np
    import fast_raw_decode as frd

    results = {}
    dist: dict[str, tuple[float, float, float]] = {}

    def record(key: str, fn, n: int = 3) -> None:
        mn, med, p95 = bench_stats(fn, n=n)
        results[key] = mn
        dist[key] = (mn, med, p95)

    record("unpack_ms", lambda: frd.unpack_raw(GOLDEN), n=5)
    u = frd.unpack_raw(GOLDEN)
    record("decode_half_ms", lambda: frd.decode_half_from_unpacked(u), n=5)
    record("decode_full_cpu_ms", lambda: frd.finish_full_decode(u), n=5)

    from raw_adjustments import apply_adjustments_to_rgb

    rgb = (np.random.RandomState(1).rand(2000, 3000, 3) * 255).astype(np.uint8)
    adj = {"Exposure2012": 0.5, "Shadows2012": 40.0}
    # Re-recorded 2026-12-19 (378ms, median of 7): the July value (168ms)
    # timed the retired gamma-space path (_apply_adjustments_to_srgb); the
    # sidecar path is scene-linear + dithered encode now, so it was a stale
    # comparison, not a regression signal. Other keys keep their baselines.
    record("sidecar_apply_6mp_ms", lambda: apply_adjustments_to_rgb(rgb, adj), n=3)
    peak_mb = _peak_rss_mb()

    rebaseline = "--rebaseline" in sys.argv or not os.path.isfile(BASELINE)
    if rebaseline:
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with open(BASELINE, "w") as f:
            json.dump(results, f, indent=2)
        print("BASELINE written:")
        for k, v in results.items():
            mn, med, p95 = dist[k]
            print(f"  {k}: min={mn:.0f}ms  med={med:.0f}ms  p95={p95:.0f}ms")
        if peak_mb > 0:
            print(f"  peak_rss: {peak_mb:.1f} MiB")
        return 0

    with open(BASELINE) as f:
        base = json.load(f)
    failures = 0
    for k, v in results.items():
        b = base.get(k)
        mn, med, p95 = dist[k]
        if b is None:
            print(
                f"NEW   {k}: min={mn:.0f}ms med={med:.0f}ms p95={p95:.0f}ms "
                f"(no baseline; rerun with --rebaseline to record)"
            )
            continue
        ok = v <= b * TOLERANCE
        print(
            f"{'PASS' if ok else 'FAIL'}  {k}: min={mn:.0f}ms med={med:.0f}ms p95={p95:.0f}ms "
            f"vs baseline {b:.0f}ms ({(v - b) / b * 100.0:+.0f}%, limit +{(TOLERANCE - 1) * 100:.0f}%)"
        )
        if not ok:
            failures += 1
    if peak_mb > 0:
        print(f"INFO  peak_rss: {peak_mb:.1f} MiB")
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
