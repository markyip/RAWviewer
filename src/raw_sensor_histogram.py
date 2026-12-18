"""True RAW sensor histogram & per-channel highlight/shadow clipping stats.

Computes a 256-bin 12-EV log2 histogram and exact R/G/B sensor clipping
percentages directly from the unpacked `uint16` Bayer mosaic (FastRawViewer
style), revealing true sensor headroom that an 8-bit display JPEG hides.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True)
class RawSensorHistogram:
    """256-bin log2 sensor histogram [-12 EV .. 0 EV] + per-channel clip %."""

    hist_r: np.ndarray  # float64 (256,)
    hist_g: np.ndarray  # float64 (256,)
    hist_b: np.ndarray  # float64 (256,)
    r_hi_pct: float
    g_hi_pct: float
    b_hi_pct: float
    r_lo_pct: float
    g_lo_pct: float
    b_lo_pct: float

    @property
    def max_hi_pct(self) -> float:
        return max(self.r_hi_pct, self.g_hi_pct, self.b_hi_pct)

    @property
    def max_lo_pct(self) -> float:
        return max(self.r_lo_pct, self.g_lo_pct, self.b_lo_pct)


_CACHE_LOCK = threading.Lock()
_HIST_CACHE: "OrderedDict[str, RawSensorHistogram]" = OrderedDict()
_HIST_CACHE_MAX = 32


def _norm_key(file_path: str) -> str:
    return os.path.normcase(os.path.abspath(file_path))


def compute_raw_sensor_histogram(
    mosaic: np.ndarray,
    pattern: np.ndarray,
    black: np.ndarray,
    white: float,
    *,
    step: int = 2,
) -> Optional[RawSensorHistogram]:
    """Compute true RAW sensor histogram from a 2D uint16 Bayer mosaic."""
    if mosaic is None or mosaic.ndim != 2 or mosaic.dtype != np.uint16:
        return None
    h, w = mosaic.shape
    if h < 2 or w < 2:
        return None

    # Fast path: hybrid Rust multi-threaded implementation (~7ms on 45MP).
    try:
        from rawviewer_core_bridge import rust_bayer_sensor_histogram

        res = rust_bayer_sensor_histogram(
            mosaic, pattern, black, float(white), step=step
        )
        if res is not None:
            hr, hg, hb, st = res
            r_tot = max(1, int(st[6]))
            g_tot = max(1, int(st[7]))
            b_tot = max(1, int(st[8]))
            return RawSensorHistogram(
                hist_r=hr.astype(np.float64),
                hist_g=hg.astype(np.float64),
                hist_b=hb.astype(np.float64),
                r_hi_pct=100.0 * float(st[0]) / r_tot,
                g_hi_pct=100.0 * float(st[1]) / g_tot,
                b_hi_pct=100.0 * float(st[2]) / b_tot,
                r_lo_pct=100.0 * float(st[3]) / r_tot,
                g_lo_pct=100.0 * float(st[4]) / g_tot,
                b_lo_pct=100.0 * float(st[5]) / b_tot,
            )
    except Exception:
        pass

    # Pure NumPy fallback (matches Rust log2 12-EV scale).
    stride = max(1, int(step)) * 2
    hr = np.zeros(256, dtype=np.float64)
    hg = np.zeros(256, dtype=np.float64)
    hb = np.zeros(256, dtype=np.float64)
    hi_cnt = [0, 0, 0]
    lo_cnt = [0, 0, 0]
    tot_cnt = [0, 0, 0]

    for (dy, dx), ci in np.ndenumerate(pattern):
        ci = int(ci)
        role = 0 if ci == 0 else (2 if ci == 2 else 1)
        plane = mosaic[dy::stride, dx::stride].ravel().astype(np.float64)
        if plane.size == 0:
            continue
        bk = max(0.0, float(black[ci]))
        span = max(1.0, float(white) - bk)
        hi_t = bk + span * 0.992
        lo_t = bk + span * 0.0005
        hi_cnt[role] += int(np.count_nonzero(plane >= hi_t))
        lo_cnt[role] += int(np.count_nonzero(plane <= lo_t))
        tot_cnt[role] += int(plane.size)

        norm = np.clip((plane - bk) / span, 1e-6, 1.0)
        bins = np.clip(((np.log2(norm) + 12.0) / 12.0) * 255.0, 0.0, 255.0).astype(np.uint8)
        bins[plane <= bk] = 0
        bc = np.bincount(bins, minlength=256).astype(np.float64)
        if role == 0:
            hr += bc
        elif role == 2:
            hb += bc
        else:
            hg += bc

    return RawSensorHistogram(
        hist_r=hr,
        hist_g=hg,
        hist_b=hb,
        r_hi_pct=100.0 * hi_cnt[0] / max(1, tot_cnt[0]),
        g_hi_pct=100.0 * hi_cnt[1] / max(1, tot_cnt[1]),
        b_hi_pct=100.0 * hi_cnt[2] / max(1, tot_cnt[2]),
        r_lo_pct=100.0 * lo_cnt[0] / max(1, tot_cnt[0]),
        g_lo_pct=100.0 * lo_cnt[1] / max(1, tot_cnt[1]),
        b_lo_pct=100.0 * lo_cnt[2] / max(1, tot_cnt[2]),
    )


def cache_raw_sensor_histogram_from_unpacked(unpacked: Any) -> Optional[RawSensorHistogram]:
    """Compute and session-cache the sensor histogram for an UnpackedRaw."""
    if unpacked is None or not getattr(unpacked, "file_path", None):
        return None
    hist = compute_raw_sensor_histogram(
        unpacked.mosaic,
        unpacked.pattern,
        unpacked.black,
        float(getattr(unpacked, "white", 65535.0) or 65535.0),
    )
    if hist is None:
        return None
    key = _norm_key(unpacked.file_path)
    with _CACHE_LOCK:
        _HIST_CACHE[key] = hist
        _HIST_CACHE.move_to_end(key)
        while len(_HIST_CACHE) > _HIST_CACHE_MAX:
            _HIST_CACHE.popitem(last=False)
    return hist


def get_cached_raw_sensor_histogram(file_path: str) -> Optional[RawSensorHistogram]:
    if not file_path:
        return None
    key = _norm_key(file_path)
    with _CACHE_LOCK:
        hist = _HIST_CACHE.get(key)
        if hist is not None:
            _HIST_CACHE.move_to_end(key)
        return hist
