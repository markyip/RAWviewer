"""Quick browse-only ±EV exposure-check preview (FastRawViewer style).

Applies a true linear-light exposure stop shift (via BT.709 inverse -> 2^EV ->
BT.709 encode) as a cached 256-entry LUT executed in Rust (<2ms) or NumPy.
Session-only: never writes an XMP sidecar and resets on photo change.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

MIN_QUICK_EV = -2.0
MAX_QUICK_EV = 2.0
QUICK_EV_STEP = 1.0

_LUT_CACHE: Dict[float, np.ndarray] = {}


def ev_shift_lut_u8(ev: float) -> np.ndarray:
    """256-entry uint8 LUT shifting display-referred BT.709 RGB by ``ev`` stops."""
    key = round(float(ev), 3)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached
    if abs(key) < 1e-4:
        lut = np.arange(256, dtype=np.uint8)
        _LUT_CACHE[key] = lut
        return lut

    from fast_raw_decode import _gamma_lut8
    from raw_edit_pipeline import _bt709_u8_to_linear_lut

    lin = _bt709_u8_to_linear_lut().astype(np.float64)
    shifted = np.clip(lin * (2.0 ** key), 0.0, 1.0)
    idx16 = np.clip(shifted * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
    lut = np.ascontiguousarray(_gamma_lut8()[idx16], dtype=np.uint8)
    _LUT_CACHE[key] = lut
    return lut


def apply_quick_ev_u8(rgb: np.ndarray, ev: float) -> np.ndarray:
    """Apply a quick ±EV exposure check to a uint8 RGB array."""
    if rgb is None or abs(float(ev)) < 1e-4:
        return rgb
    if rgb.dtype != np.uint8:
        return rgb
    lut = ev_shift_lut_u8(ev)
    try:
        from rawviewer_core_bridge import rust_apply_u8_lut

        out = rust_apply_u8_lut(rgb, lut)
        if out is not None:
            return out
    except Exception:
        pass
    return lut[rgb]
