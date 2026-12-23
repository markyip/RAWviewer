"""Lightroom-style HSL per-color adjustments in display-linear RGB.

OpenCV float32 ``COLOR_BGR2HSV`` uses H in [0, 360] and S/V in [0, 1]
(unlike uint8 HSV where H is [0, 179] and S/V are [0, 255]). Callers must
never rescale float HSV as if it were uint8 — that was Performance review #6.
"""

from __future__ import annotations

import numpy as np

HSL_COLOR_NAMES: tuple[str, ...] = (
    "Red",
    "Orange",
    "Yellow",
    "Green",
    "Aqua",
    "Blue",
    "Purple",
    "Magenta",
)

# Hue centers (degrees). A band is at full strength at its own center and has faded out
# at its neighbors' centers; everywhere the eight weights add up to 1.
_HSL_CENTERS: tuple[float, ...] = (0.0, 30.0, 55.0, 120.0, 175.0, 220.0, 275.0, 315.0)

# A near-grey pixel has no dependable hue: noise alone can make it "blue". The mixer
# fades in up to this saturation, or it would cut hard-edged patches into shadows.
_HSL_GREY_SAT = 0.15
# Luminance +-100, in stops. A proportional change keeps shadows from being cut to black,
# which taking away a fixed amount of light did.
_HSL_LUM_STOPS = 1.5


_HSV_PACKING_PROBE = None


def _cv2_packs_hsv_as_uint8() -> bool:
    """Whether this OpenCV build returns uint8-scaled HSV for float input.

    A property of the build, so it is measured once on a 2x2 image rather
    than re-measured on every frame at full resolution.
    """
    global _HSV_PACKING_PROBE
    if _HSV_PACKING_PROBE is None:
        try:
            import cv2

            probe = np.array(
                [[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
                 [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5]]],
                dtype=np.float32,
            )
            out = cv2.cvtColor(probe, cv2.COLOR_BGR2HSV)
            _HSV_PACKING_PROBE = bool(
                float(np.nanmax(out[:, :, 1])) > 1.5
                or float(np.nanmax(out[:, :, 2])) > 1.5
            )
        except Exception:
            _HSV_PACKING_PROBE = False
    return _HSV_PACKING_PROBE


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB float [0,1] → H [0,360], S/V [0,1] (OpenCV float32 HSV convention)."""
    import cv2

    bgr = np.ascontiguousarray(np.clip(rgb[..., ::-1], 0.0, 1.0), dtype=np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Defensive: some builds historically surprised callers with uint8-like
    # packing even on float input.
    #
    # This used to run two full-plane nanmax scans on EVERY HSL-active tick --
    # ~20 ms at 24MP -- to test a property of the OpenCV build, which cannot
    # change between frames. The input is already clipped to [0,1] just above,
    # so a conforming build always returns S,V in [0,1] and the branch never
    # fired. Probed once on a 2x2 image instead.
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    if _cv2_packs_hsv_as_uint8():
        # Treat as uint8-scaled channels packed into float.
        h = h * (360.0 / 179.0) if float(np.nanmax(h)) <= 180.5 else h
        s = s / 255.0
        v = v / 255.0
    return h.astype(np.float32, copy=False), s.astype(np.float32, copy=False), v.astype(
        np.float32, copy=False
    )


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """H [0,360], S/V [0,1] → RGB float [0,1]."""
    import cv2

    hsv = np.stack(
        [
            np.clip(h, 0.0, 360.0).astype(np.float32, copy=False),
            np.clip(s, 0.0, 1.0).astype(np.float32, copy=False),
            np.clip(v, 0.0, 1.0).astype(np.float32, copy=False),
        ],
        axis=-1,
    )
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return np.clip(bgr[..., ::-1], 0.0, 1.0)


def _hue_distance(h: np.ndarray, center: float) -> np.ndarray:
    d = np.abs(h - center)
    return np.minimum(d, 360.0 - d)


def _active_bands(adj: dict[str, float]) -> np.ndarray:
    """Per band in use: center, 1/reach below, 1/reach above, hue degrees, saturation
    fraction, luminance stops."""
    n = len(_HSL_CENTERS)
    bands = []
    for i, color in enumerate(HSL_COLOR_NAMES):
        hv, sv, lv = (
            float(adj.get(f"{kind}Adjustment{color}", 0.0) or 0.0)
            for kind in ("Hue", "Saturation", "Luminance")
        )
        if max(abs(hv), abs(sv), abs(lv)) < 1e-4:
            continue
        c = _HSL_CENTERS[i]
        below = (c - _HSL_CENTERS[i - 1]) % 360.0
        above = (_HSL_CENTERS[(i + 1) % n] - c) % 360.0
        bands.append(
            (c, 1.0 / below, 1.0 / above, hv / 100.0 * 35.0, sv / 100.0, lv / 100.0 * _HSL_LUM_STOPS)
        )
    return np.asarray(bands, dtype=np.float32).reshape(-1, 6)


def _smooth01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_hsl_adjustments(display_linear: np.ndarray, adj: dict[str, float]) -> np.ndarray:
    """Per-color hue / saturation / luminance (Lightroom HSL panel)."""
    if display_linear is None:
        return display_linear
    bands = _active_bands(adj)
    if not len(bands):
        return display_linear

    # Fused Rust pass (no full-frame temporaries); the NumPy code below is the reference.
    if display_linear.ndim == 3 and display_linear.shape[2] == 3:
        try:
            from rawviewer_core_bridge import rust_color_mixer_f32

            rust_out = rust_color_mixer_f32(display_linear, bands, _HSL_GREY_SAT)
            if rust_out is not None:
                return rust_out
        except Exception:
            pass

    rgb = np.clip(display_linear.astype(np.float32), 0.0, 1.0)
    h, s, v = _rgb_to_hsv(rgb)
    dh = np.zeros_like(h)
    ds = np.zeros_like(s)
    dl = np.zeros_like(v)
    for center, inv_below, inv_above, bh, bs, bl in bands:
        d = (h - center + 180.0) % 360.0 - 180.0
        w = _smooth01(1.0 - np.abs(d) * np.where(d < 0.0, inv_below, inv_above))
        dh += w * bh
        ds += w * bs
        dl += w * bl

    colourful = _smooth01(s / _HSL_GREY_SAT)
    h = (h + dh * colourful) % 360.0
    s = np.clip(s * (1.0 + ds * colourful), 0.0, 1.0)
    gain = np.exp2(dl * colourful)
    # Brightening rolls off towards white, so bright areas keep their detail.
    v = v * gain / (1.0 + v * np.maximum(gain - 1.0, 0.0))
    return _hsv_to_rgb(h, s, v)
