"""
Multi-cue Smart Object mask refinement engine.

Combines up to five complementary cues into a single non-destructive
``MaskLayer.alpha`` matte:

    1. AI Selection / Subject prior  (SAM 2.1 click or Apple Vision / BiRefNet)
    2. Edge Snap                     (OpenCV Guided Filter on full-res luminance)
    3. Depth Match                   (cached DA3-Small depth band around seed)
    4. Color Match                   (CIELAB chroma-weighted distance from seed)
    5. Luminance Match               (Rec. 601 luminance band around seed)

By default, AI + Edge Snap start enabled; Depth, Color, and Luminance are
opt-in refinement toggles that recompute in ~5-15 ms on cached image/depth
buffers whenever the user drags a slider.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:  # threaded Rust np.clip for packed float32; np.clip otherwise
    from rust_mask_kernels import clip as _fast_clip
except Exception:  # pragma: no cover - import guard
    _fast_clip = np.clip


def default_smart_refine_params() -> dict:
    """Fresh default Smart Refine recipe (AI + Edge Snap on; cues opt-in)."""
    return {
        "edge_snap": True,
        "edge_strength": 60,
        "depth_enabled": False,
        "depth_tolerance": 30,
        "color_enabled": False,
        "color_tolerance": 30,
        "luma_enabled": False,
        "luma_tolerance": 30,
        "seed_depth": None,
        "seed_lab": None,
        "seed_luma": None,
        "seed_xy": None,  # normalized (nx, ny) in [0, 1] when seeded by click
    }


def _to_float_rgb(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Normalize RGB to contiguous float32 [0, 1] at ``target_hw``."""
    import cv2

    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype == np.uint8:
        out = arr.astype(np.float32) * np.float32(1.0 / 255.0)
    elif arr.dtype == np.uint16:
        out = arr.astype(np.float32) * np.float32(1.0 / 65535.0)
    else:
        # Same values as clip(astype(float32)); skips the copy for float32 input.
        out = _fast_clip(arr if arr.dtype == np.float32 else arr.astype(np.float32), 0.0, 1.0)
    th, tw = int(target_hw[0]), int(target_hw[1])
    if out.shape[0] != th or out.shape[1] != tw:
        interp = cv2.INTER_AREA if (out.shape[0] > th or out.shape[1] > tw) else cv2.INTER_LINEAR
        out = cv2.resize(out, (tw, th), interpolation=interp)
    return np.ascontiguousarray(out, dtype=np.float32)


def _rgb_to_luma(rgb_f32: np.ndarray) -> np.ndarray:
    return (
        np.float32(0.299) * rgb_f32[:, :, 0]
        + np.float32(0.587) * rgb_f32[:, :, 1]
        + np.float32(0.114) * rgb_f32[:, :, 2]
    ).astype(np.float32)


def _rgb_to_lab(rgb_f32: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab).astype(np.float32)


def _resize_map(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    import cv2

    a = np.asarray(arr, dtype=np.float32)
    th, tw = int(target_hw[0]), int(target_hw[1])
    if a.shape[0] == th and a.shape[1] == tw:
        return a
    return cv2.resize(a, (tw, th), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def sample_smart_seed(
    rgb: Optional[np.ndarray],
    base_alpha: Optional[np.ndarray],
    *,
    click_xy: Optional[tuple[float, float]] = None,
    depth_map: Optional[np.ndarray] = None,
) -> dict:
    """Sample median color (Lab), luminance, and optional depth at the seed.

    When ``click_xy`` is provided (in ``base_alpha`` pixel coordinates), samples
    a 7x7 patch around the click so the seed matches the exact sub-region the
    user clicked (e.g. the yellow nose of a train). Otherwise samples the median
    over the interior of ``base_alpha > 0.5`` (e.g. 1-click Subject).
    """
    seed = {
        "seed_lab": None,
        "seed_luma": None,
        "seed_depth": None,
        "seed_xy": None,
    }
    if rgb is None or base_alpha is None:
        return seed

    h, w = int(base_alpha.shape[0]), int(base_alpha.shape[1])
    if h <= 0 or w <= 0:
        return seed

    rgb_f32 = _to_float_rgb(rgb, (h, w))
    luma = _rgb_to_luma(rgb_f32)
    lab = _rgb_to_lab(rgb_f32)
    depth_rs = _resize_map(depth_map, (h, w)) if depth_map is not None else None

    if click_xy is not None:
        cx = int(round(max(0.0, min(float(w - 1), float(click_xy[0])))))
        cy = int(round(max(0.0, min(float(h - 1), float(click_xy[1])))))
        r = 3
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        seed["seed_xy"] = [float(cx) / float(max(1, w - 1)), float(cy) / float(max(1, h - 1))]
        seed["seed_luma"] = float(np.median(luma[y0:y1, x0:x1]))
        patch_lab = lab[y0:y1, x0:x1].reshape(-1, 3)
        seed["seed_lab"] = [float(v) for v in np.median(patch_lab, axis=0)]
        if depth_rs is not None:
            seed["seed_depth"] = float(np.median(depth_rs[y0:y1, x0:x1]))
        return seed

    interior = np.asarray(base_alpha, dtype=np.float32) >= 0.5
    if not np.any(interior):
        interior = np.asarray(base_alpha, dtype=np.float32) > 0.1
    if not np.any(interior):
        return seed

    # Subsample large interiors for <1 ms median computation.
    ys, xs = np.nonzero(interior)
    step = max(1, len(ys) // 4096)
    ys_s, xs_s = ys[::step], xs[::step]
    seed["seed_luma"] = float(np.median(luma[ys_s, xs_s]))
    seed["seed_lab"] = [float(v) for v in np.median(lab[ys_s, xs_s], axis=0)]
    if depth_rs is not None:
        seed["seed_depth"] = float(np.median(depth_rs[ys_s, xs_s]))
    return seed


def sample_seed_depth_only(
    depth_map: np.ndarray,
    base_alpha: np.ndarray,
    seed_xy: Optional[list | tuple] = None,
) -> Optional[float]:
    """Sample just the depth seed once a depth map arrives asynchronously."""
    if depth_map is None or base_alpha is None:
        return None
    h, w = int(base_alpha.shape[0]), int(base_alpha.shape[1])
    if h <= 0 or w <= 0:
        return None
    depth_rs = _resize_map(depth_map, (h, w))
    if seed_xy is not None and len(seed_xy) == 2:
        cx = int(round(max(0.0, min(1.0, float(seed_xy[0]))) * float(max(1, w - 1))))
        cy = int(round(max(0.0, min(1.0, float(seed_xy[1]))) * float(max(1, h - 1))))
        r = 3
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        return float(np.median(depth_rs[y0:y1, x0:x1]))
    interior = np.asarray(base_alpha, dtype=np.float32) >= 0.5
    if not np.any(interior):
        return None
    ys, xs = np.nonzero(interior)
    step = max(1, len(ys) // 4096)
    return float(np.median(depth_rs[ys[::step], xs[::step]]))


def _soft_band_weight(dist: np.ndarray, tolerance: float) -> np.ndarray:
    """Smooth flat-top band weight: 1.0 inside core, linear ramp to 0 at edge."""
    tol = max(1e-4, float(tolerance))
    core = tol * 0.45
    ramp = max(1e-4, tol * 0.55)
    return np.clip(
        np.float32(1.0) - np.maximum(dist - np.float32(core), np.float32(0.0)) / np.float32(ramp),
        0.0,
        1.0,
    ).astype(np.float32)


def _rust_band(m: np.ndarray, src: np.ndarray, mode: int, seed, tolerance: float) -> bool:
    """``m *= _soft_band_weight(dist, tolerance)`` in one Rust pass, if available."""
    try:
        from rust_mask_kernels import soft_band_mul

        tol = max(1e-4, float(tolerance))
        return soft_band_mul(
            m, src, mode=mode, seed=seed, core=tol * 0.45, ramp=max(1e-4, tol * 0.55)
        )
    except Exception:
        return False


def compose_smart_object_alpha(
    base_alpha: np.ndarray,
    rgb: Optional[np.ndarray],
    params: Optional[dict],
    *,
    depth_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fuse AI prior with enabled Depth / Color / Luminance / Edge Snap cues.

    Runs in ~5-15 ms at preview resolution so slider drags feel instantaneous.
    """
    m = _fast_clip(np.asarray(base_alpha, dtype=np.float32), 0.0, 1.0)  # a new array
    if rgb is None or not params:
        return m

    h, w = int(m.shape[0]), int(m.shape[1])
    if h <= 0 or w <= 0:
        return m

    rgb_f32 = _to_float_rgb(rgb, (h, w))

    # 1. Depth Match (restricts mask to the same depth plane as the seed)
    if params.get("depth_enabled") and depth_map is not None:
        seed_d = params.get("seed_depth")
        if seed_d is None:
            seed_d = sample_seed_depth_only(depth_map, m, params.get("seed_xy"))
        if seed_d is not None:
            depth_rs = _resize_map(depth_map, (h, w))
            tol_pct = max(5.0, min(100.0, float(params.get("depth_tolerance", 30))))
            tol = 0.04 + (tol_pct / 100.0) * 0.60
            if not _rust_band(m, depth_rs, 0, float(seed_d), tol):
                dist = np.abs(depth_rs - np.float32(seed_d))
                m *= _soft_band_weight(dist, tol)

    # 2. Color Match (chroma-weighted CIELAB distance around seed color)
    if params.get("color_enabled"):
        seed_lab = params.get("seed_lab")
        if seed_lab is not None and len(seed_lab) == 3:
            lab = _rgb_to_lab(rgb_f32)
            tol_pct = max(5.0, min(100.0, float(params.get("color_tolerance", 30))))
            tol_de = 8.0 + (tol_pct / 100.0) * 65.0
            if not _rust_band(m, np.ascontiguousarray(lab), 1, [float(v) for v in seed_lab], tol_de):
                dl = lab[:, :, 0] - np.float32(seed_lab[0])
                da = lab[:, :, 1] - np.float32(seed_lab[1])
                db = lab[:, :, 2] - np.float32(seed_lab[2])
                # Down-weight lightness so shadows on a colored object stay included.
                de = np.sqrt(np.float32(0.30) * dl * dl + da * da + db * db)
                m *= _soft_band_weight(de, tol_de)

    # 3. Luminance Match (Rec. 601 luma band around seed brightness)
    if params.get("luma_enabled"):
        seed_luma = params.get("seed_luma")
        if seed_luma is not None:
            tol_pct = max(5.0, min(100.0, float(params.get("luma_tolerance", 30))))
            tol_l = 0.04 + (tol_pct / 100.0) * 0.65
            if not _rust_band(m, rgb_f32, 2, float(seed_luma), tol_l):
                luma = _rgb_to_luma(rgb_f32)
                dist = np.abs(luma - np.float32(seed_luma))
                m *= _soft_band_weight(dist, tol_l)

    # 4. Edge Snap (zero-MB Guided Filter locking matte to full-res luminance edges)
    if params.get("edge_snap", True):
        strength = max(0.0, min(100.0, float(params.get("edge_strength", 60)))) / 100.0
        if strength > 1e-3:
            try:
                from raw_ai_masks import edge_snap_alpha

                snapped = edge_snap_alpha(m, rgb_f32, is_depth=False)
                if snapped is not None and snapped.shape == m.shape:
                    if strength >= 0.999:
                        m = snapped
                    else:
                        s = np.float32(strength)
                        m = (np.float32(1.0) - s) * m + s * snapped
            except Exception:
                pass

    return _fast_clip(m, 0.0, 1.0).astype(np.float32, copy=False)
