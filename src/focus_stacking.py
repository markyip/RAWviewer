"""Focus stacking engine for RAWviewer.

Combines a set of photos of the same scene shot at different focal planes into a
single frame that is sharp everywhere, by picking the sharpest source per region
and blending the seams away.

Pipeline (mirrors raw_stitching.py's shape so the host worker/dialog reuse the
same StitchResult contract):

    decode (host)  -> align (ECC affine)  -> per-image sharpness map
                   -> Laplacian-pyramid fusion weighted by sharpness
                   -> optional auto-crop of the alignment border

Alignment note: focus stacks share exposure but NOT magnification -- as focus
shifts, the lens breathes (scale/perspective drift), so the MTB translation-only
aligner used for HDR brackets (raw_stitching.align_hdr_images) is wrong here.
We use findTransformECC with an affine model, which absorbs the small scale and
shift breathing introduces. Feature-based homography is the v2 path for heavier
handheld/parallax cases; see FocusStackResult.alignment_warnings.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ProgressCb = Optional[Callable[[int, str], None]]

# Every frame is held in RAM simultaneously with several working copies, so an
# unbounded stack can exhaust memory. Cap it (override via env for power users
# with the RAM to spare).
try:
    _MAX_FRAMES = max(2, int(os.environ.get("RAWVIEWER_FOCUS_STACK_MAX_FRAMES", "30")))
except ValueError:
    _MAX_FRAMES = 30


@dataclass
class FocusStackResult:
    """Result of a focus-stacking merge (shares StitchResult's success/image/
    error_message contract so the host worker can treat them interchangeably)."""

    success: bool
    image: Optional[np.ndarray] = None
    error_message: str = ""
    rejected_paths: List[str] = field(default_factory=list)
    alignment_warnings: List[str] = field(default_factory=list)


def _to_gray_u8(img: np.ndarray) -> np.ndarray:
    """Luma as uint8, whatever the source dtype (uint8/uint16/float)."""
    if img.dtype == np.uint8:
        base = img
    elif img.dtype == np.uint16:
        base = (img.astype(np.float32) / 257.0).astype(np.uint8)
    else:
        base = (np.clip(img.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.uint8)
    if base.ndim == 3:
        return cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    return base


def _as_float32(img: np.ndarray) -> np.ndarray:
    """Normalise any supported dtype to float32 in [0, 1] for blending."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


# Below this ECC correlation the solve has not found the frame; see the call site.
_MIN_ECC_CC = 0.15


def _plausible_alignment(cc: float, warp: np.ndarray) -> bool:
    """Is this ECC solve a focus-breathing correction, or noise?

    Breathing is a small uniform scale with a shift. Anything with real
    rotation or shear in it is the solver wandering off, whatever it scored.
    """
    if not np.isfinite(cc) or cc < _MIN_ECC_CC:
        return False
    a = warp[:2, :2]
    if not np.all(np.isfinite(a)):
        return False
    return (
        abs(a[0, 0] - 1.0) <= 0.2
        and abs(a[1, 1] - 1.0) <= 0.2
        and abs(a[0, 1]) <= 0.1
        and abs(a[1, 0]) <= 0.1
    )


def align_focus_stack(
    images: List[np.ndarray],
    progress_callback: ProgressCb = None,
    return_masks: bool = False,
    ref_idx: Optional[int] = None,
):
    """Align every frame to the reference frame using an ECC affine model.

    Defaults to the middle frame (``(len(images) - 1) // 2``) as reference,
    which halves worst-case focus-breathing scale and cumulative parallax drift
    compared to aligning to the nearest/farthest extreme frame (and uses frame 0
    for 2-frame stacks).

    Returns (aligned_images, warnings), or (aligned_images, warnings, masks)
    when ``return_masks`` is set. Frames that fail to converge are passed
    through unaligned with a warning rather than dropped.
    """
    if len(images) < 2:
        return (images, [], [np.ones(im.shape[:2], np.uint8) for im in images]) if return_masks else (images, [])

    ref_i = (
        (len(images) - 1) // 2
        if ref_idx is None
        else max(0, min(len(images) - 1, int(ref_idx)))
    )
    ref_gray = _to_gray_u8(images[ref_i]).astype(np.float32)
    h, w = ref_gray.shape
    scale = min(1.0, 1024.0 / max(h, w))
    ref_small = cv2.resize(ref_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else ref_gray

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    aligned: List[Optional[np.ndarray]] = [None] * len(images)
    warnings: List[str] = []
    ones = np.ones((h, w), np.uint8)
    masks: List[Optional[np.ndarray]] = [None] * len(images)
    aligned[ref_i] = images[ref_i]
    masks[ref_i] = ones.copy()

    work_indices = [idx for idx in range(len(images)) if idx != ref_i]
    n_workers = min(4, max(1, (os.cpu_count() or 2) // 2), len(work_indices))

    def _align_one(idx: int):
        mov = images[idx]
        mov_gray = _to_gray_u8(mov).astype(np.float32)
        mov_small = (
            cv2.resize(mov_gray, (ref_small.shape[1], ref_small.shape[0]), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else mov_gray
        )
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(
                ref_small, mov_small, warp, cv2.MOTION_AFFINE, criteria, None, 5
            )
            if not _plausible_alignment(cc, warp):
                logger.warning(
                    "ECC solve for frame %d rejected (cc=%.3f, warp=%s)",
                    idx, cc, np.array2string(warp, precision=3),
                )
                return (
                    idx,
                    mov,
                    ones.copy() if return_masks else None,
                    f"Frame {idx + 1} could not be registered against the reference frame; used as-is.",
                )
            if scale < 1.0:
                warp[0, 2] /= scale
                warp[1, 2] /= scale
            al = cv2.warpAffine(
                mov, warp, (w, h),
                flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT,
            )
            mk = (
                cv2.warpAffine(
                    ones, warp, (w, h),
                    flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0,
                )
                if return_masks
                else None
            )
            return idx, al, mk, None
        except cv2.error as exc:
            logger.warning("ECC align failed for frame %d: %s", idx, exc)
            return (
                idx,
                mov,
                ones.copy() if return_masks else None,
                f"Frame {idx + 1} could not be aligned; used as-is.",
            )

    if n_workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        prev_cv = cv2.getNumThreads()
        cv2.setNumThreads(max(1, prev_cv // n_workers))
        try:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="fstack-align") as ex:
                futs = {ex.submit(_align_one, idx): idx for idx in work_indices}
                done_count = 0
                for fut in as_completed(futs):
                    idx, al, mk, warn = fut.result()
                    aligned[idx] = al
                    if return_masks:
                        masks[idx] = mk
                    if warn:
                        warnings.append(warn)
                    done_count += 1
                    if progress_callback:
                        progress_callback(10 + int(30 * done_count / len(images)), f"Aligning frame {done_count + 1}/{len(images)}…")
        finally:
            cv2.setNumThreads(prev_cv)
    else:
        for step, idx in enumerate(work_indices, start=1):
            if progress_callback:
                progress_callback(10 + int(30 * step / len(images)), f"Aligning frame {idx + 1}…")
            _, al, mk, warn = _align_one(idx)
            aligned[idx] = al
            if return_masks:
                masks[idx] = mk
            if warn:
                warnings.append(warn)

    return (aligned, warnings, masks) if return_masks else (aligned, warnings)


def refine_alignment_flow(
    images: List[np.ndarray],
    ref_idx: int = 0,
    max_shift_frac: float = 0.03,
    progress_callback: ProgressCb = None,
    masks: Optional[List[np.ndarray]] = None,
) -> Tuple[List[np.ndarray], float]:
    """Non-rigid (per-pixel) refinement after the global affine align.

    A single affine cannot satisfy parallax -- near objects shift more than far
    ones between viewpoints, so the global solve leaves depth-dependent residual
    that makes the sharpness selector composite a shifted foreground edge from
    two positions (the classic doubled-edge ghost). Dense optical flow warps
    each frame's geometry onto the reference to absorb that.

    The flow is estimated on *heavily blurred* luma on purpose: focus stacks
    have regions sharp in one frame and soft in another, and raw flow would be
    dominated by that focus difference. Parallax is a low-frequency geometric
    offset, so blurring to low frequencies leaves the shared structure the flow
    should track and discards the focus mismatch. Vectors are clamped to
    ``max_shift_frac`` of the frame so textureless/out-of-focus areas cannot
    inject wild warps.

    ``masks``: optional coverage maps from :func:`align_focus_stack`, updated
    in place through the same remap so the auto-crop still knows where each
    frame genuinely has data. Without this the flow's reflect border would
    re-contaminate the edge the affine mask had just marked invalid.

    Returns (refined_images, parallax_px) where parallax_px is the median flow
    magnitude across frames -- a cheap "how much parallax is present" signal for
    the caller's warning.
    """
    if len(images) < 2:
        return images, 0.0

    ref = images[ref_idx]
    ref_gray = _to_gray_u8(ref)
    h, w = ref_gray.shape
    sigma = max(2.0, min(h, w) / 200.0)
    ref_blur = cv2.GaussianBlur(ref_gray, (0, 0), sigma)
    max_shift = max_shift_frac * max(h, w)

    # Confidence: only warp where the REFERENCE has real structure to register
    # against. A focus stack's reference is sharp in some regions and soft in
    # others; warping a frame's SHARP region against a reference that is SOFT
    # there resamples good detail into mush (measured: it halved sharpness).
    # Raising the normalised contrast to a >1 power collapses weakly-structured
    # (blurred) regions toward zero confidence so their original pixels pass
    # through cleanly, while genuinely-detailed regions -- where parallax
    # actually shows -- keep near-full confidence. The 1.5 exponent balances
    # sharp-detail preservation on tripod stacks (~0.75 of a no-warp merge)
    # against parallax reduction on handheld ones (~0.5 residual); real stacks
    # will refine this.
    ref_struct = cv2.GaussianBlur(np.abs(cv2.Laplacian(ref_blur, cv2.CV_32F)), (0, 0), sigma)
    thresh = np.percentile(ref_struct, 78) + 1e-6
    confidence = np.clip(ref_struct / thresh, 0.0, 1.0) ** 1.5

    x_1d = np.arange(w, dtype=np.float32)[None, :]
    y_1d = np.arange(h, dtype=np.float32)[:, None]

    refined = list(images)
    work_indices = [idx for idx in range(len(images)) if idx != ref_idx]
    n_workers = min(4, max(1, (os.cpu_count() or 2) // 2), len(work_indices))
    conf_gt_half = confidence > 0.5

    # OpenCV 5's DISOpticalFlow, GaussianBlur, and remap already saturate all
    # CPU cores internally; running them serially avoids memory-bandwidth
    # contention and thread-pool throttling (measured 1.45x faster than an
    # outer Python ThreadPoolExecutor on 6x 3.8MP).
    dis_local = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    mags: List[float] = []
    for idx in work_indices:
        if progress_callback:
            progress_callback(40 + int(8 * idx / len(images)), f"Refining alignment {idx + 1}…")
        img = images[idx]
        mov_blur = cv2.GaussianBlur(_to_gray_u8(img), (0, 0), sigma)
        flow = dis_local.calc(ref_blur, mov_blur, None)
        flow = np.clip(flow, -max_shift, max_shift)
        flow[..., 0] = cv2.GaussianBlur(flow[..., 0] * confidence, (0, 0), sigma)
        flow[..., 1] = cv2.GaussianBlur(flow[..., 1] * confidence, (0, 0), sigma)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mags.append(float(np.median(mag[mag > 0.1])) if np.any(mag > 0.1) else 0.0)
        map_x = x_1d + flow[..., 0]
        map_y = y_1d + flow[..., 1]
        warped = cv2.remap(
            img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        conf3 = confidence[..., None] if img.ndim == 3 else confidence
        blended = warped.astype(np.float32) * conf3 + img.astype(np.float32) * (1.0 - conf3)
        refined[idx] = blended.astype(img.dtype)
        if masks is not None and idx < len(masks):
            remapped = cv2.remap(
                masks[idx], map_x, map_y,
                interpolation=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            masks[idx] = np.where(conf_gt_half, remapped, masks[idx]).astype(np.uint8)

    return refined, (float(np.median(mags)) if mags else 0.0)


def _sharpness_map(gray_u8: np.ndarray, blur: int = 5) -> np.ndarray:
    """Local focus measure: |Laplacian|, smoothed so selection is region-wise.

    Response to noise is suppressed by averaging the absolute Laplacian over a
    small window (a cheap stand-in for a variance-of-Laplacian window), which
    keeps the weight map coherent instead of speckled per pixel.
    """
    lap = cv2.Laplacian(gray_u8, cv2.CV_32F, ksize=3)
    sharp = np.abs(lap)
    k = blur | 1  # odd
    return cv2.GaussianBlur(sharp, (k, k), 0)


def apply_focus_points(
    sharp_maps: List[np.ndarray],
    focus_points: Optional[List[Tuple[float, float, float, int]]],
) -> List[np.ndarray]:
    """Bias the source selection toward a chosen frame around a chosen spot.

    ``focus_points`` are ``(x, y, radius, frame_index)`` with x/y/radius
    NORMALISED to 0-1 of the frame. Normalised on purpose: the point is picked
    on a downscaled proxy in the tuning panel and re-applied to the full-size
    aligned stack, which is a different pixel grid (and, after auto-crop, a
    different extent). Absolute coordinates would land somewhere else.

    The bias is a soft radial lift on that frame's sharpness map, large enough
    to win the per-pixel argmax inside the spot and fading to nothing outside,
    so :func:`_seam_aware_weights` hands that region to the frame the user
    pointed at while the guided filter keeps the boundary on real image edges.
    """
    if not focus_points:
        return sharp_maps
    h, w = sharp_maps[0].shape
    peak = max(float(m.max()) for m in sharp_maps) + 1e-6
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = np.arange(w, dtype=np.float32)[None, :]
    out = [m.copy() for m in sharp_maps]
    for nx, ny, nr, frame_idx in focus_points:
        if not (0 <= int(frame_idx) < len(out)):
            continue
        cx, cy = float(nx) * w, float(ny) * h
        sigma = max(2.0, float(nr) * max(h, w) * 0.5)
        falloff = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma ** 2)))
        out[int(frame_idx)] = out[int(frame_idx)] + falloff.astype(np.float32) * peak * 2.0
    return out


def _sharpness_map_from_float(img_f32: np.ndarray, blur: int = 5) -> np.ndarray:
    """Full-precision float32 local focus measure (preserves 16-bit shadow detail)."""
    if img_f32.ndim == 3:
        gray = (
            np.float32(0.2126) * img_f32[:, :, 0]
            + np.float32(0.7152) * img_f32[:, :, 1]
            + np.float32(0.0722) * img_f32[:, :, 2]
        )
    else:
        gray = img_f32
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sharp = np.abs(lap)
    k = blur | 1
    return cv2.GaussianBlur(sharp, (k, k), 0)


def guided_filter_gray(
    guide_u8_or_f32: np.ndarray,
    src_f32: np.ndarray,
    radius: int = 24,
    eps: float = 1e-3,
) -> np.ndarray:
    """Pure-OpenCV O(N) edge-preserving Guided Filter (He et al. 2013).

    Works with base ``opencv-python-headless`` (no ``opencv-contrib`` /
    ``cv2.ximgproc`` required), snapping mask transitions cleanly onto real
    luminance edges rather than blurring across object boundaries.
    """
    if guide_u8_or_f32.dtype == np.uint8:
        I = guide_u8_or_f32.astype(np.float32) * (1.0 / 255.0)
    else:
        I = guide_u8_or_f32.astype(np.float32)
    p = src_f32.astype(np.float32)
    r = max(1, int(radius))
    ksize = (2 * r + 1, 2 * r + 1)

    mean_I = cv2.boxFilter(I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_Ip = cv2.boxFilter(I * p, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(I * I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(mean_II - mean_I * mean_I, 0.0)

    a = cov_Ip / (var_I + np.float32(eps))
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    return mean_a * I + mean_b


def _seam_aware_weights(
    sharp_maps: List[np.ndarray],
    guide_gray_u8: np.ndarray,
    radius: int = 24,
    eps: float = 1e-3,
) -> List[np.ndarray]:
    """Coherent per-source weights: which frame owns each region, seam-aware.

    Takes the per-pixel argmax to decide the sharpest source, then regularises
    each source's mask with an edge-preserving guided filter keyed on the
    reference luma so region boundaries snap cleanly to real image edges even
    without ``opencv-contrib`` / ``cv2.ximgproc``.
    """
    stack = np.stack(sharp_maps, axis=0)  # (N, H, W)
    labels = np.argmax(stack, axis=0)
    # Prefer C++ cv2.ximgproc.createGuidedFilter when available (precomputes
    # guide stats once and runs SIMD across all cores without Python/NumPy
    # intermediates); otherwise hoist mean_I/var_I and parallelize pure-OpenCV.
    guided = getattr(cv2, "ximgproc", None)
    if guided is not None and hasattr(guided, "createGuidedFilter"):
        try:
            gf_obj = guided.createGuidedFilter(guide_gray_u8, radius, eps)
            return [
                np.clip(gf_obj.filter((labels == i).astype(np.float32)), 0.0, 1.0)
                for i in range(len(sharp_maps))
            ]
        except Exception:
            pass

    guide_I = guide_gray_u8.astype(np.float32) * np.float32(1.0 / 255.0)
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide_I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    mean_II = cv2.boxFilter(guide_I * guide_I, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
    var_I = np.maximum(mean_II - mean_I * mean_I, np.float32(0.0))
    eps32 = np.float32(eps)

    def _filter_one(i: int) -> np.ndarray:
        mask = (labels == i).astype(np.float32)
        mean_p = cv2.boxFilter(mask, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
        mean_Ip = cv2.boxFilter(guide_I * mask, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
        a = (mean_Ip - mean_I * mean_p) / (var_I + eps32)
        b = mean_p - a * mean_I
        mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
        mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize, borderType=cv2.BORDER_REFLECT)
        return np.clip(mean_a * guide_I + mean_b, 0.0, 1.0)

    n_frames = len(sharp_maps)
    n_workers = min(4, max(1, (os.cpu_count() or 2) // 2), n_frames)
    if n_workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        prev_cv = cv2.getNumThreads()
        cv2.setNumThreads(max(1, prev_cv // n_workers))
        try:
            with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="fstack-gf") as ex:
                weights = list(ex.map(_filter_one, range(n_frames)))
        finally:
            cv2.setNumThreads(prev_cv)
    else:
        weights = [_filter_one(i) for i in range(n_frames)]
    return weights


def _fuse_pyramid(
    images: List[np.ndarray],
    weights: List[np.ndarray],
    levels: int = 5,
) -> np.ndarray:
    """Blend float32 images by per-pixel weight through a Laplacian pyramid.

    A single-level (hard argmax) selection leaves visible seams where the
    sharpest source switches; blending the Laplacian bands under a Gaussian
    pyramid of the weights carries fine detail from the sharp frame while
    cross-fading low frequencies, which hides the transitions.
    """
    # Normalise weights to sum to 1 per pixel.
    wsum = np.zeros(weights[0].shape, dtype=np.float32)
    for wmap in weights:
        wsum += wmap
    wsum = np.maximum(wsum, 1e-6)
    norm_w = [w / wsum for w in weights]

    h, w = images[0].shape[:2]
    max_levels = max(1, int(np.floor(np.log2(max(1, min(h, w))))) - 1)
    levels = max(1, min(levels, max_levels))

    def gauss_pyr(x: np.ndarray) -> List[np.ndarray]:
        pyr = [x]
        for _ in range(levels):
            pyr.append(cv2.pyrDown(pyr[-1]))
        return pyr

    def lap_pyr(x: np.ndarray) -> List[np.ndarray]:
        gp = gauss_pyr(x)
        lp = []
        for i in range(levels):
            up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
            lp.append(gp[i] - up)
        lp.append(gp[-1])
        return lp

    # Accumulate blended Laplacian bands in-place across all sources (halves
    # peak pyramid RAM and uses parallel Rust accumulation when available).
    from rawviewer_core_bridge import rust_pyr_accum_f32

    blended: Optional[List[np.ndarray]] = None
    for img, wmap in zip(images, norm_w):
        lp = lap_pyr(img)
        wp = gauss_pyr(wmap)
        if blended is None:
            blended = [np.zeros_like(b, dtype=np.float32) for b in lp]
        for dst_b, band, wband in zip(blended, lp, wp):
            if not rust_pyr_accum_f32(dst_b, band, wband):
                wexp = wband[..., None] if band.ndim == 3 else wband
                dst_b += band * wexp

    # Collapse the pyramid.
    out = blended[-1]
    for i in range(len(blended) - 2, -1, -1):
        out = cv2.pyrUp(out, dstsize=(blended[i].shape[1], blended[i].shape[0])) + blended[i]
    return np.clip(out, 0.0, 1.0)


def _auto_crop_border(img: np.ndarray, aligned_masks: List[np.ndarray]) -> np.ndarray:
    """Trim to the rectangle every aligned frame covers (no reflect-padding edges).

    Takes fully-covered rows and columns rather than the bounding box of any
    covered pixel: for the translation/affine warps here that IS the common
    rectangle, whereas a bounding box keeps rows the border only partly eats.
    """
    valid = np.ones(img.shape[:2], dtype=bool)
    for m in aligned_masks:
        valid &= m.astype(bool)
    rows = np.where(valid.all(axis=1))[0]
    cols = np.where(valid.all(axis=0))[0]
    if rows.size and cols.size:
        return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    # Nothing is covered edge to edge (a heavy rotation, say): fall back to the
    # bounding box of covered pixels rather than returning an empty frame.
    ys, xs = np.where(valid)
    if ys.size == 0:
        return img
    return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


# Above this median residual flow (in pixels), the global affine left parallax
# the sharpness selector will ghost on; the caller surfaces it as a warning.
_PARALLAX_WARN_PX = 2.0


@dataclass
class FocusStackPrep:
    """Everything a fusion needs, with the expensive stages already done.

    Alignment (ECC, then dense optical flow) costs orders of magnitude more
    than the fusion and does not depend on any of the tuning controls, so the
    tuning panel prepares once and re-fuses on every slider move and every
    focus point the user places.
    """

    floats: List[np.ndarray]          # aligned frames, float32 [0, 1]
    sharp_maps: List[np.ndarray]      # per-frame focus measure
    guide: np.ndarray                 # uint8 luma of the reference frame
    coverage: Optional[List[np.ndarray]]
    dtype: Any                        # bit-depth family to return in
    warnings: List[str] = field(default_factory=list)


def fuse_prepared_stack(
    prep: FocusStackPrep,
    seam_aware: bool = True,
    auto_crop: bool = True,
    frame_weights: Optional[List[float]] = None,
    focus_points: Optional[List[Tuple[float, float, float, int]]] = None,
) -> np.ndarray:
    """Fuse an aligned stack. Cheap enough to re-run interactively.

    ``frame_weights``: per-frame multipliers on the focus measure; 0 drops a
    frame from the selection without re-aligning the set.
    ``focus_points``: see :func:`apply_focus_points`.
    """
    sharp_maps = prep.sharp_maps
    if frame_weights and len(frame_weights) == len(sharp_maps):
        sharp_maps = [m * max(0.0, float(w)) for m, w in zip(sharp_maps, frame_weights)]
    sharp_maps = apply_focus_points(sharp_maps, focus_points)

    weights = _seam_aware_weights(sharp_maps, prep.guide) if seam_aware else sharp_maps
    fused = _fuse_pyramid(prep.floats, weights)
    del weights, sharp_maps

    if auto_crop and prep.coverage is not None:
        fused = _auto_crop_border(fused, prep.coverage)

    # Return in the input's bit-depth family (rounded, not truncated).
    if prep.dtype == np.uint16:
        return np.clip(fused * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
    if prep.dtype == np.uint8:
        return np.clip(fused * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return fused.astype(np.float32)


def source_label_map(
    prep: FocusStackPrep,
    frame_weights: Optional[List[float]] = None,
    focus_points: Optional[List[Tuple[float, float, float, int]]] = None,
    auto_crop: bool = True,
) -> np.ndarray:
    """Which frame owns each pixel (int32 index), for the panel's source map."""
    sharp_maps = prep.sharp_maps
    if frame_weights and len(frame_weights) == len(sharp_maps):
        sharp_maps = [m * max(0.0, float(w)) for m, w in zip(sharp_maps, frame_weights)]
    sharp_maps = apply_focus_points(sharp_maps, focus_points)
    labels = np.argmax(np.stack(sharp_maps, axis=0), axis=0).astype(np.int32)
    if auto_crop and prep.coverage is not None:
        labels = _auto_crop_border(labels, prep.coverage)
    return labels


def prepare_focus_stack(
    images: List[np.ndarray],
    align: bool = True,
    local_align: bool = True,
    auto_crop: bool = True,
    progress_callback: ProgressCb = None,
) -> FocusStackPrep:
    """Align a stack and measure its sharpness, ready for repeated fusion."""
    warnings: List[str] = []
    coverage: Optional[List[np.ndarray]] = None
    ref_i = (len(images) - 1) // 2
    if align:
        if auto_crop:
            images, warnings, coverage = align_focus_stack(
                images, progress_callback, return_masks=True, ref_idx=ref_i
            )
        else:
            images, warnings = align_focus_stack(images, progress_callback, ref_idx=ref_i)
    if local_align:
        images, parallax_px = refine_alignment_flow(
            images, ref_idx=ref_i, progress_callback=progress_callback, masks=coverage
        )
        if parallax_px > _PARALLAX_WARN_PX:
            warnings.append(
                f"Significant parallax detected (~{parallax_px:.1f}px between frames). "
                "Edges of near objects may still show softness; a tripod or focus rail "
                "avoids this."
            )
    floats = [_as_float32(im) for im in images]
    return FocusStackPrep(
        floats=floats,
        sharp_maps=[_sharpness_map_from_float(f) for f in floats],
        guide=_to_gray_u8(images[ref_i]),
        coverage=coverage if auto_crop else None,
        dtype=images[0].dtype,
        warnings=warnings,
    )


def focus_stack(
    images: List[np.ndarray],
    paths: Optional[List[str]] = None,
    align: bool = True,
    local_align: bool = True,
    seam_aware: bool = True,
    auto_crop: bool = True,
    progress_callback: ProgressCb = None,
    frame_weights: Optional[List[float]] = None,
    focus_points: Optional[List[Tuple[float, float, float, int]]] = None,
) -> FocusStackResult:
    """Merge a focus bracket into one all-in-focus frame.

    ``images`` are same-scene frames at different focal planes (any of uint8 /
    uint16 / float32; the output matches the input bit depth family). Order does
    not matter -- selection is per-region by sharpness.

    ``local_align`` (v2) adds dense optical-flow refinement after the global
    affine to absorb parallax the affine cannot. ``seam_aware`` (v2) selects
    each region's owning frame coherently instead of per-pixel, so contested
    parallax areas are not composited from two frames at once.

    ``paths``: source filenames, used to name the frames a rejection is about.
    ``frame_weights`` / ``focus_points``: the tuning panel's overrides; see
    :func:`fuse_prepared_stack` and :func:`apply_focus_points`.
    """
    names = list(paths) if paths and len(paths) == len(images) else []

    if not images or len(images) < 2:
        return FocusStackResult(False, error_message="Focus stacking needs at least 2 photos.")

    if len(images) > _MAX_FRAMES:
        return FocusStackResult(
            False,
            error_message=(
                f"Too many frames for focus stacking ({len(images)}; limit {_MAX_FRAMES}). "
                "Every frame is held in memory at once with several working copies, so a "
                "larger stack risks exhausting RAM. Select fewer frames or raise "
                "RAWVIEWER_FOCUS_STACK_MAX_FRAMES."
            ),
            rejected_paths=names,
        )

    shapes = {im.shape[:2] for im in images}
    if len(shapes) != 1:
        # Name the odd ones out: with a dozen frames selected, "not the same
        # dimensions" alone leaves the user to find them by hand.
        ref_shape = images[0].shape[:2]
        odd = [
            (names[i] if names else f"Image {i + 1}")
            for i, im in enumerate(images)
            if im.shape[:2] != ref_shape
        ]
        return FocusStackResult(
            False,
            error_message=(
                "Selected photos are not the same dimensions; focus stacking needs "
                f"identical frames. Different from the first: {', '.join(os.path.basename(o) for o in odd)}."
            ),
            rejected_paths=odd,
        )

    warnings: List[str] = []
    try:
        # Coverage travels with the frames through every warp; see
        # align_focus_stack. Only built when the crop will actually use it.
        coverage: Optional[List[np.ndarray]] = None
        ref_i = (len(images) - 1) // 2
        if align:
            if auto_crop:
                images, warnings, coverage = align_focus_stack(
                    images, progress_callback, return_masks=True, ref_idx=ref_i
                )
            else:
                images, warnings = align_focus_stack(images, progress_callback, ref_idx=ref_i)

        if local_align:
            images, parallax_px = refine_alignment_flow(
                images, ref_idx=ref_i, progress_callback=progress_callback, masks=coverage
            )
            if parallax_px > _PARALLAX_WARN_PX:
                warnings.append(
                    f"Significant parallax detected (~{parallax_px:.1f}px between frames). "
                    "Edges of near objects may still show softness; a tripod or focus rail "
                    "avoids this."
                )

        if progress_callback:
            progress_callback(50, "Measuring sharpness…")

        floats = [_as_float32(im) for im in images]
        prep = FocusStackPrep(
            floats=floats,
            sharp_maps=[_sharpness_map_from_float(f) for f in floats],
            guide=_to_gray_u8(images[ref_i]),
            coverage=coverage if auto_crop else None,
            dtype=images[0].dtype,
            warnings=warnings,
        )
        images = None  # source frames no longer needed -- release before fusion

        if progress_callback:
            progress_callback(70, "Blending sharpest regions…")
        out = fuse_prepared_stack(
            prep,
            seam_aware=seam_aware,
            auto_crop=auto_crop,
            frame_weights=frame_weights,
            focus_points=focus_points,
        )

        if progress_callback:
            progress_callback(100, "Focus stack complete")
        return FocusStackResult(True, image=out, alignment_warnings=warnings)
    except Exception as exc:
        logger.exception("Focus stacking failed")
        return FocusStackResult(False, error_message=f"Focus stacking failed: {exc}", alignment_warnings=warnings)
