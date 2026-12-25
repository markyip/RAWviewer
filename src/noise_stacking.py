"""Multi-frame noise reduction: average a burst, with heat-noise handling.

Random sensor noise (shot + read noise) falls as 1/sqrt(N) when N aligned
frames of the same exposure are averaged -- 8 frames is a 3-stop cleaner
image with no smoothing of real detail. That is what astro "stacking",
phone night modes and Photoshop's Median/Mean stack modes do.

Heat noise needs more than averaging, because it is not random from frame to
frame: hot pixels and amp glow sit at the same SENSOR position in every frame.

* **Dark frames.** Frames in the selection that are essentially black (shot
  with the lens cap on, same exposure and temperature) are detected
  automatically, median-combined into a master dark and subtracted from every
  light frame BEFORE alignment, while sensor positions still line up. This
  removes hot pixels and amp glow and lowers the black-level pattern.
* **Hot-pixel map.** Without dark frames, and only when the frames moved
  relative to each other (handheld), pixels that are an isolated bright
  maximum at the same SENSOR position in nearly every frame are hot (real
  detail moves with the scene, a hot pixel does not); they are replaced by
  their neighbourhood median before alignment. On a tripod a hot pixel and a
  star look the same, so use dark frames there.
* **Reference-based merge.** After alignment each frame contributes to a
  pixel only where its locally averaged value agrees with the reference
  frame's within the measured noise level (HDR+-style robust merge). Static
  areas get the full sqrt(N) gain; a moving subject keeps the reference
  frame's pose -- sharp, just less denoised -- instead of a ghosted blend of
  every pose that a median/sigma-clip stack produces.

Input/outputs are scene-linear float32 RGB (the Adjust edit base), so the
result is a clean RAW-like base for further editing.
"""

from __future__ import annotations

import itertools
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

DARK_FRAME_MAX_MEAN = 0.004  # scene-linear mean below this = lens-cap frame
_HOT_SIGMA = 8.0
_HOT_FRACTION = 0.9
_ALIGN_EDGE = 1024


def spool_threshold_bytes() -> float:
    """Negative disables disk backing, zero forces it for testing."""
    try:
        mb = float(os.environ.get("RAWVIEWER_NOISE_STACK_SPOOL_MB", "512"))
    except ValueError:
        mb = 512.0
    return (mb if np.isfinite(mb) else 512.0) * 1024**2


class FrameSpool:
    """Own temporary frames until the last consumer finishes, including on cancel."""

    def __init__(self, expected_bytes):
        root = tempfile.gettempdir()
        free = shutil.disk_usage(root).free
        required = int(expected_bytes) + 64 * 1024**2
        if free < required:
            raise OSError(f"Not enough temporary disk space: need {required / 1e9:.2f} GB, "
                          f"only {free / 1e9:.2f} GB available.")
        self.folder = tempfile.TemporaryDirectory(prefix="rawviewer_nstack_", dir=root)
        self.frames = []
        self._names = itertools.count()

    def store(self, frame, dtype, check_cancel=None):
        path = os.path.join(self.folder.name, str(next(self._names)))  # unique across threads
        # Write bounded strips before mapping read-only. A full filesystem then
        # raises a catchable OSError instead of SIGBUS on a dirty mmap page.
        with open(path, "wb") as stream:
            for y in range(0, frame.shape[0], 128):
                if check_cancel is not None:
                    check_cancel()
                strip = np.ascontiguousarray(frame[y:y + 128], dtype=dtype)
                if stream.write(memoryview(strip).cast("B")) != strip.nbytes:
                    raise OSError("Incomplete temporary frame write")
        mapped = np.memmap(path, dtype=dtype, mode="r", shape=frame.shape)
        self.frames.append(mapped)
        return mapped

    def close(self):
        for frame in self.frames:
            try:
                frame._mmap.close()
            except Exception:
                logger.warning("Could not unmap noise stack frame", exc_info=True)
        self.frames.clear()
        try:
            self.folder.cleanup()
        except OSError:
            logger.warning("Could not remove noise stack spool %s", self.folder.name, exc_info=True)


@dataclass
class NoiseStackResult:
    success: bool
    image: Optional[np.ndarray] = None
    error_message: str = ""
    frames_used: int = 0
    dark_frames: int = 0
    hot_pixels: int = 0
    rejected: List[int] = field(default_factory=list)
    mean_frames: float = 0.0
    notes: List[str] = field(default_factory=list)


def _as_rgb(img: np.ndarray) -> np.ndarray:
    """3-channel view of a frame: grey is replicated, alpha is dropped."""
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    if img.ndim == 3 and img.shape[2] > 3:
        return np.ascontiguousarray(img[..., :3])
    return img


def _lum(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def detect_dark_frames(images: List[np.ndarray]) -> List[int]:
    """Indices of lens-cap (dark) frames.

    Relative as well as absolute: a night/astro burst is dark too, so a
    frame only counts as a lens-cap frame when it is also far darker than
    the brightest frames of the selection, and never all frames.
    """
    means = [float(np.mean(_lum(im[::8, ::8]))) for im in images]
    p999 = [float(np.percentile(_lum(im[::8, ::8]), 99.9)) for im in images]
    bright = sorted(means)[-1] if means else 0.0
    out = [
        i
        for i, (m, p) in enumerate(zip(means, p999))
        if m < DARK_FRAME_MAX_MEAN and p < 0.05 and m < 0.1 * bright
    ]
    if len(images) - len(out) < 2:
        return []
    return out


def hot_pixel_map(images: List[np.ndarray]) -> np.ndarray:
    """bool HxW: isolated bright maxima at a fixed sensor position.

    A candidate must exceed its 3x3 median by ``_HOT_SIGMA`` robust sigmas
    AND be the strict maximum of its 3x3 neighbourhood, in at least
    ``_HOT_FRACTION`` of the frames. Only meaningful for frames that moved
    relative to each other (see ``noise_stack``).
    """
    import cv2

    votes = None
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    for im in images:
        y = np.ascontiguousarray(_lum(im), dtype=np.float32)
        resid = y - _median3(y)
        mad = float(np.median(np.abs(resid))) * 1.4826 + 1e-6
        neigh_max = cv2.dilate(y, kernel)
        hot = (resid > _HOT_SIGMA * mad) & (y > neigh_max)
        votes = hot.astype(np.uint16) if votes is None else votes + hot
    return votes >= max(2, int(np.ceil(_HOT_FRACTION * len(images))))


def _median3(y: np.ndarray) -> np.ndarray:
    import cv2

    # cv2.medianBlur supports float32 only for ksize 3/5.
    return cv2.medianBlur(np.ascontiguousarray(y, dtype=np.float32), 3)


def _fix_hot_pixels(img: np.ndarray, hot: np.ndarray) -> np.ndarray:
    if not hot.any():
        return img
    out = img.copy()
    for c in range(img.shape[2]):
        med = _median3(img[..., c])
        out[..., c][hot] = med[hot]
    return out


def _sqrt_lum(rows: Callable[[slice], np.ndarray], h: int, w: int) -> np.ndarray:
    """Perceptual-ish luma of a whole frame, given ``h`` rows of RGB a strip at a time."""
    g = np.empty((h, w), np.float32)
    for y in range(0, h, 512):
        r = slice(y, min(h, y + 512))
        g[r] = np.sqrt(np.clip(_lum(rows(r)), 0.0, 1.0))
    return g


def _align_gray(img: np.ndarray, scale: float, prepare=None) -> np.ndarray:
    import cv2

    g = _sqrt_lum(lambda r: prepare(img[r]) if prepare else img[r], *img.shape[:2])
    if scale < 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (0, 0), 1.0)


def estimate_homography(ref: np.ndarray, mov: np.ndarray, scale: float) -> Optional[np.ndarray]:
    """Homography mapping ``mov`` onto ``ref`` (full-res coordinates), or None."""
    import cv2

    rg, mg = _align_gray(ref, scale), _align_gray(mov, scale)
    H = None
    try:
        orb = cv2.ORB_create(4000)
        k1, d1 = orb.detectAndCompute((rg * 255).astype(np.uint8), None)
        k2, d2 = orb.detectAndCompute((mg * 255).astype(np.uint8), None)
        if d1 is not None and d2 is not None and len(k1) > 30 and len(k2) > 30:
            m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d2, d1)
            if len(m) >= 20:
                src = np.float32([k2[x.queryIdx].pt for x in m])
                dst = np.float32([k1[x.trainIdx].pt for x in m])
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
                if H is None or inl is None or int(inl.sum()) < 15:
                    H = None
    except cv2.error:
        H = None
    # ECC refines a warp in the opposite direction (template=ref coords ->
    # input=mov coords), so seed it with inv(H) and invert its answer.
    try:
        warp = np.eye(3, dtype=np.float32) if H is None else np.linalg.inv(H).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        _cc, warp = cv2.findTransformECC(rg, mg, warp, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
        H = np.linalg.inv(warp.astype(np.float64))
    except (cv2.error, np.linalg.LinAlgError):
        pass
    if H is None:
        return None
    S = np.diag([scale, scale, 1.0]).astype(np.float64)
    return np.linalg.inv(S) @ np.asarray(H, np.float64) @ S


_FLOW_EDGE = 2400  # long edge the dense flow is computed at
_FLOW_MAX_PX = 24.0  # residual flow beyond this (full-res px) is motion, not misalignment


def _refine_with_flow(ref: np.ndarray, warped: np.ndarray) -> np.ndarray:
    """Remove residual misalignment after the global homography.

    One homography estimated at ~1024 px leaves sub-pixel-to-several-pixel
    error at full resolution (lens distortion, parallax, wind in foliage),
    which softens fine texture and inflates the noise estimate that drives
    rejection. Dense DIS optical flow (computed at ~2400 px, upsampled)
    re-registers each frame to the reference locally. Large flow is real
    subject motion: it is clamped so a moving person is not smeared into
    the reference pose -- the reference-based merge rejects those pixels.

    Changes ``warped`` (a pixel with any missing channel becomes all missing).
    """
    import cv2

    h, w = ref.shape[:2]
    s = min(1.0, _FLOW_EDGE / float(max(h, w)))
    for y in range(0, h, 512):
        rows = warped[y:y + 512]
        rows[np.isnan(rows).any(axis=2)] = np.nan

    def filled(r):
        rows = warped[r]
        return np.where(np.isnan(rows[..., :1]), ref[r], rows)

    def gray(rows):
        g = _sqrt_lum(rows, h, w)
        if s < 1.0:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return np.clip(g * 255.0, 0, 255).astype(np.uint8)

    try:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(gray(lambda r: ref[r]), gray(filled), None)
    except cv2.error:
        return warped
    flow = cv2.GaussianBlur(flow, (0, 0), 2.0)
    mag = np.sqrt((flow * flow).sum(axis=2))
    lim = _FLOW_MAX_PX * s
    flow *= np.minimum(1.0, lim / np.maximum(mag, 1e-6))[..., None]
    if s < 1.0:
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / s
    out = np.empty(warped.shape, np.float32)
    gx = np.arange(w, dtype=np.float32)[None, :]
    for y in range(0, h, 512):
        rows = flow[y:y + 512]
        gy = np.arange(y, y + rows.shape[0], dtype=np.float32)[:, None]
        out[y:y + 512] = cv2.remap(
            warped, gx + rows[..., 0], gy + rows[..., 1], cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan,
        )
    return out


# A stackable burst differs by hand shake: a few % of scale/rotation and a
# modest shift. Anything beyond that is a different composition.
_MAX_SCALE_DEV = 0.05
_MAX_SHIFT_FRAC = 0.15
_MIN_ALIGNED_NCC = 0.6


def _burst_compatible(H: Optional[np.ndarray], w: int, h: int) -> bool:
    if H is None or not np.all(np.isfinite(H)):
        return False
    det = float(np.linalg.det(H[:2, :2]))
    if det <= 0 or abs(np.sqrt(det) - 1.0) > _MAX_SCALE_DEV:
        return False
    if abs(H[2, 0]) * w > 0.05 or abs(H[2, 1]) * h > 0.05:  # strong keystone
        return False
    cx, cy = w / 2.0, h / 2.0
    p = H @ np.array([cx, cy, 1.0])
    if abs(p[2]) < 1e-9:
        return False
    dx, dy = p[0] / p[2] - cx, p[1] / p[2] - cy
    return abs(dx) <= _MAX_SHIFT_FRAC * w and abs(dy) <= _MAX_SHIFT_FRAC * h


def _aligned_similarity(ref: np.ndarray, warped: np.ndarray, scale: float) -> float:
    """Normalized cross-correlation of the overlap, on band-passed luma."""
    import cv2

    a = _align_gray(ref, scale)
    b = _align_gray(warped, scale, lambda x: np.nan_to_num(x, nan=0.0))
    valid = _align_gray(
        warped, scale, lambda x: np.where(np.isnan(x), 0.0, 1.0).astype(np.float32)
    ) > 0.99
    # Remove low frequencies so exposure/vignette drift doesn't dominate.
    a = a - cv2.GaussianBlur(a, (0, 0), 8)
    b = b - cv2.GaussianBlur(b, (0, 0), 8)
    if int(valid.sum()) < 1000:
        return 0.0
    # Median over tiles, not one global score: a moving subject (people
    # walking through a static scene) drags a global NCC down although most
    # of the frame lines up -- and the per-pixel sigma clip handles movers.
    # Misregistration, by contrast, lowers every textured tile.
    t = 48
    scores = []
    for y in range(0, a.shape[0] - t + 1, t):
        for x in range(0, a.shape[1] - t + 1, t):
            if not valid[y : y + t, x : x + t].all():
                continue
            av = a[y : y + t, x : x + t].ravel()
            bv = b[y : y + t, x : x + t].ravel()
            av = av - av.mean()
            bv = bv - bv.mean()
            ea, eb = float((av * av).sum()), float((bv * bv).sum())
            if ea < 1e-5 * av.size:  # flat tile: no structure to compare
                continue
            scores.append(float((av * bv).sum()) / (np.sqrt(ea * eb) + 1e-12))
    if len(scores) < 8:
        return 0.0
    return float(np.median(scores))


_MERGE_BOX = 5  # local averaging window for the agree-with-reference test
_MERGE_ERODE = 7


def _diff_and_level(ref_lum: np.ndarray, frm_lum: np.ndarray):
    import cv2

    k = (_MERGE_BOX, _MERGE_BOX)
    return cv2.blur(frm_lum - ref_lum, k), cv2.blur(ref_lum, k)


def _noise_table(samples_lvl: np.ndarray, samples_d: np.ndarray):
    """Noise of the box-averaged difference as a function of brightness.

    One table per frame for the WHOLE image (estimating it per band made
    the weights jump at band boundaries: visible seams). Most pixels of a
    burst are static, so a robust (MAD) spread within a brightness bin is
    that bin's noise; it grows with signal (shot noise).
    """
    samples_lvl = np.asarray(samples_lvl).ravel()
    samples_d = np.asarray(samples_d).ravel()
    if samples_lvl.size < 50:
        # No valid overlap with the reference (alignment pushed the frame
        # out, or it is tiny): a flat table; its merge weights are mostly 0
        # anyway because invalid pixels fall back to the reference.
        return np.array([0.0, 1.0]), np.array([1e-3, 1e-3])
    edges = np.quantile(samples_lvl, np.linspace(0.0, 1.0, 17))
    centers, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (samples_lvl >= lo) & (samples_lvl <= hi)
        if int(m.sum()) < 50:
            continue
        dv = samples_d[m]
        centers.append(float(np.median(samples_lvl[m])))
        sig.append(max(float(np.median(np.abs(dv - np.median(dv)))) * 1.4826, 1e-6))
    if not centers:
        return np.array([0.0, 1.0]), np.array([1e-3, 1e-3])
    return np.asarray(centers), np.maximum.accumulate(np.asarray(sig))


def _merge_weights(d: np.ndarray, lvl: np.ndarray, table, kappa: float) -> np.ndarray:
    """Per-pixel weight in [0,1]: how well a frame agrees with the reference.

    The box-averaged difference ``d`` (single-pixel noise does not decide)
    is scaled by the noise expected at that brightness; the result is eroded
    so rejection also covers the soft fringe around a moving edge, which
    otherwise leaves faint ghost outlines.
    """
    import cv2

    sigma = np.interp(lvl, table[0], table[1]).astype(np.float32)
    z = d / (kappa * sigma)
    wgt = np.exp(-(z * z)).astype(np.float32)
    return cv2.erode(wgt, np.ones((_MERGE_ERODE, _MERGE_ERODE), np.uint8))


def noise_stack(
    images: List[np.ndarray],
    *,
    align: bool = True,
    kappa: float = 2.0,
    remove_hot_pixels: bool = True,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    band_rows: int = 256,
    refine_flow: bool = True,
) -> NoiseStackResult:
    """Average aligned frames with dark-frame / hot-pixel handling.

    ``images``: scene-linear float RGB frames of the same size (first light
    frame is the alignment reference). ``progress_callback(pct, msg)`` may
    raise to cancel (the merge worker uses that for Cancel / timeout).
    """
    import cv2

    def prog(p, m):
        if progress_callback:
            progress_callback(int(p), m)

    imgs = [_as_rgb(np.asarray(im, dtype=np.float32)) for im in images if im is not None]
    if len(imgs) < 2:
        return NoiseStackResult(False, error_message="Need at least two frames to stack.")
    h, w = imgs[0].shape[:2]
    if any(im.shape != imgs[0].shape for im in imgs):
        return NoiseStackResult(False, error_message="Frames differ in size; stack frames from one camera/setting.")
    res = NoiseStackResult(False)

    dark_idx = detect_dark_frames(imgs)
    lights = [im for i, im in enumerate(imgs) if i not in dark_idx]
    if len(lights) < 2:
        return NoiseStackResult(False, error_message="Need at least two non-dark (light) frames.")
    prog(5, "Preparing frames")
    master = None
    hot = None
    if dark_idx:
        if len(dark_idx) == 1:
            master = imgs[dark_idx[0]]
        else:
            master = np.empty_like(lights[0])
            for r in range(0, h, band_rows):
                band = slice(r, r + band_rows)
                samples = np.stack([imgs[i][band] for i in dark_idx])
                np.median(samples, axis=0, out=master[band], overwrite_input=True)
                del samples
        res.dark_frames = len(dark_idx)
        res.notes.append(f"Subtracted a master dark from {len(dark_idx)} dark frame(s).")

    def corrected(im):
        # Never retain a second full burst of corrected float32 inputs.
        if master is not None:
            frame = im - master
            return np.maximum(frame, 0.0, out=frame)
        return _fix_hot_pixels(im, hot) if hot is not None else im

    ref = corrected(lights[0])
    scale = min(1.0, _ALIGN_EDGE / float(max(h, w)))
    homs: List[Optional[np.ndarray]] = [np.eye(3)] + [None] * (len(lights) - 1)
    if align and len(lights) > 2:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        n_w = min(4, max(1, (os.cpu_count() or 2) // 2), len(lights) - 1)
        prev_cv = cv2.getNumThreads()
        cv2.setNumThreads(max(1, prev_cv // n_w))
        try:
            with ThreadPoolExecutor(max_workers=n_w, thread_name_prefix="nstack-hom") as ex:
                futs = {
                    ex.submit(estimate_homography, ref, corrected(im), scale): i
                    for i, im in enumerate(lights[1:], start=1)
                }
                done_c = 0
                for fut in as_completed(futs):
                    idx_h = futs[fut]
                    homs[idx_h] = fut.result()
                    done_c += 1
                    prog(8 + 30 * done_c / len(lights), f"Aligning frame {done_c + 1}/{len(lights)}")
        finally:
            cv2.setNumThreads(prev_cv)
    else:
        for i, im in enumerate(lights[1:], start=1):
            prog(8 + 30 * i / len(lights), f"Aligning frame {i + 1}/{len(lights)}")
            homs[i] = estimate_homography(ref, corrected(im), scale) if align else np.eye(3)

    # Hot pixels: only separable from real detail when the scene moved on
    # the sensor between frames (handheld). Dark frames cover the tripod case.
    shifts = [
        float(np.hypot(*H[:2, 2])) for H in homs[1:] if H is not None and _burst_compatible(H, w, h)
    ]
    moved = bool(shifts) and float(np.median(shifts)) >= 2.0
    if remove_hot_pixels and len(lights) >= 3 and moved and not dark_idx:
        hot = hot_pixel_map(lights)
        res.hot_pixels = int(hot.sum())
        if res.hot_pixels:
            ref = corrected(lights[0])
            res.notes.append(f"Repaired {res.hot_pixels} hot pixel(s).")
        else:
            hot = None
    elif remove_hot_pixels and not dark_idx and not moved:
        res.notes.append(
            "Frames did not move on the sensor (tripod), so hot pixels could "
            "not be told from detail -- add lens-cap dark frames to remove them."
        )

    # The reference already seeds every band in float32.
    # For large bursts (e.g. 8+ x 45 MP), spool aligned float16 frames to
    # band-readable memory-mapped temp files so peak RSS stays bounded on
    # 8-16 GB machines, with guaranteed cleanup on cancel/error.
    threshold = spool_threshold_bytes()
    est_aligned_bytes = max(0, len(lights) - 1) * h * w * 3 * 2
    spool = None
    aligned = []
    try:
        if 0 <= threshold < est_aligned_bytes:
            spool = FrameSpool(est_aligned_bytes)

        def _warp_and_refine(i: int, im: np.ndarray):
            H = homs[i]
            if not _burst_compatible(H, w, h):
                return i, None
            warped = cv2.warpPerspective(
                corrected(im), H, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan
            )
            if _aligned_similarity(ref, warped, scale) < _MIN_ALIGNED_NCC:
                del warped
                return i, None
            if align and refine_flow:
                warped = _refine_with_flow(ref, warped)
            if spool is not None:
                res_frame = spool.store(
                    warped,
                    np.float16,
                    check_cancel=lambda _i=i: prog(
                        40 + 30 * _i / len(lights),
                        f"Spooling frame {_i + 1}/{len(lights)}",
                    ),
                )
            else:
                res_frame = warped.astype(np.float16)
            del warped
            return i, res_frame

        # Bound warp/flow concurrency to 2-3 workers to keep peak RSS safe on 33-45 MP bursts.
        warp_workers = min(3, max(1, (os.cpu_count() or 2) // 2), len(lights) - 1)
        if warp_workers > 1 and spool is None:
            from concurrent.futures import ThreadPoolExecutor, as_completed

            prev_cv = cv2.getNumThreads()
            cv2.setNumThreads(max(1, prev_cv // warp_workers))
            results_by_idx: dict[int, Optional[np.ndarray]] = {}
            try:
                with ThreadPoolExecutor(max_workers=warp_workers, thread_name_prefix="nstack-warp") as ex:
                    futs = {
                        ex.submit(_warp_and_refine, i, im): i
                        for i, im in enumerate(lights[1:], start=1)
                    }
                    done_w = 0
                    for fut in as_completed(futs):
                        idx_w, out_f = fut.result()
                        results_by_idx[idx_w] = out_f
                        done_w += 1
                        prog(40 + 30 * done_w / len(lights), f"Warping frame {done_w + 1}/{len(lights)}")
            finally:
                cv2.setNumThreads(prev_cv)
            for i in range(1, len(lights)):
                out_f = results_by_idx.get(i)
                if out_f is None:
                    res.rejected.append(i)
                else:
                    aligned.append(out_f)
        else:
            for i, im in enumerate(lights[1:], start=1):
                prog(40 + 30 * i / len(lights), f"Warping frame {i + 1}/{len(lights)}")
                _, out_f = _warp_and_refine(i, im)
                if out_f is None:
                    res.rejected.append(i)
                else:
                    aligned.append(out_f)
        master = hot = None
        if res.rejected:
            res.notes.append(
                f"{len(res.rejected)} frame(s) differed too much from the first "
                "(reframed, zoomed or moving subject) and were left out."
            )
        if not aligned:
            res.error_message = (
                "These photos are not a stackable burst: the framing or subject "
                "changes between frames. Use a burst of the same still scene "
                "(tripod or steady hands, same zoom and exposure)."
            )
            return res

        # Reference-based robust merge, in row bands with a margin for the
        # box filter + erosion. Pass 1 samples each frame's difference to build
        # one global noise table per frame; pass 2 merges.
        from rawviewer_core_bridge import rust_stack_accumulate

        n = 1 + len(aligned)
        out = np.empty((h, w, 3), np.float32)
        margin = _MERGE_BOX + _MERGE_ERODE
        ref_lum_full = _lum(ref).astype(np.float32, copy=False)

        def frame_band(a, a0, a1):
            f = np.asarray(a[a0:a1], dtype=np.float32)
            invalid = np.isnan(f[..., 0])
            invalid |= np.isnan(f[..., 1])
            invalid |= np.isnan(f[..., 2])
            if invalid.any():
                np.copyto(f, ref[a0:a1], where=invalid[..., None])
            return f, ~invalid

        tables = []
        for j, a in enumerate(aligned, start=1):
            prog(70 + 8 * j / n, "Measuring noise")
            sl, sd = [], []
            for r0 in range(0, h, band_rows * 4):
                r1 = min(h, r0 + band_rows)
                f, valid = frame_band(a, r0, r1)
                d, lvl = _diff_and_level(ref_lum_full[r0:r1], _lum(f))
                sel = valid[::5, ::5]
                sl.append(lvl[::5, ::5][sel])
                sd.append(d[::5, ::5][sel])
            tables.append(_noise_table(np.concatenate(sl), np.concatenate(sd)))

        total_w = 0.0
        for r0 in range(0, h, band_rows):
            r1 = min(h, r0 + band_rows)
            a0, a1 = max(0, r0 - margin), min(h, r1 + margin)
            prog(78 + 20 * r0 / h, "Merging frames")
            ref_l = ref_lum_full[a0:a1]
            acc = ref[a0:a1].copy()
            wsum = np.ones(ref_l.shape, np.float32)
            for a, table in zip(aligned, tables):
                f, valid = frame_band(a, a0, a1)
                d, lvl = _diff_and_level(ref_l, _lum(f))
                wgt = _merge_weights(d, lvl, table, kappa)
                wgt *= valid
                if not rust_stack_accumulate(acc, wsum, f, wgt):
                    acc += f * wgt[..., None]
                    wsum += wgt
            o0 = r0 - a0
            core = slice(o0, o0 + r1 - r0)
            np.divide(acc[core], wsum[core, :, None], out=out[r0:r1])
            total_w += float(wsum[core].sum())
        res.mean_frames = round(total_w / float(h * w), 2)
        res.success = True
        res.image = out
        res.frames_used = n
        res.notes.insert(
            0,
            f"Merged {n} frames (static areas: noise up to ~{np.sqrt(n):.1f}x lower; "
            "moving subjects keep the first frame).",
        )
        prog(99, "Finishing")
        return res
    except OSError as exc:
        return NoiseStackResult(False, error_message=f"Noise stack temporary storage failed: {exc}")
    finally:
        aligned.clear()
        if spool is not None:
            spool.close()
