"""RAW colour rendering audit: view vs Adjust (before/after editing), per camera.

For each sample RAW this compares, at a common ~768 px long edge:

  view     -- RAW-mode viewer render (LibRaw display decode)
  neutral  -- the Adjust panel's render of the linear edit base with default
              sliders (decode_raw_edit_base + render_adjust_preview_uint8):
              entering Adjust must not change the picture
  camera   -- the camera's own embedded JPEG: what Preview mode (the default)
              shows before Adjust opens. Picture styles differ, but a big
              brightness gap is a visible jump when editing starts.
  edited   -- neutral + Exposure +0.7: a linear exposure change must not
              rotate hue (measured on chroma-rich, unclipped pixels)

Reported per file: dE76 median / p95 view->neutral (unclipped pixels), mean Lab cast vs camera
(da, db), luminance ratio vs camera, and hue drift (deg) under exposure.

Usage:
    PYTHONPATH=src pixi run python scripts/test/raw_color_render_audit.py FILE...
Exit status 1 if any file fails the view==neutral or hue-drift thresholds.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_SIDECAR_ADJUSTMENTS", "0")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

EDGE = 768
VIEW_NEUTRAL_P95_MAX = 6.0  # dE76: entering Adjust must look the same
HUE_DRIFT_MAX_DEG = 4.0


def _to_rgb_u8(img) -> np.ndarray | None:
    if img is None:
        return None
    if not isinstance(img, np.ndarray):
        from PyQt6.QtGui import QImage, QPixmap

        if isinstance(img, QPixmap):
            img = img.toImage()
        if isinstance(img, QImage):
            q = img.convertToFormat(QImage.Format.Format_RGB888)
            w, h, bpl = q.width(), q.height(), q.bytesPerLine()
            ptr = q.constBits()
            ptr.setsize(h * bpl)
            img = np.frombuffer(ptr, np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()
        else:
            return None
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    a = a[..., :3]
    if a.dtype == np.uint16:
        a = (a.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = np.clip(a.astype(np.float32) * (255.0 if a.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    return a


def _fit(a: np.ndarray, shape_hw: tuple[int, int] | None = None) -> np.ndarray:
    if shape_hw is None:
        h, w = a.shape[:2]
        s = EDGE / max(h, w)
        shape_hw = (max(1, round(h * s)), max(1, round(w * s)))
    return cv2.resize(a, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_AREA)


def _lab(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(a.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _orient_match(ref: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Rotate ``cand`` (0/90/180/270) to best match ``ref``'s aspect + content."""
    best, best_err = None, None
    for k in range(4):
        c = np.rot90(cand, k)
        if (c.shape[0] >= c.shape[1]) != (ref.shape[0] >= ref.shape[1]):
            continue
        c = _fit(c, ref.shape[:2])
        err = float(np.mean(np.abs(c.astype(np.int16) - ref.astype(np.int16))))
        if best_err is None or err < best_err:
            best, best_err = c, err
    return best if best is not None else _fit(cand, ref.shape[:2])


def _model(path: str) -> str:
    # The app's metadata reader (pyexiv2 when present): plain exifread cannot
    # parse RAF containers, which left the model column blank for Fujifilm.
    try:
        import metadata_backend

        t = metadata_backend.process_file_from_path(path, details=False) or {}
        return str(t.get("Image Model", "?")).strip() or "?"
    except Exception:
        return "?"


def audit(path: str) -> dict:
    from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint8
    from unified_image_processor import UnifiedImageProcessor
    from enhanced_raw_processor import extract_embedded_jpeg_by_scan

    proc = UnifiedImageProcessor()
    row: dict = {"file": os.path.basename(path), "model": _model(path)}
    t0 = time.perf_counter()
    # RAW-mode view: the LibRaw display decode (EnhancedRAWProcessor params,
    # half size for speed). Preview mode instead shows the camera's embedded
    # JPEG, compared separately below as "camera".
    import rawpy
    from enhanced_raw_processor import OptimizedRAWProcessor

    params = OptimizedRAWProcessor().get_optimized_processing_params(path, None)
    params["half_size"] = True
    with rawpy.imread(path) as raw:
        view = raw.postprocess(**params)
    base = proc.decode_raw_edit_base(path)
    row["base"] = "none" if base is None else f"{base.dtype}"
    row["sec"] = time.perf_counter() - t0
    if view is None or base is None:
        row["error"] = "view" if view is None else "edit base"
        return row
    # What the Adjust panel opens with on a file that has no XMP: defaults,
    # As Shot white balance (+ any calibrated camera profile shift).
    from raw_adjustments import AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS, read_as_shot_temperature

    neutral_adj = dict(DEFAULT_ADJUSTMENTS)
    as_shot = read_as_shot_temperature(path)
    neutral_adj[AS_SHOT_TEMP_KEY] = as_shot
    neutral_adj["Temperature"] = as_shot
    neutral = render_adjust_preview_uint8(base, neutral_adj, PreviewStageCache())
    edited = render_adjust_preview_uint8(base, {**neutral_adj, "Exposure2012": 0.7}, PreviewStageCache())
    row["as_shot_K"] = as_shot
    view = _fit(view)
    neutral = _orient_match(view, neutral)
    edited = _orient_match(view, edited)

    lv, ln, le = _lab(view), _lab(neutral), _lab(edited)
    de = np.linalg.norm(lv - ln, axis=2)
    # Blown highlights legitimately differ: the viewer clips per channel,
    # Adjust reconstructs (Highlights headroom). Compare unclipped pixels.
    unclipped = view.max(axis=2) < 250
    row["clipped"] = float(1.0 - unclipped.mean())
    if unclipped.sum() > 1000:
        de = de[unclipped]
    row["dE_med"] = float(np.median(de))
    row["L_view"] = float((np.mean(ln[..., 0]) + 1) / (np.mean(lv[..., 0]) + 1))
    row["dE_p95"] = float(np.percentile(de, 95))

    # Hue drift under +0.7 EV on chroma-rich pixels unclipped in both renders.
    cn = np.hypot(ln[..., 1], ln[..., 2])
    ok = (cn > 12) & (neutral.max(axis=2) < 235) & (edited.max(axis=2) < 250) & (ln[..., 0] > 8)
    if ok.sum() > 200:
        hn = np.degrees(np.arctan2(ln[..., 2], ln[..., 1]))[ok]
        he = np.degrees(np.arctan2(le[..., 2], le[..., 1]))[ok]
        d = (he - hn + 180.0) % 360.0 - 180.0
        row["hue_drift"] = float(np.median(np.abs(d)))
    else:
        row["hue_drift"] = float("nan")

    cam = extract_embedded_jpeg_by_scan(path, 2048)
    cam = _to_rgb_u8(cam) if cam is not None else None
    if cam is not None:
        cam = _orient_match(view, cam)
        lc = _lab(cam)
        row["cast_da"] = float(np.mean(ln[..., 1] - lc[..., 1]))
        row["cast_db"] = float(np.mean(ln[..., 2] - lc[..., 2]))
        row["L_ratio"] = float((np.mean(ln[..., 0]) + 1) / (np.mean(lc[..., 0]) + 1))
        row["dE_cam_med"] = float(np.median(np.linalg.norm(ln - lc, axis=2)))
    row["fail"] = bool(
        row["dE_p95"] > VIEW_NEUTRAL_P95_MAX
        or (row["hue_drift"] == row["hue_drift"] and row["hue_drift"] > HUE_DRIFT_MAX_DEG)
    )
    return row


def main(argv: list[str]) -> int:
    import rawpy

    mode = "RAW" if os.environ.get("RAWVIEWER_LIBRAW_CONSISTENT_PREVIEW", "0") not in ("0", "", "false", "no", "off") else "Preview (embedded JPEG)"
    print(f"LibRaw {'.'.join(map(str, rawpy.libraw_version))}  rawpy {rawpy.__version__}  viewer mode: {mode}")
    hdr = f"{'model':<20}{'file':<16}{'dE med/p95':>12}{'hue':>6}{'da':>6}{'db':>6}{'L':>6}{'dEcam':>7}{'L/view':>7}  note"
    print(hdr)
    bad = 0
    for p in argv:
        try:
            r = audit(p)
        except Exception as exc:  # report, keep going
            r = {"file": os.path.basename(p), "model": _model(p), "error": f"{type(exc).__name__}: {exc}"}
        if "error" in r:
            bad += 1
            print(f"{r['model'][:19]:<20}{r['file'][:15]:<16}  ERROR {r['error']}")
            continue
        bad += int(r["fail"])
        print(
            f"{r['model'][:19]:<20}{r['file'][:15]:<16}"
            f"{r['dE_med']:>5.1f}/{r['dE_p95']:<6.1f}{r['hue_drift']:>6.1f}"
            f"{r.get('cast_da', float('nan')):>6.1f}{r.get('cast_db', float('nan')):>6.1f}"
            f"{r.get('L_ratio', float('nan')):>6.2f}{r.get('dE_cam_med', float('nan')):>7.1f}{r['L_view']:>7.2f}"
            f"  {'FAIL' if r['fail'] else 'ok'}"
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
