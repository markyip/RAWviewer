"""Fujifilm X-Trans RAF compatibility, one file per sensor generation.

Samples: raw.pixls.us (CC0), X-Pro1 / X-T1 / X-T2 / X-T4 / X-H2S / X-T5 /
X100VI, i.e. X-Trans I to V (HR and stacked HS), uncompressed, lossless and
lossy compressed. Folder: RAWVIEWER_XTRANS_SAMPLES (default
/Volumes/Development/Development/XTrans_Sample, one sub-folder per body).
Skipped when absent.

Checks per body:
- LibRaw sees a 6x6 X-Trans CFA and the app decodes an edit base.
- The camera JPEG comes from the lock-free RAF header reader (not the
  LibRaw fallback under _rawpy_global_lock) and is oriented like LibRaw's.
- Entering Adjust does not change the picture (view vs neutral p95 dE < 6).
- Camera Match brings the render to the camera JPEG's brightness (L ratio
  0.85-1.15; uncorrected renders sit at 0.4-0.7).
"""

import glob
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "test"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "0"

SAMPLES = os.environ.get("RAWVIEWER_XTRANS_SAMPLES", "/Volumes/Development/Development/XTrans_Sample")
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    bodies = sorted(d for d in glob.glob(os.path.join(SAMPLES, "*")) if os.path.isdir(d))
    if not bodies:
        print(f"SKIP  no X-Trans samples at {SAMPLES}")
        return 0
    import tempfile

    os.environ["HOME"] = tempfile.mkdtemp()  # Camera Match disk cache stays out of ~
    import numpy as np
    import rawpy

    import camera_match as CM
    import enhanced_raw_processor as E
    import raw_color_render_audit as A
    from common_image_loader import load_raw_preview_array
    from raw_adjustments import AS_SHOT_TEMP_KEY, DEFAULT_ADJUSTMENTS, read_as_shot_temperature
    from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint8
    from unified_image_processor import UnifiedImageProcessor

    proc = UnifiedImageProcessor()
    for d in bodies:
        files = sorted(glob.glob(os.path.join(d, "*.[rR][aA][fF]")))
        if not files:
            continue
        f = files[0]
        body = os.path.basename(d)
        with rawpy.imread(f) as raw:
            pat = raw.raw_pattern
        check(f"{body}: 6x6 X-Trans CFA", pat is not None and pat.shape == (6, 6))

        scan = E._extract_raf_embedded_jpeg(f, 1024)
        check(f"{body}: camera JPEG via RAF header (lock-free)", scan is not None and scan.ndim == 3)
        with E.rawpy_imread_warm(f) as raw:
            lib = E.ThumbnailExtractor()._extract_from_raw_obj(raw, f, 1024)
        final = load_raw_preview_array(f, max_size=1024)
        if lib is not None and final is not None:
            same_orient = (final.shape[0] > final.shape[1]) == (lib.shape[0] > lib.shape[1])
            check(f"{body}: preview orientation matches LibRaw's", same_orient, f"{final.shape} vs {lib.shape}")

        r = A.audit(f)
        check(f"{body}: entering Adjust keeps the picture", "error" not in r and r["dE_p95"] < 6.0,
              f"p95 dE {r.get('dE_p95', float('nan')):.1f}")

        base = proc.decode_raw_edit_base(f)
        adj = dict(DEFAULT_ADJUSTMENTS)
        k = read_as_shot_temperature(f)
        adj[AS_SHOT_TEMP_KEY] = k
        adj["Temperature"] = k
        CM.ensure_curve(f, base)
        on = render_adjust_preview_uint8(base, CM.with_camera_match({**adj, "CameraMatch": 1.0}, f), PreviewStageCache())
        cam = A._to_rgb_u8(scan)
        on = A._orient_match(cam, on)
        lc, ln = A._lab(cam), A._lab(on)
        ratio = float((ln[..., 0].mean() + 1) / (lc[..., 0].mean() + 1))
        check(f"{body}: Camera Match matches camera brightness", 0.85 <= ratio <= 1.15, f"L ratio {ratio:.2f}")

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
