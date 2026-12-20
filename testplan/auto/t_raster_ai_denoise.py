"""AI denoise for non-RAW files (JPEG, HEIC), as Lightroom 16.1 offers.

* HEIC/HEIF opens in Adjust at all (OpenCV cannot read it; it used to fall
  through to LibRaw and fail), upright, at the brightness of the same photo
  as JPEG.
* Export -> AI Denoise on a JPEG and a HEIC runs the denoiser on a [0, 1]
  buffer and writes a file at the source brightness.

A stand-in denoiser replaces SCUNet (the model is an optional download); the
test covers decoding, plumbing and brightness, not denoise quality.
Synthetic photo, HEIC made with pillow-heif: no sample folders needed.
"""

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "0"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    os.environ["HOME"] = tempfile.mkdtemp()
    import cv2
    import numpy as np
    from PIL import Image

    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        print("SKIP  pillow-heif not installed")
        return 0

    import onnx_scunet as O

    seen = []

    class _Stub:
        def __init__(self, _p):
            pass

        def process(self, img, **_k):
            seen.append((float(img.min()), float(img.max())))
            return cv2.GaussianBlur(img, (0, 0), 1.2)

    O.SCUNetONNX = _Stub
    O.is_valid_onnx_model_file = lambda _p: True

    from raw_adjustments import DEFAULT_ADJUSTMENTS
    from raw_edit_pipeline import PreviewStageCache, export_adjusted_image, render_adjust_preview_uint8
    from unified_image_processor import UnifiedImageProcessor

    tmp = tempfile.mkdtemp(prefix="rv_raster_")
    rng = np.random.default_rng(2)
    small = (rng.random((12, 18, 3)) * 200 + 25).astype(np.uint8)
    photo = cv2.resize(small, (1200, 800), interpolation=cv2.INTER_CUBIC)
    photo = np.clip(photo.astype(np.int16) + rng.normal(0, 10, photo.shape), 0, 255).astype(np.uint8)
    jpg = os.path.join(tmp, "p.jpg")
    heic = os.path.join(tmp, "p.heic")
    Image.fromarray(photo).save(jpg, quality=95)
    Image.fromarray(photo).save(heic, quality=95)

    proc = UnifiedImageProcessor()
    bj = proc.decode_raw_edit_base(jpg, use_full_resolution=True)
    bh = proc.decode_raw_edit_base(heic, use_full_resolution=True)
    check("JPEG edit base decodes", bj is not None)
    check("HEIC edit base decodes", bh is not None, "" if bh is None else f"{bh.dtype} {bh.shape}")
    if bj is None or bh is None:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    check("HEIC upright, same size as JPEG", bh.shape[:2] == bj.shape[:2], f"{bh.shape} vs {bj.shape}")
    rj = render_adjust_preview_uint8(bj, dict(DEFAULT_ADJUSTMENTS), PreviewStageCache()).astype(float)
    rh = render_adjust_preview_uint8(bh, dict(DEFAULT_ADJUSTMENTS), PreviewStageCache()).astype(float)
    check("HEIC opens in Adjust at the JPEG's brightness", abs(rh.mean() - rj.mean()) < 1.5, f"{rh.mean():.1f} vs {rj.mean():.1f}")
    check("Adjust shows a JPEG unchanged", abs(rj.mean() - photo.mean()) < 1.0, f"{rj.mean():.1f} vs {photo.mean():.1f}")

    for name, src, base in (("JPEG", jpg, bj), ("HEIC", heic, bh)):
        seen.clear()
        out = os.path.join(tmp, f"out_{name}.jpg")
        export_adjusted_image(
            "jpeg", output_path=out, rgb_linear=base, adj=dict(DEFAULT_ADJUSTMENTS),
            use_ai_denoise=True, source_path=src,
        )
        o = cv2.imread(out)
        check(f"{name}: AI denoise ran on a [0, 1] buffer", bool(seen) and seen[0][0] >= 0 and seen[0][1] <= 1.0 + 1e-6, str(seen))
        check(f"{name}: denoised export keeps brightness", o is not None and abs(float(o.mean()) - float(photo.mean())) < 2.5,
              "" if o is None else f"{o.mean():.1f} vs {photo.mean():.1f}")
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
