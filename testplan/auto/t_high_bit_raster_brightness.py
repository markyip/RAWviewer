#!/usr/bin/env python3
"""A 16-bit picture opens in Adjust, exports and merges at its own brightness.

Its display curve used to stay on while the pipeline took the values as
linear light, so the curve was applied twice and the photo came out washed
out. 8-bit files were always right; both depths must now agree.
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2
import numpy as np

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    os.environ["HOME"] = tempfile.mkdtemp()
    from raw_adjustments import apply_adjustments_to_linear_uint16, apply_adjustments_to_rgb
    from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint8
    from raw_stitching import to_display_referred
    from unified_image_processor import UnifiedImageProcessor

    proc = UnifiedImageProcessor()
    ramp = np.linspace(0, 65535, 65536).astype(np.uint16).reshape(256, 256)
    photo = np.dstack([ramp, ramp[::-1], ramp.T])
    with tempfile.TemporaryDirectory() as d:
        bases = {}
        for ext in ("tif", "png"):
            path = os.path.join(d, f"deep.{ext}")
            cv2.imwrite(path, photo[..., ::-1])
            bases[ext] = proc.decode_raw_edit_base(path, use_full_resolution=True)
        eight = os.path.join(d, "eight.png")
        cv2.imwrite(eight, (photo >> 8).astype(np.uint8)[..., ::-1])
        base8 = proc.decode_raw_edit_base(eight, use_full_resolution=True)
        want8 = (photo >> 8).astype(int)

        for ext, base in bases.items():
            shown = render_adjust_preview_uint8(base, {}, PreviewStageCache()).astype(int)
            check(f"{ext}: Adjust shows the file", np.abs(shown - want8).max() <= 1, np.abs(shown - want8).max())
            deep = render_adjust_preview_uint8(base, {}, PreviewStageCache(), output_bps=16).astype(int)
            check(f"{ext}: 16-bit preview too", np.abs(deep - photo).max() <= 4, np.abs(deep - photo).max())
            thumb = apply_adjustments_to_rgb(base, {}).astype(int)
            check(f"{ext}: gallery render too", np.abs(thumb - want8).max() <= 1, np.abs(thumb - want8).max())
            out = apply_adjustments_to_linear_uint16(base, {}).astype(int)
            check(f"{ext}: 16-bit export returns the file", np.abs(out - photo).max() <= 4, np.abs(out - photo).max())
            merged = to_display_referred(base).astype(int)
            check(f"{ext}: merges see the file", np.abs(merged - photo).max() <= 4, np.abs(merged - photo).max())
            check(f"{ext}: every level survives", len(np.unique(base[..., 0])) == 65536, len(np.unique(base[..., 0])))
            check(f"{ext}: black and white are exact", base.min() == 0.0 and base.max() == 1.0)

        adj = {"Exposure2012": 0.7, "Contrast2012": 20.0, "Saturation": 15.0}
        a = render_adjust_preview_uint8(bases["tif"], adj, PreviewStageCache()).astype(int)
        b = render_adjust_preview_uint8(base8, adj, PreviewStageCache()).astype(int)
        check("the same edit looks the same at either depth", np.abs(a - b).mean() < 1.5, round(np.abs(a - b).mean(), 2))

        path = os.path.join(d, "float.tif")
        cv2.imwrite(path, np.full((64, 64, 3), 0.25, np.float32))
        flt = proc.decode_raw_edit_base(path, use_full_resolution=True)
        check("a float TIFF is linear already", flt is not None and abs(float(flt.mean()) - 0.25) < 1e-6)

        try:
            import pillow_heif
        except Exception:
            print("SKIP  pillow-heif not installed")
        else:
            soft = cv2.resize(photo, (512, 512))
            path = os.path.join(d, "deep.heic")
            pillow_heif.encode("RGB;16", (512, 512), soft.tobytes(), path, quality=95)
            base = proc.decode_raw_edit_base(path, use_full_resolution=True)
            check("deep HEIC stays deep", base is not None and base.dtype == np.float32)
            shown = render_adjust_preview_uint8(base, {}, PreviewStageCache()).astype(int)
            off = abs(float(shown.mean() - (soft >> 8).mean()))
            check("deep HEIC opens at its brightness", off < 1.5, round(off, 2))
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
