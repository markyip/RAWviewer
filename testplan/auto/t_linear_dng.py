"""Linear DNG output (noise stack "Save as linear DNG").

1. Writer/reader round trip on synthetic scene-linear data with highlight
   headroom: values come back exactly (1/65535), DNG colour tags are the ones
   for linear sRGB/D65 (ColorMatrix1, D65, AsShotNeutral 1,1,1), the
   BaselineExposure carries the headroom, and LibRaw opens it as 3-colour
   linear data.
2. Browse and Adjust in RAWviewer show the DNG at the brightness of the data
   it was written from (LibRaw alone would rescale it and ignore
   BaselineExposure).
3. The real merge worker, Noise Reduction Stack on three X-T4 RAFs with
   save_dng=True, writes NoiseStack_*.dng whose edit base matches the source
   brightness. Skipped without the X-Trans samples.
"""

import glob
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "0"
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    os.environ["HOME"] = tempfile.mkdtemp()  # caches stay out of ~
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication(sys.argv)
    import rawpy
    import tifffile

    import linear_dng as LD

    tmp = tempfile.mkdtemp(prefix="rv_dng_")
    # 1. round trip
    rng = np.random.default_rng(1)
    img = (rng.random((300, 400, 3)) ** 2.2).astype(np.float32) * 0.9
    img[10:40, 10:40] = 2.6  # reconstructed highlights above 1.0
    p = os.path.join(tmp, "rt.dng")
    LD.write_linear_dng(p, img)
    back = LD.read_rawviewer_linear_dng(p)
    err = float(np.abs(back - img).max()) if back is not None else 9.0
    check("round trip exact incl. headroom", float((np.abs(back - img) / (img + 1e-3)).max()) < 1e-3, f"max err {err:.2e}")
    with tifffile.TiffFile(p) as tf:
        t = tf.pages[0].tags
        photometric = int(tf.pages[0].pages[0].tags[262].value)
        check("preview first, photo in a SubIFD", int(t[254].value) == 1 and tf.pages[0].pages[0].shape == img.shape)
        cm = t[50721].value
        illum = t[50778].value
        neutral = t[50728].value
        be = t[50730].value
    check("PhotometricInterpretation = LinearRaw", photometric == 34892, str(photometric))
    m = np.array([cm[i] / cm[i + 1] for i in range(0, 18, 2)]).reshape(3, 3)
    check("ColorMatrix1 = XYZ(D65)->linear sRGB", np.allclose(m, LD.XYZ_TO_SRGB_D65, atol=2e-4))
    check("CalibrationIlluminant1 = D65", int(illum) == 21, str(illum))
    check("AsShotNeutral = 1,1,1", tuple(neutral) == (1, 1, 1, 1, 1, 1), str(neutral))
    check("BaselineExposure = 2 stops of headroom", abs(be[0] / be[1] - 2.0) < 1e-6, str(be))
    from enhanced_raw_processor import EXIFExtractor

    for name, options in (("rt2.dng", {}), ("size.dng", {})):
        big = np.zeros((1500, 2400, 3), np.float32) + 0.2
        q = os.path.join(tmp, name)
        LD.write_linear_dng(q, big, **options)
        if name == "size.dng":  # as other programs write it: only the preview's size up front
            data = open(q, "rb").read()
            at = data.index(b"\x02\x00\x02\xa0")
            open(q, "wb").write(data[:at] + data[at:at + 26].replace(b"\xa0", b"\xa3") + data[at + 26:])
        found = EXIFExtractor().extract_exif_data(q) or {}
        check(f"size is the photo's, not the preview's ({name})", (found.get("original_width"), found.get("original_height")) == (2400, 1500), str(found.get("original_width")))
    old = os.path.join(tmp, "old.dng")
    tifffile.imwrite(old, np.clip(img / 4 * 65535 + 0.5, 0, 65535).astype(np.uint16), photometric=34892, planarconfig="contig", metadata=None,
                     extratags=[(50706, "B", 4, (1, 4, 0, 0), True), (50708, "s", 0, "RAWviewer Linear sRGB (x)", True), (50730, "2i", 1, (2, 1), True)])
    back = LD.read_rawviewer_linear_dng(old)
    check("DNG from an earlier version still opens", back is not None and float(np.abs(back - img).max()) < 1e-4, "nothing read" if back is None else f"{np.abs(back - img).max():.2e}")
    wide = np.geomspace(1e-5, 60.0, 600 * 520, dtype=np.float32).reshape(520, 600, 1).repeat(3, axis=2)
    LD.write_linear_dng(p + "w.dng", wide)
    back = LD.read_rawviewer_linear_dng(p + "w.dng")
    check("deep shadows and 60x highlights both survive", float(np.max(np.abs(back - wide) / (wide + 4e-3))) < 1e-3)
    for h, w in ((300, 2000), (513, 511), (33, 47)):
        q = os.path.join(tmp, f"size{h}.dng")
        some = (rng.random((h, w, 3)) * 0.9).astype(np.float32)
        LD.write_linear_dng(q, some)
        with rawpy.imread(q) as r:
            out = r.postprocess(gamma=(1, 1), no_auto_bright=True, adjust_maximum_thr=0, output_bps=16, use_camera_wb=True)
        check(f"LibRaw reads {w} x {h} the same", out.shape == some.shape and float(np.abs(out / 65535 - some).max()) < 1e-3)
    with rawpy.imread(p) as r:
        check("LibRaw opens it as 3-colour linear data", r.num_colors == 3 and r.raw_image.ndim == 3)

    # 2. browse / Adjust brightness in RAWviewer
    from enhanced_raw_processor import OptimizedRAWProcessor
    from unified_image_processor import UnifiedImageProcessor

    base = UnifiedImageProcessor().decode_raw_edit_base(p, use_full_resolution=True)
    check("Adjust edit base = written data", base is not None and abs(float(base.mean()) / float(img.mean()) - 1) < 1e-3)
    prm = OptimizedRAWProcessor().get_optimized_processing_params(p, None)
    check("browse decode honours BaselineExposure", prm.get("bright") == 4.0 and prm.get("adjust_maximum_thr") == 0.0, str({k: prm.get(k) for k in ("bright", "adjust_maximum_thr")}))

    # 3. merge worker -> NoiseStack_*.dng
    raws = sorted(glob.glob("/Volumes/Development/Development/XTrans_Sample/X-T4/*.RAF"))
    if len(raws) < 3:
        print("SKIP  merge worker (X-T4 samples absent)")
    else:
        import main as M

        M.np = np
        dialogs = []

        class _Dialog:
            """Stands in for the app's own pop-up: records the text, shows nothing."""

            def __init__(self, parent=None, title="", message="", informative_text=""):
                dialogs.append(f"{message}: {informative_text}")

            def exec(self):
                return 1

        M.CustomWarningDialog = _Dialog

        class _Bar:
            def showMessage(self, *_a):  # noqa: N802
                pass

        class Win(QWidget):
            _start_hdr_panorama_worker = M.RAWImageViewer._start_hdr_panorama_worker
            _free_memory_for_merge = M.RAWImageViewer._free_memory_for_merge
            _on_stitch_progress = M.RAWImageViewer._on_stitch_progress
            _on_stitch_finished = M.RAWImageViewer._on_stitch_finished

            def __init__(self):
                super().__init__()
                self.status_bar = _Bar()
                self.registered = []

            def register_new_file(self, p, select=True):
                self.registered.append(p)
                return True

            def _show_created_file(self, p):
                pass

            def _update_gallery_view(self):
                pass

        work = os.path.join(tmp, "stack")
        os.makedirs(work)
        srcs = []
        for r in raws[:3]:
            dst = os.path.join(work, os.path.basename(r))
            os.symlink(r, dst)
            srcs.append(dst)
        w = Win()
        w._start_hdr_panorama_worker("noise_stack", srcs, True, {}, save_dng=True)
        end = time.time() + 600
        while time.time() < end and w._stitch_in_progress:
            app.processEvents()
            time.sleep(0.05)
        out = w.registered[0] if w.registered else ""
        check("noise stack saved as .dng", out.endswith(".dng"), f"{out} {dialogs}")
        if out.endswith(".dng"):
            proc = UnifiedImageProcessor()
            a = proc.decode_raw_edit_base(srcs[0])
            b = proc.decode_raw_edit_base(out)
            ratio = float(b.mean()) / float(a.mean())
            check("stacked DNG opens at the source brightness", abs(ratio - 1.0) < 0.05, f"mean ratio {ratio:.3f}")
            check("no partial file left", not glob.glob(os.path.join(work, "*.partial*")))
    # 4. Export -> AI Denoise -> Linear DNG (stand-in model: the real SCUNet
    #    download is optional; this covers the plumbing, scaling and output).
    rafs = sorted(glob.glob("/Volumes/Development/Development/XTrans_Sample/X-T1/*.RAF"))
    if not rafs:
        print("SKIP  denoise -> DNG export (X-T1 sample absent)")
    else:
        import cv2

        import main as M
        import onnx_scunet as O

        M.np = np
        seen = []

        class _StubSCUNet:
            def __init__(self, _p):
                pass

            def process(self, img, **_k):
                seen.append(float(img.max()))
                return cv2.GaussianBlur(img, (0, 0), 1.5)

        O.SCUNetONNX = _StubSCUNet
        O.is_valid_onnx_model_file = lambda _p: True
        res = []
        sig = M._AdjustExportSignals()
        sig.finished.connect(lambda *a: res.append(a))
        out = os.path.join(tmp, "denoised.dng")
        M._AdjustExportWorker(rafs[0], out, {}, "dng_linear", sig, use_ai_denoise=True).run()
        app.processEvents()
        check("denoise export finishes without error", bool(res) and res[-1][3] is None, str(res[-1][3] if res else "no signal"))
        check("model input scaled into [0, 1]", bool(seen) and seen[0] <= 1.0, str(seen))
        if os.path.isfile(out):
            proc = UnifiedImageProcessor()
            a = proc.decode_raw_edit_base(rafs[0], use_full_resolution=True)
            b = proc.decode_raw_edit_base(out, use_full_resolution=True)
            check("denoised DNG keeps brightness", abs(float(b.mean()) / float(a.mean()) - 1) < 0.01, f"{float(b.mean()) / float(a.mean()):.4f}")
            # Exactly what the stand-in model makes of the source, highlights
            # above 1.0 included: scale in, blur, scale back.
            k = float(2 ** int(np.ceil(np.log2(max(1.0, float(a.max()))))))
            want = cv2.GaussianBlur(a / k, (0, 0), 1.5) * k
            err = float(np.abs(b - want).max())
            check("denoised DNG = model output, headroom kept", err < 3e-3 * k and abs(float(b.max()) - float(want.max())) < 3e-3 * k, f"max {float(b.max()):.4f} vs {float(want.max()):.4f}, err {err:.2e}")

        # A 16-bit TIFF is display-referred: refused, nothing written.
        import tifffile

        tif = os.path.join(tmp, "sixteen.tif")
        tifffile.imwrite(tif, (np.random.default_rng(3).random((64, 96, 3)) * 65535).astype(np.uint16))
        res.clear()
        out_t = os.path.join(tmp, "from_tiff.dng")
        M._AdjustExportWorker(tif, out_t, {}, "dng_linear", sig, use_ai_denoise=True).run()
        app.processEvents()
        check(
            "16-bit TIFF is refused for Linear DNG",
            bool(res) and res[-1][3] is not None and "RAW" in str(res[-1][3]) and not os.path.isfile(out_t),
            str(res[-1][3] if res else "no signal"),
        )

        # Portrait RAW (orientation 8) comes out upright.
        portrait = sorted(glob.glob("/Volumes/Development/Development/XTrans_Sample/X100VI/*.RAF"))
        if portrait:
            res.clear()
            out_p = os.path.join(tmp, "portrait.dng")
            M._AdjustExportWorker(portrait[0], out_p, {}, "dng_linear", sig, use_ai_denoise=True).run()
            app.processEvents()
            proc = UnifiedImageProcessor()
            a = proc.decode_raw_edit_base(portrait[0])
            b = proc.decode_raw_edit_base(out_p) if os.path.isfile(out_p) else None
            check("portrait RAW exports upright", b is not None and b.shape[:2] == a.shape[:2] and a.shape[0] > a.shape[1], f"{None if b is None else b.shape} vs {a.shape}")

    # 5. Export options: strip GPS / copy metadata are honoured.
    from metadata_backend import exiv2_image
    from PIL import Image

    jpg = os.path.join(tmp, "gps.jpg")
    Image.fromarray((rng.random((64, 64, 3)) * 255).astype("uint8")).save(jpg)
    with exiv2_image(jpg, write=True) as im:
        im.modify_exif({"Exif.GPSInfo.GPSLatitudeRef": "N", "Exif.GPSInfo.GPSLatitude": "51/1 30/1 0/1", "Exif.Photo.DateTimeOriginal": "2026:01:02 03:04:05"})
    small = (rng.random((64, 64, 3)) * 0.8).astype(np.float32)

    def _exif(path):
        with exiv2_image(path) as im:
            return im.read_exif()

    p1, p2, p3 = (os.path.join(tmp, n) for n in ("keep.dng", "nogps.dng", "nometa.dng"))
    LD.write_linear_dng(p1, small, source_path=jpg)
    LD.write_linear_dng(p2, small, source_path=jpg, strip_gps=True)
    LD.write_linear_dng(p3, small, source_path=jpg, copy_metadata=False)
    e1, e2, e3 = _exif(p1), _exif(p2), _exif(p3)
    check("GPS copied by default", "Exif.GPSInfo.GPSLatitude" in e1)
    check("strip GPS removes GPS, keeps capture date", "Exif.GPSInfo.GPSLatitude" not in e2 and "Exif.Photo.DateTimeOriginal" in e2)
    check("copy metadata off copies nothing", "Exif.Photo.DateTimeOriginal" not in e3 and "Exif.GPSInfo.GPSLatitude" not in e3)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
