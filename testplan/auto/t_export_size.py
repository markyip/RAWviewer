"""Exports in a chosen size, sharpness, quality, file size and pixel density."""

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import tifffile
from PIL import Image
from PyQt6.QtCore import QPointF, QPoint, QSettings, Qt
from PyQt6.QtGui import QWheelEvent
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import export_options as eo
import raw_edit_pipeline as rep
from raw_adjustments import DEFAULT_ADJUSTMENTS

FAILURES = []
FORMATS = (("jpeg", ".jpg"), ("webp", ".webp"), ("tiff16", ".tif"))


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def export(fmt, out, base, **kw):
    kw.setdefault("source_path", "")
    rep.export_adjusted_image(fmt, output_path=out, rgb_linear=base, adj=dict(DEFAULT_ADJUSTMENTS), **kw)
    with Image.open(out) as im:
        return np.asarray(im.convert("RGB")), im.info, dict(im.getexif())


def scene(h=800, w=1200):
    """Smooth sky over fine texture, as linear light."""
    rng = np.random.default_rng(4)
    a = np.repeat(np.linspace(0.05, 0.7, h, dtype=np.float32)[:, None, None], w, 1).repeat(3, 2)
    a[h // 2 :] *= rng.uniform(0.5, 1.2, (h - h // 2, w, 1)).astype(np.float32)
    return a


def test_sizes():
    for args, want in (
        ((6000, 4000, None), (6000, 4000)),
        ((6000, 4000, ("long", 2048)), (2048, 1365)),
        ((4000, 6000, ("long", 2048)), (1365, 2048)),
        ((6000, 4000, ("short", 1080)), (1620, 1080)),
        ((6000, 4000, ("box", 1920, 1080)), (1620, 1080)),
        ((4000, 6000, ("box", 1920, 1080)), (720, 1080)),
        ((6000, 4000, ("box", 1200, 0)), (1200, 800)),
        ((6000, 4000, ("percent", 50)), (3000, 2000)),
        ((6000, 4000, ("megapixels", 6)), (3000, 2000)),
        ((600, 400, ("long", 2048)), (600, 400)),
        ((600, 400, ("percent", 200)), (600, 400)),
        ((600, 400, ("long", 0)), (600, 400)),
        ((9000, 10, ("long", 100)), (100, 1)),
    ):
        check(f"{args}", eo.export_size(*args) == want, eo.export_size(*args))
    check("a crop and a quarter turn", eo.edited_size(6000, 4000, {"CropLeft": 0.1, "CropTop": 0.25}, 90) == (3000, 5400))
    from raw_transform import apply_geometry

    adj = {"CropAngle": 4.0, "CropLeft": 0.1, "PerspectiveVertical": 20.0, "Distortion": 30.0}
    real = apply_geometry(np.zeros((1500, 2400, 3), np.uint8), adj).shape
    got = eo.edited_size(2400, 1500, adj)
    check("and straightening", abs(got[0] - real[1]) <= 8 and abs(got[1] - real[0]) <= 8, (got, real))


def test_pixels(d):
    base = scene()
    for fmt, ext in FORMATS:
        out = d + "/a" + ext
        px, _info, _exif = export(fmt, out, base, resize=("long", 300), rotate_degrees=90, output_sharpen="auto")
        check(f"{fmt}: turned, then made smaller", px.shape == (300, 200, 3), px.shape)
        px, *_ = export(fmt, out, base, resize=("long", 5000), output_sharpen="auto")
        full, *_ = export(fmt, d + "/b" + ext, base)
        check(f"{fmt}: never made larger, and then the same file", px.shape == (800, 1200, 3) and np.array_equal(px, full))
        if fmt != "tiff16":
            same = export(fmt, d + "/c" + ext, base, quality=eo.DEFAULT_QUALITY[fmt], ppi=0, max_bytes=0)[0]
            with open(d + "/c" + ext, "rb") as a, open(d + "/b" + ext, "rb") as b:
                check(f"{fmt}: the usual quality is the usual file", a.read() == b.read() and np.array_equal(same, full))

    out = d + "/deep.tif"
    export("tiff16", out, np.repeat(np.linspace(0.2, 0.3, 1200, dtype=np.float32)[None, :, None], 900, 0).repeat(3, 2),
           resize=("long", 600), output_sharpen="standard")
    deep = tifffile.imread(out)
    check("a smaller TIFF keeps 16 bits", deep.dtype == np.uint16 and len(np.unique(deep)) > 500 and
          (np.diff(deep[200, 5:-5, 0].astype(int)) >= 0).all(), (deep.dtype, len(np.unique(deep))))

    # Averages as light: fine black and white stripes are as bright from afar.
    stripes = np.zeros((800, 1200, 3), np.float32)
    stripes[:, ::2] = 1.0
    px, *_ = export("tiff16", out, stripes, resize=("percent", 25), output_sharpen="off")
    half, *_ = export("tiff16", out, np.full((40, 40, 3), 0.5, np.float32))
    check("fine stripes keep their brightness", abs(int(px[100, 150, 0]) - int(half[20, 20, 0])) <= 3, (px[100, 150], half[20, 20]))
    # A dark roof before a bright sky gets no black line.
    edge = np.full((800, 1200, 3), 0.03, np.float32)
    edge[:, 613:] = 0.85
    row = export("tiff16", out, edge, resize=("long", 433), output_sharpen="off")[0][100, :, 1].astype(int)
    check("no lines along edges", row.min() >= row[5] - 1 and row.max() <= row[-5] + 1, (row.min(), row[5], row.max(), row[-5]))

    # Sharpening: more each step, brightness kept, automatic only for smaller photos.
    def detail(**kw):
        a = export("tiff16", out, base, **kw)[0][..., 1].astype(np.float32)
        half = a[a.shape[0] // 2 + 5 :]
        return float(cv2.Laplacian(half, cv2.CV_32F).std()), float(half.mean())

    off, std, strong, auto = (detail(resize=("long", 600), output_sharpen=s) for s in ("off", "standard", "strong", "auto"))
    check("off, standard, strong", off[0] * 1.1 < std[0] < strong[0] * 0.95 and strong[0] < off[0] * 3, (off, std, strong))
    check("the same brightness", abs(off[1] - strong[1]) < 0.5, (off[1], strong[1]))
    check("automatic is standard when smaller", auto == std)
    check("and off when not", detail(output_sharpen="auto") == detail(output_sharpen="off") != detail(output_sharpen="standard"))

    grey = np.full((900, 1200, 3), 0.2, np.float32)
    marks = []
    for w in (1200, 600):
        a = export("jpeg", d + "/m.jpg", grey, resize=("long", w), watermark_text="MARK", quality=100)[0].astype(int)
        ys, _xs = np.nonzero(np.abs(a[..., 1] - np.median(a)) > 25)
        marks.append(np.ptp(ys) / a.shape[0])
    check("the watermark is drawn for the final size", 0.6 < marks[0] / marks[1] < 1.4, marks)


def test_quality_and_limit(d):
    base = scene()
    for fmt, ext in FORMATS[:2]:
        size = {}
        for q in (30, 92, 100):
            export(fmt, d + "/q" + ext, base, quality=q)
            size[q] = os.path.getsize(d + "/q" + ext)
        check(f"{fmt}: quality counts", size[30] < size[92] < size[100], size)
        limit = (size[30] + size[92]) // 2
        export(fmt, d + "/q" + ext, base, max_bytes=limit)
        got = os.path.getsize(d + "/q" + ext)
        check(f"{fmt}: fits the limit and uses it", limit * 0.85 < got <= limit, (got, limit))
        export(fmt, d + "/q" + ext, base, quality=30, max_bytes=10**9)
        check(f"{fmt}: a limit with room changes nothing", os.path.getsize(d + "/q" + ext) == size[30])
        try:
            export(fmt, d + "/no" + ext, base, max_bytes=2000)
            check(f"{fmt}: says so when it cannot fit", False)
        except RuntimeError as exc:
            check(f"{fmt}: says so when it cannot fit", "does not fit" in str(exc))
        try:
            asked = []
            export(fmt, d + "/no" + ext, base, max_bytes=limit, cancel_check=lambda: asked.append(1) or len(asked) > 4)
            check(f"{fmt}: can be cancelled meanwhile", False)
        except rep.ExportCancelled:
            check(f"{fmt}: can be cancelled meanwhile", True)


def test_ppi(d):
    from metadata_backend import exiv2_image, has_pyexiv2, read_exif_raw_string_dict

    base = scene(80, 120)
    exif = Image.Exif()
    exif[271], exif[282], exif[283], exif[296] = "Maker", 72.0, 72.0, 2
    src = d + "/src.jpg"
    Image.new("RGB", (120, 80), (90, 90, 90)).save(src, exif=exif)
    sources = [("", ""), ("a JPEG", src)]
    if has_pyexiv2():  # a file Pillow cannot open, as most RAW files
        raw = d + "/a.NEF"
        tifffile.imwrite(raw, np.zeros((16, 24, 3), np.uint8), photometric="rgb")
        with exiv2_image(raw, write=True) as img:
            img.modify_exif({"Exif.Image.Make": "Maker", "Exif.Image.XResolution": "72/1", "Exif.Image.YResolution": "72/1"})
        with tifffile.TiffFile(raw, mode="r+b") as tif:
            tif.pages[0].tags["Compression"].overwrite(34713)
        sources.append(("a RAW", raw))
    for fmt, ext in FORMATS:
        for name, source in sources:
            _px, info, tags = export(fmt, d + "/p" + ext, base, ppi=240, source_path=source)
            ok = [float(tags.get(t, 0)) for t in (282, 283)] == [240.0, 240.0] and tags.get(296) == 2
            if ext != ".webp":
                ok = ok and round(info["dpi"][0]) == 240
            check(f"{fmt} from {name or 'nothing'}: 240 ppi", ok and (not source or tags.get(271) == "Maker"),
                  (tags, info.get("dpi")))
        _px, info, tags = export(fmt, d + "/p" + ext, base, source_path=src)
        if fmt != "tiff16":
            check(f"{fmt}: as in the photo when not chosen", float(tags.get(282)) == 72.0, tags)


def test_prefs(d):
    s = QSettings(d + "/p.ini", QSettings.Format.IniFormat)
    p = eo.load_export_prefs(s)
    check("nothing changes until chosen", eo.size_kwargs_from_prefs(p, "jpeg") ==
          {"resize": None, "output_sharpen": "auto", "ppi": 0, "quality": 92}, eo.size_kwargs_from_prefs(p, "jpeg"))
    check("WebP has its own quality", eo.size_kwargs_from_prefs(p, "webp")["quality"] == 95)
    p.update(resize_mode="megapixels", resize_megapixels=8.5, output_sharpen="strong", jpeg_quality=80,
             limit_file_size=True, file_limit=500.0, file_limit_unit="kb", ppi=300)
    eo.save_export_prefs(s, p)
    s.sync()
    p = eo.load_export_prefs(QSettings(d + "/p.ini", QSettings.Format.IniFormat))
    want = {"resize": ("megapixels", 8.5), "output_sharpen": "strong", "ppi": 300}
    check("kept for next time", eo.size_kwargs_from_prefs(p, "jpeg") == {**want, "quality": 80, "max_bytes": 500_000}, p)
    check("TIFF has no quality or limit", eo.size_kwargs_from_prefs(p, "tiff16") == want)
    check("a linear DNG is never resized", eo.size_kwargs_from_prefs(p, "dng_linear") == {})
    for key, bad in (("resize_mode", "huge"), ("jpeg_quality", "x"), ("resize_megapixels", "nan"), ("ppi", -5)):
        s.setValue("export/" + key, bad)
    eo.size_kwargs_from_prefs(eo.load_export_prefs(s), "jpeg")
    check("damaged settings do no harm", eo.load_export_prefs(s)["resize_mode"] == "" and eo.load_export_prefs(s)["jpeg_quality"] == 92)


def test_dialog(d):
    from rawviewer_ui.export_options_dialog import ExportOptionsDialog

    prefs = eo.load_export_prefs(QSettings(d + "/new.ini", QSettings.Format.IniFormat))
    dlg = ExportOptionsDialog(prefs=prefs, export_format="jpeg", photo_size=(6000, 4000))
    f = dlg.form
    dlg.show()
    check("the photo's size is shown", f.size_label.text() == "Result: 6000 × 4000 px", f.size_label.text())
    check("its values are the saved ones", {k: v for k, v in dlg.values().items() if k in prefs} ==
          {k: prefs[k] for k in dlg.values() if k in prefs})
    f.resize_mode.setCurrentIndex(f.resize_mode.findData("long"))
    check("the result follows", f.size_label.text() == "Result: 2048 × 1365 px" and f.resize_edge.isVisible()
          and not f.resize_width.isVisible(), f.size_label.text())
    f.resize_mode.setCurrentIndex(f.resize_mode.findData("box"))
    app.processEvents()
    check("everything fits in the window", f.minimumSizeHint().width() <= dlg._area.viewport().width() + 1,
          (f.minimumSizeHint().width(), dlg._area.viewport().width()))
    f.quality.clearFocus()
    before = f.quality.value()
    wheel = QWheelEvent(QPointF(5, 5), QPointF(f.quality.mapToGlobal(QPoint(5, 5))), QPoint(), QPoint(0, 120),
                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    app.sendEvent(f.quality, wheel)
    check("scrolling past a value leaves it", f.quality.value() == before)
    named = (f.resize_mode, f.resize_edge, f.resize_width, f.resize_height, f.resize_percent, f.resize_megapixels,
             f.output_sharpen, f.quality, f.file_limit, f.file_limit_unit, f.ppi)
    check("every control has a name", all(w.accessibleName() for w in named))
    dlg.close()
    dlg = ExportOptionsDialog(prefs=prefs, export_format="jpeg", photo_size=(600, 400), use_ai_upscale=True)
    check("AI upscale counts", dlg.form.size_label.text() == "Result: 1200 × 800 px", dlg.form.size_label.text())
    dlg = ExportOptionsDialog(prefs=prefs, export_format="tiff16")
    f = dlg.form
    check("TIFF: no quality, but a size", not f.quality.isEnabled() and not f.limit_file_size.isEnabled() and f.resize_mode.isEnabled())
    dlg = ExportOptionsDialog(prefs=prefs, export_format="dng_linear", photo_size=(600, 400))
    f = dlg.form
    check("linear DNG: no size", not f.resize_mode.isEnabled() and not f.ppi.isEnabled() and not f.size_label.text())

    dlg = ExportOptionsDialog(prefs=prefs, queue_mode=True, count=3)
    f = dlg.form
    f.quality.setValue(70)
    f.format_combo.setCurrentIndex(f.format_combo.findData("webp"))
    check("each format keeps its quality", f.quality.value() == 95)
    f.quality.setValue(60)
    f.format_combo.setCurrentIndex(f.format_combo.findData("tiff16"))
    f.format_combo.setCurrentIndex(f.format_combo.findData("jpeg"))
    v = f.values()
    check("and hands both over", (f.quality.value(), v["jpeg_quality"], v["webp_quality"]) == (70, 70, 60), v)


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for t in (test_sizes, test_pixels, test_quality_and_limit, test_ppi, test_prefs, test_dialog):
            print(t.__name__, flush=True)
            try:
                t(*([d] if t is not test_sizes else []))
            except Exception as exc:
                import traceback

                traceback.print_exc()
                check(t.__name__, False, repr(exc))
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
