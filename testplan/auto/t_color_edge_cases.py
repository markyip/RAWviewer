"""Less common pictures look right too: turned after a tile was made, transparent,
unusual profiles and TIFF kinds, AVIF, and copies made for sharing."""

import io
import json
import os
import struct
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_PERSISTENT_CACHE", "0")

import numpy as np
import tifffile
from PIL import Image, ImageCms, ImageOps, features
from PyQt6 import QtCore
from PyQt6.QtGui import QColorSpace, QImage
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import color_profiles as cp
import common_image_loader as loader
from enhanced_raw_processor import ThumbnailExtractor
from raw_edit_pipeline import linear_to_display_uint8
from unified_image_processor import UnifiedImageProcessor

FAILURES = []
NAMED = QColorSpace.NamedColorSpace


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def icc_of(space):
    return bytes(QColorSpace(space).iccProfile())


def rgb_of(a):
    """Any picture the app hands around, as 8-bit RGB."""
    if a is None:
        return None
    if hasattr(a, "toImage"):
        a = a.toImage()
    if isinstance(a, QImage):
        if a.isNull():
            return None
        a = a.convertToFormat(QImage.Format.Format_RGB888)
        px = np.frombuffer(a.constBits().asstring(a.sizeInBytes()), np.uint8)
        return px.reshape(a.height(), a.bytesPerLine())[:, : a.width() * 3].reshape(a.height(), a.width(), 3)
    return a if a.dtype == np.uint8 else linear_to_display_uint8(a, {})


def adjust(path):
    return rgb_of(UnifiedImageProcessor().decode_raw_edit_base(path, use_full_resolution=True))


def tile(path, size=256):
    return rgb_of(ThumbnailExtractor().extract_thumbnail_from_image(path, size))


def near(a, want, tol):
    return a is not None and a.shape == want.shape and int(np.abs(a.astype(int) - want).max()) <= tol


def quarters(w=600, h=400):
    """White at the top left, grey at the top right, black below."""
    a = np.zeros((h, w, 3), np.uint8)
    a[: h // 2, : w // 2], a[: h // 2, w // 2 :] = 255, 128
    return a


def test_turned_after_tile(d):
    """Making the gallery tile first must not turn the photo in Adjust."""
    a = quarters()
    for ext in (".jpg", ".png", ".webp", ".tif"):
        path = d + "/tile_first" + ext
        exif = Image.Exif()
        exif[274] = 6
        kw = {".jpg": dict(quality=100, subsampling=0), ".webp": dict(lossless=True)}.get(ext, {})
        Image.fromarray(a).save(path, exif=exif, **kw)
        want = np.rot90(a, -1)
        proc = UnifiedImageProcessor()
        proc.process_thumbnail(path)
        loader.load_pixmap_safe(path)
        base = rgb_of(proc.decode_raw_edit_base(path, use_full_resolution=True))
        check(f"turned {ext[1:]} is upright in Adjust after its tile was made", near(base, want, 3),
              None if base is None else base.shape)


def test_transparency(d):
    """Soft shadows of a Display P3 picture stay soft."""
    a = np.zeros((40, 60, 4), np.uint8)
    a[..., :3], a[..., 3] = (230, 90, 70), np.linspace(0, 255, 60).astype(np.uint8)
    icc = icc_of(NAMED.DisplayP3)
    for ext in (".png", ".webp"):
        path = d + "/clear" + ext
        Image.fromarray(a).save(path, icc_profile=icc, **({"lossless": True, "exact": True} if ext == ".webp" else {}))
        q = loader.load_qimage_safe(path)
        got = [q.pixelColor(x, 20).alpha() for x in (0, 30, 59)]
        solid = q.pixelColor(59, 20)
        check(f"{ext[1:]} keeps its transparency", got == [int(a[0, x, 3]) for x in (0, 30, 59)], got)
        check(f"{ext[1:]} is converted as well", solid.red() > 240 and solid.green() < 85, solid.getRgb())
        pm = loader.load_pixmap_safe(path)
        check(f"{ext[1:]} in the viewer too", pm.toImage().pixelColor(0, 20).alpha() == 0)


def test_profiles_qt_cannot_read(d):
    """16-bit pixels are converted by LittleCMS when Qt gives up."""
    icc = icc_of(NAMED.DisplayP3)
    rng = np.random.default_rng(1)
    deep = rng.integers(0, 65536, (50, 70, 3), np.uint16)
    want = cp.to_srgb(deep, icc)
    real, cp._qt_space = cp._qt_space, lambda _icc: None
    try:
        got = cp.to_srgb(deep, icc)
        ramp = np.repeat(np.arange(20000, 30000, dtype=np.uint16)[None, :, None], 3, 2)
        steps = len(np.unique(cp.to_srgb(ramp, icc)[..., 0]))
    finally:
        cp._qt_space = real
    off = np.abs(got.astype(int) - want.astype(int))
    # Colours sRGB cannot hold are cut off a little differently by a table.
    check("16-bit pixels are converted", np.percentile(off, 98) < 500 and np.abs(got.astype(int) - deep).max() > 3000,
          np.percentile(off, (50, 98)))
    check("with their fine steps", steps > 5000, steps)


def test_one_pixel(d):
    icc = icc_of(NAMED.DisplayP3)
    got = [cp.to_srgb(np.array([[[230, 90, 70]]], t) * (257 if t == np.uint16 else 1), icc) for t in (np.uint8, np.uint16)]
    check("a 1 x 1 picture owns its pixels", all(g.base is None or isinstance(g.base, np.ndarray) and g.flags.owndata
                                                or g.flags.owndata for g in got), [type(g.base) for g in got])


def test_tiff_kinds(d):
    a = quarters(60, 40)
    # Float RGB, which Pillow cannot open.
    light = np.zeros((40, 60, 3), np.float32)
    light[:20, :30], light[:20, 30:] = 1.0, 0.2
    flat = d + "/float.tif"
    tifffile.imwrite(flat, light, photometric="rgb")
    seen = rgb_of(loader.load_qimage_safe(flat))
    check("the tile of a float TIFF is as bright as the viewer",
          abs(int(tile(flat)[5, 45, 0]) - int(seen[5, 45, 0])) <= 2, (tile(flat)[5, 45], seen[5, 45]))
    for turn in (3, 6, 8):
        path = f"{d}/float{turn}.tif"
        tifffile.imwrite(path, light, photometric="rgb", extratags=[(274, "H", 1, turn, True)])
        want = loader._turned(seen, turn)
        for name, got in (("viewer", rgb_of(loader.load_pixmap_safe(path))), ("tile", tile(path)), ("Adjust", adjust(path))):
            check(f"float TIFF turned {turn} is upright ({name})", near(got, want, 2), None if got is None else got.shape)

    for bits in (8, 16):
        for turn in range(1, 9):
            path = f"{d}/big{bits}_{turn}.tif"
            px = a if bits == 8 else a.astype(np.uint16) * 257
            tifffile.imwrite(path, px, photometric="rgb", bigtiff=True, extratags=[(274, "H", 1, turn, True)])
            want = a if turn == 1 else loader._turned(a, turn)
            got = {"viewer": rgb_of(loader.load_pixmap_safe(path)), "Adjust": adjust(path)}
            wrong = [k for k, v in got.items() if not near(v, want, 1)]
            if wrong or turn in (3, 6):
                check(f"BigTIFF {bits}-bit turned {turn} is upright", not wrong, wrong)

    ink = np.zeros((40, 60, 4), np.uint16)
    ink[..., 0] = 65535
    path = d + "/cmyk16.tif"
    tifffile.imwrite(path, ink, photometric="separated")
    want = np.broadcast_to(np.array([0, 255, 255]), (40, 60, 3))
    for name, got in (("viewer", rgb_of(loader.load_pixmap_safe(path))), ("Adjust", adjust(path))):
        check(f"cyan ink is cyan in a 16-bit CMYK TIFF ({name})", near(got, want, 2), None if got is None else got[5, 5])

    from share_payload import write_jpeg_proxy

    grey = np.repeat(np.linspace(0, 65535, 60).astype(np.uint16)[None], 40, 0)
    for name, px in (("16-bit grey", grey), ("float", light)):
        path = d + "/share_src.tif"
        tifffile.imwrite(path, px, photometric="rgb" if px.ndim == 3 else "minisblack")
        out = d + "/share_out.jpg"
        ok = write_jpeg_proxy(path, out)
        got = np.asarray(Image.open(out).convert("RGB")) if ok else None
        check(f"a shared {name} TIFF looks as in the viewer", near(got, rgb_of(loader.load_qimage_safe(path)), 6),
              None if got is None else got[5, ::12, 0])
    Image.fromarray(grey).save(d + "/grey16.png")
    ok = write_jpeg_proxy(d + "/grey16.png", d + "/grey16.jpg")
    got = np.asarray(Image.open(d + "/grey16.jpg").convert("RGB")) if ok else None
    check("a shared 16-bit grey PNG as well", near(got, rgb_of(loader.load_qimage_safe(d + "/grey16.png")), 6))


def avif_with(path, primaries, transfer, **kw):
    """Pillow writes sRGB; the two numbers are changed in the file."""
    buf = io.BytesIO()
    kw.pop("im").save(buf, "AVIF", quality=100, subsampling="4:4:4", **kw)
    data = bytearray(buf.getvalue())
    at = data.find(b"colrnclx")
    assert at > 0
    data[at + 8 : at + 12] = struct.pack(">HH", primaries, transfer)
    with open(path, "wb") as fh:
        fh.write(data)


def test_avif(d):
    if not features.check("avif"):
        print("skip  AVIF: this Pillow has no encoder")
        return
    im = Image.new("RGB", (60, 40), (230, 90, 70))
    icc = icc_of(NAMED.DisplayP3)
    want = cp.to_srgb(np.asarray(im), icc)
    path = d + "/p3.avif"
    avif_with(path, 12, 13, im=im)
    for name, got in (("viewer", rgb_of(loader.load_pixmap_safe(path))), ("tile", tile(path)), ("Adjust", adjust(path))):
        check(f"Display P3 AVIF without a profile ({name})", near(got, want, 4), None if got is None else got[5, 5])
    path = d + "/srgb.avif"
    avif_with(path, 1, 13, im=im)
    check("sRGB AVIF is left alone", cp.file_profile(path) is None)
    check("and opens in Adjust", near(adjust(path), np.asarray(im), 4))
    a = quarters(60, 40)
    exif = Image.Exif()
    exif[274] = 6
    path = d + "/turned.avif"
    Image.fromarray(a).save(path, quality=100, subsampling="4:4:4", exif=exif)
    for name, got in (("viewer", rgb_of(loader.load_pixmap_safe(path))), ("Adjust", adjust(path))):
        check(f"a turned AVIF is upright ({name})", near(got, np.rot90(a, -1), 20), None if got is None else got.shape)


def test_shared_copies(d):
    import rawviewer_share_agent as agent
    import share_payload as sp

    # Adobe RGB marked in EXIF only.
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0xA005] = {1: "R03"}
    exif[271] = "Maker"
    im = Image.new("RGB", (60, 40), (40, 160, 90))
    path, out = d + "/_R03.jpg", d + "/preview.jpg"
    im.save(path, quality=100, subsampling=0, exif=exif)
    want = cp.to_srgb(np.asarray(im), icc_of(NAMED.AdobeRgb))
    ok = agent.bake_preview_jpeg(path, out)
    with Image.open(out) as got:
        px = np.asarray(got.convert("RGB"))
        check("the assistant sees Adobe RGB colours right", ok and near(px, want, 4) and cp.picture_profile(got) is None, px[5, 5])
        check("without camera information", not got.getexif())
    im.save(path, quality=100, subsampling=0, icc_profile=icc_of(NAMED.DisplayP3))
    agent.bake_preview_jpeg(path, out)
    with Image.open(out) as got:
        # As the reader of the file sees it: converted from its profile, if any.
        px = cp.to_srgb(np.asarray(got.convert("RGB")), cp.picture_profile(got))
        check("and Display P3 ones", near(px, cp.to_srgb(np.asarray(im), icc_of(NAMED.DisplayP3)), 4), px[5, 5])

    # Turned by the user in the app.
    from rawviewer_app.env import _norm_path

    import pillow_heif

    pillow_heif.register_heif_opener()
    a = quarters(60, 40)
    files = {}
    for ext in (".jpg", ".png", ".heic"):
        files[ext] = d + "/turned" + ext
        Image.fromarray(a).save(files[ext], quality=95, exif=exif)
    real, ini = QtCore.QSettings, d + "/settings.ini"

    class Settings(real):
        def __init__(self, *_a):
            super().__init__(ini, real.Format.IniFormat)

    QtCore.QSettings = Settings
    try:
        check("a photo that is not turned is shared as it is", not sp.share_needs_copy(files[".jpg"]))
        s = Settings()
        s.setValue("visual_rotations", json.dumps({_norm_path(p): 90 for p in files.values()}))
        s.sync()
        for ext, p in files.items():
            check(f"a turned {ext[1:]} needs a copy", sp.share_needs_copy(p) and not sp.needs_jpeg_proxy(p))
            ok = agent.bake_preview_jpeg(p, out)
            with Image.open(out) as got:
                check(f"the assistant sees the {ext[1:]} turned", ok and near(np.asarray(got), np.rot90(a, -1), 60), got.size)
        ok = sp.write_jpeg_proxy(files[".jpg"], out)
        with Image.open(out) as got:
            check("a turned copy keeps the camera information", ok and got.getexif().get(271) == "Maker")
        ok = sp.write_jpeg_proxy(files[".jpg"], out, apply_edits=False)
        with Image.open(out) as got:
            check("not turned when asked not to", got.size == (60, 40))
    finally:
        QtCore.QSettings = real


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for t in (test_turned_after_tile, test_transparency, test_profiles_qt_cannot_read, test_one_pixel,
                  test_tiff_kinds, test_avif, test_shared_copies):
            print(t.__name__, flush=True)
            try:
                t(d)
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
