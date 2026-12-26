"""Pictures in Display P3, Adobe RGB and ProPhoto, and 16-bit TIFFs, look right.

The viewer, the thumbnails, Adjust, sharing and exports are all sRGB. A picture
with another profile was shown and exported with its numbers taken for sRGB
(dull), and a 16-bit TIFF was tone-mapped as if it were HDR (white came out
187). Exports now carry an sRGB profile, so other programs need not guess.
"""

import io
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_PERSISTENT_CACHE", "0")

import numpy as np
from PIL import Image, ImageCms, ImageOps
from PyQt6.QtGui import QColorSpace, QImage, QPixmap
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail != '' else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


W, H = 600, 400
COLORS = [(230, 90, 70), (40, 160, 90), (60, 80, 200), (128, 128, 128), (250, 240, 200)]
NAMED = QColorSpace.NamedColorSpace


def icc_of(space):
    return bytes(QColorSpace(space).iccProfile())


def bands(dtype=np.uint8):
    im = np.zeros((H, W, 3), dtype)
    for i, c in enumerate(COLORS):
        im[:, i * 120:(i + 1) * 120] = np.array(c, dtype) * (257 if dtype == np.uint16 else 1)
    return im


def expected(icc):
    """What the bands are in sRGB, from LittleCMS: not the code under test."""
    src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
    t = ImageCms.buildTransform(src, ImageCms.createProfile("sRGB"), "RGB", "RGB")
    return sample(np.asarray(ImageCms.applyTransform(Image.fromarray(bands()), t)))


def sample(a):
    """The five band colours of an array, QImage, QPixmap or picture file."""
    if isinstance(a, str):
        with Image.open(a) as im:
            a = np.asarray(im.convert("RGB"))
    if isinstance(a, QPixmap):
        a = a.toImage()
    if isinstance(a, QImage):
        w, h = a.width(), a.height()
        cs = [a.pixelColor(int((i + 0.5) * w / 5), h // 2) for i in range(5)]
        return np.array([(c.red(), c.green(), c.blue()) for c in cs])
    h, w = a.shape[:2]
    return np.array([a[h // 2, int((i + 0.5) * w / 5)][:3] for i in range(5)]).astype(int)


def off(got, want):
    return int(np.abs(np.asarray(got, int) - np.asarray(want, int)).max())


def shown_u8(base):
    from raw_edit_pipeline import linear_to_display_uint8

    return base if base.dtype == np.uint8 else linear_to_display_uint8(base, {})


def everywhere(path, want, name, tol=3):
    """The same colours in every place that reads the file."""
    from PyQt6.QtCore import QSize

    import common_image_loader as loader
    from enhanced_raw_processor import ThumbnailExtractor
    from unified_image_processor import UnifiedImageProcessor

    proc, thumbs = UnifiedImageProcessor(), ThumbnailExtractor()
    seen = {
        "viewer, reduced": loader.load_pixmap_safe(path, max_edge=300),
        "viewer": loader.load_pixmap_safe(path),
        "loading thread": loader.load_qimage_safe(path),
        "loading thread, reduced": loader.load_qimage_safe(path, max_edge=300),
        "thumbnail": thumbs.extract_thumbnail_from_image(path, 256),
        "tile": thumbs.extract_thumbnail_from_image(path, 256, target_size=QSize(200, 134)),
        "Adjust": shown_u8(proc.decode_raw_edit_base(path, use_full_resolution=True)),
    }
    wrong = {}
    for k, v in seen.items():
        if v is None or (hasattr(v, "isNull") and v.isNull()):
            wrong[k] = "nothing"
        elif off(sample(v), want) > tol:
            wrong[k] = sample(v).tolist()
    check(f"{name}: right everywhere", not wrong, wrong or "")


def test_profiles(d):
    import pillow_heif
    import tifffile

    pillow_heif.register_heif_opener()
    for name, space in (("Display P3", NAMED.DisplayP3), ("Adobe RGB", NAMED.AdobeRgb),
                        ("ProPhoto", NAMED.ProPhotoRgb)):
        icc = icc_of(space)
        want = expected(icc)
        assert off(want, COLORS) > 15, name
        stem = os.path.join(d, name.replace(" ", ""))
        im = Image.fromarray(bands())
        im.save(stem + ".jpg", quality=100, subsampling=0, icc_profile=icc)
        im.save(stem + ".png", icc_profile=icc)
        im.save(stem + ".webp", lossless=True, icc_profile=icc)
        im.save(stem + ".tif", icc_profile=icc)
        tifffile.imwrite(stem + "_16.tif", bands(np.uint16), photometric="rgb", iccprofile=icc)
        for ext in (".jpg", ".png", ".webp", ".tif", "_16.tif"):
            everywhere(stem + ext, want, name + ext)
    icc = icc_of(NAMED.DisplayP3)
    try:
        Image.fromarray(bands()).save(d + "/p3.heic", quality=100, icc_profile=icc)
    except Exception as exc:  # this build of libheif cannot write HEIC
        print("skip  HEIC:", exc)
    else:
        everywhere(d + "/p3.heic", expected(icc), "Display P3.heic", tol=6)


def test_adobe_rgb_by_exif(d):
    """Cameras mark Adobe RGB JPEGs in EXIF only."""
    path = d + "/_R03.jpg"
    exif = Image.Exif()
    photo = exif.get_ifd(0x8769)
    photo[0xA001] = 65535
    photo[0xA005] = {1: "R03"}
    Image.fromarray(bands()).save(path, quality=100, subsampling=0, exif=exif.tobytes())
    with Image.open(path) as im:
        check("(the test photo is marked)", im.getexif().get_ifd(0xA005).get(1) == "R03")
    everywhere(path, expected(icc_of(NAMED.AdobeRgb)), "Adobe RGB by EXIF")


def test_srgb_untouched(d):
    """The many ordinary photos keep every value they had."""
    import color_profiles as cp
    import common_image_loader as loader

    a = np.random.default_rng(3).integers(0, 256, (H, W, 3), np.uint8)
    lcms_srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    grey = b"\0" * 16 + b"GRAY" + b"\0" * 200
    for name, icc in (("none", None), ("sRGB", icc_of(NAMED.SRgb)), ("another sRGB", lcms_srgb),
                      ("grey", grey), ("damaged", b"\0" * 16 + b"RGB " + b"x" * 200)):
        path = f"{d}/s_{name.replace(' ', '')}.png"
        Image.fromarray(a).save(path, **({"icc_profile": icc} if icc else {}))
        check(f"profile {name}: left alone", cp.file_profile(path) is None)
        q = loader.load_qimage_safe(path).convertToFormat(QImage.Format.Format_RGB888)
        px = np.frombuffer(q.constBits().asstring(q.sizeInBytes()), np.uint8).reshape(H, -1)[:, : W * 3]
        check(f"profile {name}: same pixels", np.array_equal(px.reshape(H, W, 3), a))


def test_deep_tiff(d):
    import tifffile

    import common_image_loader as loader
    from raw_adjustments import DEFAULT_ADJUSTMENTS
    from raw_edit_pipeline import export_adjusted_tiff16
    from unified_image_processor import UnifiedImageProcessor

    greys = [(v, v, v) for v in (0, 64, 128, 192, 255)]
    g = np.zeros((H, W, 3), np.uint16)
    for i, v in enumerate(greys):
        g[:, i * 120:(i + 1) * 120] = np.array(v, np.uint16) * 257
    path = d + "/grey16.tif"
    tifffile.imwrite(path, g, photometric="rgb")
    everywhere(path, greys, "16-bit TIFF", tol=1)
    tifffile.imwrite(d + "/one16.tif", g[..., 0], photometric="minisblack")
    everywhere(d + "/one16.tif", greys, "16-bit TIFF, one channel", tol=1)

    tifffile.imwrite(d + "/dark16.tif", (g // 40).astype(np.uint16), photometric="rgb")
    got = sample(loader.load_pixmap_safe(d + "/dark16.tif"))[:, 0].tolist()
    check("a dark 16-bit TIFF stays dark", max(got) <= 7, got)

    turned = d + "/turned16.tif"
    tifffile.imwrite(turned, g, photometric="rgb", extratags=[(274, "H", 1, 6, True)])
    for name, img in (("viewer", loader.load_pixmap_safe(turned).toImage()),
                      ("loading thread", loader.load_qimage_safe(turned))):
        got = (img.width(), img.height(), img.pixelColor(200, 60).red(), img.pixelColor(200, 540).red())
        check(f"a 16-bit TIFF marked as turned is upright ({name})", got == (H, W, 0, 255), got)

    # Adjust opens turned TIFFs, the right way up (OpenCV 5 refused them).
    small = np.zeros((40, 60, 3), np.uint8)
    small[:, :20], small[:20, 40:] = 255, 128
    wrong = []
    for bits in (8, 16):
        for turn in (1, 2, 3, 4, 5, 6, 7, 8):
            f = f"{d}/turn{bits}_{turn}.tif"
            tifffile.imwrite(f, small if bits == 8 else small.astype(np.uint16) * 257,
                             photometric="rgb", extratags=[(274, "H", 1, turn, True)])
            with Image.open(f) as im:
                want = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            got = UnifiedImageProcessor().decode_raw_edit_base(f, use_full_resolution=True)
            got = None if got is None else shown_u8(got)
            if got is None or got.shape != want.shape or off(got, want) > 1:
                wrong.append((bits, turn))
    check("turned TIFFs open upright in Adjust", not wrong, wrong or "")

    light = np.linspace(0, 1, W, dtype=np.float32)[None, :, None].repeat(H, 0).repeat(3, 2)
    tifffile.imwrite(d + "/float.tif", light, photometric="rgb")
    seen = sample(loader.load_pixmap_safe(d + "/float.tif"))
    base = UnifiedImageProcessor().decode_raw_edit_base(d + "/float.tif", use_full_resolution=True)
    check("a float TIFF looks the same in Adjust", off(seen, sample(shown_u8(base))) <= 1, seen[:, 0].tolist())

    base = UnifiedImageProcessor().decode_raw_edit_base(path, use_full_resolution=True)
    out = d + "/own.tif"
    export_adjusted_tiff16(base, dict(DEFAULT_ADJUSTMENTS), out, source_path="")
    seen = sample(loader.load_pixmap_safe(out))
    check("the app's own 16-bit export opens as it was", off(seen, greys) <= 1, seen[:, 0].tolist())


def test_exports(d):
    import color_profiles as cp
    from raw_adjustments import DEFAULT_ADJUSTMENTS
    from raw_edit_pipeline import export_adjusted_image
    from share_payload import write_jpeg_proxy
    from unified_image_processor import UnifiedImageProcessor

    icc = icc_of(NAMED.DisplayP3)
    want = expected(icc)
    src = d + "/exp_src.jpg"
    exif = Image.Exif()
    exif[271] = "Maker"
    exif.get_ifd(0x8769)[0xA001] = 65535
    Image.fromarray(bands()).save(
        src, quality=100, subsampling=0, icc_profile=icc, exif=exif.tobytes())
    base = UnifiedImageProcessor().decode_raw_edit_base(src, use_full_resolution=True)
    for fmt, ext in (("jpeg", ".jpg"), ("webp", ".webp"), ("tiff16", ".tif")):
        out = d + "/exp_out" + ext
        export_adjusted_image(fmt, output_path=out, rgb_linear=base,
                              adj=dict(DEFAULT_ADJUSTMENTS), source_path=src)
        with Image.open(out) as im:
            found = im.info.get("icc_profile")
            space = im.getexif().get_ifd(0x8769).get(0xA001)
        check(f"{fmt} export: right colours", off(sample(out), want) <= 6, off(sample(out), want))
        check(f"{fmt} export: has the sRGB profile", found == cp.srgb_icc())
        check(f"{fmt} export: opens unchanged", cp.file_profile(out) is None)
        check(f"{fmt} export: EXIF does not say Adobe RGB", space in (None, 1), space)
    for edge in (None, 300):
        out = d + "/shared.jpg"
        ok = write_jpeg_proxy(src, out, max_long_edge=edge)
        check(f"shared copy (edge {edge}): right colours", ok and off(sample(out), want) <= 6,
              off(sample(out), want))


def test_saved_thumbnails_refreshed(d):
    """Thumbnails saved before this are dropped once, those of RAW files kept."""
    from image_cache import ImageCache

    store = d + "/cache"
    files = {}
    for n in ("a.jpg", "b.NEF", "c.heic"):
        files[n] = os.path.join(d, n)
        with open(files[n], "wb") as fh:
            fh.write(b"x" * 50)
    buf = io.BytesIO()
    Image.fromarray(bands()).save(buf, format="JPEG")
    cache = ImageCache(store, persistent_cache_enabled=True)
    marker = os.path.join(store, "picture_color_ver.txt")
    check("a new store is marked", os.path.exists(marker))

    def tiers(c):
        return c.disk_thumbnail_cache, c.disk_grid_cache, c.disk_preview_cache

    def held(c):
        return [sorted(n for n, p in files.items() if t.get(p) is not None) for t in tiers(c)]

    for t in tiers(cache):
        for p in files.values():
            t.put(p, buf.getvalue())
    cache.close()
    cache = ImageCache(store, persistent_cache_enabled=True)
    check("kept when marked", held(cache) == [sorted(files)] * 3, held(cache))
    cache.close()
    os.remove(marker)
    cache = ImageCache(store, persistent_cache_enabled=True)
    check("only RAW thumbnails kept from before", held(cache) == [["b.NEF"]] * 3, held(cache))
    cache.close()


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for t in (test_profiles, test_adobe_rgb_by_exif, test_srgb_untouched, test_deep_tiff,
                  test_exports, test_saved_thumbnails_refreshed):
            print(t.__name__, flush=True)
            try:
                t(d)
            except Exception as exc:
                check(t.__name__, False, repr(exc))
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
