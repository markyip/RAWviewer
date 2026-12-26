"""HDR photos (HEIC, HIF and AVIF stored in PQ or HLG) look like ordinary ones.

They were shown grey: their numbers were taken for sRGB. The 10-bit HEIC files
here are real ones, written with pillow-heif; the AVIF one has the two numbers
that say PQ changed in the file, as Pillow writes sRGB only.
"""

import io
import os
import struct
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("RAWVIEWER_PERSISTENT_CACHE", "0")

import numpy as np
import pillow_heif
from PIL import Image, features
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import color_profiles as cp
import common_image_loader as loader
from enhanced_raw_processor import ThumbnailExtractor
from raw_edit_pipeline import linear_to_display_uint8
from share_payload import write_jpeg_proxy
from unified_image_processor import UnifiedImageProcessor

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


PQ, HLG = 16, 18
W, H = 600, 400
# Light in nits, BT.2020: mid grey, skin, white paper, a lamp, deep shadow.
LIGHT = np.array([(36, 36, 36), (110, 75, 60), (203, 203, 203), (1000, 1000, 1000), (0.5, 0.5, 0.5)], float)


def encode(nits, transfer):
    """The reverse of what the app does, written from the standards (BT.2100)."""
    if transfer == PQ:
        y = (nits / 10000.0) ** (2610 / 16384)
        return ((3424 / 4096 + 2413 / 128 * y) / (1 + 2392 / 128 * y)) ** (2523 / 32)
    screen = nits / 1000.0
    y = (screen @ [0.2627, 0.6780, 0.0593])[..., None]
    scene = screen * np.maximum(y, 1e-9) ** (1 / 1.2 - 1)
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    return np.where(scene <= 1 / 12, np.sqrt(3 * scene), a * np.log(np.maximum(12 * scene - b, 1e-9)) + c)


def bands(colors):
    return np.repeat(np.repeat(np.asarray(colors, float)[None], W // 5, 1), H, 0).reshape(H, W, 3)


def write_heic(path, coded, transfer, primaries=9, **kw):
    px = (np.clip(coded, 0, 1) * 1023 + 0.5).astype(np.uint16) << 6
    im = pillow_heif.from_bytes("RGB;16", (W, H), px.tobytes())
    im.save(path, quality=100, chroma=444, color_primaries=primaries, transfer_characteristics=transfer,
            matrix_coefficients=9 if primaries == 9 else 1, full_range_flag=1, **kw)


def sample(a):
    if hasattr(a, "toImage"):
        a = a.toImage()
    if isinstance(a, QImage):
        w, h = a.width(), a.height()
        cs = [a.pixelColor(int((i + 0.5) * w / 5), h // 2) for i in range(5)]
        return np.array([(c.red(), c.green(), c.blue()) for c in cs])
    if a.dtype != np.uint8:
        a = linear_to_display_uint8(a, {})
    return np.array([a[a.shape[0] // 2, int((i + 0.5) * a.shape[1] / 5)][:3] for i in range(5)]).astype(int)


def everywhere(path, d):
    import rawviewer_share_agent as agent

    thumbs = ThumbnailExtractor()
    seen = {
        "viewer": loader.load_pixmap_safe(path),
        "viewer, reduced": loader.load_qimage_safe(path, max_edge=300),
        "thumbnail": thumbs.extract_thumbnail_from_image(path, 256),
        "tile": thumbs.extract_thumbnail_from_image(path, 256, target_size=QSize(200, 134)),
        "Adjust": UnifiedImageProcessor().decode_raw_edit_base(path, use_full_resolution=True),
    }
    for name, write in (("share", write_jpeg_proxy), ("assistant", agent.bake_preview_jpeg)):
        out = f"{d}/{name}.jpg"
        seen[name] = np.asarray(Image.open(out).convert("RGB")) if write(path, out) else None
    return {k: None if v is None else sample(v) for k, v in seen.items()}


def test_look(d):
    for name, transfer in (("PQ", PQ), ("HLG", HLG)):
        path = f"{d}/{name}.heic"
        write_heic(path, bands(encode(LIGHT, transfer)), transfer)
        with Image.open(path) as im:
            check(f"(the {name} file is 10 bit)", im.info["bit_depth"] == 10
                  and im.info["nclx_profile"]["transfer_characteristics"] == transfer)
        got = everywhere(path, d)
        ref = got["viewer"]
        wrong = {k: None if v is None else v.tolist() for k, v in got.items() if v is None or np.abs(v - ref).max() > 5}
        check(f"{name}: the same in tile, viewer, Adjust and shared copies", not wrong, wrong or ref.tolist())
        grey, skin, white, lamp, shadow = ref
        check(f"{name}: middle grey is middle grey", abs(grey.mean() - 118) <= 3 and np.ptp(grey) <= 3, grey)
        check(f"{name}: white is nearly full, with room above", 226 <= white.min() <= white.max() <= 236, white)
        check(f"{name}: a lamp is brighter still", 248 <= lamp.min() and lamp.min() > white.max(), lamp)
        check(f"{name}: skin keeps its hue", skin[0] > skin[1] > skin[2] and skin[0] - skin[2] > 40, skin)
        check(f"{name}: shadows stay dark", shadow.max() <= 14, shadow)


def test_smooth(d):
    """Brightness rises evenly from black to the brightest, in 10-bit steps."""
    for name, transfer in (("PQ", PQ), ("HLG", HLG)):
        profile = b"HDR:" + bytes((transfer, 9))
        for t, tol in ((np.uint8, 0), (np.uint16, 0)):
            top = np.iinfo(t).max
            ramp = np.repeat(np.arange(top + 1, dtype=t)[None, :, None], 3, 2)
            out = cp.to_srgb(ramp, profile)[0, :, 1].astype(int)
            check(f"{name} {t.__name__}: never darker for more light", np.diff(out).min() >= -tol and out[0] == 0
                  and out[-1] == top, (out[0], out[-1]))
        ten = np.repeat((np.arange(1024, dtype=np.uint16) * 64)[None, :, None], 3, 2)
        step = np.diff(cp.to_srgb(ten, profile)[0, :, 1].astype(int)).max() / 257
        check(f"{name}: no jump between 10-bit steps", step < 1.6, step)
    p3 = cp.to_srgb(np.full((2, 2, 3), 38000, np.uint16), b"HDR:\x10\x0c")
    check("grey stays grey with Display P3 primaries", np.ptp(p3) <= 3, np.ptp(p3))


def test_ordinary_untouched(d):
    """SDR HEIC, 8 and 10 bit, and one with a gain map as phones write it."""
    greys = np.array([(v, v, v) for v in (0, 64, 128, 192, 255)]) / 255.0
    write_heic(d + "/sdr10.heic", bands(greys), 13, primaries=1)
    px = Image.fromarray((bands(greys) * 255 + 0.5).astype(np.uint8))
    px.save(d + "/sdr8.heic", quality=100)
    for f in ("sdr10.heic", "sdr8.heic"):
        check(f"{f} has no profile", cp.file_profile(d + "/" + f) is None)
        got = everywhere(d + "/" + f, d)
        want = np.array([[v] * 3 for v in (0, 64, 128, 192, 255)])
        wrong = {k: v.tolist() for k, v in got.items() if np.abs(v - want).max() > 2}
        check(f"{f} is shown as it is", not wrong, wrong)

    class Phone:
        """An iPhone photo: Display P3, SDR, the HDR part in a separate map."""
        info = {"icc_profile": cp._named_icc(cp._NAMED.DisplayP3), "aux": {"urn:com:apple:photo:2020:aux:hdrgainmap": [2]},
                "nclx_profile": {"color_primaries": 12, "transfer_characteristics": 13}}
        format = "HEIF"

    check("a photo with a gain map keeps its own profile", cp.picture_profile(Phone) == Phone.info["icc_profile"])


def test_avif(d):
    if not features.check("avif"):
        print("skip  AVIF: this Pillow has no encoder")
        return
    im = Image.fromarray((bands(encode(LIGHT, PQ)) * 255 + 0.5).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "AVIF", quality=100, subsampling="4:4:4")
    data = bytearray(buf.getvalue())
    at = data.find(b"colrnclx")
    data[at + 8 : at + 12] = struct.pack(">HH", 9, PQ)
    path = d + "/pq.avif"
    with open(path, "wb") as fh:
        fh.write(data)
    got = everywhere(path, d)
    ref = got["viewer"]
    wrong = {k: None if v is None else v.tolist() for k, v in got.items() if v is None or np.abs(v - ref).max() > 6}
    check("PQ AVIF: the same everywhere", not wrong, wrong or ref.tolist())
    check("PQ AVIF: right brightness", abs(ref[0].mean() - 118) <= 5 and 224 <= ref[2].min() <= 238, ref.tolist())
    for bad in (b"", b"\0" * 40, bytes(data[:60]), bytes(data[: at + 9])):
        check("a damaged file does no harm", cp._nclx_of_main_picture(bad) is None)


def test_saved_tiles_refreshed(d):
    from image_cache import ImageCache

    store, photo = d + "/cache", d + "/x.heic"
    with open(photo, "wb") as fh:
        fh.write(b"x" * 50)
    buf = io.BytesIO()
    Image.new("RGB", (60, 40)).save(buf, "JPEG")
    cache = ImageCache(store, persistent_cache_enabled=True)
    cache.disk_grid_cache.put(photo, buf.getvalue())
    cache.close()
    with open(store + "/picture_color_ver.txt", "w") as fh:
        fh.write("1")  # as the version before this one left it
    cache = ImageCache(store, persistent_cache_enabled=True)
    check("tiles saved before are made again", cache.disk_grid_cache.get(photo) is None)
    cache.disk_grid_cache.put(photo, buf.getvalue())
    cache.close()
    cache = ImageCache(store, persistent_cache_enabled=True)
    check("once", cache.disk_grid_cache.get(photo) is not None)
    cache.close()


def main():
    pillow_heif.register_heif_opener()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for t in (test_look, test_smooth, test_ordinary_untouched, test_avif, test_saved_tiles_refreshed):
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
