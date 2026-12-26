#!/usr/bin/env python3
"""Exported photos keep the camera's information: from RAW files Pillow cannot open,
in every format, and from folders named in other alphabets."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import tifffile
from PIL import Image

import raw_edit_pipeline as pipeline
from card_ingest import read_ingest_info
from linear_dng import _copy_capture_metadata
from metadata_backend import (
    exiv2_image,
    has_pyexiv2,
    read_exif_orientation,
    read_exif_raw_string_dict,
    rotate_exif_orientation_meta_cw90,
)

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


if not has_pyexiv2():
    print("SKIP  metadata library is not available")
    sys.exit(0)

TAKEN = "2024:12:26 10:19:06"
TAGS = {
    "Exif.Image.Make": "NIKON CORPORATION",
    "Exif.Image.Model": "NIKON Z50_2",
    "Exif.Image.Orientation": "6",
    "Exif.Photo.DateTimeOriginal": TAKEN,
    "Exif.Photo.ExposureTime": "1/250",
    "Exif.Photo.LensModel": "NIKKOR Z DX 16-50mm",
    "Exif.Photo.ColorSpace": "65535",
    "Exif.Photo.PixelXDimension": "5600",
    "Exif.GPSInfo.GPSLatitudeRef": "N",
    "Exif.GPSInfo.GPSLatitude": "22/1 17/1 0/1",
}


def make_raw(path):
    """A TIFF marked as Nikon's own compression, which Pillow refuses like a real NEF."""
    tifffile.imwrite(path, np.zeros((16, 24, 3), np.uint8), photometric="rgb")
    with exiv2_image(path, write=True) as img:
        img.modify_exif(TAGS)
    with tifffile.TiffFile(path, mode="r+b") as tif:
        tif.pages[0].tags["Compression"].overwrite(34713)


tmp = tempfile.mkdtemp()
rng = np.random.default_rng(1)
rgb = rng.random((60, 40, 3)).astype(np.float32) * 0.5
exporters = {
    "jpg": pipeline.export_adjusted_jpeg,
    "webp": pipeline.export_adjusted_webp,
    "tif": pipeline.export_adjusted_tiff16,
}

# The last two have letters no single Windows code page holds together; the second has
# a character whose second byte is a backslash in the Traditional Chinese one.
for folder in ("plain", "許功蓋 照片", "фото 사진", "🙂 café"):
    label = ascii(folder)
    home = os.path.join(tmp, folder)
    os.makedirs(home)
    raw = os.path.join(home, "a.NEF")
    make_raw(raw)
    try:
        Image.open(raw).close()
        opened = True
    except Exception:
        opened = False
    check(f"{label}: Pillow cannot open the sample", not opened)
    check(f"{label}: its tags are read", (read_exif_raw_string_dict(raw) or {}).get("Exif.Photo.DateTimeOriginal") == TAKEN)

    for ext, export in exporters.items():
        out = os.path.join(home, "out." + ext)
        export(rgb, {}, out, source_path=raw, strip_gps=False)
        got = read_exif_raw_string_dict(out) or {}
        check(
            f"{label}: {ext} keeps camera, date, exposure, lens and place",
            all(got.get(k) == TAGS[k] for k in TAGS if k not in (
                "Exif.Image.Orientation", "Exif.Photo.ColorSpace", "Exif.Photo.PixelXDimension")),
            got,
        )
        check(f"{label}: {ext} is not marked to be turned", got.get("Exif.Image.Orientation", "1") == "1", got)
        check(f"{label}: {ext} does not claim the RAW's size", got.get("Exif.Photo.PixelXDimension") != "5600", got)

        bare = os.path.join(home, "bare." + ext)
        export(rgb, {}, bare, source_path=raw, copy_metadata=False)
        got = read_exif_raw_string_dict(bare) or {}
        check(f"{label}: {ext} has none of it when turned off", "Exif.Photo.DateTimeOriginal" not in got and "Exif.Image.Model" not in got, got)
        if ext != "tif":
            with Image.open(out) as a, Image.open(bare) as b:
                check(f"{label}: {ext} has the same picture", a.size == (40, 60) and np.array_equal(np.array(a), np.array(b)))

        export(rgb, {}, out, source_path=raw, strip_gps=True)
        got = read_exif_raw_string_dict(out) or {}
        check(
            f"{label}: {ext} leaves only the place out when asked",
            got.get("Exif.Photo.DateTimeOriginal") == TAKEN and not any("GPSInfo" in k for k in got),
            got,
        )

    dng = os.path.join(home, "merged.dng")
    tifffile.imwrite(dng, np.zeros((16, 24, 3), np.uint16), photometric="rgb")
    _copy_capture_metadata(raw, dng)
    check(f"{label}: a merged DNG keeps the date", (read_exif_raw_string_dict(dng) or {}).get("Exif.Photo.DateTimeOriginal") == TAKEN)

    photo = os.path.join(home, "rated.jpg")
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x0110] = "CamX"
    exif[0x0100], exif[0x0101] = 60, 40
    exif.get_ifd(0x8769).update({0x9003: TAKEN, 0xA002: 60, 0xA003: 40})
    Image.new("RGB", (60, 40), (90, 120, 30)).save(photo, exif=exif)
    with exiv2_image(photo, write=True) as img:
        img.modify_xmp({"Xmp.xmp.Rating": "4"})
    check(f"{label}: card import sees the rating", read_ingest_info(photo).rating == 4)
    for ext in ("jpg", "webp"):
        out = os.path.join(home, "portrait." + ext)
        exporters[ext](rgb, {}, out, source_path=photo)
        with Image.open(out) as im:
            got = im.getexif()
            check(f"{label}: {ext} of a portrait JPEG stays upright", got.get(0x0110) == "CamX" and got.get(0x0112, 1) == 1, dict(got))
            shot = got.get_ifd(0x8769)
            check(f"{label}: {ext} keeps its date", shot.get(0x9003) == TAKEN, shot)
            check(f"{label}: {ext} does not claim the old size", not ({0x0100, 0x0101} & set(got) or {0xA002, 0xA003} & set(shot)), (dict(got), shot))
    rotate_exif_orientation_meta_cw90(photo)
    check(f"{label}: turning a photo is saved", read_exif_orientation(photo) == 3)
    check(f"{label}: no stray files", not [n for n in os.listdir(home) if n.endswith(".tmp")])

print(f"{failures} failure(s)")
sys.exit(1 if failures else 0)
