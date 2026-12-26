#!/usr/bin/env python3
"""Native metadata library: standard tags, MakerNote focus, writes, and fallbacks.

Real camera files are used when they are present. Olympus focus is also
covered with a synthetic MakerNote, because the OM-1 sample has no usable AF
point. Brands the current focus code does not support (Pentax and others)
are listed at the end.
"""
from __future__ import annotations

import os
import stat
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from metadata_backend import (  # noqa: E402
    exiv2_image,
    has_native_metadata,
    process_file_from_path,
    read_exif_orientation,
    read_exif_raw_string_dict,
    rotate_exif_orientation_meta_cw90,
)
from exif_subject_area import _get_focus_hint_sensor_space  # noqa: E402
from photo_info import write_info_to_export  # noqa: E402
from linear_dng import _copy_capture_metadata  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        FAILURES.append(name)


def sample_dir():
    for path in (
        os.environ.get("RAWVIEWER_META_SAMPLES", ""),
        "/tmp/raw-samples",
        os.path.join(ROOT, "testplan", "fixtures", "raw"),
    ):
        if path and os.path.isdir(path):
            return path
    return ""


def write_tiff_with_makernote(path, make, note, width=4000, height=3000):
    """Little-endian TIFF: Make, size, and an Exif MakerNote."""
    make_b = make.encode("ascii") + b"\0"
    # Layout: header, IFD0, Make bytes, Exif IFD, MakerNote bytes.
    ifd0_at = 8
    ifd0_count = 4
    ifd0_size = 2 + ifd0_count * 12 + 4
    make_at = ifd0_at + ifd0_size
    exif_at = make_at + len(make_b) + (len(make_b) % 2)
    exif_count = 3
    exif_size = 2 + exif_count * 12 + 4
    note_at = exif_at + exif_size

    def entry(tag, typ, count, value_or_off, inline=False):
        if inline:
            payload = struct.pack("<I", value_or_off)[:4]
            if typ == 3:
                payload = struct.pack("<H", value_or_off) + b"\0\0"
            return struct.pack("<HHI", tag, typ, count) + payload
        return struct.pack("<HHII", tag, typ, count, value_or_off)

    ifd0 = struct.pack("<H", ifd0_count)
    ifd0 += entry(0x010F, 2, len(make_b), make_at)
    ifd0 += entry(0x0100, 4, 1, width, inline=True)
    ifd0 += entry(0x0101, 4, 1, height, inline=True)
    ifd0 += entry(0x8769, 4, 1, exif_at)
    ifd0 += b"\0\0\0\0"

    exif = struct.pack("<H", exif_count)
    exif += entry(0xA002, 4, 1, width, inline=True)
    exif += entry(0xA003, 4, 1, height, inline=True)
    exif += entry(0x927C, 7, len(note), note_at)
    exif += b"\0\0\0\0"

    blob = b"II" + struct.pack("<HI", 42, ifd0_at) + ifd0 + make_b
    if len(make_b) % 2:
        blob += b"\0"
    blob += exif + note
    with open(path, "wb") as fh:
        fh.write(blob)


def panasonic_note(x_num=512, y_num=384, den=1024):
    header = b"Panasonic\0\0\0"
    ifd_at = 12
    data_at = ifd_at + 2 + 12 + 4
    ifd = struct.pack("<H", 1)
    ifd += struct.pack("<HHII", 0x004D, 5, 2, data_at)
    ifd += b"\0\0\0\0"
    data = struct.pack("<IIII", x_num, den, y_num, den)
    return header + ifd + data


def olympus_note(x_num=320, y_num=240, den=640):
    # OLYMPUS MakerNote: 8-byte signature, byte order, two bytes, IFD at 12.
    header = b"OLYMPUS\0II\0\0"
    ifd_at = 12
    data_at = ifd_at + 2 + 12 + 4
    ifd = struct.pack("<H", 1)
    ifd += struct.pack("<HHII", 0x0305, 10, 3, data_at)
    ifd += b"\0\0\0\0"
    data = struct.pack("<iiiiii", 0, 1, x_num, den, y_num, den)
    return header + ifd + data


if not has_native_metadata():
    print("SKIP  native metadata library is not built")
    sys.exit(0)

tmp = tempfile.mkdtemp(prefix="rvmeta_")

# --- JPEG / TIFF / WebP round trip ---
from PIL import Image
import numpy as np
import tifffile

jpg = os.path.join(tmp, "a.jpg")
Image.new("RGB", (48, 32), (20, 40, 60)).save(jpg, quality=90)
with exiv2_image(jpg, write=True) as img:
    img.modify_exif({
        "Exif.Image.Make": "TestCam",
        "Exif.Image.Orientation": "6",
        "Exif.Photo.DateTimeOriginal": "2026:01:02 03:04:05",
        "Exif.Photo.SubjectArea": "24 16 8 8",
    })
    img.modify_xmp({"Xmp.xmp.Rating": "4", "Xmp.dc.title": {'lang="x-default"': "Hello"}})
    img.modify_iptc({
        "Iptc.Envelope.CharacterSet": "\x1b%G",
        "Iptc.Application2.ObjectName": "Title",
        "Iptc.Application2.Byline": ["Ada"],
    })
got = read_exif_raw_string_dict(jpg) or {}
check("JPEG keeps Make and capture time", got.get("Exif.Image.Make") == "TestCam" and got.get("Exif.Photo.DateTimeOriginal") == "2026:01:02 03:04:05", got)
check("JPEG keeps SubjectArea", "24" in (got.get("Exif.Photo.SubjectArea") or ""), got.get("Exif.Photo.SubjectArea"))
with exiv2_image(jpg) as img:
    check("JPEG keeps XMP rating", str(img.read_xmp().get("Xmp.xmp.Rating")) == "4", img.read_xmp())
    iptc = img.read_iptc()
    check("JPEG keeps IPTC title and byline", iptc.get("Iptc.Application2.ObjectName") == "Title" and iptc.get("Iptc.Application2.Byline") == ["Ada"], iptc)

tif = os.path.join(tmp, "a.tif")
pixels = np.arange(24, dtype=np.uint16).reshape(4, 6)
tifffile.imwrite(tif, pixels, photometric="minisblack")
before = tifffile.imread(tif)
with exiv2_image(tif, write=True) as img:
    img.modify_exif({"Exif.Image.Make": "ScanCam", "Exif.Photo.DateTimeOriginal": "2026:02:03 04:05:06"})
after = tifffile.imread(tif)
got = read_exif_raw_string_dict(tif) or {}
check("TIFF keeps Make", got.get("Exif.Image.Make") == "ScanCam", got)
check("TIFF pixels stay the same", np.array_equal(before, after))

webp = os.path.join(tmp, "a.webp")
Image.new("RGB", (20, 16), (9, 8, 7)).save(webp, "WEBP")
with exiv2_image(webp, write=True) as img:
    img.modify_exif({"Exif.Image.Model": "WebCam"})
    img.modify_xmp({"Xmp.xmp.Label": "Red"})
got = read_exif_raw_string_dict(webp) or {}
check("WebP keeps Model", got.get("Exif.Image.Model") == "WebCam", got)

# --- export photo info, including JPEG IPTC ---
export = os.path.join(tmp, "export.jpg")
Image.new("RGB", (32, 24), (1, 2, 3)).save(export)
ok = write_info_to_export(export, {
    "title": "Harbour",
    "caption": "Evening",
    "creator": "Lee",
    "copyright": "Me",
    "capture_time": "2026-03-04T05:06:07",
})
check("export photo info writes", ok)
with exiv2_image(export) as img:
    exif = img.read_exif()
    iptc = img.read_iptc()
    xmp = img.read_xmp()
check("export writes EXIF artist", exif.get("Exif.Image.Artist") == "Lee", exif)
check("export writes JPEG IPTC", iptc.get("Iptc.Application2.ObjectName") == "Harbour", iptc)
check("export writes XMP title", "Harbour" in str(xmp.get("Xmp.dc.title")), xmp)

# --- write failures are visible ---
readonly = os.path.join(tmp, "locked.jpg")
Image.new("RGB", (8, 8), (0, 0, 0)).save(readonly)
os.chmod(readonly, stat.S_IREAD)
raised = False
try:
    with exiv2_image(readonly, write=True) as img:
        img.modify_exif({"Exif.Image.Make": "Nope"})
except Exception:
    raised = True
os.chmod(readonly, stat.S_IREAD | stat.S_IWRITE)
check("a failed EXIF write raises", raised)

raw_src = os.path.join(tmp, "src.NEF")
tifffile.imwrite(raw_src, np.zeros((8, 8, 3), np.uint8), photometric="rgb")
with exiv2_image(raw_src, write=True) as img:
    img.modify_exif({"Exif.Photo.DateTimeOriginal": "2026:04:05 06:07:08", "Exif.Image.Orientation": "6"})
orient_before = read_exif_orientation(raw_src)
raised = False
try:
    rotate_exif_orientation_meta_cw90(raw_src)
except RuntimeError:
    raised = True
check("orientation is not written back to the original RAW", raised and read_exif_orientation(raw_src) == orient_before)

bad_out = os.path.join(tmp, "missing-dir", "out.jpg")
raised = False
try:
    from raw_edit_pipeline import _copy_source_exif

    _copy_source_exif(raw_src, bad_out, strip_gps=False)
except ImportError:
    print("NOTE  export copy check skipped: raw_edit_pipeline dependencies are missing")
except Exception:
    raised = True
    check("copying EXIF onto a missing export raises", raised)
else:
    check("copying EXIF onto a missing export raises", raised)

dng = os.path.join(tmp, "out.dng")
tifffile.imwrite(dng, np.zeros((8, 8, 3), np.uint16), photometric="rgb")
_copy_capture_metadata(raw_src, dng)
check("linear DNG keeps the capture date", (read_exif_raw_string_dict(dng) or {}).get("Exif.Photo.DateTimeOriginal") == "2026:04:05 06:07:08")

# --- details=True stays on exifread; exifread remains the read fallback ---
phone = os.path.join(ROOT, "testplan", "fixtures", "phone_portrait.jpg")
if os.path.isfile(phone):
    tags = process_file_from_path(phone, details=True)
    check("details=True still returns exifread tags", bool(tags), tags)
    orient = read_exif_orientation(phone)
    check("phone JPEG orientation is read", orient in range(1, 9), orient)

env = os.environ.copy()
env["RAWVIEWER_RUST_META"] = "0"
env["RAWVIEWER_EXIF_BACKEND"] = "exifread"
env["PYTHONPATH"] = os.path.join(ROOT, "src")
probe = subprocess.run(
    [sys.executable, "-c",
     "from metadata_backend import has_native_metadata, process_file_from_path; "
     "import sys; p=sys.argv[1]; "
     "print('native', has_native_metadata()); "
     "print('tags', len(process_file_from_path(p)))",
     jpg],
    env=env, capture_output=True, text=True,
)
check("exifread fallback still reads when the native library is off",
      probe.returncode == 0 and "native False" in probe.stdout and "tags " in probe.stdout,
      probe.stdout + probe.stderr)

# --- synthetic MakerNotes for brands whose samples have no AF point ---
pana = os.path.join(tmp, "pana.RW2")
# RW2 is a TIFF variant; a plain TIFF named .RW2 is enough for the MakerNote reader
# only if the container is recognised. Use .TIF so the TIFF walker runs, with Panasonic Make.
pana = os.path.join(tmp, "pana.tif")
write_tiff_with_makernote(pana, "Panasonic", panasonic_note())
got = read_exif_raw_string_dict(pana) or {}
check("synthetic Panasonic AFPointPosition", got.get("Exif.Panasonic.AFPointPosition") == "512/1024 384/1024", got)
hint = _get_focus_hint_sensor_space(pana)
check("synthetic Panasonic focus hint", hint is not None and hint[1] == "maker_af", hint)

oly = os.path.join(tmp, "oly.tif")
write_tiff_with_makernote(oly, "OLYMPUS", olympus_note())
got = read_exif_raw_string_dict(oly) or {}
check("synthetic Olympus AFPointSelected", "320/640" in (got.get("Exif.Olympus.AFPointSelected") or ""), got)
hint = _get_focus_hint_sensor_space(oly)
check("synthetic Olympus focus hint", hint is not None and hint[1] == "maker_af", hint)

# --- real samples ---
samples = sample_dir()
covered = []
missing = []
expected = {
    "Canon-5D-Mark-IV.CR2": ("Canon", "Exif.Canon.AFImageWidth"),
    "Canon-EOS-R.CR3": ("Canon", "Exif.Canon.AFImageWidth"),
    "Nikon-Z6.NEF": ("Nikon", "Exif.Nikon3.AFInfo2"),
    "Sony-a7III.ARW": ("Sony", "Exif.Sony1.FocusLocation"),
    "Fujifilm-X-T4.RAF": ("Fuji", "Exif.Fujifilm.FocusPoint"),
    "Panasonic-G9.RW2": ("Panasonic", "Exif.Panasonic.AFPointPosition"),
    "OM-System-OM-1.ORF": ("OM System", "Exif.Olympus.AFPointSelected"),
}
if not samples:
    print("NOTE  no real RAW sample directory; synthetic MakerNotes still ran")
else:
    for name, (brand, key) in expected.items():
        path = os.path.join(samples, name)
        if not os.path.isfile(path):
            missing.append(name)
            continue
        got = read_exif_raw_string_dict(path) or {}
        check(f"{name}: Make and capture time", bool(got.get("Exif.Image.Make")) and bool(got.get("Exif.Photo.DateTimeOriginal")), list(got)[:8])
        check(f"{name}: {key}", bool(got.get(key)), got.get(key))
        hint = _get_focus_hint_sensor_space(path)
        if name == "Panasonic-G9.RW2":
            check(
                f"{name}: AFPointPosition matches the camera value",
                got.get(key) == "184/256 128/256",
                got.get(key),
            )
            check(f"{name}: focus hint", hint is not None and hint[1] == "maker_af", hint)
            check(
                f"{name}: focus box uses the sensor canvas",
                hint == ((3675, 1844, 216, 216), "maker_af", 5264, 3904),
                hint,
            )
        elif name == "OM-System-OM-1.ORF":
            print(f"NOTE  {name} has no usable AF point on this sample; hint={hint}")
        else:
            check(f"{name}: focus hint", hint is not None and hint[1] == "maker_af", hint)
        covered.append(brand)

heic = os.path.join(ROOT, "testplan", "fixtures", "phone_portrait.heic")
if os.path.isfile(heic):
    got = read_exif_raw_string_dict(heic) or {}
    print(f"NOTE  HEIC fixture returned {len(got)} tags")

print("covered real samples:", ", ".join(covered) or "(none)")
print("missing real samples:", ", ".join(missing) or "(none)")
print("brands not covered by a usable real AF point: OM System OM-1 sample")
print("brands the current focus code does not support: Pentax, Samsung, Sigma, Ricoh, Hasselblad, Phase One")

print(f"{len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)
