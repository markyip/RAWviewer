#!/usr/bin/env python3
"""photo_health: cut-off photos are named, healthy ones are left alone.

Set RAWVIEWER_TEST_PHOTOS to folders (separated like PATH) to also check every
photo in them: whole it must be quiet, cut to 60 % it must be reported.
"""
import io
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from PIL import Image

import photo_health as ph
from raw_file_extensions import RAW_FILE_EXTENSIONS

FAILURES = []
TMP = tempfile.TemporaryDirectory()


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def note(name, data):
    path = os.path.join(TMP.name, name)
    with open(path, "wb") as fh:
        fh.write(data)
    return ph.damage_note(path)


def jpeg(pixels, **kw):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "JPEG", **kw)
    return out.getvalue()


def ifd(order, tags, following=0):
    body = struct.pack(order + "H", len(tags))
    for tag, value in tags:
        body += struct.pack(order + "HHII", tag, 4, 1, value)
    return body + struct.pack(order + "I", following)


def main() -> int:
    y, x = np.mgrid[:600, :900]
    photo = np.stack([x * 255 // 900, y * 255 // 600, (x * y) % 256], -1).astype(np.uint8)
    flat = np.zeros_like(photo)

    check("empty file", note("a.jpg", b"") == note("a.nef", b"") == ph.EMPTY)
    check("nothing but zeros", note("z.jpg", bytes(9000)) == note("z.cr3", bytes(9000)) == ph.NO_DATA)

    kinds = {
        "ordinary": jpeg(photo),
        "4:4:4": jpeg(photo, subsampling=0),
        "progressive": jpeg(photo, progressive=True),
        "grey": jpeg(photo[..., 0]),
        "one colour": jpeg(flat, quality=10, optimize=True),
        "one colour, grey": jpeg(flat[..., 0], quality=10, optimize=True),
        "restart markers": jpeg(photo, restart_marker_rows=1),
        "restart markers everywhere": jpeg(photo, restart_marker_blocks=1),
        "own thumbnail": jpeg(photo, exif=b"Exif\0\0" + jpeg(photo[::8, ::8])),
    }
    other = jpeg(photo[::4, ::4])
    for kind, data in kinds.items():
        check(f"JPEG, {kind}: healthy", note("ok.jpg", data) == "")
        check(f"JPEG, {kind}: with a second picture behind it", note("mpf.jpg", data + other) == "")
        check(f"JPEG, {kind}: with a video behind it", note("motion.jpg", data + b"\0\0\0\x18ftypmp42" + os.urandom(3 << 20)) == "")
        check(f"JPEG, {kind}: with zeros behind it", note("pad.jpg", data + bytes(70000)) == "")
        for share in (0.98, 0.5, 0.05):
            check(f"JPEG, {kind}: cut to {share:.0%}", note("cut.jpg", data[: int(len(data) * share)]) == ph.CUT_OFF)
        half = len(data) // 2
        check(f"JPEG, {kind}: second half is zeros", note("zeros.jpg", data[:half] + bytes(half)) == ph.CUT_OFF)
    marked = kinds["restart markers"]
    check("a short scan with an end marker", note("s.jpg", marked[: len(marked) // 2] + b"\xff\xd9") == ph.CUT_OFF)
    plain = kinds["ordinary"]
    start = plain.index(b"\xff\xda") + 14
    check("a scan that has hardly begun", note("s.jpg", plain[: start + 200] + b"\xff\xd9") == ph.CUT_OFF)

    data = bytes(range(1, 251)) * 400  # 100 000 bytes of "sensor data"
    for order, magic in (("<", b"II*\0"), (">", b"MM\0*"), ("<", b"IIRO")):
        sub = 8 + 2 + 12 + 4
        raw = magic + struct.pack(order + "I", 8) + ifd(order, [(330, sub)], following=0x7FFFFFF0)
        raw += ifd(order, [(273, 1000), (279, len(data))])
        raw = raw.ljust(1000, b"\1") + data
        check(f"TIFF based RAW {magic}: healthy", note("r.nef", raw) == "")
        check(f"TIFF based RAW {magic}: cut", note("r.nef", raw[:60000]) == ph.CUT_OFF)
        check(f"TIFF based RAW {magic}: directory missing", note("r.nef", raw[:30].ljust(sub, b"\1")) == ph.CUT_OFF)

    box = lambda kind, body: struct.pack(">I4s", 8 + len(body), kind) + body
    top = box(b"ftyp", b"crx \0\0\0\1") + box(b"moov", b"\1" * 500)
    big = struct.pack(">I4sQ", 1, b"mdat", 16 + len(data)) + data
    check("CR3: healthy", note("c.cr3", top + big) == "")
    check("CR3: with padding", note("c.cr3", top + big + bytes(64)) == "")
    check("CR3: cut in the picture", note("c.cr3", (top + big)[:50000]) == ph.CUT_OFF)
    check("CR3: cut before the picture", note("c.cr3", top) == ph.CUT_OFF)

    raf = b"FUJIFILMCCD-RAW ".ljust(84, b"\1") + struct.pack(">6I", 148, 50, 200, 50, 300, len(data))
    raf = raf.ljust(300, b"\1") + data
    check("RAF: healthy", note("f.raf", raf) == "")
    check("RAF: cut", note("f.raf", raf[:50000]) == ph.CUT_OFF)

    check("an unknown RAW is left alone", note("x.x3f", b"FOVb" + bytes(range(256))) == "")
    check("other formats are left alone", note("x.png", b"\x89PNG cut") == "")
    check("a HEIC named .jpg is left alone", note("h.jpg", b"\0\0\0\x18ftypheic" + b"\1" * 99) == "")
    check("a missing file is left alone", ph.damage_note(os.path.join(TMP.name, "no.jpg")) == "")

    seen = []
    inspect, ph._inspect = ph._inspect, lambda p, s: seen.append(p) or inspect(p, s)
    path = os.path.join(TMP.name, "again.jpg")
    note("again.jpg", plain[:5000])
    ph.damage_note(path)
    check("asked twice, read once", len(seen) == 1, seen)
    check("a repaired file is read again", note("again.jpg", plain) == "" and len(seen) == 2)
    ph._inspect = inspect

    for folder in filter(None, os.environ.get("RAWVIEWER_TEST_PHOTOS", "").split(os.pathsep)):
        for base, _dirs, names in os.walk(folder):
            for name in names:
                ext = os.path.splitext(name)[1].lower()
                if ext.lstrip(".") not in RAW_FILE_EXTENSIONS | {"jpg", "jpeg"}:
                    continue
                path = os.path.join(base, name)
                if ph.damage_note(path):
                    check(f"{path} is healthy", False, ph.damage_note(path))
                with open(path, "rb") as fh:
                    part = fh.read(os.path.getsize(path) * 6 // 10)
                if not note("cut" + ext, part):
                    check(f"{path} cut to 60 % is reported", False)

    TMP.cleanup()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
