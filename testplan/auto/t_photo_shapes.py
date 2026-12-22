"""Photo shapes come from the file head, and JPEG tiles from a reduced decode.

Both must agree with a full read of the picture for every orientation.
"""
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import photo_shapes as ps  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool) -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    if not ok:
        FAILURES.append(name)


def raw_like(order: str, orientation: int) -> bytes:
    """A RAW-style TIFF: small preview first, the sensor picture in a sub-directory."""
    def directory(*tags):
        body = struct.pack(order + "H", len(tags))
        for tag, kind, value in tags:
            packed = struct.pack(order + "HH", value, 0) if kind == 3 else struct.pack(order + "I", value)
            body += struct.pack(order + "HHI", tag, kind, 1) + packed
        return body + bytes(4)

    main = directory((0x100, 4, 160), (0x101, 4, 120), (0x112, 3, orientation), (0x14A, 4, 40_000))
    head = (b"II" if order == "<" else b"MM") + struct.pack(order + "HI", 42, 8) + main
    return head.ljust(40_000, b"\0") + directory((0x100, 4, 6000), (0x101, 4, 4000))


def main() -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from enhanced_raw_processor import ThumbnailExtractor, _jpeg_file_thumbnail, _qimage_to_rgb_array

    y, x = np.mgrid[0:1200, 0:1800]
    picture = Image.fromarray(np.dstack([x * 255 // 1799, y * 255 // 1199, (x + y) % 256 // 2]).astype(np.uint8))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shapes_ok = tiles_ok = True
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[0x112] = orientation
            path = tmp / f"{orientation}.jpg"
            # A long comment pushes the size past the part that is read first.
            picture.save(path, quality=95, exif=exif, comment=b"x" * 40_000)
            with Image.open(path) as im:
                full = ImageOps.exif_transpose(im)
                shapes_ok &= abs(ps.read_shape(str(path)) - full.width / full.height) < 1e-6
                full.thumbnail((512, 512), Image.Resampling.LANCZOS)
            tile = _jpeg_file_thumbnail(str(path), 512)
            tiles_ok &= tile is not None and tile.shape == (full.height, full.width, 3)
            tiles_ok &= np.abs(tile.astype(int) - np.asarray(full)).mean() < 4
        check("JPEG shape, all 8 orientations", shapes_ok)
        check("JPEG tile matches a full read, all 8 orientations", bool(tiles_ok))

        grey = tmp / "grey.jpg"
        picture.convert("L").save(grey)
        check("grey JPEG tile is RGB", _jpeg_file_thumbnail(str(grey), 512).shape == (341, 512, 3))
        cmyk = tmp / "cmyk.jpg"
        picture.convert("CMYK").save(cmyk)
        check("CMYK JPEG is left to the other readers", _jpeg_file_thumbnail(str(cmyk), 512) is None)

        for order in "<>":
            for orientation, want in ((1, 1.5), (6, 2 / 3), (8, 2 / 3), (3, 1.5)):
                path = tmp / "a.arw"
                path.write_bytes(raw_like(order, orientation))
                got = ps.read_shape(str(path))
                check(f"RAW shape {order} orientation {orientation}", got is not None and abs(got - want) < 1e-6)

        path = tmp / "cut.arw"
        path.write_bytes(raw_like("<", 1)[:30_000])
        check("a file cut short is unknown", ps.read_shape(str(path)) is None)
        path = tmp / "real_name.jpg"
        picture.save(path, format="WEBP")
        check("a WebP named .jpg is unknown", ps.read_shape(str(path)) is None)
        check("missing file is unknown", ps.read_shape(str(tmp / "none.jpg")) is None)

        reader = ThumbnailExtractor()
        for suffix, kind in ((".png", "PNG"), (".tif", "TIFF"), (".jpg", "WEBP")):
            path = tmp / f"other{suffix}"
            picture.save(path, format=kind)
            out = reader.extract_thumbnail_from_image(str(path), max_size=512)
            out = out if isinstance(out, np.ndarray) or out is None else _qimage_to_rgb_array(out)
            check(f"{kind} tile", out is not None and max(out.shape[:2]) == 512 and abs(int(out[-1, -1, 0]) - 255) < 6)

        paths = [str(tmp / f"{i}.jpg") for i in range(1, 9)]
        ready = threading.Event()
        ps.read_folder(paths, done=ready.set)
        check("a folder is read in the background", ready.wait(10) and all(ps.known_shape(p) for p in paths))
        again = threading.Event()
        ps.read_folder(paths, done=again.set)
        check("and only once", not again.wait(0.2))
        ps.forget(paths[0])
        check("until a photo changes", ps.known_shape(paths[0]) is None)
    del app
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
