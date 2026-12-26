"""Colour profiles of ordinary pictures (JPEG, HEIC, PNG, WebP, TIFF).

Everything the app shows, edits and exports is sRGB. A picture saved in Display
P3 (phones), Adobe RGB or ProPhoto has other numbers for the same colours, so
it is converted when it is read; shown as it stands it looks dull or off.

``picture_profile`` / ``file_profile`` give None for the many pictures that are
sRGB already: those are left exactly as they are, and cost nothing.

HDR photos (HEIC, HIF and AVIF stored in PQ or HLG) have no ICC profile: they
get a short made-up one here (``_HDR_MARK``) and are toned down for an ordinary
screen by the same ``to_srgb``, so they look alike everywhere.
Safe on any thread: QImage and QColorSpace, never QPixmap.
"""

import io
import logging
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Optional

import numpy as np
from PyQt6.QtGui import QColorSpace, QImage

logger = logging.getLogger(__name__)

_NAMED = QColorSpace.NamedColorSpace


@lru_cache(maxsize=None)
def _named_icc(space: QColorSpace.NamedColorSpace) -> bytes:
    return bytes(QColorSpace(space).iccProfile())


def srgb_icc() -> bytes:
    """The profile to put in exported files (480 bytes, the same every time)."""
    return _named_icc(_NAMED.SRgb)


def picture_profile(im) -> Optional[bytes]:
    """The profile an open Pillow image must be converted from, or None."""
    try:
        icc = im.info.get("icc_profile")
        primaries, transfer = _coded_colours(im)
        if transfer in (_PQ, _HLG):
            return _HDR_MARK + bytes((transfer, primaries if primaries in _PRIMARIES else 9))
        if not icc:
            if primaries == 12 and transfer in (2, 13):
                icc = _named_icc(_NAMED.DisplayP3)  # HEIC/AVIF without an ICC profile
            elif im.format in ("JPEG", "MPO"):
                # Cameras set to Adobe RGB say so in EXIF only.
                if im.getexif().get_ifd(0xA005).get(1) == "R03":
                    icc = _named_icc(_NAMED.AdobeRgb)
        return icc if icc and _differs_from_srgb(bytes(icc)) else None
    except Exception:
        logger.debug("colour profile not read", exc_info=True)
        return None


def is_hdr(profile: Optional[bytes]) -> bool:
    """Whether ``picture_profile`` found a photo stored in PQ or HLG."""
    return bool(profile) and profile.startswith(_HDR_MARK)


def _coded_colours(im) -> tuple:
    """Colour primaries and transfer curve a HEIC or AVIF states as numbers (H.273)."""
    nclx = im.info.get("nclx_profile")
    if nclx:
        return nclx.get("color_primaries", 2), nclx.get("transfer_characteristics", 2)
    if getattr(im, "format", None) == "AVIF":  # Pillow's reader does not tell
        name = getattr(im, "filename", "")
        if name:
            with open(name, "rb") as fh:
                return _nclx_of_main_picture(fh.read(1 << 20)) or (2, 2)
    return 2, 2


def _boxes(data: bytes, at: int, end: int):
    """The (type, start, end) of the ISO media file boxes in part of a file."""
    while at + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, at)
        head = 8
        if size == 1 and at + 16 <= end:
            size, head = struct.unpack_from(">Q", data, at + 8)[0], 16
        stop = end if size == 0 else at + size
        if stop < at + head:
            return
        yield kind, at + head, min(stop, end)
        at = stop


def _nclx_of_main_picture(data: bytes) -> Optional[tuple]:
    """Primaries and transfer from the ``colr`` box of an AVIF's main picture.

    A file may hold several (a gain map has its own), so follow the list of
    which property belongs to which picture.
    """
    try:
        meta = next(b for b in _boxes(data, 0, len(data)) if b[0] == b"meta")
        parts = {k: (a, b) for k, a, b in _boxes(data, meta[1] + 4, meta[2])}
        at = parts[b"pitm"][0]
        main = struct.unpack_from(">H" if data[at] == 0 else ">I", data, at + 4)[0]
        found = {k: (a, b) for k, a, b in _boxes(data, *parts[b"iprp"])}
        properties = list(_boxes(data, *found[b"ipco"]))
        at = found[b"ipma"][0]
        wide_id, wide_index = data[at] > 0, data[at + 3] & 1
        count = struct.unpack_from(">I", data, at + 4)[0]
        at += 8
        for _ in range(count):
            item = struct.unpack_from(">I" if wide_id else ">H", data, at)[0]
            at += 4 if wide_id else 2
            many = data[at]
            at += 1
            for _ in range(many):
                if wide_index:
                    index = struct.unpack_from(">H", data, at)[0] & 0x7FFF
                    at += 2
                else:
                    index = data[at] & 0x7F
                    at += 1
                if item != main or not 0 < index <= len(properties):
                    continue
                kind, start, _end = properties[index - 1]
                if kind == b"colr" and data[start : start + 4] == b"nclx":
                    return struct.unpack_from(">HH", data, start + 4)
    except (StopIteration, KeyError, IndexError, struct.error):
        pass
    return None


def file_profile(file_path: str) -> Optional[bytes]:
    """``picture_profile`` of a file. Reads the header only."""
    try:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = 200_000_000  # as the loaders: phones make 200 MP photos
        with Image.open(file_path) as im:
            return picture_profile(im)
    except Exception:
        return None


@lru_cache(maxsize=32)
def _differs_from_srgb(icc: bytes) -> bool:
    """Whether converting changes anything. Not for grey or CMYK profiles."""
    if icc[16:20] != b"RGB ":
        return False
    steps = np.linspace(0, 255, 9).round().astype(np.uint8)
    cube = np.stack(np.meshgrid(steps, steps, steps), axis=-1).reshape(27, 27, 3)
    try:
        moved = np.abs(to_srgb(cube, icc).astype(int) - cube).max()
    except Exception:
        logger.info("unusable colour profile ignored", exc_info=True)
        return False
    return bool(moved > 3)


@lru_cache(maxsize=32)
def _qt_space(icc: bytes) -> Optional[QColorSpace]:
    space = QColorSpace.fromIccProfile(icc)
    return space if space.isValid() else None


@lru_cache(maxsize=8)
def _lcms_transform(icc: bytes):
    """For the profiles Qt cannot read (some scanners' and printers')."""
    from PIL import ImageCms

    return ImageCms.buildTransform(
        ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), "RGB", "RGB"
    )


@lru_cache(maxsize=4)
def _lcms_grid(icc: bytes):
    """A table of ``_lcms_transform``, which takes 8-bit pixels only, for deeper ones."""
    from PIL import Image, ImageCms

    from raw_lut import CubeLUT

    n = 52  # every fifth 8-bit value: exact at each point
    steps = np.arange(n, dtype=np.uint8) * 5
    blue, green, red = np.meshgrid(steps, steps, steps, indexing="ij")
    points = Image.fromarray(np.stack([red, green, blue], -1).reshape(n, n * n, 3))
    grid = np.array(ImageCms.applyTransform(points, _lcms_transform(icc)), np.float32)
    ends = np.zeros(3, np.float32), np.ones(3, np.float32)
    return CubeLUT("", n, grid.reshape(n, n, n, 3) / 255.0, *ends)


def to_srgb(rgb: np.ndarray, icc: Optional[bytes]) -> np.ndarray:
    """Encoded RGB pixels (H, W, 3; uint8 or uint16) in sRGB, same type."""
    if not icc:
        return rgb
    if is_hdr(icc):
        return _hdr_to_srgb(rgb, *icc[len(_HDR_MARK) :])
    h, w = rgb.shape[:2]
    space = _qt_space(icc)
    if space is None:
        if rgb.dtype != np.uint8:
            from raw_lut import apply_cube_lut

            out = apply_cube_lut(rgb.astype(np.float32) / np.float32(65535.0), _lcms_grid(icc))
            return (out * 65535.0 + 0.5).astype(np.uint16)
        from PIL import Image, ImageCms

        return np.array(ImageCms.applyTransform(Image.fromarray(rgb), _lcms_transform(icc)))
    if rgb.dtype == np.uint8:
        rgb = np.ascontiguousarray(rgb)
        # Four bytes a pixel: Qt converts those ten times as fast.
        image = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).convertToFormat(
            QImage.Format.Format_RGBX8888
        )
    else:
        wide = np.full((h, w, 4), 65535, np.uint16)
        wide[..., :3] = rgb
        image = QImage(wide.data, w, h, w * 8, QImage.Format.Format_RGBX64)
    image.setColorSpace(space)
    image.convertToColorSpace(QColorSpace(_NAMED.SRgb))
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    # Always a copy: the pixels go with ``image``.
    return np.array(np.frombuffer(bits, rgb.dtype).reshape(h, w, 4)[..., :3], order="C")


def image_to_srgb(image: QImage, icc: Optional[bytes]) -> QImage:
    """``to_srgb`` for a QImage, with its transparency."""
    if not icc or image.isNull():
        return image
    n = 4 if image.hasAlphaChannel() else 3
    kind = QImage.Format.Format_RGBA8888 if n == 4 else QImage.Format.Format_RGB888
    image = image.convertToFormat(kind)
    w, h, step = image.width(), image.height(), image.bytesPerLine()
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    pixels = np.frombuffer(bits, np.uint8).reshape(h, step)[:, : w * n].reshape(h, w, n)
    out = to_srgb(pixels[..., :3], icc)
    if n == 4:
        out = np.dstack([out, pixels[..., 3]])
    return QImage(out.data, w, h, w * n, kind).copy()


# HDR ------------------------------------------------------------------------

_PQ, _HLG = 16, 18  # H.273 transfer curves
_HDR_MARK = b"HDR:"
_WHITE_NITS = 203.0  # diffuse white in HDR pictures (ITU-R BT.2408)
_HLG_PEAK = 1000.0 / _WHITE_NITS
# x and y of red, green and blue; white is D65 for all of them.
_PRIMARIES = {
    1: ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    9: ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
    12: ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
}
# Where highlights start to be held back (1.0 = diffuse white). White itself
# comes out at 231 of 255, 1000 nits at 251.
_KNEE = 0.6


def _to_xyz(primaries: int) -> np.ndarray:
    xyz = np.array([(x / y, 1.0, (1.0 - x - y) / y) for x, y in _PRIMARIES[primaries]]).T
    white = np.array([0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290])
    return xyz * np.linalg.solve(xyz, white)


@lru_cache(maxsize=4)
def _hdr_light(transfer: int, top: int) -> np.ndarray:
    """Light for each stored value. PQ: 1.0 is diffuse white. HLG: 1.0 is the peak."""
    v = np.linspace(0.0, 1.0, top + 1)
    if transfer == _PQ:
        m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
        p = v ** (1.0 / m2)
        light = (np.maximum(p - c1, 0.0) / (c2 - c3 * p)) ** (1.0 / m1) * (10000.0 / _WHITE_NITS)
    else:
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        light = np.where(v <= 0.5, v * v / 3.0, (np.exp((v - c) / a) + b) / 12.0)
    return light.astype(np.float32)


@lru_cache(maxsize=2)
def _srgb_codes(top: int) -> np.ndarray:
    """sRGB value for each of 65536 steps of light."""
    x = np.linspace(0.0, 1.0, 65536)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)
    return (y * top + 0.5).astype(np.uint8 if top == 255 else np.uint16)


def _hold_back(x: np.ndarray, peak: float) -> np.ndarray:
    """Light as it is up to ``_KNEE``, then an ever flatter curve; ``peak`` becomes 1.0."""
    t = np.maximum((x - _KNEE) * (1.0 / (1.0 - _KNEE)), 0.0)
    far = (peak - _KNEE) / (1.0 - _KNEE)
    return np.minimum(x, _KNEE) + (1.0 - _KNEE) * t * (1.0 + t / (far * far)) / (1.0 + t)


def _hdr_to_srgb(rgb: np.ndarray, transfer: int, primaries: int) -> np.ndarray:
    """PQ or HLG pixels as an ordinary picture, same type.

    Everything up to skin and clouds keeps its brightness; what is brighter
    than white is pressed into the last steps instead of being cut off.
    """
    import cv2

    top = int(np.iinfo(rgb.dtype).max)
    light, codes = _hdr_light(transfer, top), _srgb_codes(top)
    xyz = _to_xyz(primaries)
    matrix = (np.linalg.inv(_to_xyz(1)) @ xyz).astype(np.float32)
    luma = xyz[1:2].astype(np.float32)
    peak = _HLG_PEAK if transfer == _HLG else 10000.0 / _WHITE_NITS
    out = np.empty(rgb.shape, rgb.dtype)

    def band(y0: int) -> None:
        x = light[rgb[y0 : y0 + 128]]
        if transfer == _HLG:  # the curve of a 1000-nit screen (BT.2100)
            y = cv2.transform(x, luma).reshape(x.shape[:2])
            x *= (np.maximum(y, 1e-6) ** 0.2 * _HLG_PEAK)[..., None]
        x = np.maximum(cv2.transform(x, matrix), 0.0)
        # Half by the strongest channel, which keeps the hue, half channel by
        # channel, which lets very bright colours go towards white as film does.
        most = np.maximum(x.max(axis=2), 1e-6)
        x = 0.5 * (x * (_hold_back(most, peak) / most)[..., None] + _hold_back(x, peak))
        out[y0 : y0 + 128] = codes[(np.minimum(x, 1.0) * 65535.0 + 0.5).astype(np.uint16)]

    rows = range(0, rgb.shape[0], 128)
    if len(rows) > 2:
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            list(pool.map(band, rows))
    else:
        for y0 in rows:
            band(y0)
    return out
