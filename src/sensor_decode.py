"""Our own reader for sensor data: Sony ARW, Nikon NEF and DNG.

LibRaw reads these on one core. The Rust versions (``sensor_decode.rs``,
``lossless_jpeg.rs``) use every core and give the same samples; everything else about the photo (levels,
colour matrix, white balance, picture area) still comes from LibRaw, which
knows it as soon as it has read the header (``rawpy_gil.read_header``).

Covers Sony ARW, uncompressed and compressed (not the newer lossless kind);
Nikon NEF, lossless, 14-bit lossy and 14-bit uncompressed (not HE); and DNG
with lossless JPEG data, as phones write it. Anything else, anything unusual and
anything damaged goes to LibRaw, which already reads Canon CR3, Nikon HE and
compressed Fujifilm on several cores. ``RAWVIEWER_SENSOR_DECODE=0`` turns this off.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
from typing import Any, NamedTuple, Optional

import numpy as np

from nikon_check import _codes, _coded_data, _directory, _values
from rawviewer_core_bridge import _effective_threads, get_rust_core
from rust_mask_kernels import bayer_max

logger = logging.getLogger(__name__)

# The tags mostly sit at the start of the file; the sensor data is read on its own.
_HEAD_BYTES = 1 << 21
_EXTENSIONS = (".arw", ".dng", ".nef")
_SONY_CURVE = 0x7010
_UNCOMPRESSED, _SONY_PACKED = 1, 32767


class Sensor:
    """A photo's sensor data under the names ``rawpy.RawPy`` uses."""

    num_colors = 3

    def __init__(self, full: np.ndarray, header: Any, sizes: Any):
        top, left = int(sizes.top_margin), int(sizes.left_margin)
        self.sizes = sizes
        self.raw_image_visible = full[top : top + int(sizes.height), left : left + int(sizes.width)]
        self.raw_pattern = self.raw_colors_visible = header.pattern
        self.black_level_per_channel = list(header.black)
        self.white_level = header.white
        self.camera_whitebalance = list(header.camera_wb)
        self.rgb_xyz_matrix = header.xyz_to_cam
        self.color_matrix = header.cam_to_rgb


class _Strip(NamedTuple):
    offset: int
    size: int
    bits_per_sample: int
    compression: int
    curve: Optional[np.ndarray]


def _sony_curve(points: tuple) -> np.ndarray:
    """14-bit values of the 2048 packed ones: straight lines, each twice as steep."""
    ends = [0, *(p >> 2 & 0xFFF for p in points), 4095]
    curve = np.zeros(4096, np.int64)
    for i in range(5):
        curve[ends[i] + 1 : ends[i + 1] + 1] = 1 << i
    return np.cumsum(curve)[::2].astype(np.uint16)


def _sony_strip(head: bytes, file_size: int, height: int, width: int) -> Optional[_Strip]:
    if head[:2] != b"II":
        return None
    main = _directory(head, 0, struct.unpack_from("<I", head, 4)[0], "<")
    for offset in _values(head, main[0x14A], "<"):
        tags = _directory(head, 0, offset, "<")
        if not {0x100, 0x101, 0x102, 0x103, 0x111, 0x117} <= tags.keys():
            continue
        w, h, bps, kind = (_values(head, tags[t], "<")[0] for t in (0x100, 0x101, 0x102, 0x103))
        starts, counts = (_values(head, tags[t], "<") for t in (0x111, 0x117))
        if (h, w) != (height, width) or len(starts) != 1 or len(counts) != 1:
            continue
        need = height * width * (2 if kind == _UNCOMPRESSED else 1)
        if kind not in (_UNCOMPRESSED, _SONY_PACKED) or counts[0] != need or starts[0] + need > file_size:
            return None
        curve = None
        if kind == _SONY_PACKED:
            points = _values(head, tags[_SONY_CURVE], "<")
            if len(points) != 4 or list(points) != sorted(points):
                return None
            curve = _sony_curve(points)
        return _Strip(starts[0], need, bps, kind, curve)
    return None


class _Tiles(NamedTuple):
    starts: np.ndarray
    sizes: np.ndarray
    width: int
    height: int


def _dng_tiles(head: bytes, file_size: int, height: int, width: int) -> Optional[_Tiles]:
    """Where a DNG's lossless JPEG sensor data is; None for any other kind."""
    order = {b"II": "<", b"MM": ">"}[head[:2]]
    main = _directory(head, 0, struct.unpack_from(order + "I", head, 4)[0], order)
    inner = _values(head, main[0x14A], order) if 0x14A in main else ()
    for tags in (main, *(_directory(head, 0, at, order) for at in inner)):
        one = {t: _values(head, tags[t], order)[0]
               for t in (0x100, 0x101, 0x103, 0x106, 0x115, 0x116, 0x142, 0x143, 0xC617) if t in tags}
        # A colour filter picture of this size, one sample per pixel.
        if one.get(0x106) != 32803 or (one.get(0x101), one.get(0x100)) != (height, width):
            continue
        # Not a value table, or rows interleaved in some other order.
        if one.get(0x103) != 7 or one.get(0x115) != 1 or one.get(0xC617, 1) != 1 or 0xC618 in tags or 0xC71F in tags:
            return None
        tiled = 0x144 in tags
        starts, sizes = (np.array(_values(head, tags[t], order), np.uint64)
                         for t in ((0x144, 0x145) if tiled else (0x111, 0x117)))
        tw, th = (one[0x142], one[0x143]) if tiled else (width, one.get(0x116, height))
        if starts.size != sizes.size or int((starts + sizes).max()) > file_size:
            return None
        return _Tiles(starts, sizes, tw, th)
    return None


def _dng(f: Any, tiles: _Tiles, height: int, width: int) -> Optional[np.ndarray]:
    first = int(tiles.starts.min())
    data = np.empty(int((tiles.starts + tiles.sizes).max()) - first, np.uint8)
    if not _read_into(f, first, data):
        return None
    out = np.empty((height, width), np.uint16)
    starts, whole = tiles.starts - np.uint64(first), ctypes.c_uint32()
    fn = get_rust_core().rv_lossless_jpeg_tiles
    p, n = ctypes.c_void_p, ctypes.c_size_t
    fn.argtypes, fn.restype = [p, n, p, p, n, n, n, n, n, p, p, ctypes.c_uint32], ctypes.c_int32
    rc = fn(data.ctypes.data, data.size, starts.ctypes.data, tiles.sizes.ctypes.data, starts.size, tiles.width,
            tiles.height, width, height, out.ctypes.data, ctypes.addressof(whole), _effective_threads(0))
    return _if_whole(f, out, rc, whole)


def _if_whole(f: Any, out: np.ndarray, rc: int, whole: Any) -> Optional[np.ndarray]:
    if rc != 0:
        return None
    if not whole.value:
        logger.warning("[SENSOR] %s looks damaged, using LibRaw", os.path.basename(f.name))
        return None
    return out


def _read_into(f: Any, offset: int, out: np.ndarray) -> bool:
    f.seek(offset)
    view, done = memoryview(out).cast("B"), 0
    while done < len(view):
        got = f.readinto(view[done:])
        if not got:
            return False
        done += got
    return True


def _sony(f: Any, strip: _Strip, height: int, width: int) -> Optional[np.ndarray]:
    out = np.empty((height, width), np.uint16)
    if strip.compression == _UNCOMPRESSED:
        if not np.little_endian or not _read_into(f, strip.offset, out):
            return None
        peaks = bayer_max(out)
        return None if peaks is None or int(peaks.max()) >> 14 else out
    data = np.empty(strip.size, np.uint8)
    if not _read_into(f, strip.offset, data):
        return None
    fn = get_rust_core().rv_sony_packed_decode
    p, n = ctypes.c_void_p, ctypes.c_size_t
    fn.argtypes, fn.restype = [p, n, n, p, p, ctypes.c_uint32], ctypes.c_int32
    rc = fn(data.ctypes.data, width, height, strip.curve.ctypes.data, out.ctypes.data, _effective_threads(0))
    return out if rc == 0 else None


def _nikon_data(head: bytes, file_size: int, height: int, width: int) -> Any:
    return _coded_data(head, height, width, file_size, True)


def _nikon(f: Any, coded: Any, height: int, width: int) -> Optional[np.ndarray]:
    data = np.empty(coded.size, np.uint8)
    if not _read_into(f, coded.offset, data):
        return None
    out = np.empty((height, width), np.uint16)
    if coded.row_bytes:
        fn = get_rust_core().rv_unpack_14_bit
        fn.argtypes = [ctypes.c_void_p, *[ctypes.c_size_t] * 3, ctypes.c_void_p, ctypes.c_uint32]
        fn.restype = ctypes.c_int32
        rc = fn(data.ctypes.data, coded.row_bytes, width, height, out.ctypes.data, _effective_threads(0))
        return out if rc == 0 else None
    start = np.array(coded.start, np.uint16)
    lossy = coded.curve is not None
    codes, lengths = _codes(coded.bits_per_sample, lossy)
    whole = ctypes.c_uint32()
    fn = get_rust_core().rv_nikon_lossless_decode
    p, n, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    fn.argtypes, fn.restype = [p, n, n, n, p, p, p, u, p, u, p, p, u], ctypes.c_int32
    rc = fn(data.ctypes.data, data.size, width, height, start.ctypes.data, codes.ctypes.data, lengths.ctypes.data,
            coded.bits_per_sample, coded.curve.ctypes.data if lossy else None,
            len(coded.curve) if lossy else 1 << coded.bits_per_sample, out.ctypes.data, ctypes.addressof(whole), _effective_threads(0))
    return _if_whole(f, out, rc, whole)


def read_mosaic(file_path: str, height: int, width: int) -> Optional[np.ndarray]:
    """Every sample of the sensor as LibRaw's ``raw_image``, or None to use LibRaw."""
    kind = os.path.splitext(file_path)[1].lower()
    if kind not in _EXTENSIONS or getattr(get_rust_core(), "rv_lossless_jpeg_tiles", None) is None:
        return None
    try:
        with open(file_path, "rb", buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            find, decode = {".arw": (_sony_strip, _sony), ".dng": (_dng_tiles, _dng), ".nef": (_nikon_data, _nikon)}[kind]
            head = f.read(_HEAD_BYTES)
            try:
                found = find(head, size, height, width)
            except struct.error:  # some bodies write their tags after the picture
                f.seek(0)
                found = find(f.read(), size, height, width)
            return decode(f, found, height, width) if found else None
    except (OSError, KeyError, IndexError, OverflowError, ValueError, struct.error) as exc:
        logger.info("[SENSOR] %s: using LibRaw (%s)", os.path.basename(file_path), exc)
        return None


def read_sensor(file_path: str, opened: Any) -> Optional[Sensor]:
    """Sensor data and levels of ``file_path``, or None to use LibRaw.

    ``opened`` is the file's ``rawpy.RawPy``; its sizes are known before it decodes.
    """
    if os.environ.get("RAWVIEWER_SENSOR_DECODE", "1") == "0" or not file_path.lower().endswith(_EXTENSIONS):
        return None
    try:
        if opened.num_colors != 3:
            return None
        from rawpy_gil import read_header

        header = read_header(file_path)
        if header is None:
            return None
        sizes = opened.sizes
        # A zero floor is a body whose level LibRaw does not know; its path repairs
        # it. In a DNG it means the level was taken off already.
        if min(header.black) <= 0 and not file_path.lower().endswith(".dng"):
            return None
        height, width = int(sizes.raw_height), int(sizes.raw_width)
        if (min(sizes.top_margin, sizes.left_margin) < 0 or min(sizes.height, sizes.width) <= 0
                or sizes.top_margin + sizes.height > height or sizes.left_margin + sizes.width > width):
            return None
        full = read_mosaic(file_path, height, width)
        return None if full is None else Sensor(full, header, sizes)
    except Exception as exc:
        logger.warning("[SENSOR] %s: using LibRaw (%s)", os.path.basename(file_path), exc)
        return None
