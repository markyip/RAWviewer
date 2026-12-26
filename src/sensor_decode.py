"""Our own reader for sensor data: Sony ARW, Nikon NEF, Canon CR3 and DNG.

LibRaw reads these on one core (CR3 on four). The Rust versions
(``sensor_decode.rs``, ``canon_crx.rs``, ``lossless_jpeg.rs``) use every core and give the same samples; everything else about the photo (levels,
colour matrix, white balance, picture area) still comes from LibRaw, which
knows it as soon as it has read the header (``rawpy_gil.read_header``).

Covers Sony ARW, uncompressed and compressed (not the newer lossless kind);
Nikon NEF, lossless, 14-bit lossy and 14-bit uncompressed (not HE); Canon CR3,
lossless (not C-RAW); and DNG
with lossless JPEG data, as phones write it. Anything else, anything unusual and
anything damaged goes to LibRaw, which already reads C-RAW, Nikon HE and
compressed Fujifilm on several cores. ``RAWVIEWER_SENSOR_DECODE=0`` turns this off.
"""

from __future__ import annotations

import ctypes
import logging
import os
import struct
from typing import Any, Iterator, NamedTuple, Optional

import numpy as np

from nikon_check import _codes, _coded_data, _directory, _values
from rawviewer_core_bridge import _effective_threads, get_rust_core
from rust_mask_kernels import bayer_max

logger = logging.getLogger(__name__)

# The tags mostly sit at the start of the file; the sensor data is read on its own.
_HEAD_BYTES = 1 << 21
_EXTENSIONS = (".arw", ".cr3", ".dng", ".nef")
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


class _Crx(NamedTuple):
    offset: int
    size: int
    bits: int
    shape: tuple  # length of the marks, picture and tile size


def _boxes(head: bytes, at: int, end: int) -> Iterator[tuple]:
    """(type, content start, content end) of the MP4-style boxes in a CR3."""
    while at + 8 <= end:
        size, kind = struct.unpack_from(">I4s", head, at)
        start = at + 8
        if size == 1:
            size, start = struct.unpack_from(">Q", head, start)[0], at + 16
        if size < start - at:  # 0 means up to the end of the file: the picture data
            return
        yield kind, start, min(at + size, end)
        at += size


def _box(head: bytes, at: int, end: int, *names: bytes) -> Optional[tuple]:
    for name in names:
        found = next((b for b in _boxes(head, at, end) if b[0] == name), None)
        if found is None:
            return None
        at, end = found[1:]
    return at, end


def _canon_parts(head: bytes, file_size: int, height: int, width: int) -> Optional[_Crx]:
    """Where a CR3's lossless sensor data is; None for C-RAW and anything new."""
    moov = _box(head, 0, len(head), b"moov")
    if moov is None:
        return None
    for kind, at, end in _boxes(head, *moov):
        table = _box(head, at, end, b"mdia", b"minf", b"stbl") if kind == b"trak" else None
        about, where, sizes = ((_box(head, *table, n) for n in (b"stsd", b"co64", b"stsz")) if table else (None,) * 3)
        codec = head.find(b"CMP1", *about) if about else -1
        if codec < 0 or where is None or sizes is None:
            continue
        version, w, h, tile_w, tile_h = struct.unpack_from(">H2xIIII", head, codec + 8)
        bits, planes, kinds, _, header = struct.unpack_from(">4BI", head, codec + 28)
        # 0x40: four planes, red first. 0: lossless, no wavelet levels.
        if (h, w) != (height, width) or version != 0x100 or planes != 0x40 or kinds != 0 or not 8 <= bits <= 16:
            continue
        if min(tile_w, tile_h) < 2 or (w | h | tile_w | tile_h) & 1 or not 0 < header < 4096:
            return None
        count, offset = struct.unpack_from(">I", head, where[0] + 4)[0], struct.unpack_from(">Q", head, where[0] + 8)[0]
        size = struct.unpack_from(">I", head, sizes[0] + 4)[0] or struct.unpack_from(">I", head, sizes[0] + 12)[0]
        if count != 1 or size <= header or offset + size > file_size:
            return None
        return _Crx(offset, size, bits, (header, w, h, tile_w, tile_h))
    return None


def _canon_planes(marks: bytes, shape: tuple, size: int) -> Optional[np.ndarray]:
    """``Part`` of canon_crx.rs for every plane, from the marks in front of the data."""
    start, w, h, tile_w, tile_h = shape
    parts, at = [], 0
    for top in range(0, h, tile_h):
        for left in range(0, w, tile_w):
            mark, length, tile_size = struct.unpack_from(">HHI", marks, at)
            if (mark, length) != (0xFF01, 8):
                return None
            at, first = at + 12, start
            for plane in range(4):
                mark, length, plane_size, how = struct.unpack_from(">HHIB", marks, at)
                # 8: predicted from the row above, without rounding.
                if (mark, length) != (0xFF02, 8) or how != plane << 4 | 8:
                    return None
                mark, length, coded, detail = struct.unpack_from(">HHII", marks, at + 12)
                filler = detail & 0x7FFFF
                # 4: the step size that leaves the samples as they are.
                if (mark, length) != (0xFF03, 8) or detail >> 19 != 4 or coded != plane_size or filler >= coded:
                    return None
                at += 24
                parts.append((start, coded - filler, (top + plane // 2) * w + left + plane % 2,
                              min(tile_w, w - left) // 2, min(tile_h, h - top) // 2))
                start += coded
            if start - first != tile_size:
                return None
    return np.array(parts, np.uint64) if start <= size else None


def _canon(f: Any, found: _Crx, height: int, width: int) -> Optional[np.ndarray]:
    data = np.empty(found.size, np.uint8)
    if not _read_into(f, found.offset, data):
        return None
    parts = _canon_planes(data[: found.shape[0]].tobytes(), found.shape, found.size)
    if parts is None:
        return None
    out, whole = np.empty((height, width), np.uint16), ctypes.c_uint32()
    fn = get_rust_core().rv_canon_crx_decode
    p, n, u = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    fn.argtypes, fn.restype = [p, n, p, n, p, n, n, u, p, u], ctypes.c_int32
    rc = fn(data.ctypes.data, data.size, parts.ctypes.data, len(parts), out.ctypes.data, width, height, found.bits,
            ctypes.addressof(whole), _effective_threads(0))
    return _if_whole(f, out, rc, whole)


def _covered_black(full: np.ndarray, sizes: Any, header: Any) -> Optional[tuple]:
    """Black per colour as LibRaw takes it from a Canon sensor (crop_masked_pixels):
    the average of columns beside the picture that no light reaches. Which ones it
    knows for each model; without that it is all but two on either side."""
    top, left, width = int(sizes.top_margin), int(sizes.left_margin), int(sizes.width)
    if header.frame != (*full.shape, int(sizes.height), width, top, left) or header.mask[2:].any():
        return None
    first = int(header.mask[1, 1]) + 2
    spans = ((first, left + int(header.mask[0, 3]) - 2), (left + width + first, full.shape[1] + int(header.mask[1, 3])))
    total, count, zeros = np.zeros(4, np.int64), np.zeros(4, np.int64), 0
    for start, end in spans:
        area = full[top : top + int(sizes.height), max(start, 0) : max(end, 0)]
        if not area.size:
            continue
        zeros += area.size - int(np.count_nonzero(area))
        for y in (0, 1):
            for x in (0, 1):
                part = area[y::2, x::2]
                colour = header.pattern[y, (max(start, 0) - left + x) % 2]
                total[colour] += int(part.sum(dtype=np.int64))
                count[colour] += part.size
    if not count.all() or zeros >= count[0]:
        return None
    return tuple(int(v) for v in total // count)


def read_mosaic(file_path: str, height: int, width: int) -> Optional[np.ndarray]:
    """Every sample of the sensor as LibRaw's ``raw_image``, or None to use LibRaw."""
    kind = os.path.splitext(file_path)[1].lower()
    newest = "rv_canon_crx_decode" if kind == ".cr3" else "rv_lossless_jpeg_tiles"
    if kind not in _EXTENSIONS or getattr(get_rust_core(), newest, None) is None:
        return None
    try:
        with open(file_path, "rb", buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            find, decode = {".arw": (_sony_strip, _sony), ".dng": (_dng_tiles, _dng), ".nef": (_nikon_data, _nikon),
                            ".cr3": (_canon_parts, _canon)}[kind]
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
        kind = os.path.splitext(file_path)[1].lower()
        # A zero floor is a body whose level LibRaw does not know; its path repairs
        # it. In a DNG it means the level was taken off already. For most CR3 LibRaw
        # measures it after decoding, so all of them are 0 at this point.
        measure = kind == ".cr3" and max(header.black) == 0
        if min(header.black) <= 0 and kind != ".dng" and not measure:
            return None
        height, width = int(sizes.raw_height), int(sizes.raw_width)
        if (min(sizes.top_margin, sizes.left_margin) < 0 or min(sizes.height, sizes.width) <= 0
                or sizes.top_margin + sizes.height > height or sizes.left_margin + sizes.width > width):
            return None
        full = read_mosaic(file_path, height, width)
        if full is not None and measure:
            black = _covered_black(full, sizes, header)
            if black is None or min(black) <= 0:
                return None
            header = header._replace(black=black)
        return None if full is None else Sensor(full, header, sizes)
    except Exception as exc:
        logger.warning("[SENSOR] %s: using LibRaw (%s)", os.path.basename(file_path), exc)
        return None
