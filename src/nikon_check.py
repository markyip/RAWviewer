"""Was a lossless compressed NEF decoded from an undamaged file?

A lossless NEF is one long run of variable-length codes with no checksum. A
bad byte puts the decoder out of step and everything after it is wrong, but a
decoder can carry on to the end without noticing, clipping what does not fit.

Nikon's coding has only one way to write a given picture, so coding the
decoded pixels again must give back the file, bit for bit. Anything the decoder
clipped, invented or skipped shows up as a difference. What stays unnoticed is
damage that is itself a valid picture; LibRaw cannot see that either.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any, NamedTuple, Optional

import numpy as np

from rawviewer_core_bridge import _effective_threads, get_rust_core

_COMPRESSED = 34713
_LOSSLESS = (0x46, 0x30)
# Lossy: fewer steps in the highlights, by a curve in the file.
_PACKED_14 = 10  # NEFCompression
_LOSSY = ((0x44, 0x20), (0x44, 0x40))

# Codes per code length (1, 2, ...), then the difference sizes they stand for,
# shortest code first. Nikon's fixed lossless tables, by bits per sample.
_CODES = {
    12: ((0, 1, 4, 2, 3, 1, 2), (5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12)),
    14: ((0, 1, 4, 2, 2, 3, 1, 2), (7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14)),
}

# 12-bit lossy files are left to LibRaw: there was no sample to check against.
_LOSSY_CODES = {
    14: ((0, 1, 4, 3, 1, 1, 1, 1, 1, 2), (5, 6, 4, 7, 8, 3, 9, 2, 1, 0, 10, 11, 12, 13, 14)),
}


class _Coded(NamedTuple):
    offset: int  # where the coded data starts in the file
    size: int  # and its length in bytes
    bits_per_sample: int
    start: tuple  # what the first two pixels of rows 0 and 1 are coded against
    curve: Optional[np.ndarray] = None  # lossy only: the real value of each coded one
    row_bytes: int = 0  # not coded at all: 14-bit samples side by side


def _directory(data: Any, base: int, offset: int, order: str) -> dict:
    """TIFF tags: tag -> (type, count, position of the value)."""
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 13: 4}
    (n,) = struct.unpack_from(order + "H", data, base + offset)
    tags = {}
    for i in range(n):
        at = base + offset + 2 + 12 * i
        tag, kind, count = struct.unpack_from(order + "HHI", data, at)
        pos = at + 8
        if sizes.get(kind, 1) * count > 4:
            pos = base + struct.unpack_from(order + "I", data, pos)[0]
        tags[tag] = (kind, count, pos)
    return tags


def _values(data: Any, entry: tuple, order: str) -> tuple:
    kind, count, pos = entry
    return struct.unpack_from(f"{order}{count}{ {3: 'H', 4: 'I', 13: 'I'}[kind] }", data, pos)


def _lossy_curve(data: Any, table: int, order: str, bits_per_sample: int, height: int) -> Optional[np.ndarray]:
    """Values between the points in the file are on straight lines."""
    (n,) = struct.unpack_from(order + "H", data, table + 10)
    (split,) = struct.unpack_from(order + "H", data, table + 562)
    top = 1 << bits_per_sample
    # Older bodies change to another code part-way down; LibRaw reads those.
    if n < 2 or 0 < split < height:
        return None
    step = top // (n - 1)
    if data[table + 1] == 0x40:
        step, top = step // 4, top // 4
    if step < 1 or (n - 1) * step != top:
        return None
    points = np.array(struct.unpack_from(f"{order}{n}H", data, table + 12), np.int64)
    at = np.arange(top)
    k, part = at // step, at % step
    curve = ((points[k] * (step - part) + points[k + 1] * part) // step).astype(np.uint16)
    while top > 2 and curve[top - 2] == curve[top - 1]:  # nothing codes these
        top -= 1
    return curve[:top].copy()


def _coded_data(data: Any, height: int, width: int, file_size: Optional[int] = None,
                every_kind: bool = False) -> Optional[_Coded]:
    """``data`` is the file, or its start when ``file_size`` is given.

    Lossless only, unless ``every_kind``: then also lossy and packed 14-bit.
    """
    file_size = len(data) if file_size is None else file_size
    order = {b"II": "<", b"MM": ">"}[bytes(data[:2])]
    main = _directory(data, 0, struct.unpack_from(order + "I", data, 4)[0], order)
    for offset in _values(data, main[0x14A], order):
        tags = _directory(data, 0, offset, order)
        if not {0x100, 0x101, 0x102, 0x103, 0x111, 0x117} <= tags.keys():
            continue
        w, h, bps, kind = (_values(data, tags[t], order)[0] for t in (0x100, 0x101, 0x102, 0x103))
        if (h, w, kind) == (height, width, _COMPRESSED):
            offsets, counts = (_values(data, tags[t], order) for t in (0x111, 0x117))
            if len(offsets) != 1 or len(counts) != 1 or offsets[0] + counts[0] > file_size:
                return None
            break
    else:
        return None
    exif = _directory(data, 0, _values(data, main[0x8769], order)[0], order)
    note = exif[0x927C][2]
    if bytes(data[note : note + 6]) != b"Nikon\0":
        return None
    base = note + 10
    order = {b"II": "<", b"MM": ">"}[bytes(data[base : base + 2])]
    tags = _directory(data, base, struct.unpack_from(order + "I", data, base + 4)[0], order)
    if every_kind and 0x96 not in tags and 0x93 in tags and _values(data, tags[0x93], order)[0] == _PACKED_14:
        row_bytes = counts[0] // height
        if bps != 14 or width % 4 or counts[0] % height or not 0 <= row_bytes - width * 7 // 4 < 64:
            return None
        return _Coded(offsets[0], counts[0], bps, (), None, row_bytes)
    table = tags[0x96][2]
    kind, curve = tuple(data[table : table + 2]), None
    if every_kind and kind in _LOSSY and bps in _LOSSY_CODES:
        curve = _lossy_curve(data, table, order, bps, height)
    if kind != _LOSSLESS and curve is None:
        return None
    return _Coded(offsets[0], counts[0], bps, struct.unpack_from(order + "4H", data, table + 2), curve)


def _codes(bits_per_sample: int, lossy: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Code and code length for a difference of N significant bits (0: none)."""
    counts, sizes = (_LOSSY_CODES if lossy else _CODES)[bits_per_sample]
    codes, lengths = np.zeros(32, np.uint32), np.zeros(32, np.uint32)
    code, k = 0, 0
    for i, n in enumerate(counts):
        code <<= 1
        for size in sizes[k : k + n]:
            codes[size], lengths[size] = code, i + 1
            code += 1
        k += n
    return codes, lengths


class LosslessNef:
    """The coded bytes of a lossless NEF, to check a decoded picture against."""

    def __init__(self, data: bytes, coded: _Coded):
        self._data = data
        self._coded = coded

    @classmethod
    def read(cls, file_path: str, height: int, width: int) -> Optional["LosslessNef"]:
        """None when the file cannot be checked: another kind of compression,
        an unknown layout, or no Rust library."""
        try:
            if getattr(get_rust_core(), "rv_nikon_codes_back", None) is None:
                return None
            with open(file_path, "rb") as f:
                data = f.read()
            coded = _coded_data(data, height, width)
            return cls(data, coded) if coded else None
        except Exception:
            return None

    def matches(self, sensor: np.ndarray) -> bool:
        """True when ``sensor`` (the whole sensor area) codes back to the file."""
        coded = self._coded
        if sensor.dtype != np.uint16 or int(sensor.max()) >> coded.bits_per_sample:
            return False
        sensor = np.ascontiguousarray(sensor)
        start = np.array(coded.start, np.uint16)
        codes, lengths = _codes(coded.bits_per_sample)
        strip = np.frombuffer(self._data, np.uint8, coded.size, coded.offset)
        result = ctypes.c_uint32()
        p, n = ctypes.c_void_p, ctypes.c_size_t
        fn = get_rust_core().rv_nikon_codes_back
        fn.argtypes = [p, n, n, p, p, p, p, n, p, ctypes.c_uint32]
        fn.restype = ctypes.c_int32
        rc = fn(sensor.ctypes.data, *sensor.shape, start.ctypes.data, codes.ctypes.data,
                lengths.ctypes.data, strip.ctypes.data, coded.size, ctypes.addressof(result),
                _effective_threads(0))
        return rc == 0 and result.value == 1
