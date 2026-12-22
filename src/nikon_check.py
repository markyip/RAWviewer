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

# Codes per code length (1, 2, ...), then the difference sizes they stand for,
# shortest code first. Nikon's fixed lossless tables, by bits per sample.
_CODES = {
    12: ((0, 1, 4, 2, 3, 1, 2), (5, 4, 6, 3, 7, 2, 8, 1, 9, 0, 10, 11, 12)),
    14: ((0, 1, 4, 2, 2, 3, 1, 2), (7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14)),
}


class _Coded(NamedTuple):
    offset: int  # where the coded data starts in the file
    size: int  # and its length in bytes
    bits_per_sample: int
    start: tuple  # what the first two pixels of rows 0 and 1 are coded against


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


def _coded_data(data: Any, height: int, width: int) -> Optional[_Coded]:
    order = {b"II": "<", b"MM": ">"}[bytes(data[:2])]
    main = _directory(data, 0, struct.unpack_from(order + "I", data, 4)[0], order)
    for offset in _values(data, main[0x14A], order):
        tags = _directory(data, 0, offset, order)
        if not {0x100, 0x101, 0x102, 0x103, 0x111, 0x117} <= tags.keys():
            continue
        w, h, bps, kind = (_values(data, tags[t], order)[0] for t in (0x100, 0x101, 0x102, 0x103))
        if (h, w, kind) == (height, width, _COMPRESSED):
            offsets, counts = (_values(data, tags[t], order) for t in (0x111, 0x117))
            if len(offsets) != 1 or len(counts) != 1 or offsets[0] + counts[0] > len(data):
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
    table = tags[0x96][2]
    if tuple(data[table : table + 2]) != _LOSSLESS:
        return None
    return _Coded(offsets[0], counts[0], bps, struct.unpack_from(order + "4H", data, table + 2))


def _codes(bits_per_sample: int) -> tuple[np.ndarray, np.ndarray]:
    """Code and code length for a difference of N significant bits (0: none)."""
    counts, sizes = _CODES[bits_per_sample]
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
