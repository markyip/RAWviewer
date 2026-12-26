"""Does a photo's file end too early? Read from its headers, without decoding.

Pillow and LibRaw both show what they can of a cut-off file (a grey area, or
the RAW's embedded preview) and report no error, so nobody would know that the
copy on this disk is broken. ``damage_note`` compares where the headers say the
picture data ends with where the file ends.

Safe on any thread, and cheap: a few small reads, except for a JPEG with
restart markers or with data after its end, which is searched once.
"""

from __future__ import annotations

import math
import os
import struct
import threading
from collections import OrderedDict
from typing import BinaryIO, Iterator, Optional

from raw_file_extensions import RAW_FILE_EXTENSIONS

EMPTY = "This file is empty (0 bytes)."
NO_DATA = "This file contains no picture data."
CUT_OFF = "This file is damaged: its end is missing, so part of the photo cannot be shown."

# A block that is this much short costs a row or two at most, and cameras round
# the sizes they write.
_SLACK = 4096
_CACHE_MAX = 4096
_CHUNK = 1 << 20

_cache: "OrderedDict[str, tuple]" = OrderedDict()
_cache_lock = threading.Lock()


def damage_note(path: str) -> str:
    """What is wrong with the file, as a short English sentence, or ``""``.

    ``""`` also for files it cannot judge: other formats, or unreadable ones.
    """
    try:
        st = os.stat(path)
    except (OSError, TypeError, ValueError):
        return ""
    stamp = (st.st_mtime_ns, st.st_size)
    key = os.path.normcase(os.path.abspath(path))
    with _cache_lock:
        known = _cache.get(key)
        if known is not None and known[0] == stamp:
            _cache.move_to_end(key)
            return known[1]
    try:
        note = _inspect(path, st.st_size)
    except OSError:
        return ""  # Unplugged card, no permission: not known, so not remembered.
    except (struct.error, IndexError, ValueError, OverflowError):
        note = ""
    with _cache_lock:
        _cache[key] = (stamp, note)
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
    return note


def _inspect(path: str, size: int) -> str:
    if size == 0:
        return EMPTY
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    is_raw = ext in RAW_FILE_EXTENSIONS
    if not is_raw and ext not in ("jpg", "jpeg"):
        return ""
    with open(path, "rb") as fh:
        head = fh.read(512)
        if not head.strip(b"\0"):
            return NO_DATA
        # By content, not by name: photos do get renamed.
        if head.startswith(b"\xff\xd8"):
            cut = _jpeg_is_cut(fh, size)
        elif not is_raw:
            cut = False
        elif head[4:8] == b"ftyp":
            cut = _bmff_is_cut(fh, size)
        elif head.startswith(b"FUJIFILMCCD-RAW"):
            # Offset and length of the preview, the metadata and the sensor data.
            cut = any(
                offset + length > size + _SLACK
                for offset, length in struct.iter_unpack(">II", head[84:108])
            )
        elif head[:4] in _TIFF_MAGIC:
            cut = _tiff_is_cut(fh, size, "<" if head[:1] == b"I" else ">")
        else:
            cut = False
    return CUT_OFF if cut else ""


# -- TIFF based RAW ------------------------------------------------------------

# Plain TIFF, Olympus (RO, RS) and Panasonic (U).
_TIFF_MAGIC = (b"II*\0", b"MM\0*", b"IIRO", b"IIRS", b"MMOR", b"IIU\0")
_TIFF_TYPES = {1: "B", 3: "H", 4: "I", 7: "B", 13: "I"}
_STRIPS, _TILES, _SUB_IFDS = (273, 279), (324, 325), 330
_PANA_OFFSETS, _PANA_BITS = 0x44, 0x46


def _tiff_is_cut(fh: BinaryIO, size: int, order: str) -> bool:
    """A strip or tile, or a directory of one, lies behind the end of the file.

    The JPEG tags (513, 514) are not looked at: programs that rewrite a RAW
    leave stale ones behind.
    """
    fh.seek(4)
    (first,) = struct.unpack(order + "I", fh.read(4))
    todo, seen = [(first, True)], set()
    while todo and len(seen) < 32:
        at, required = todo.pop()
        if at in seen or at == 0:
            continue
        seen.add(at)
        fh.seek(at)
        count = fh.read(2)
        entries = b""
        if len(count) == 2:
            wanted = 12 * struct.unpack(order + "H", count)[0]
            entries = fh.read(wanted + 4)
        if len(count) < 2 or len(entries) < wanted:
            if required:
                return True
            continue  # The "next directory" link of some cameras is garbage.
        tags = {}
        for i in range(0, wanted, 12):
            tag, kind, n = struct.unpack_from(order + "HHI", entries, i)
            if tag in (*_STRIPS, *_TILES, _SUB_IFDS, _PANA_OFFSETS, _PANA_BITS) and kind in _TIFF_TYPES:
                item = struct.Struct(order + _TIFF_TYPES[kind])
                length = item.size * n
                raw = entries[i + 8 : i + 8 + length]
                if length > 4:
                    (where,) = struct.unpack_from(order + "I", entries, i + 8)
                    if where + length > size:
                        return True
                    if n > 1 << 20:
                        continue
                    fh.seek(where)
                    raw = fh.read(length)
                tags[tag] = raw if kind == 7 else [v[0] for v in item.iter_unpack(raw)]
        for offsets, lengths in (_STRIPS, _TILES):
            for offset, length in zip(tags.get(offsets, ()), tags.get(lengths, ())):
                if offset + length > size + _SLACK:
                    return True
        # Panasonic: a 16-bit count, then the offset or the size in bits of each strip.
        offsets, bits = tags.get(_PANA_OFFSETS), tags.get(_PANA_BITS)
        if isinstance(offsets, bytes) and isinstance(bits, bytes):
            (n,) = struct.unpack_from(order + "H", offsets)
            for i in range(min(n, 8)):
                (offset,) = struct.unpack_from(order + "I", offsets, 2 + 4 * i)
                (length,) = struct.unpack_from(order + "I", bits, 2 + 4 * i)
                if offset + length // 8 > size + _SLACK:
                    return True
        todo += [(v, True) for v in tags.get(_SUB_IFDS, ())]
        if len(entries) == wanted + 4:
            todo.append((struct.unpack_from(order + "I", entries, wanted)[0], False))
    return False


# -- CR3 -------------------------------------------------------------------------


def _bmff_is_cut(fh: BinaryIO, size: int) -> bool:
    """A box is longer than the file, or the one with the picture never came."""
    at, has_data = 0, False
    while at + 8 <= size:
        fh.seek(at)
        head = fh.read(16)
        length, kind = struct.unpack_from(">I4s", head)
        if not kind.strip(b"\0"):
            break  # Padding behind the last box.
        if length == 1:
            (length,) = struct.unpack_from(">Q", head, 8)
        elif length == 0:
            length = size - at
        if length < 8:
            return False
        has_data |= kind == b"mdat"
        at += length
    return at > size or not has_data


# -- JPEG ------------------------------------------------------------------------


def _jpeg_is_cut(fh: BinaryIO, size: int) -> bool:
    scan = _read_jpeg_header(fh, size)
    if scan is None:
        return False
    if scan.start >= size:
        return True
    fh.seek(max(scan.start, size - _CHUNK // 16))
    tail_ended = fh.read().rstrip(b"\0").endswith(b"\xff\xd9")
    if not scan.restarts and tail_ended:
        return size - scan.start < scan.least_bytes
    # Motion Photos, MPF and gain maps go on after the photo's own end: look
    # for that. In picture data FF is always followed by 00 or a restart marker.
    marks, end = 0, -1
    for at, block in _blocks(fh, scan.start):
        end = block.find(b"\xff\xd9")
        part = block if end < 0 else block[:end]
        if scan.restarts:
            marks += sum(part.count(bytes((0xFF, 0xD0 + i))) for i in range(8))
        if end >= 0:
            end += at
            break
    if end < 0:
        return True
    return end - scan.start < scan.least_bytes or marks < scan.restarts


class _Scan:
    """``start`` of the picture data, and the least that has to follow it."""

    def __init__(self, start: int, least_bytes: int = 0, restarts: int = 0):
        self.start, self.least_bytes, self.restarts = start, least_bytes, restarts


def _read_jpeg_header(fh: BinaryIO, size: int) -> Optional[_Scan]:
    """Up to the first scan. None if this is no JPEG as we know it."""
    at, interval, frame, shortest = 2, 0, None, {}
    while True:
        fh.seek(at)
        head = fh.read(4)
        if len(head) < 4:
            return _Scan(size)
        if head[0] != 0xFF:
            return None
        if head[1] == 0xFF:  # fill byte
            at += 1
            continue
        marker, (length,) = head[1], struct.unpack(">H", head[2:])
        if marker == 0xD9 or length < 2:
            return None
        at += 2 + length
        if at >= size:
            return _Scan(size)
        if marker in (0xC0, 0xC1, 0xC4, 0xDA, 0xDD):
            body = fh.read(length - 2)
        if marker in (0xC0, 0xC1):
            height, width, parts = struct.unpack_from(">HHB", body, 1)
            frame = height, width, [(b >> 4, b & 15) for b in body[7 : 6 + 3 * parts : 3]]
        elif marker == 0xC4:
            while len(body) >= 17:
                lengths = body[1:17]
                if any(lengths):
                    shortest[body[0]] = next(i + 1 for i, n in enumerate(lengths) if n)
                body = body[17 + sum(lengths) :]
        elif marker == 0xDD:
            (interval,) = struct.unpack_from(">H", body)
        elif marker == 0xDA:
            return _least_scan(at, body, frame, interval, shortest)


def _least_scan(start: int, sos: bytes, frame, interval: int, shortest: dict) -> _Scan:
    """What a scan of the whole picture has at the very least.

    Only for a sequential photo in one scan; others just need an end marker.
    """
    if frame is None or sos[0] != len(frame[2]) or not frame[0] or not frame[1]:
        return _Scan(start)
    height, width, sampling = frame
    if len(sampling) == 1:
        sampling = [(1, 1)]
    h_max, v_max = max(h for h, _ in sampling), max(v for _, v in sampling)
    units = math.ceil(width / (8 * h_max)) * math.ceil(height / (8 * v_max))
    bits = 0
    for i, (h, v) in enumerate(sampling):
        tables = sos[2 + 2 * i]
        # Each block has one DC code and at least one AC code.
        bits += h * v * (shortest.get(tables >> 4, 1) + shortest.get(0x10 | tables & 15, 1))
    restarts = (units - 1) // interval if interval else 0
    return _Scan(start, units * bits // 8, restarts)


def _blocks(fh: BinaryIO, start: int) -> Iterator[tuple]:
    """(position, bytes) from ``start`` on, no marker split between two of them."""
    fh.seek(start)
    at, rest = start, b""
    while data := fh.read(_CHUNK):
        data = rest + data
        rest = data[-1:] if data[-1] == 0xFF else b""
        block = data[: len(data) - len(rest)]
        yield at, block
        at += len(block)
