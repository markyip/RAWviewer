"""Width / height of photos, read from the first bytes of each file.

The gallery needs every photo's shape to place its rows. Learning a shape only
when the tile is decoded moved the whole page each time a portrait turned up.
Reading just the header takes well under a millisecond a file, so a folder is
known before the user scrolls to it.
"""

from __future__ import annotations

import logging
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Optional

logger = logging.getLogger(__name__)

_HEAD = 16384
_WORKERS = 4
_MAX_ENTRIES = 200_000

_shapes: dict[str, Optional[float]] = {}
_lock = threading.Lock()


class _File:
    """The head of a file in memory; anything further is read on demand."""

    def __init__(self, f):
        self._f = f
        self.head = f.read(_HEAD)

    def at(self, offset: int, size: int) -> bytes:
        if offset + size <= len(self.head):
            return self.head[offset : offset + size]
        self._f.seek(offset)
        data = self._f.read(size)
        if len(data) != size:
            raise ValueError("file ends early")
        return data


def _tiff_directory(data: _File, base: int, offset: int, order: str) -> dict:
    """Tag -> values, for the short and long integers of one directory."""
    (count,) = struct.unpack(order + "H", data.at(base + offset, 2))
    if count > 512:
        raise ValueError("not a TIFF directory")
    raw = data.at(base + offset + 2, 12 * count)
    tags = {}
    for i in range(count):
        tag, kind, n, value = struct.unpack_from(order + "HHI4s", raw, 12 * i)
        code, size = {3: ("H", 2), 4: ("I", 4), 13: ("I", 4)}.get(kind, ("", 0))
        if not size or not 0 < n <= 16:
            continue
        if n * size > 4:
            value = data.at(base + struct.unpack(order + "I", value)[0], n * size)
        tags[tag] = struct.unpack_from(f"{order}{n}{code}", value)
    return tags


def _tiff(data: _File, base: int = 0) -> tuple[int, int, int]:
    """(width, height, orientation); sizes 0 when the file does not say."""
    order = {b"II": "<", b"MM": ">"}[data.at(base, 2)]
    main = _tiff_directory(data, base, struct.unpack(order + "I", data.at(base + 4, 4))[0], order)
    width = height = 0
    for tags in [main] + [
        _tiff_directory(data, base, offset, order) for offset in main.get(0x14A, ())
    ]:
        w, h = tags.get(0x100, (0,))[0], tags.get(0x101, (0,))[0]
        if w * h > width * height:
            width, height = w, h
    return width, height, main.get(0x112, (1,))[0]


def _jpeg(data: _File, base: int = 0) -> tuple[int, int, int]:
    if data.at(base, 2) != b"\xff\xd8":
        raise ValueError("not a JPEG")
    pos, orientation = base + 2, 1
    while True:
        marker, size = struct.unpack(">HH", data.at(pos, 4))
        if marker >> 8 != 0xFF:
            raise ValueError("lost in the JPEG")
        if marker == 0xFFE1 and data.at(pos + 4, 6) == b"Exif\0\0":
            try:
                orientation = _tiff(data, pos + 10)[2]
            except Exception:
                pass
        if 0xFFC0 <= marker <= 0xFFCF and marker not in (0xFFC4, 0xFFC8, 0xFFCC):
            height, width = struct.unpack(">HH", data.at(pos + 5, 4))
            return width, height, orientation
        pos += 2 + size


def _read(path: str) -> Optional[float]:
    with open(path, "rb", buffering=0) as f:
        data = _File(f)
        head = data.head
        if head[:2] == b"\xff\xd8":
            width, height, orientation = _jpeg(data)
        elif head[:4] in (b"II*\0", b"MM\0*"):
            width, height, orientation = _tiff(data)
        elif head[4:12] == b"ftypcrx ":  # Canon CR3
            width, height, orientation = _tiff(data, head.index(b"CMT1") + 4)
        elif head[:8] == b"FUJIFILM":
            width, height, orientation = _jpeg(data, struct.unpack_from(">I", head, 84)[0])
        else:
            return None
    if width <= 0 or height <= 0:
        return None
    return height / width if orientation in (5, 6, 7, 8) else width / height


def read_shape(path: str) -> Optional[float]:
    """Width / height as displayed, or None when it cannot be told cheaply."""
    try:
        return _read(path)
    except Exception:
        return None


def known_shape(path: str) -> Optional[float]:
    """The shape if it has been read; never touches the disk."""
    return _shapes.get(path)


def forget(path: str) -> None:
    """The file changed (rotated or replaced)."""
    with _lock:
        _shapes.pop(path, None)


def read_folder(
    paths: Iterable[str],
    done: Optional[Callable[[], None]] = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> None:
    """Read the shapes not known yet in the background, then call ``done()``
    from that thread. ``done`` is not called when nothing new was read."""
    missing = [p for p in paths if p not in _shapes]
    if not missing:
        return

    def one(path: str) -> None:
        if not cancelled():
            shape = read_shape(path)
            with _lock:
                if len(_shapes) >= _MAX_ENTRIES:
                    _shapes.clear()
                _shapes[path] = shape

    def run() -> None:
        try:
            with ThreadPoolExecutor(_WORKERS, thread_name_prefix="shapes") as pool:
                list(pool.map(one, missing))
            if done is not None and not cancelled():
                done()
        except Exception as exc:
            logger.warning("[SHAPES] Could not read photo shapes: %s", exc)

    threading.Thread(target=run, name="photo-shapes", daemon=True).start()
