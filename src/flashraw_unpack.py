"""Optional FlashRaw decoder for the sensor-data step of ``fast_raw_decode``.

Off unless ``RAWVIEWER_FLASHRAW=1``. Covers Sony ARW, Canon CR3 and Nikon NEF
(HE, HE*, lossless and uncompressed).

FlashRaw (Rust, https://github.com/ybouane/flashraw) reads these files several
times faster than LibRaw and gives the same sensor values. LibRaw still opens
the file and supplies the picture area and the embedded preview, and it takes
over whenever anything here is missing, unusual or damaged.

FlashRaw 0.7.0 decodes a damaged lossless NEF without reporting it, where
LibRaw refuses the file, so those pictures are checked against the file first
(``nikon_check``). Lossy compressed NEF cannot be checked and stays on LibRaw.
"""

from __future__ import annotations

import logging
import os
from typing import Any, NamedTuple, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Output is only checked against LibRaw's for this version
# (testplan/auto/t_flashraw_unpack.py).
VERSION = "0.7.0"

_VERIFIED = {
    ("ARW", "uncompressed"),
    ("ARW", "sony-arw2"),
    ("CR3", "canon-crx"),
    ("NEF", "uncompressed"),
    ("NEF", "nikon-he"),
    ("NEF", "nikon-huffman"),
}
_EXTENSIONS = (".arw", ".cr3", ".nef")

# LibRaw's channel numbers for an RGGB sensor: 3 is the green of the blue rows.
_RGGB = np.array([[0, 1], [3, 2]], dtype=np.int32)

_module: Any = None
_module_tried = False


class SensorData(NamedTuple):
    mosaic: np.ndarray  # uint16, LibRaw's visible area, C-contiguous copy
    pattern: np.ndarray  # 2x2 LibRaw channel indices at the visible origin
    black: np.ndarray  # per LibRaw channel
    white: float
    camera_wb: np.ndarray  # 4 values, green = 1
    xyz_to_cam: np.ndarray  # 3x3


def _enabled() -> bool:
    mode = os.environ.get("RAWVIEWER_FLASHRAW", "").strip().lower()
    return mode not in ("", "0", "off", "false", "no")


def _load() -> Any:
    global _module, _module_tried
    if not _module_tried:
        try:
            import flashraw

            if flashraw.__version__ == VERSION:
                _module = flashraw
            else:
                logger.warning(
                    "[FLASHRAW] Version %s ignored; only %s is checked",
                    flashraw.__version__, VERSION,
                )
        except Exception as exc:
            logger.warning("[FLASHRAW] Not available, using LibRaw: %s", exc)
        _module_tried = True
    return _module


def _black_levels(level: Any) -> Optional[np.ndarray]:
    """Per LibRaw channel. LibRaw drops the fraction of a measured level."""
    values = np.floor(np.asarray(level.values, dtype=np.float64))
    if any(level.row_deltas) or any(level.col_deltas):
        return None
    if values.size == 1:
        black = np.full(4, values[0])
    elif values.size == 4 and level.rows == level.cols == 2:
        black = np.empty(4)
        black[_RGGB.ravel()] = values
    else:
        return None
    # A zero floor is a body whose level is not known; LibRaw's path repairs it.
    return black if black.min() > 0 else None


def read_sensor(file_path: str, opened: Any) -> Optional[SensorData]:
    """Sensor data of ``file_path``, or None to use LibRaw.

    ``opened`` is the file's ``rawpy.RawPy``; its sizes are known before unpacking.
    """
    if not _enabled() or not file_path.lower().endswith(_EXTENSIONS):
        return None
    flashraw = _load()
    if flashraw is None:
        return None
    try:
        sizes = opened.sizes
        with flashraw.open(file_path) as raw:
            info = raw.frame_info
            if (raw.format, info.compression) not in _VERIFIED:
                return None
            if info.layout != "bayer" or info.cfa is None or info.cfa.pattern != "RGGB":
                return None
            coded = None
            if info.compression == "nikon-huffman":
                from nikon_check import LosslessNef

                shape = int(sizes.raw_height), int(sizes.raw_width)
                coded = LosslessNef.read(file_path, *shape)
                if coded is None:
                    return None
            frame = raw.decode("raw-u16", corruption_policy="strict")
        full = np.asarray(frame.array)
        if full.ndim == 3 and full.shape[2] == 1:
            full = full[:, :, 0]
        top, left = int(sizes.top_margin), int(sizes.left_margin)
        height, width = int(sizes.height), int(sizes.width)
        if (
            full.dtype != np.uint16
            or full.shape != (int(sizes.raw_height), int(sizes.raw_width))
            or min(top, left) < 0
            or min(height, width) <= 0
            or top + height > full.shape[0]
            or left + width > full.shape[1]
            or frame.warnings
        ):
            return None
        if coded is not None and not coded.matches(full):
            logger.warning("[FLASHRAW] %s looks damaged, using LibRaw", os.path.basename(file_path))
            return None
        black = _black_levels(frame.black_level)
        matrices = frame.color_matrices.color
        wb = np.asarray(frame.white_balance or (), dtype=np.float32)
        white = set(frame.white_level or ())
        if black is None or len(matrices) != 1 or wb.size < 3 or len(white) != 1:
            return None
        matrix = np.asarray(matrices[0].values, dtype=np.float32)
        if matrix.size != 9 or not (wb[:3] > 0).all():
            return None
        from fast_raw_decode import _chunked_copy

        return SensorData(
            mosaic=_chunked_copy(full[top : top + height, left : left + width]),
            pattern=np.roll(_RGGB, (-(top % 2), -(left % 2)), axis=(0, 1)),
            black=black,
            white=float(white.pop()),
            camera_wb=np.array([wb[0], wb[1], wb[2], wb[1]], dtype=np.float64),
            xyz_to_cam=matrix.reshape(3, 3),
        )
    except Exception as exc:
        logger.info("[FLASHRAW] %s: using LibRaw (%s)", os.path.basename(file_path), exc)
        return None
