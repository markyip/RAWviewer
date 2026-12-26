"""LibRaw's processing for a linear edit, with the slow parts done in Rust.

Two steps, each falling back to LibRaw on its own:

* ``_camera_picture``: black level, white balance and demosaicing, straight
  from the sensor data. For the formats checked against sample photos. The data
  comes from ``sensor_decode`` where that can read it, else from LibRaw.
* The highlight rebuild and colour matrix, described below.

``postprocess(highlight_mode=5)`` spends most of its time (up to 1.1 s of 1.35 s
for a half-size edit) spreading colour ratios into blown areas. LibRaw does the
rest here, and hands over the picture in camera colours; Rust rebuilds the
highlights and applies the colour matrix. The result is LibRaw's own to within
one step in 65535. Files whose colour handling is unusual take LibRaw's path.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import numpy as np

from buffer_pool import pooled

logger = logging.getLogger(__name__)

# Where every sample photo gave LibRaw's picture (t_rust_demosaic.py).
_MOSAIC_FORMATS = (".arw", ".cr3", ".nef", ".dng", ".raf")

# LibRaw's own constants. The digits matter: AHD compares near-equal guesses.
_XYZ_RGB = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)

# The only settings this knows how to reproduce; anything else goes to LibRaw.
_KNOWN = {
    "use_camera_wb", "use_auto_wb", "output_bps", "gamma", "no_auto_bright", "bright",
    "user_flip", "half_size", "highlight_mode", "demosaic_algorithm", "user_wb",
    # Applied before the colours are mixed, so the two halves still fit.
    "exp_shift", "exp_preserve_highlights",
}


def has_own_matrix(raw: Any, file_path: str) -> bool:
    """Whether LibRaw takes the colour matrix from the photo itself.

    Only for a DNG. Olympus ORF and Hasselblad 3FR files bring one too, but
    LibRaw goes by its own table for those.
    """
    return file_path.lower().endswith(".dng") and bool(np.any(raw.color_matrix))


def _camera_matrix(raw: Any, file_path: str) -> Optional[np.ndarray]:
    """Camera colours to sRGB primaries, as LibRaw picks it."""
    from fast_raw_decode import _rgb_cam_from_cam_xyz

    if has_own_matrix(raw, file_path):
        return own_matrix(raw)
    return _rgb_cam_from_cam_xyz(raw.rgb_xyz_matrix)


def _lab_matrix(raw: Any, file_path: str) -> Optional[np.ndarray]:
    """Camera colours to XYZ relative to white, for AHD's comparisons."""
    to_rgb = own_matrix(raw) if has_own_matrix(raw, file_path) else _inverse_camera_matrix(raw)
    if to_rgb is None:
        return None
    out = np.zeros((3, 3), np.float32)
    for k in range(3):  # summed in single precision, as LibRaw does
        out = (out + _XYZ_RGB[:, k:k + 1] * to_rgb[k:k + 1] / _WHITE[:, None].astype(np.float64)).astype(np.float32)
    return out


def _inverse_camera_matrix(raw: Any) -> Optional[np.ndarray]:
    cam = np.asarray(raw.rgb_xyz_matrix, dtype=np.float32)[:3, :3].astype(np.float64) @ _XYZ_RGB
    rows = cam.sum(axis=1, keepdims=True)
    if cam.shape != (3, 3) or not (rows > 0).all():
        return None
    return np.linalg.pinv(cam / rows).astype(np.float32)


def _demosaics(params: dict, file_path: str) -> bool:
    """Whether ``_camera_picture`` is for this kind of file and decode."""
    return (os.environ.get("RAWVIEWER_FAST_DEMOSAIC", "1") != "0"
            and file_path.lower().endswith(_MOSAIC_FORMATS)
            and not params.get("exp_shift") and not params.get("exp_preserve_highlights")
            and (bool(params.get("half_size"))
                 or getattr(params.get("demosaic_algorithm"), "name", "AHD") == "AHD"))


def _camera_picture(raw: Any, params: dict, mul: np.ndarray, file_path: str) -> Optional[np.ndarray]:
    """``postprocess(highlight_mode=Ignore, output_color=raw)`` in Rust, or None."""
    if not _demosaics(params, file_path):
        return None
    if np.shape(raw.raw_pattern) == (6, 6):
        return None if params.get("half_size") else _xtrans_picture(raw, mul, file_path)
    if np.shape(raw.raw_pattern) != (2, 2) or file_path.lower().endswith(".raf"):
        return None
    from fast_raw_decode import _visible_pattern
    from rust_mask_kernels import bayer_max, bayer_to_camera

    half = bool(params.get("half_size"))
    pattern = _visible_pattern(raw)
    black = np.array(raw.black_level_per_channel, dtype=np.int64)
    mul = np.array(mul, dtype=np.float32)
    if pattern is None or black.shape != (4,) or mul.size not in (3, 4):
        return None
    if mul.size == 3 or mul[3] == 0:
        mul = np.append(mul[:3], mul[1])
    if not (mul > 1e-5).all():
        return None
    mosaic = raw.raw_image_visible
    peaks = bayer_max(mosaic)
    if peaks is None:
        return None
    white = _white(raw, int(black.min()), int((peaks.astype(np.int64) - black[np.asarray(pattern)]).max()))
    if white <= 0:
        return None
    scale = mul / mul.max() * np.float32(65535.0) / np.float32(white)
    to_lab = None
    if not half:
        to_lab = _lab_matrix(raw, file_path)
        if to_lab is None:
            return None
    return bayer_to_camera(mosaic, pattern, black, scale, to_lab)


def _white(raw: Any, black: int, peak: int) -> int:
    """LibRaw stretches to the brightest sample when that is a little below the
    camera's stated white. Both above black; 0 or less is unusable."""
    white = int(raw.white_level) - black
    return peak if 0 < peak < white and peak > np.float32(white) * np.float32(0.75) else white


def _xtrans_picture(raw: Any, mul: np.ndarray, file_path: str) -> Optional[np.ndarray]:
    """A Fujifilm X-Trans photo at full size."""
    from rust_mask_kernels import xtrans_to_camera

    black, to_lab = raw.black_level_per_channel, _lab_matrix(raw, file_path)
    if to_lab is None or len(set(black)) != 1 or raw.sizes.flip not in (0, 3, 5, 6):
        return None
    mosaic, sizes = raw.raw_image_visible, raw.sizes
    if mosaic.shape != (sizes.iheight, sizes.iwidth):
        return None
    white = _white(raw, int(black[0]), int(mosaic.max()) - int(black[0]))
    if white <= 0:
        return None
    mul = np.array(mul[:3], np.float32)
    colours = [[raw.raw_color(sizes.top_margin + y, sizes.left_margin + x) for x in range(6)] for y in range(6)]
    scale = mul / mul.max() * np.float32(65535.0) / np.float32(white)
    return xtrans_to_camera(mosaic, colours, black[0], scale, to_lab)


def own_matrix(raw: Any) -> Optional[np.ndarray]:
    """A DNG's camera to sRGB matrix, or None where LibRaw would not use it."""
    own = np.array(raw.color_matrix, dtype=np.float32)[:3, :3]
    return own if own[0, 0] > 0.125 and np.isfinite(own).all() else None


def automatic_white(raw: Any) -> Optional[np.ndarray]:
    from sensor_decode import Sensor

    if not isinstance(raw, Sensor):
        return None
    from rust_mask_kernels import bayer_auto_white

    return bayer_auto_white(raw.raw_image_visible, raw.raw_pattern, raw.black_level_per_channel, raw.white_level)


def _rebuilds(params: dict) -> bool:
    """Whether these are decode settings the Rust highlight rebuild covers."""
    return (3 <= int(params.get("highlight_mode") or 0) <= 9 and set(params) <= _KNOWN
            and params.get("output_bps") == 16 and tuple(params.get("gamma") or ()) == (1, 1)
            and bool(params.get("no_auto_bright")) and params.get("bright") == 1.0
            and params.get("user_flip") == 0 and not params.get("use_auto_wb"))


def _white_balance(raw: Any, params: dict, file_path: str) -> Optional[np.ndarray]:
    """The three or four multipliers LibRaw would use."""
    mul = params.get("user_wb")
    if not mul:
        from rawpy_gil import read_white_balance

        read = read_white_balance(file_path) if params.get("use_camera_wb") else None
        if read is None:
            return None
        mul = read[0]
        if mul[0] == 0:
            # None that LibRaw understands, such as a DNG that stores the colour
            # of the light instead (Pixel phones). It then goes by the picture.
            mul = automatic_white(raw)
            if mul is None:
                return None
    mul = np.asarray(list(mul), dtype=np.float32)
    if mul.size not in (3, 4) or not np.isfinite(mul).all() or mul[:3].min() <= 1e-5:
        return None
    return mul


def _plan(raw: Any, params: dict, file_path: str) -> Optional[tuple]:
    """((clip levels, strongest channel, grid cell, matrix), multipliers), or None to use LibRaw."""
    if not _rebuilds(params):
        return None
    # Bayer and X-Trans only: no pattern means linear, monochrome or sRAW.
    if raw.num_colors != 3 or np.shape(raw.raw_pattern) not in ((2, 2), (6, 6)):
        return None
    if raw.sizes.pixel_aspect != 1.0:
        return None
    given = _white_balance(raw, params, file_path)
    if given is None:
        return None
    mul = given[:3]
    matrix = _camera_matrix(raw, file_path)
    if matrix is None:
        return None
    clip = (np.float32(32000.0) * (mul / given.max())).astype(np.uint32)
    return (clip, int(np.argmax(mul)), 2 if params.get("half_size") else 4, matrix), given


@pooled
def postprocess(raw: Any, params: dict, file_path: str, used: Optional[dict] = None) -> Optional[np.ndarray]:
    """``raw.postprocess(**params)``, faster when highlights are rebuilt.

    ``used["white_balance"]`` receives the multipliers when LibRaw was not needed.
    """
    rebuilt = False
    if os.environ.get("RAWVIEWER_FAST_HIGHLIGHTS", "1") != "0":
        try:
            from rust_mask_kernels import rebuild_highlights, rebuild_highlights_ready

            if rebuild_highlights_ready() and _rebuilds(params):
                rebuilt = True
                source = raw
                if _demosaics(params, file_path) and not getattr(raw, "_from_unpack_stash", False):
                    from sensor_decode import read_sensor

                    source = read_sensor(file_path, raw) or raw
                plan = _plan(source, params, file_path)
                if plan is not None:
                    plan, mul = plan
                    camera = _camera_picture(source, params, mul, file_path)
                    if camera is None and hasattr(raw, "postprocess"):
                        import rawpy

                        camera = raw.postprocess(
                            **{**params, "highlight_mode": rawpy.HighlightMode.Ignore,
                               "output_color": rawpy.ColorSpace.raw})
                        # Another size means LibRaw turned or stretched the picture
                        # after the rebuild (old Fujifilm SuperCCD). It fills in
                        # these sizes itself, so they only fit its own picture.
                        sizes = raw.sizes
                        if camera.shape != (sizes.iheight, sizes.iwidth, 3):
                            camera = None
                    if camera is not None:
                        out = rebuild_highlights(camera, *plan, int(params["highlight_mode"]))
                        if out is not None:
                            if used is not None:
                                used["white_balance"] = [float(v) for v in mul]
                            return out
                        logger.warning(
                            "Highlight rebuild returned no picture for %s; using LibRaw",
                            os.path.basename(file_path),
                        )
                    else:
                        logger.warning(
                            "Highlight rebuild had no camera picture for %s; using LibRaw",
                            os.path.basename(file_path),
                        )
                else:
                    logger.warning(
                        "Highlight rebuild does not cover %s; using LibRaw",
                        os.path.basename(file_path),
                    )
        except Exception as exc:
            rebuilt = True
            logger.warning("Fast highlight rebuild skipped for %s: %s", os.path.basename(file_path), exc)
    if not hasattr(raw, "postprocess"):
        logger.warning(
            "Highlight rebuild could not finish from the unpack stash for %s",
            os.path.basename(file_path),
        )
        return None
    if rebuilt:
        logger.warning(
            "Highlight rebuild fell back to LibRaw for %s",
            os.path.basename(file_path),
        )
    return raw.postprocess(**params)


class _StashRaw:
    """Browse unpack stash, under the names the highlight rebuild reads.

    Colour metadata comes from the same source the reopen path would use
    (own sensor reader, else LibRaw). The mosaic is the one already unpacked.
    Browse repair of black is not applied: Reconstruct reads the source levels.
    """

    num_colors = 3
    _from_unpack_stash = True

    def __init__(self, unpacked: Any, source: Any):
        from sensor_decode import Sensor

        self.raw_image_visible = unpacked.mosaic
        if isinstance(source, Sensor):
            self.raw_pattern = self.raw_colors_visible = source.raw_pattern
        else:
            # rawpy unpacks on raw_colors_visible; the stash already has that pattern.
            self.raw_pattern = source.raw_pattern
            self.raw_colors_visible = unpacked.pattern
        self.black_level_per_channel = list(source.black_level_per_channel)
        self.white_level = source.white_level
        self.camera_whitebalance = list(source.camera_whitebalance)
        self.rgb_xyz_matrix = source.rgb_xyz_matrix
        self.color_matrix = source.color_matrix
        self.sizes = source.sizes
        if hasattr(source, "raw_color"):
            self.raw_color = source.raw_color


def postprocess_from_unpacked(
    unpacked: Any, params: dict, file_path: str, used: Optional[dict] = None
) -> Optional[np.ndarray]:
    """Reconstruct from a browse unpack stash. None means open the file again."""
    if unpacked is None or getattr(unpacked, "mosaic", None) is None:
        return None
    try:
        from rawpy_gil import rawpy_imread_warm
        from sensor_decode import read_sensor

        # Open for sizes and colour metadata only. Do not read
        # raw_image_visible: that would unpack the file a second time.
        with rawpy_imread_warm(file_path) as raw:
            source = None
            if _demosaics(params, file_path):
                source = read_sensor(file_path, raw)
            if source is None:
                # Touch levels LibRaw already knows after open, not the mosaic.
                _ = raw.black_level_per_channel
                source = raw
            view = _StashRaw(unpacked, source)
            return postprocess(view, params, file_path, used)
    except Exception as exc:
        logger.warning(
            "Unpack stash decode failed for %s: %s",
            os.path.basename(file_path),
            exc,
        )
        return None
