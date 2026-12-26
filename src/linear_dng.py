"""Linear DNG writer for scene-linear results (merges, AI denoise).

A *linear* DNG (PhotometricInterpretation = LinearRaw) holds demosaiced RGB
that is still scene-referred, so Lightroom / ACR / Capture One / darktable
and RAWviewer itself open it with RAW latitude: white balance, exposure and
highlight recovery work as on the original RAW. It is what Lightroom's own
Denoise and HDR merge produce.

Colour: the buffers this writes are RAWviewer's edit base, i.e. LibRaw output
with ``output_color = sRGB`` and ``gamma = (1, 1)``: linear BT.709/sRGB
primaries, D65 white, camera white balance already applied. So:

* ``ColorMatrix1`` = XYZ(D65) -> linear sRGB, ``CalibrationIlluminant1`` = D65
* ``AsShotNeutral`` = (1, 1, 1): white is already neutral. Without it, some
  readers fall back to a default neutral and open the file tinted or dark.

Range: the edit base keeps reconstructed highlights above 1.0. The data are
scaled down by a power of two so the maximum is at most 1.0, and
``BaselineExposure`` carries the same number of stops back up, so the file
opens at the brightness it had in RAWviewer with the headroom intact.

Numbers: 16-bit floating point, as in Lightroom's HDR merges. Whole numbers
would spend their steps on the highlights: with four stops of headroom the
shadows would have fewer steps than in one RAW photo.

Layout: a JPEG preview comes first and the full picture sits in a SubIFD, as
in Adobe's files. macOS cannot decode a floating-point DNG but shows the
preview. The picture is deflated in tiles, about 40% smaller than unpacked.
"""

from __future__ import annotations

import logging
import math
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# XYZ (D65) -> linear sRGB (IEC 61966-2-1).
XYZ_TO_SRGB_D65 = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float64,
)
_ILLUMINANT_D65 = 21
_MAX_HEADROOM_STOPS = 4  # at most 16x above diffuse white


def _srational(x: float, den: int = 10000) -> tuple:
    return (int(round(x * den)), den)


def headroom_stops(rgb_linear: np.ndarray) -> int:
    """Whole stops needed above 1.0 so no value clips (capped at 4).

    The true maximum, not a percentile: the pixels above 1.0 are exactly the
    reconstructed highlights a DNG is meant to keep, and a stray hot pixel
    costs at most one stop of 16-bit precision.
    """
    peak = float(np.max(rgb_linear)) if rgb_linear.size else 1.0
    if not np.isfinite(peak) or peak <= 1.0:
        return 0
    return int(min(_MAX_HEADROOM_STOPS, math.ceil(math.log2(peak))))


_TILE = 512
_DEFLATE = 8
_FLOAT_PREDICTOR = 3
_PREVIEW_WIDTH = 2048
# TIFF type: (its number, struct code, values per item)
_TIFF_TYPES = {
    "byte": (1, "B", 1), "ascii": (2, "s", 1), "short": (3, "H", 1), "long": (4, "I", 1),
    "rational": (5, "I", 2), "srational": (10, "i", 2),
}


def _ifd(tags: dict, at: int) -> bytes:
    """A TIFF directory that starts at byte ``at``: ``{code: (type, values)}``."""
    rows, tail = b"", b""
    tail_at = at + 2 + 12 * len(tags) + 4
    for code in sorted(tags):
        kind, values = tags[code]
        number, fmt, each = _TIFF_TYPES[kind]
        if kind == "ascii":
            data = str(values).encode("ascii", "replace") + b"\0"
            count = len(data)
        else:
            data = struct.pack(f"<{len(values)}{fmt}", *values)
            count = len(values) // each
        if len(data) > 4:
            place = struct.pack("<I", tail_at + len(tail))
            tail += _even(data)
        else:
            place = data.ljust(4, b"\0")
        rows += struct.pack("<HHI", code, number, count) + place
    return struct.pack("<H", len(tags)) + rows + b"\0\0\0\0" + tail


def _even(data: bytes) -> bytes:
    return data + b"\0" * (len(data) % 2)


def _pack_tile(half: np.ndarray) -> bytes:
    """Deflate with TIFF's floating-point predictor: in each row the high bytes,
    then the low ones, as differences from the pixel to the left."""
    h, w, c = half.shape
    parts = half.astype("<f2").view(np.uint8).reshape(h, w * c, 2)
    row = np.concatenate([parts[..., 1], parts[..., 0]], axis=1)
    diff = row.copy()
    diff[:, c:] -= row[:, :-c]
    return zlib.compress(diff, 6)


def _unpack_tile(data: bytes, h: int, w: int, c: int) -> np.ndarray:
    row = np.frombuffer(zlib.decompress(data), np.uint8).reshape(h, 2 * w, c)
    row = np.cumsum(row, axis=1, dtype=np.uint8).reshape(h, 2, w * c)
    parts = np.empty((h, w * c, 2), np.uint8)
    parts[..., 0], parts[..., 1] = row[:, 1], row[:, 0]
    return parts.view("<f2").reshape(h, w, c)


def _preview_jpeg(rgb_linear: np.ndarray) -> tuple[bytes, int, int]:
    import cv2

    from raw_stitching import to_display_referred

    h, w = rgb_linear.shape[:2]
    scale = min(1.0, _PREVIEW_WIDTH / float(max(h, w)))
    pw, ph = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(rgb_linear, (pw, ph), interpolation=cv2.INTER_AREA)
    small = (to_display_referred(np.maximum(small, 0.0, dtype=np.float32)) / 257.0 + 0.5).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", small[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise OSError("could not make the DNG preview")
    return jpeg.tobytes(), ph, pw


def write_linear_dng(
    path: str,
    rgb_linear: np.ndarray,
    *,
    source_path: Optional[str] = None,
    software: str = "RAWviewer",
    description: str = "",
    baseline_exposure: float = 0.0,
    copy_metadata: bool = True,
    strip_gps: bool = False,
) -> str:
    """Write ``rgb_linear`` (H, W, 3 float, linear sRGB/D65, WB applied) as a
    floating-point LinearRaw DNG at ``path`` (atomic). Returns ``path``.

    ``source_path``: the original RAW; its capture metadata (date, exposure,
    lens, GPS) is copied so catalogues sort and filter the DNG like the
    original. Make/Model stay the camera's; UniqueCameraModel is our own, so
    raw converters use the embedded matrix rather than a camera profile made
    for that camera's sensor RGB.
    """
    a = np.asarray(rgb_linear)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"expected HxWx3 linear RGB, got {a.shape}")
    a = a[..., :3]
    if a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    elif a.dtype == np.uint8:
        raise ValueError("8-bit input is display-referred; a linear DNG needs scene-linear data")
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    h, w, c = a.shape
    peak = float(a.max()) if a.size else 1.0
    stops = max(0, math.ceil(math.log2(peak))) if peak > 0.0 else 0

    make, model = "RAWviewer", "Linear DNG"
    if source_path:
        try:
            from metadata_backend import read_exif_raw_string_dict

            d = read_exif_raw_string_dict(source_path) or {}
            make = str(d.get("Exif.Image.Make") or make).strip() or make
            model = str(d.get("Exif.Image.Model") or model).strip() or model
        except Exception:
            pass

    # LibRaw needs more than one tile both ways: smaller ones for small pictures.
    th, tw = (min(_TILE, -(-side // 32) * 16) for side in (h, w))

    def packed(corner) -> bytes:
        y, x = corner
        tile = np.maximum(a[y:y + th, x:x + tw], 0.0) * np.float32(2.0 ** -stops)
        pad = (th - tile.shape[0], tw - tile.shape[1])
        if any(pad):
            tile = np.pad(tile, ((0, pad[0]), (0, pad[1]), (0, 0)), mode="edge")
        return _pack_tile(tile.astype(np.float16))

    corners = [(y, x) for y in range(0, h, th) for x in range(0, w, tw)]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        tiles = list(pool.map(packed, corners))
    jpeg, ph, pw = _preview_jpeg(a)

    offsets = []
    at = 8 + len(_even(jpeg))
    for tile in tiles:
        offsets.append(at)
        at += len(_even(tile))
    if at > 0xFFF00000:
        raise ValueError("too large for a DNG file")
    picture = _even(_ifd({
        254: ("long", (0,)),  # NewSubfileType: the picture itself
        256: ("long", (w,)),
        257: ("long", (h,)),
        258: ("short", (16,) * c),
        259: ("short", (_DEFLATE,)),
        262: ("short", (34892,)),  # LinearRaw
        277: ("short", (c,)),
        284: ("short", (1,)),
        317: ("short", (_FLOAT_PREDICTOR,)),
        322: ("long", (tw,)),
        323: ("long", (th,)),
        324: ("long", offsets),
        325: ("long", [len(tile) for tile in tiles]),
        339: ("short", (3,) * c),  # SampleFormat: floating point
        50714: ("short", (0,) * c),  # BlackLevel
        50717: ("short", (1,) * c),  # WhiteLevel
    }, at))
    # The photo's size, for readers that look no further than the preview's.
    exif_at = at + len(picture)
    exif = _even(_ifd({40962: ("long", (w,)), 40963: ("long", (h,))}, exif_at))
    first_at = exif_at + len(exif)
    tags = {
        254: ("long", (1,)),  # NewSubfileType: a preview
        256: ("long", (pw,)),
        257: ("long", (ph,)),
        258: ("short", (8,) * 3),
        259: ("short", (7,)),  # JPEG
        262: ("short", (6,)),  # YCbCr
        271: ("ascii", make),
        272: ("ascii", model),
        273: ("long", (8,)),
        274: ("short", (1,)),  # Orientation (pixels are upright)
        277: ("short", (3,)),
        278: ("long", (ph,)),
        279: ("long", (len(jpeg),)),
        284: ("short", (1,)),
        305: ("ascii", software),
        330: ("long", (at,)),  # SubIFD: the picture
        530: ("short", (2, 2)),
        34665: ("long", (exif_at,)),
        50706: ("byte", (1, 4, 0, 0)),  # DNGVersion
        50707: ("byte", (1, 4, 0, 0)),  # DNGBackwardVersion: floating point
        50708: ("ascii", f"RAWviewer Linear sRGB ({make} {model})"),  # UniqueCameraModel
        50721: ("srational", [v for x in XYZ_TO_SRGB_D65.ravel() for v in _srational(float(x))]),
        50728: ("rational", (1,) * 6),  # AsShotNeutral
        50730: ("srational", _srational(float(stops) + float(baseline_exposure))),
        50778: ("short", (_ILLUMINANT_D65,)),
    }
    if description:
        tags[270] = ("ascii", description)
    tmp = path + ".partial.dng"
    try:
        with open(tmp, "wb") as fh:
            fh.write(b"II*\0" + struct.pack("<I", first_at) + _even(jpeg))
            for tile in tiles:
                fh.write(_even(tile))
            fh.write(picture + exif + _ifd(tags, first_at))
        if source_path and copy_metadata:
            _copy_capture_metadata(source_path, tmp, strip_gps=strip_gps)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return path


_COPY_PREFIXES = ("Exif.Photo.", "Exif.GPSInfo.")
_COPY_SKIP = {
    "Exif.Photo.MakerNote",
    "Exif.Photo.PixelXDimension",
    "Exif.Photo.PixelYDimension",
    "Exif.Photo.InteroperabilityTag",
}


def copy_capture_metadata_to_jpeg(source_path: str, jpeg_path: str) -> None:
    """The same for an sRGB JPEG, which also needs the camera name."""
    _copy_capture_metadata(
        source_path, jpeg_path,
        also=("Exif.Image.Make", "Exif.Image.Model"),
        fixed={"Exif.Photo.ColorSpace": "1"},
    )


def _copy_capture_metadata(
    source_path: str, dng_path: str, *, strip_gps: bool = False, also=(), fixed=None
) -> None:
    """Capture date, exposure, lens and (unless ``strip_gps``) GPS from the
    source RAW. A write failure is raised after it is logged."""
    try:
        from metadata_backend import exiv2_image, has_metadata_engine

        if not has_metadata_engine():
            logger.warning("Capture metadata not copied into %s: metadata library unavailable", dng_path)
            return
        with exiv2_image(source_path) as src:
            exif = src.read_exif() or {}
        keep = {
            k: v
            for k, v in exif.items()
            if k.startswith(_COPY_PREFIXES)
            and k not in _COPY_SKIP
            and not (strip_gps and k.startswith("Exif.GPSInfo."))
            and isinstance(v, str)
            and len(v) < 512
        }
        for k in ("Exif.Image.DateTime", "Exif.Image.Artist", "Exif.Image.Copyright", *also):
            if exif.get(k):
                keep[k] = exif[k]
        if keep:
            keep.update(fixed or {})
            with exiv2_image(dng_path, write=True) as dst:
                dst.modify_exif(keep)
    except Exception:
        logger.warning(
            "Could not copy capture metadata from %s to %s", source_path, dng_path, exc_info=True
        )
        raise


# ---------------------------------------------------------------------------
# Reading our own linear DNGs back
# ---------------------------------------------------------------------------

_UCM_PREFIX = "RAWviewer Linear"


def _dng_tags_key(path: str):
    try:
        st = os.stat(path)
        return (os.path.abspath(path), st.st_size, int(st.st_mtime_ns))
    except OSError:
        return None


_tag_cache: dict = {}


def rawviewer_dng_baseline_exposure(path: str) -> Optional[float]:
    """BaselineExposure (stops) if ``path`` is a linear DNG written by
    RAWviewer, else None. Cheap: reads the first IFD's tags only."""
    if not path or os.path.splitext(path)[1].lower() != ".dng":
        return None
    key = _dng_tags_key(path)
    if key is None:
        return None
    if key in _tag_cache:
        return _tag_cache[key]
    val: Optional[float] = None
    try:
        import tifffile

        with tifffile.TiffFile(path) as tf:
            tags = tf.pages[0].tags
            ucm = tags.get(50708)
            if ucm is not None and str(ucm.value).startswith(_UCM_PREFIX):
                be = tags.get(50730)
                v = be.value if be is not None else (0, 1)
                val = float(v[0]) / float(v[1] or 1) if isinstance(v, tuple) else float(v)
    except Exception:
        val = None
    if len(_tag_cache) > 512:
        _tag_cache.clear()
    _tag_cache[key] = val
    return val


def _read_pixels(path: str) -> Optional[np.ndarray]:
    import tifffile

    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        if not page.pages:  # written before 4.0: one plain 16-bit picture
            return page.asarray()
        page = page.pages[0]
        h, w, c = page.shape
        if (int(page.compression), int(page.predictor), page.dtype) != (
            _DEFLATE, _FLOAT_PREDICTOR, np.dtype(np.float16)
        ):
            return None
        places = list(zip(page.dataoffsets, page.databytecounts))
        th, tw = page.tilelength, page.tilewidth
    out = np.empty((h, w, c), np.float16)
    across = -(-w // tw)

    def read(i: int) -> None:
        with open(path, "rb") as fh:
            fh.seek(places[i][0])
            tile = _unpack_tile(fh.read(places[i][1]), th, tw, c)
        y, x = i // across * th, i % across * tw
        part = out[y:y + th, x:x + tw]
        part[...] = tile[:part.shape[0], :part.shape[1]]

    with ThreadPoolExecutor(min(8, os.cpu_count() or 2)) as pool:
        list(pool.map(read, range(len(places))))
    return out


def read_rawviewer_linear_dng(path: str, half_size: bool = False) -> Optional[np.ndarray]:
    """Scene-linear float32 RGB exactly as written (headroom restored), or None."""
    be = rawviewer_dng_baseline_exposure(path)
    if be is None:
        return None
    data = _read_pixels(path)
    if data is None or data.ndim != 3 or data.shape[2] < 3:
        return None
    top = 65535.0 if data.dtype == np.uint16 else 1.0
    out = data[..., :3].astype(np.float32) * np.float32(2.0 ** be / top)
    if half_size:
        import cv2

        out = cv2.resize(out, (max(1, out.shape[1] // 2), max(1, out.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    return out
