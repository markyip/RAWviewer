"""Linear DNG writer for scene-linear results (noise stack, AI denoise).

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
scaled down by a power of two so the maximum fits in 16 bits, and
``BaselineExposure`` carries the same number of stops back up, so the file
opens at the brightness it had in RAWviewer with the headroom intact.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import numpy as np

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


def _quantize_linear_dng(rgb: np.ndarray) -> tuple[np.ndarray, int]:
    """Keep the pixel scaling and BaselineExposure tag in sync."""
    from rawviewer_core_bridge import rust_linear_dng

    a = rgb.astype(np.float32, copy=False)
    native = rust_linear_dng(a, _MAX_HEADROOM_STOPS)
    if native is not None:
        return native
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    stops = headroom_stops(a)
    scale = 65535.0 / float(2**stops)
    return np.clip(a * scale + 0.5, 0.0, 65535.0).astype(np.uint16), stops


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
    16-bit LinearRaw DNG at ``path`` (atomic). Returns ``path``.

    ``source_path``: the original RAW; its capture metadata (date, exposure,
    lens, GPS) is copied so catalogues sort and filter the DNG like the
    original. Make/Model stay the camera's; UniqueCameraModel is our own, so
    raw converters use the embedded matrix rather than a camera profile made
    for that camera's sensor RGB.
    """
    import tifffile

    a = np.asarray(rgb_linear)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"expected HxWx3 linear RGB, got {a.shape}")
    a = a[..., :3]
    if a.dtype == np.uint16:
        a = a.astype(np.float32) / 65535.0
    elif a.dtype == np.uint8:
        raise ValueError("8-bit input is display-referred; a linear DNG needs scene-linear data")
    data, stops = _quantize_linear_dng(a)

    make, model = "RAWviewer", "Linear DNG"
    if source_path:
        try:
            from metadata_backend import read_exif_raw_string_dict

            d = read_exif_raw_string_dict(source_path) or {}
            make = str(d.get("Exif.Image.Make") or make).strip() or make
            model = str(d.get("Exif.Image.Model") or model).strip() or model
        except Exception:
            pass

    cm = XYZ_TO_SRGB_D65.ravel()
    extratags = [
        (50706, "B", 4, (1, 4, 0, 0), True),  # DNGVersion
        (50707, "B", 4, (1, 1, 0, 0), True),  # DNGBackwardVersion
        (50708, "s", 0, f"RAWviewer Linear sRGB ({make} {model})", True),  # UniqueCameraModel
        (50721, "2i", 9, tuple(v for x in cm for v in _srational(float(x))), True),  # ColorMatrix1
        (50778, "H", 1, _ILLUMINANT_D65, True),  # CalibrationIlluminant1
        (50728, "2I", 3, (1, 1, 1, 1, 1, 1), True),  # AsShotNeutral
        (50730, "2i", 1, _srational(float(stops) + float(baseline_exposure)), True),  # BaselineExposure
        (50714, "H", 3, (0, 0, 0), True),  # BlackLevel
        (50717, "H", 3, (65535, 65535, 65535), True),  # WhiteLevel
        (271, "s", 0, make, True),  # Make
        (272, "s", 0, model, True),  # Model
        (274, "H", 1, 1, True),  # Orientation (pixels are upright)
    ]
    tmp = path + ".partial.dng"
    try:
        tifffile.imwrite(
            tmp,
            data,
            photometric=34892,  # LinearRaw
            planarconfig="contig",
            subfiletype=0,
            software=software,
            description=description or None,
            extratags=extratags,
            metadata=None,
        )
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


def _copy_capture_metadata(source_path: str, dng_path: str, *, strip_gps: bool = False) -> None:
    """Capture date, exposure, lens and (unless ``strip_gps``) GPS from the
    source RAW (best effort)."""
    try:
        from metadata_backend import has_pyexiv2

        if not has_pyexiv2():
            return
        import pyexiv2

        with pyexiv2.Image(source_path) as src:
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
        for k in ("Exif.Image.DateTime", "Exif.Image.Artist", "Exif.Image.Copyright"):
            if exif.get(k):
                keep[k] = exif[k]
        if keep:
            with pyexiv2.Image(dng_path) as dst:
                dst.modify_exif(keep)
    except Exception:
        pass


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


def read_rawviewer_linear_dng(path: str, half_size: bool = False) -> Optional[np.ndarray]:
    """Scene-linear float32 RGB exactly as written (headroom restored), or None."""
    be = rawviewer_dng_baseline_exposure(path)
    if be is None:
        return None
    import tifffile

    data = tifffile.imread(path)
    if data.ndim != 3 or data.shape[2] < 3:
        return None
    out = data[..., :3].astype(np.float32) * (float(2.0 ** be) / 65535.0)
    if half_size:
        import cv2

        out = cv2.resize(out, (max(1, out.shape[1] // 2), max(1, out.shape[0] // 2)), interpolation=cv2.INTER_AREA)
    return out
