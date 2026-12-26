"""Share payloads: oriented JPEG proxies for messaging apps and AirDrop.

Messaging apps (WhatsApp, LINE, Signal, Messages, Telegram) and iOS Photos via
AirDrop expect standard oriented JPEGs rather than 50 MB camera RAWs, and
several messaging apps strip EXIF Orientation tags on upload (leaving portrait
photos rotated sideways unless orientation is baked into pixel order).

When a photo has active non-default XMP sidecar edits from the Adjust panel,
JPEG proxies bake those edits so shared photos match what the user sees on
screen.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Formats messaging apps generally accept directly as an inline photo.
SHARE_DIRECT_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".heic",
    ".heif",
    ".bmp",
}

# Mapping from EXIF Orientation (2..8) to Pillow transpose sequence.
_EXIF_ORIENTATION_TRANSFORMS = {
    2: ("FLIP_LEFT_RIGHT",),
    3: ("ROTATE_180",),
    4: ("FLIP_TOP_BOTTOM",),
    5: ("TRANSPOSE",),
    6: ("ROTATE_270",),  # 90° CW
    7: ("TRANSVERSE",),
    8: ("ROTATE_90",),   # 90° CCW
}


def needs_jpeg_proxy(path: str) -> bool:
    """True when the file is a RAW/TIFF/unsupported format needing a JPEG proxy."""
    ext = os.path.splitext(path or "")[1].lower()
    if not ext:
        return True
    return ext not in SHARE_DIRECT_EXTS


def saved_view_rotation(path: str) -> int:
    """How far the user has turned this photo clockwise in the app, in degrees."""
    import json

    try:
        from PyQt6.QtCore import QSettings

        from rawviewer_app.env import _norm_path

        raw = QSettings("RAWviewer", "RAWviewer").value("visual_rotations", "")
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="ignore")
        return int((json.loads(raw) if raw else {}).get(_norm_path(path), 0)) % 360
    except Exception:
        logger.debug("saved rotation not read", exc_info=True)
        return 0


def share_needs_copy(path: str) -> bool:
    """True when the file itself will not do: its format, or the user turned the photo."""
    return needs_jpeg_proxy(path) or saved_view_rotation(path) != 0


def _turn_jpeg_file(path: str, degrees: int, quality: int) -> None:
    from PIL import Image

    turn = {
        90: Image.Transpose.ROTATE_270,  # Pillow turns the other way
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_90,
    }.get(degrees)
    if turn is None:
        return
    with Image.open(path) as im:
        keep = {k: im.info[k] for k in ("exif", "icc_profile") if im.info.get(k)}
        turned = im.transpose(turn)
    turned.save(path, format="JPEG", quality=max(1, min(100, int(quality))), **keep)


def libraw_flip_to_exif_orientation(flip: int) -> int:
    """Convert LibRaw ``sizes.flip`` code to EXIF Orientation (1..8)."""
    try:
        f = int(flip)
    except (TypeError, ValueError):
        return 1
    if f == 3:
        return 3
    if f == 5:
        return 8  # 90° CCW (270° CW)
    if f == 6:
        return 6  # 90° CW
    return 1


def has_active_xmp_edits(path: str) -> bool:
    """True if ``path`` has a non-default XMP sidecar edit."""
    if not path:
        return False
    try:
        from raw_adjustments import (
            is_default_adjustments,
            load_adjustments_for_file,
            resolve_xmp_path,
            sidecar_has_edits,
        )

        xmp_path = resolve_xmp_path(path)
        if not sidecar_has_edits(xmp_path):
            return False
        adj = load_adjustments_for_file(path)
        return not is_default_adjustments(adj)
    except Exception:
        return False


def _apply_pil_orientation(im, orientation: int):
    from PIL import Image

    ops = _EXIF_ORIENTATION_TRANSFORMS.get(int(orientation))
    if not ops:
        return im
    out = im
    for op_name in ops:
        out = out.transpose(getattr(Image.Transpose, op_name))
    return out


def _resize_if_needed(im, max_long_edge: Optional[int]):
    if not max_long_edge or max_long_edge <= 0:
        return im
    w, h = im.size
    long_edge = max(w, h)
    if long_edge <= max_long_edge:
        return im
    from PIL import Image

    scale = float(max_long_edge) / float(long_edge)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def bake_exif_orientation(
    jpeg_bytes: bytes,
    *,
    fallback_orientation: Optional[int] = None,
    max_long_edge: Optional[int] = None,
    quality: int = 92,
) -> bytes:
    """Ensure JPEG pixel order is right-side-up (EXIF Orientation == 1).

    If the embedded JPEG already has normal orientation (1) and fits within
    ``max_long_edge``, returns ``jpeg_bytes`` unchanged to avoid generational
    re-compression loss.

    When EXIF Orientation is 2..8 — or missing/1 while ``fallback_orientation``
    (e.g. from LibRaw's outer TIFF IFD ``sizes.flip``) indicates rotation —
    pixels are transposed into upright order and saved with Orientation=1 so
    messaging apps that strip EXIF never display portrait photos sideways.
    """
    if not jpeg_bytes:
        return jpeg_bytes
    try:
        from PIL import Image

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            exif = im.getexif()
            exif_ori = int(exif.get(274, 1) or 1) if exif else 1
            eff_ori = exif_ori if exif_ori in _EXIF_ORIENTATION_TRANSFORMS else (
                int(fallback_orientation)
                if fallback_orientation in _EXIF_ORIENTATION_TRANSFORMS
                else 1
            )
            w, h = im.size
            needs_resize = bool(max_long_edge and max_long_edge > 0 and max(w, h) > max_long_edge)
            if eff_ori == 1 and not needs_resize:
                return jpeg_bytes

            im.load()
            if eff_ori != 1:
                im = _apply_pil_orientation(im, eff_ori)
            if needs_resize:
                im = _resize_if_needed(im, max_long_edge)
            if im.mode != "RGB":
                im = im.convert("RGB")

            # Strip stale orientation tag while keeping non-orientation EXIF safe.
            save_kwargs = {
                "format": "JPEG",
                "quality": max(1, min(100, int(quality))),
                "icc_profile": im.info.get("icc_profile"),
            }
            if exif:
                try:
                    exif[274] = 1
                    save_kwargs["exif"] = exif.tobytes()
                except Exception:
                    pass
            buf = io.BytesIO()
            im.save(buf, **save_kwargs)
            return buf.getvalue()
    except Exception as exc:
        logger.debug("bake_exif_orientation fallback (returning raw bytes): %s", exc)
        return jpeg_bytes


def extract_embedded_jpeg_bytes(
    path: str,
    *,
    bake_orientation: bool = True,
    max_long_edge: Optional[int] = None,
    quality: int = 92,
) -> Optional[bytes]:
    """Return the largest LibRaw embedded JPEG preview (oriented upright by default)."""
    try:
        import rawpy
        from rawpy_gil import rawpy_imread_warm

        with rawpy_imread_warm(path) as raw:
            flip = getattr(getattr(raw, "sizes", None), "flip", 0)
            thumb = raw.extract_thumb()
        if thumb is None or getattr(thumb, "format", None) != rawpy.ThumbFormat.JPEG:
            return None
        data = bytes(thumb.data or b"")
        if len(data) < 32 or data[:2] != b"\xff\xd8":
            return None
        if bake_orientation or max_long_edge:
            fb_ori = libraw_flip_to_exif_orientation(flip)
            return bake_exif_orientation(
                data,
                fallback_orientation=fb_ori if bake_orientation else None,
                max_long_edge=max_long_edge,
                quality=quality,
            )
        return data
    except Exception:
        return None


def _render_edited_jpeg(
    src_path: str,
    dest_path: str,
    *,
    max_long_edge: Optional[int] = None,
    quality: int = 92,
) -> bool:
    """Render an edited file through RAWviewer's Adjust export pipeline."""
    try:
        from raw_adjustments import load_adjustments_for_file
        from raw_edit_pipeline import export_adjusted_jpeg
        from unified_image_processor import UnifiedImageProcessor

        adj = load_adjustments_for_file(src_path)
        proc = UnifiedImageProcessor()
        base = proc.decode_raw_edit_base(src_path, use_full_resolution=True)
        if base is None:
            return False
        from camera_match import with_camera_match

        export_adjusted_jpeg(
            base,
            with_camera_match(adj, src_path),
            dest_path,
            quality=quality,
            rotate_degrees=saved_view_rotation(src_path),
        )
        if not (os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0):
            return False
        if max_long_edge and max_long_edge > 0:
            from PIL import Image

            with Image.open(dest_path) as im:
                if max(im.size) > max_long_edge:
                    resized = _resize_if_needed(im, max_long_edge)
                    if resized.mode != "RGB":
                        resized = resized.convert("RGB")
                    resized.save(
                        dest_path,
                        format="JPEG",
                        quality=max(1, min(100, int(quality))),
                        icc_profile=im.info.get("icc_profile"),
                    )
        return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0
    except Exception as exc:
        logger.debug("Edited share JPEG render failed for %s: %s", src_path, exc)
        return False


def write_jpeg_proxy(
    src_path: str,
    dest_path: str,
    *,
    apply_edits: bool = True,
    max_long_edge: Optional[int] = None,
    quality: int = 92,
) -> bool:
    """Write a right-side-up sRGB JPEG proxy suitable for messaging apps & AirDrop.

    With ``apply_edits`` it is also turned as the user turned the photo.

    Order of preference:
    1. If ``apply_edits`` is True and a non-default XMP sidecar exists, bake edits.
    2. For RAW files, extract the embedded JPEG preview with EXIF/LibRaw
       orientation baked into pixels.
    3. Pillow decode with ``ImageOps.exif_transpose`` (standard rasters).
    4. LibRaw ``postprocess()`` fallback for RAWs lacking an embedded JPEG preview.
    """
    if not src_path or not os.path.isfile(src_path):
        return False

    if apply_edits and has_active_xmp_edits(src_path):
        if _render_edited_jpeg(
            src_path, dest_path, max_long_edge=max_long_edge, quality=quality
        ):
            return True

    if not _write_plain_jpeg(src_path, dest_path, max_long_edge, quality):
        return False
    if apply_edits:
        _turn_jpeg_file(dest_path, saved_view_rotation(src_path), quality)
    return True


def _write_plain_jpeg(
    src_path: str, dest_path: str, max_long_edge: Optional[int], quality: int
) -> bool:
    """Steps 2 to 4 of ``write_jpeg_proxy``."""
    if needs_jpeg_proxy(src_path):
        try:
            embedded = extract_embedded_jpeg_bytes(
                src_path,
                bake_orientation=True,
                max_long_edge=max_long_edge,
                quality=quality,
            )
            if embedded:
                with open(dest_path, "wb") as fh:
                    fh.write(embedded)
                if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
                    return True
        except Exception:
            pass

    try:
        from PIL import Image

        from common_image_loader import upright_rgb8

        im = Image.fromarray(upright_rgb8(src_path, max_long_edge or 0))
        extra = {}
        if not needs_jpeg_proxy(src_path):
            # It stands in for the file itself, so it keeps the date and camera.
            from raw_edit_pipeline import _export_exif_bytes

            exif = _export_exif_bytes(src_path, strip_gps=False, copy_metadata=True)
            extra = {"exif": exif} if exif else {}
        im.save(dest_path, format="JPEG", quality=max(1, min(100, int(quality))), **extra)
        if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
            return True
    except Exception:
        pass

    # Final fallback: LibRaw full demosaic (handles RAWs with no JPEG thumb).
    if needs_jpeg_proxy(src_path):
        try:
            from PIL import Image
            from rawpy_gil import rawpy_imread_warm

            with rawpy_imread_warm(src_path) as raw:
                rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
            im = Image.fromarray(rgb, mode="RGB")
            im = _resize_if_needed(im, max_long_edge)
            im.save(dest_path, format="JPEG", quality=max(1, min(100, int(quality))))
            return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0
        except Exception:
            pass

    return False


def _safe_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path or ""))[0] or "photo"
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", stem).strip(" .")
    return cleaned or "photo"


def prepare_jpeg_proxies(
    paths: List[str],
    *,
    apply_edits: bool = True,
    max_long_edge: Optional[int] = None,
    quality: int = 92,
) -> Tuple[List[str], List[str]]:
    """Build clean, right-side-up local JPEG files with human-friendly names.

    Returns ``(jpeg_paths, temp_dirs)``. Every file is written into a local
    temp folder as ``<original_stem>.jpg`` so AirDrop / Messages / WhatsApp
    display the real photo name instead of ``rawviewer_share_xxxxxx.jpg``, and
    files on ``/Volumes/`` are staged locally for sandboxed Share Extensions.
    """
    valid_inputs = [os.path.abspath(p) for p in (paths or []) if p and os.path.isfile(p)]
    if not valid_inputs:
        return [], []

    temp_dir = tempfile.mkdtemp(prefix="rawviewer_share_")
    used_names: dict[str, int] = {}
    out_paths: List[str] = []

    for src in valid_inputs:
        stem = _safe_stem(src)
        key = stem.lower()
        count = used_names.get(key, 0) + 1
        used_names[key] = count
        filename = f"{stem}.jpg" if count == 1 else f"{stem}_{count}.jpg"
        dest = os.path.join(temp_dir, filename)
        if write_jpeg_proxy(
            src,
            dest,
            apply_edits=apply_edits,
            max_long_edge=max_long_edge,
            quality=quality,
        ):
            out_paths.append(dest)

    if not out_paths:
        try:
            os.rmdir(temp_dir)
        except OSError:
            pass
        return [], []

    return out_paths, [temp_dir]
