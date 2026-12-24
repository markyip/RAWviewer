"""Working on many photos: numbered thumbnail sheets, and one edit for a whole scene."""

from __future__ import annotations

import io
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

SHEET_COLUMNS = 6
SHEET_ROWS = 4
PHOTOS_PER_SHEET = SHEET_COLUMNS * SHEET_ROWS
_TILE_W, _TILE_H, _GAP = 250, 188, 6
MAX_COPIES = 40  # Per call: each photo is decoded once, and clients give up on long calls.
MAX_EXPOSURE_MATCH = 1.0


def scene_brightness(base: np.ndarray) -> float:
    """Middle brightness of a decoded photo in stops. Clipped and black pixels are left out."""
    from raw_edit_pipeline import _linear_float_from_buffer

    step = max(1, int(math.sqrt(base.shape[0] * base.shape[1] / 200_000)))
    lin = _linear_float_from_buffer(base[::step, ::step])
    luma = lin[..., 0] * 0.2126 + lin[..., 1] * 0.7152 + lin[..., 2] * 0.0722
    usable = luma[(luma > 1e-4) & (lin.max(axis=-1) < 0.98)]
    if usable.size < luma.size * 0.05:
        usable = np.maximum(luma, 1e-4)
    return float(np.median(np.log2(usable)))


def _thumbnail(photo: str, folder: str, number: int):
    from PIL import Image
    from share_payload import write_jpeg_proxy

    path = os.path.join(folder, f"{number}.jpg")
    if not write_jpeg_proxy(photo, path, apply_edits=False, max_long_edge=2 * _TILE_W):
        return None
    with Image.open(path) as im:
        return im.convert("RGB")


def contact_sheet(numbered: list[tuple[int, str]], edited, render) -> bytes:
    """JPEG sheet. Photos with edits are rendered with them (``render(photo)`` returns
    JPEG bytes); the rest show the picture the camera stored, which is much faster."""
    from PIL import Image, ImageDraw, ImageFont

    tiles: dict[int, Any] = {}
    plain = [(n, p) for n, p in numbered if p not in edited]
    with tempfile.TemporaryDirectory(prefix="rawviewer_sheet_") as folder:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for (n, _p), im in zip(plain, pool.map(lambda x: _safe(_thumbnail, x[1], folder, x[0]), plain)):
                tiles[n] = im
    for n, photo in numbered:
        if photo in edited:
            jpeg = _safe(render, photo)
            tiles[n] = Image.open(io.BytesIO(jpeg)).convert("RGB") if jpeg else None

    rows = math.ceil(len(numbered) / SHEET_COLUMNS)
    sheet = Image.new(
        "RGB",
        (SHEET_COLUMNS * (_TILE_W + _GAP) + _GAP, rows * (_TILE_H + _GAP) + _GAP),
        (24, 24, 24),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for i, (n, _photo) in enumerate(numbered):
        x = _GAP + (i % SHEET_COLUMNS) * (_TILE_W + _GAP)
        y = _GAP + (i // SHEET_COLUMNS) * (_TILE_H + _GAP)
        im = tiles.get(n)
        if im is not None:
            im.thumbnail((_TILE_W, _TILE_H), Image.Resampling.LANCZOS)
            sheet.paste(im, (x + (_TILE_W - im.width) // 2, y + (_TILE_H - im.height) // 2))
        else:
            draw.text((x + 60, y + 84), "no preview", fill=(170, 170, 170), font=font)
        label = str(n)
        width = int(draw.textlength(label, font=font))
        draw.rectangle((x, y, x + width + 10, y + 26), fill=(0, 0, 0))
        draw.text((x + 5, y + 1), label, fill=(255, 255, 255), font=font)
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=85)
    return out.getvalue()


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None
