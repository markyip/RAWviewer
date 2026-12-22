"""Take a photo's sidecars along when the photo itself is moved or trashed.

Edits, stars and labels live in the sidecar. Left behind, they are lost for
the photo, and the next photo of the same name picks them up.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

from raw_file_extensions import RAW_FILE_EXTENSIONS

logger = logging.getLogger(__name__)


def _is_raw(name: str) -> bool:
    return os.path.splitext(name)[1].lower().lstrip(".") in RAW_FILE_EXTENSIONS


def _another_raw_uses_stem(photo: Path) -> bool:
    """Whether a RAW beside ``photo`` shares its stem, and so its IMG_1.xmp."""
    try:
        names = os.listdir(photo.parent)
    except OSError:
        return True  # cannot tell: leave the shared sidecar where it is
    own, stem = photo.name.lower(), photo.stem.lower()
    return any(
        n.lower() != own and os.path.splitext(n)[0].lower() == stem and _is_raw(n)
        for n in names
    )


def sidecars_of(photo_path: str) -> List[Path]:
    """Sidecars that belong to this photo and to no other photo beside it."""
    from custom_models import _companion_sidecars

    photo = Path(photo_path)
    found = _companion_sidecars(photo)
    own = photo.name.lower() + "."
    if any(not s.name.lower().startswith(own) for s in found) and _another_raw_uses_stem(photo):
        found = [s for s in found if s.name.lower().startswith(own)]
    return found


def move_photo_to_discard(photo_path: str) -> str:
    """Move a photo and its sidecars into ``Discard/`` beside it; the new path.

    All of them get the same free name, so nothing there is replaced.
    """
    from custom_models import _sidecar_dest_name

    photo = Path(photo_path)
    folder = photo.parent / "Discard"
    folder.mkdir(exist_ok=True)
    sidecars = sidecars_of(photo_path)
    n = 0
    while True:
        stem = photo.stem if n == 0 else f"{photo.stem}_discarded_{n}"
        target = folder / (stem + photo.suffix)
        moves = [
            (s, folder / _sidecar_dest_name(s, {photo.name: target.name}, photo.stem, stem))
            for s in sidecars
        ]
        if not target.exists() and not any(t.exists() for _s, t in moves):
            break
        n += 1
    os.rename(photo, target)
    for src, dst in moves:
        try:
            os.rename(src, dst)
        except OSError as exc:
            logger.warning("Sidecar %s stayed behind: %s", src, exc)
    return str(target)


def trash_photo(photo_path: str) -> None:
    """Send a photo and its sidecars to the Trash / Recycle Bin."""
    from send2trash import send2trash

    sidecars = sidecars_of(photo_path)
    send2trash(os.path.normpath(photo_path))
    for s in sidecars:
        try:
            send2trash(str(s))
        except Exception as exc:
            logger.warning("Sidecar %s stayed behind: %s", s, exc)
