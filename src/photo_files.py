"""Take a photo's sidecars along when the photo itself is moved or trashed.

Edits, stars and labels live in the sidecar. Left behind, they are lost for
the photo, and the next photo of the same name picks them up.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Sequence, Tuple

from raw_file_extensions import RAW_FILE_EXTENSIONS

logger = logging.getLogger(__name__)

_SIDECAR_EXTENSIONS = (".xmp", ".dop", ".thm")


def _is_raw(name: str) -> bool:
    return os.path.splitext(name)[1].lower().lstrip(".") in RAW_FILE_EXTENSIONS


def _another_raw_uses_stem(photo: Path, together: Sequence[str] = ()) -> bool:
    """Whether a RAW that stays beside ``photo`` shares its stem, and so its
    IMG_1.xmp. ``together``: names that leave with it."""
    try:
        names = os.listdir(photo.parent)
    except OSError:
        return True  # cannot tell: leave the shared sidecar where it is
    stem = photo.stem.lower()
    leaving = {photo.name.lower(), *(n.lower() for n in together)}
    return any(
        n.lower() not in leaving and os.path.splitext(n)[0].lower() == stem and _is_raw(n)
        for n in names
    )


def sidecars_of(photo_path: str, together: Sequence[str] = ()) -> List[Path]:
    """Sidecars that belong to this photo and to no photo that stays beside it."""
    from custom_models import _companion_sidecars

    photo = Path(photo_path)
    found = _companion_sidecars(photo)
    own = photo.name.lower() + "."
    if any(not s.name.lower().startswith(own) for s in found) and _another_raw_uses_stem(
        photo, together
    ):
        found = [s for s in found if s.name.lower().startswith(own)]
    return found


def discard_photos(photo_paths: Sequence[str]) -> List[Tuple[str, str]]:
    """Move photos that belong together (a RAW and its JPEG) into ``Discard/``.

    Returns every move as (from, to), photos first, for ``restore_photos``.
    All files, sidecars included, get the same free name, so nothing there is
    replaced and a pair stays a pair. If a photo or a sidecar cannot move,
    everything already moved goes back and the error is raised.
    """
    from custom_models import _sidecar_dest_name

    photos = [Path(p) for p in photo_paths]
    old_stem = photos[0].stem
    folder = photos[0].parent / "Discard"
    folder.mkdir(exist_ok=True)
    sidecars: List[Path] = []
    for photo in photos:
        for s in sidecars_of(str(photo), [p.name for p in photos]):
            if not any(os.path.samefile(s, k) for k in sidecars):
                sidecars.append(s)
    n = 0
    while True:
        stem = old_stem if n == 0 else f"{old_stem}_discarded_{n}"
        names = {p.name: stem + p.name[len(old_stem):] for p in photos}
        photo_moves = [(p, folder / names[p.name]) for p in photos]
        side_moves = [
            (s, folder / _sidecar_dest_name(s, names, old_stem, stem)) for s in sidecars
        ]
        if not any(t.exists() for _s, t in photo_moves + side_moves):
            break
        n += 1
    done: List[Tuple[Path, Path]] = []
    try:
        for src, dst in photo_moves + side_moves:
            os.rename(src, dst)
            done.append((src, dst))
    except OSError:
        for src, dst in reversed(done):
            try:
                os.rename(dst, src)
            except OSError as rollback_exc:
                logger.error(
                    "Could not put %s back after a failed Discard: %s",
                    dst,
                    rollback_exc,
                )
        raise
    return [(str(a), str(b)) for a, b in done]


def move_photo_to_discard(photo_path: str) -> str:
    """Move one photo and its sidecars into ``Discard/`` beside it; the new path."""
    return discard_photos([photo_path])[0][1]


def restore_photos(moves: Sequence[Tuple[str, str]]) -> None:
    """Put back what ``discard_photos`` moved. Nothing is ever replaced.

    Raises ``FileExistsError`` if a name is taken again and
    ``FileNotFoundError`` if a photo is no longer in Discard; then no file moves.
    """
    todo = []
    for src, dst in moves:
        if not os.path.exists(dst):
            if os.path.splitext(dst)[1].lower() in _SIDECAR_EXTENSIONS:
                continue  # a sidecar deleted since: the photo still comes back
            raise FileNotFoundError(dst)
        if os.path.exists(src):
            raise FileExistsError(src)
        todo.append((src, dst))
    done = []
    try:
        for src, dst in todo:
            os.rename(dst, src)
            done.append((src, dst))
    except OSError:
        for src, dst in reversed(done):
            os.rename(src, dst)
        raise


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
