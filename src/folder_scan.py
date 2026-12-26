"""Find the photos of a folder, with or without its subfolders."""

from __future__ import annotations

import os
import stat as stat_module
from typing import Collection, Iterable, Iterator, Tuple

SUBFOLDERS_KEY = "browse/include_subfolders"
DISCARD = "discard"


def subfolders_from_settings(settings) -> bool:
    value = settings.value(SUBFOLDERS_KEY, False)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def is_inside(folder: str, path: str, *, subfolders: bool) -> bool:
    """Whether browsing ``folder`` shows the photo ``path``."""
    if not folder or not path:
        return False
    root, parent = _norm(folder), _norm(os.path.dirname(path))
    if parent == root:
        return True
    if not subfolders or not parent.startswith(root.rstrip("\\/") + os.sep):
        return False
    between = parent[len(root):].strip("\\/").split(os.sep)
    return not any(p.startswith(".") or p.lower() == DISCARD for p in between)


def _is_junction(entry) -> bool:
    """A Windows folder link; OneDrive's folders are marked too, but are real."""
    tag = getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
    return tag == getattr(stat_module, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def photo_files(
    folder: str, extensions: Collection[str], *, subfolders: bool = False
) -> Iterator[Tuple[str, os.stat_result]]:
    """Yield (path, stat) for the photos of ``folder``.

    With ``subfolders``, also those below it, leaving out hidden folders, the
    Discard folders and links to other folders (which could go in a circle).
    """
    waiting = [folder]
    while waiting:
        below = []
        try:
            with os.scandir(waiting.pop()) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if (
                                subfolders
                                and entry.name.lower() != DISCARD
                                and not _is_junction(entry)
                            ):
                                below.append(entry.path)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        ext = os.path.splitext(entry.name)[1].lower()
                        if ext not in extensions:
                            continue
                        if ext == ".dng":
                            from common_image_loader import dng_prefers_embedded_preview_first

                            if dng_prefers_embedded_preview_first(entry.path):
                                continue
                        stat = entry.stat()
                    except OSError:
                        continue
                    if stat.st_size > 0:
                        yield entry.path, stat
        except OSError:
            continue  # no access: the other folders still count
        waiting.extend(sorted(below, reverse=True))


def by_folder(paths: Iterable[str]) -> dict:
    """``paths`` grouped by the folder each one is in."""
    groups: dict = {}
    for path in paths:
        groups.setdefault(os.path.dirname(path), []).append(path)
    return groups
