"""Find the photos of a folder, with or without its subfolders."""

from __future__ import annotations

import os
import stat as stat_module
from typing import Collection, Iterable, Iterator, Tuple

SUBFOLDERS_KEY = "browse/include_subfolders"
DISCARD = "discard"
NO_SUBFOLDER_FALLBACK_ENV = "RAWVIEWER_NO_SUBFOLDER_FALLBACK"
MAX_FALLBACK_DIRS = 64


def subfolders_from_settings(settings) -> bool:
    value = settings.value(SUBFOLDERS_KEY, False)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def fallback_scan_enabled() -> bool:
    """Empty-folder one-level scan, unless ``RAWVIEWER_NO_SUBFOLDER_FALLBACK`` is set."""
    raw = os.environ.get(NO_SUBFOLDER_FALLBACK_ENV)
    if raw is None:
        return True
    return str(raw).strip().lower() not in {"1", "true", "yes", "on"}


def is_inside(folder: str, path: str, *, subfolders: bool, one_level: bool = False) -> bool:
    """Whether browsing ``folder`` shows the photo ``path``."""
    if not folder or not path:
        return False
    root, parent = _norm(folder), _norm(os.path.dirname(path))
    if parent == root:
        return True
    if not parent.startswith(root.rstrip("\\/") + os.sep):
        return False
    between = parent[len(root):].strip("\\/").split(os.sep)
    if any(p.startswith(".") or p.lower() == DISCARD for p in between):
        return False
    if subfolders:
        return True
    return bool(one_level) and len(between) == 1


def _is_junction(entry) -> bool:
    """A Windows folder link; OneDrive's folders are marked too, but are real."""
    tag = getattr(entry.stat(follow_symlinks=False), "st_reparse_tag", 0)
    return tag == getattr(stat_module, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _scan_one_folder(
    folder: str, extensions: Collection[str], *, collect_dirs: bool
) -> Iterator[Tuple[str, os.stat_result] | str]:
    """Yield photos in ``folder``. With ``collect_dirs``, also yield child folder paths."""
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if entry.name.startswith("."):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if (
                            collect_dirs
                            and entry.name.lower() != DISCARD
                            and not _is_junction(entry)
                        ):
                            yield entry.path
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
        return  # no access: the other folders still count


def photo_files(
    folder: str,
    extensions: Collection[str],
    *,
    subfolders: bool = False,
    one_level: bool = False,
) -> Iterator[Tuple[str, os.stat_result]]:
    """Yield (path, stat) for the photos of ``folder``.

    With ``subfolders``, also those below it, leaving out hidden folders, the
    Discard folders and links to other folders (which could go in a circle).
    With ``one_level`` (and not ``subfolders``), also photos in the immediate
    child folders, still leaving out hidden folders, Discard, and junctions.
    """
    if subfolders:
        waiting = [folder]
        while waiting:
            below = []
            for item in _scan_one_folder(waiting.pop(), extensions, collect_dirs=True):
                if isinstance(item, str):
                    below.append(item)
                else:
                    yield item
            waiting.extend(sorted(below, reverse=True))
        return

    found = False
    children: list[str] = []
    for item in _scan_one_folder(folder, extensions, collect_dirs=one_level):
        if isinstance(item, str):
            children.append(item)
        else:
            found = True
            yield item
    if not one_level:
        return
    for child in sorted(children)[:MAX_FALLBACK_DIRS]:
        yield from (
            item
            for item in _scan_one_folder(child, extensions, collect_dirs=False)
            if not isinstance(item, str)
        )


def photo_files_for_browse(
    folder: str, extensions: Collection[str], *, subfolders: bool = False
) -> Tuple[list[Tuple[str, os.stat_result]], bool]:
    """Photos to show for ``folder``, and whether an empty folder used the one-level fallback.

    Include Subfolders stays a separate recursive scan. The fallback only runs
    when that option is off, the folder itself has no supported photos, and
    ``RAWVIEWER_NO_SUBFOLDER_FALLBACK`` is unset.
    """
    if subfolders:
        return list(photo_files(folder, extensions, subfolders=True)), False
    top = list(photo_files(folder, extensions, subfolders=False))
    if top or not fallback_scan_enabled():
        return top, False
    nested = list(photo_files(folder, extensions, one_level=True))
    return nested, bool(nested)


def by_folder(paths: Iterable[str]) -> dict:
    """``paths`` grouped by the folder each one is in."""
    groups: dict = {}
    for path in paths:
        groups.setdefault(os.path.dirname(path), []).append(path)
    return groups
