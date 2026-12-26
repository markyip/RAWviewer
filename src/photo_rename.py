"""Rename many photos at once from a template, and take it back again.

A RAW, its JPEG or HEIC partner and all their sidecars keep one common name:
the sidecars hold the edits, and are found by name only. The whole batch is
renamed or nothing is, and no file is ever replaced.

Nothing here touches the UI. ``load_rename_sources`` and ``rename_photos`` use
the disk, so call them from a worker; ``plan_batch`` does not, so it can run for
every letter typed. ``progress(done, total)`` and ``cancel()`` are optional.
"""

from __future__ import annotations

import errno
import logging
import os
import re
import sys
import time
import unicodedata
import uuid
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from custom_models import _companion_sidecars, _is_pair_photo, _sidecar_dest_name
from export_options import (
    format_export_filename,
    sanitize_filename_component,
    template_context_for_path,
)
from photo_files import _SIDECAR_EXTENSIONS, _is_raw

logger = logging.getLogger(__name__)

DEFAULT_RENAME_TEMPLATE = "{yyyy}{mm}{dd}_{seq}"
PLACEHOLDERS = (
    "name", "seq", "camera", "yyyy", "yy", "mm", "dd", "hh", "min", "ss", "rating", "label",
)

Moves = List[Tuple[str, str]]
Progress = Optional[Callable[[int, int], None]]
Cancel = Optional[Callable[[], bool]]

_TOKEN_RE = re.compile(r"\{([a-zA-Z_]+)\}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Windows gives these names to devices, whatever the extension.
_DEVICE_RE = re.compile(r"(con|prn|aux|nul|(com|lpt)[0-9¹²³])(\..*)?", re.IGNORECASE)


class RenameError(OSError):
    """Nothing was renamed. ``stranded`` lists (where a file is, where it belongs)
    for files that could not even be put back; normally empty."""

    def __init__(self, message: str, stranded: Sequence[Tuple[str, str]] = ()):
        super().__init__(message)
        self.stranded = list(stranded)


class RenameCancelled(RenameError):
    pass


def _fold(name: str) -> str:
    """Names that are one file on Windows and macOS are equal here."""
    return unicodedata.normalize("NFC", name).casefold()


def _place(path: str) -> Tuple[str, str]:
    folder, name = os.path.split(os.path.abspath(path))
    return os.path.normcase(folder), _fold(name)


def _is_sidecar(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in _SIDECAR_EXTENSIONS


# --- what is selected ------------------------------------------------------


@dataclass
class RenameGroup:
    """One shot: the files that share a name."""

    folder: str
    stem: str
    photos: List[str]  # file names, the RAW first
    sidecars: List[str]
    context: Dict[str, object]  # for the template
    alone: bool = True  # False: another photo of this name is not part of the shot


@dataclass
class RenameSources:
    groups: List[RenameGroup] = field(default_factory=list)
    # folder -> name without its last extension(s) -> a file that stays and uses it
    taken: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # folder -> every name that stays
    staying: Dict[str, set] = field(default_factory=dict)


def _note_files_that_stay(sources: RenameSources, listings: Dict[str, List[str]]) -> None:
    moving: Dict[str, set] = {}
    for g in sources.groups:
        moving.setdefault(g.folder, set()).update(_fold(n) for n in g.photos + g.sidecars)
    sources.taken, sources.staying = {}, {}
    for folder, names in listings.items():
        stay = [n for n in names if _fold(n) not in moving.get(folder, ())]
        sources.staying[folder] = {_fold(n) for n in stay}
        taken = sources.taken[folder] = {}
        for name in stay:
            if not (_is_sidecar(name) or _is_pair_photo(Path(name))):
                continue
            stem = name
            while "." in stem:  # a.CR3.xmp belongs to "a.CR3" and to "a"
                stem = stem.rpartition(".")[0]
                taken.setdefault(_fold(stem), name)


def _find_sidecars(
    folder: str, photos: Sequence[str], listing: Dict[str, str], alone: bool = True
) -> List[str]:
    """``listing``: the folder's names, by themselves and folded."""
    found: List[str] = []
    for name in photos:
        for s in _companion_sidecars(Path(folder, name)):
            real = listing.get(s.name) or listing.get(_fold(s.name)) or s.name
            # The other photo of this name stays, so a sidecar they share does too.
            if real not in found and (alone or _fold(real).startswith(_fold(name) + ".")):
                found.append(real)
    return found


def _by_name(names: Sequence[str]) -> Dict[str, str]:
    out = {_fold(n): n for n in names}
    out.update((n, n) for n in names)
    return out


def _describe(path: str, info: Optional[dict]) -> Dict[str, object]:
    """Capture time, camera and the like for the template."""
    from photo_info import CaptureTime, capture_time_override
    from raw_adjustments import load_catalog_for_file

    when = CaptureTime.parse(capture_time_override(path))
    camera = ""
    if info:
        from common_image_loader import normalize_capture_time_string

        if when is None:
            shown = normalize_capture_time_string(info.get("capture_time"))  # "HH:MM:SS YYYY-MM-DD"
            when = CaptureTime.parse(" ".join(reversed(shown.split()))) if shown else None
        camera = str(info.get("camera_model") or "").strip()
        camera = "" if camera.lower() == "unknown" else camera
    if when is None or not camera:
        try:
            from metadata_backend import process_file_from_path

            tags = process_file_from_path(path, details=False) or {}
        except Exception:
            tags = {}
        camera = camera or str(tags.get("Image Model") or "").strip()
        for tag in ("EXIF DateTimeOriginal", "EXIF DateTimeDigitized", "Image DateTime"):
            when = when or CaptureTime.parse(tags.get(tag))
    rating, label, _words = load_catalog_for_file(path)
    context = template_context_for_path(path, export_format="jpeg", rating=rating)
    context["capture_time"] = when.moment if when else ""  # then the file's own date is used
    context["camera"] = sanitize_filename_component(camera) if camera else "camera"
    context["label_text"] = sanitize_filename_component(label) if label else ""
    return context


def load_rename_sources(
    paths: Sequence[str],
    *,
    info_for: Optional[Callable[[str], Optional[dict]]] = None,
    progress: Progress = None,
    cancel: Cancel = None,
) -> RenameSources:
    """Find the partners and sidecars of ``paths``, in that order.

    A photo with the same name as a RAW beside it is its partner, selected or
    not. ``info_for(path)`` may give a dict with ``capture_time`` and
    ``camera_model`` (the image cache does), which saves opening the file.
    """
    sources = RenameSources()
    listings: Dict[str, List[str]] = {}
    spelling: Dict[str, Dict[str, str]] = {}
    by_stem: Dict[str, Dict[str, List[str]]] = {}
    spelled: Dict[str, str] = {}  # one folder may come as D:/Trip and d:/trip
    done = set()
    for i, path in enumerate(paths):
        if cancel is not None and cancel():
            raise RenameCancelled("Cancelled")
        folder, name = os.path.split(os.path.abspath(path))
        folder = spelled.setdefault(os.path.normcase(folder), folder)
        if folder not in listings:
            try:
                listings[folder] = os.listdir(folder)
            except OSError as exc:
                raise RenameError(_reason(folder, exc)) from exc
            spelling[folder] = _by_name(listings[folder])
            stems = by_stem[folder] = {}
            for n in listings[folder]:
                if _is_pair_photo(Path(n)):
                    stems.setdefault(_fold(os.path.splitext(n)[0]), []).append(n)
        # As the folder spells it; the caller's path may differ in case.
        same = by_stem[folder].get(_fold(os.path.splitext(name)[0]), [])
        real = next((n for n in same if n == name), None) or next(
            (n for n in same if _fold(n) == _fold(name)), None
        )
        if real is None:
            if not os.path.isfile(path):
                raise RenameError(f"{name} is no longer there")
            real, same = name, [name]
        if (folder, real) in done:
            continue
        shot = same if any(_is_raw(n) for n in same) else [real]
        shot = sorted(shot, key=lambda n: (not _is_raw(n), n))
        done.update((folder, n) for n in shot)
        stem = os.path.splitext(shot[0])[0]
        alone = len(same) == len(shot)
        lead = os.path.join(folder, shot[0])
        context = _describe(lead, info_for(lead) if info_for else None)
        sources.groups.append(
            RenameGroup(folder, stem, shot, _find_sidecars(folder, shot, spelling[folder], alone), context, alone)
        )
        if progress is not None:
            progress(i + 1, len(paths))
    _note_files_that_stay(sources, listings)
    return sources


# --- the new names ---------------------------------------------------------


@dataclass
class RenamePlan:
    moves: Moves = field(default_factory=list)  # every file, photos before their sidecars
    names: List[Tuple[str, str]] = field(default_factory=list)  # (old, new) of each shot, to show
    problems: List[str] = field(default_factory=list)  # why it cannot be done
    settings: Tuple[str, int, int] = ("", 1, 3)  # template, start, digits

    @property
    def ok(self) -> bool:
        return bool(self.moves) and not self.problems


def _new_stem(template: str, context: Dict[str, object], number: int, digits: int) -> str:
    # The counter's digits and the camera are not among the export placeholders.
    values = {
        "seq": f"{number:0{max(1, digits)}d}",
        "camera": re.sub(r"[{}]", "", str(context["camera"])),
        "label": re.sub(r"[{}]", "", str(context["label_text"])),
    }
    filled = _TOKEN_RE.sub(lambda m: values.get(m.group(1), m.group(0)), template)
    # The "_" keeps a name that starts with dots from being taken for an extension.
    whole = format_export_filename("_" + filled + ".{ext}", context)
    stem = _CONTROL_RE.sub("", whole[1 : -len("." + str(context["ext"]))])
    return sanitize_filename_component(stem) if stem.strip(" .") else ""


def _length(name: str) -> int:
    """In the units the file system limits to 255."""
    return len(name.encode("utf-16-le")) // 2 if sys.platform == "win32" else len(name.encode("utf-8"))


def plan_batch(
    sources: RenameSources, template: str, *, start: int = 1, digits: int = 3
) -> RenamePlan:
    """The new name of every file, and what stands in the way. No disk access."""
    plan = RenamePlan(settings=(template, start, digits))
    template = re.sub(r"\.\{ext\}\s*$", "", template or "").strip()  # every file keeps its own
    problems: Dict[str, None] = {}
    if not template:
        plan.problems = ["Type a name first"]
        return plan
    for token in re.findall(r"\{[^{}]*\}", template):
        if token[1:-1] not in PLACEHOLDERS:
            problems[f"Unknown placeholder: {token}"] = None
    used: Dict[Tuple[str, str], str] = {}  # new stem -> old stem
    targets = set()
    for i, g in enumerate(sources.groups):
        new = _new_stem(template, g.context, start + i, digits)
        if not new:
            problems["The new name is empty"] = None
            continue
        photos = {n: new + os.path.splitext(n)[1] for n in g.photos}
        sidecars = {s: _sidecar_dest_name(Path(s), photos, g.stem, new) for s in g.sidecars}
        plan.names.append((g.photos[0], photos[g.photos[0]]))
        first = photos[g.photos[0]]
        if _DEVICE_RE.fullmatch(new):
            problems[f"{first} is not allowed as a file name"] = None
        if max(_length(n) for n in (*photos.values(), *sidecars.values())) > 255:
            problems["The new name is too long"] = None
        folder = os.path.normcase(g.folder)
        old_stem = used.setdefault((folder, _fold(new)), _fold(g.stem))
        everything = [*photos.items(), *sidecars.items()]
        clash = old_stem != _fold(g.stem)
        for _old, name in everything:
            clash = clash or (folder, _fold(name)) in targets
            targets.add((folder, _fold(name)))
        if clash:
            problems[f"More than one photo would be named {first}. Add {{seq}} to number them."] = None
        staying = sources.staying.get(g.folder, ())
        blocker = next((name for _old, name in everything if _fold(name) in staying), None)
        if blocker is None and _fold(new) != _fold(g.stem):
            # A stray sidecar or photo of that name would be taken for this photo's.
            blocker = sources.taken.get(g.folder, {}).get(_fold(new))
        if blocker is not None:
            problems[f"{blocker} already exists"] = None
        plan.moves.extend(
            (os.path.join(g.folder, old), os.path.join(g.folder, name))
            for old, name in everything
            if old != name
        )
    plan.problems = list(problems)
    return plan


# --- doing it --------------------------------------------------------------


def _reason(path: str, exc: OSError) -> str:
    name = os.path.basename(path)
    if isinstance(exc, FileExistsError):
        return f"{name} already exists"
    if isinstance(exc, FileNotFoundError):
        return f"{name} is no longer there"
    if isinstance(exc, PermissionError):
        return f"{name} is in use, or its folder is read-only"
    return f"{name}: {exc.strerror or exc}"


def _rename_one(src: str, dst: str) -> None:
    """os.rename that never replaces a file, and waits for a virus scanner."""
    from raw_adjustments import _xmp_write_lock, forget_cached_sidecar

    sidecar = next((p for p in (src, dst) if _is_sidecar(p)), None)
    # Not in the middle of an edit being saved.
    with _xmp_write_lock(sidecar) if sidecar else nullcontext():
        for wait in (0.05, 0.1, 0.2, 0.4, None):
            # Windows refuses by itself; elsewhere a rename replaces silently.
            if os.name != "nt" and os.path.lexists(dst):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), dst)
            try:
                os.rename(src, dst)
                break
            except FileExistsError:
                raise
            except PermissionError:
                if os.name != "nt" or wait is None:
                    raise
                time.sleep(wait)
    if sidecar:
        forget_cached_sidecar(src)
        forget_cached_sidecar(dst)


def _move_all(moves: Moves, progress: Progress = None, cancel: Cancel = None) -> None:
    """Every move or none. Names may swap: those go through a temporary one."""
    sources = {_place(a): a for a, _b in moves}
    wanted = [_place(b) for _a, b in moves]
    for src, _dst in moves:
        if not os.path.lexists(src):
            raise RenameError(f"{os.path.basename(src)} is no longer there")
    seen = set()
    for (_src, dst), place in zip(moves, wanted):
        if place in seen or (os.path.lexists(dst) and place not in sources):
            raise RenameError(f"{os.path.basename(dst)} already exists")
        seen.add(place)
    token = uuid.uuid4().hex[:6]
    steps: Moves = []
    first: Moves = []
    for i, (src, dst) in enumerate(moves):
        if _place(src) in seen:  # its name is needed by another file, or changes case only
            folder, name = os.path.split(src)
            # The old name stays readable, should the computer stop half way.
            shown = name if _length(name) < 200 else str(i)
            waiting = os.path.join(folder, f"{shown}.{token}.renaming")
            first.append((src, waiting))
            src = waiting
        steps.append((src, dst))
    steps = first + steps
    done: Moves = []
    try:
        for n, (src, dst) in enumerate(steps):
            if cancel is not None and cancel():
                raise RenameCancelled("Cancelled")
            try:
                _rename_one(src, dst)
            except OSError as exc:
                blamed = dst if isinstance(exc, FileExistsError) else src
                blamed = next((a for a, w in first if w == blamed), blamed)
                raise RenameError(_reason(blamed, exc)) from exc
            done.append((src, dst))
            if progress is not None:
                progress(n + 1, len(steps))
    except BaseException as exc:
        stranded = []
        for src, dst in reversed(done):
            try:
                _rename_one(dst, src)
            except OSError:
                logger.error("Could not rename %s back to %s", dst, src, exc_info=True)
                stranded.append((dst, next((a for a, w in first if w == src), src)))
        if stranded:
            names = ", ".join(os.path.basename(p) for p, _home in stranded)
            raise RenameError(f"{exc}\n\nThese files could not be renamed back: {names}", stranded) from exc
        raise


def rename_photos(
    sources: RenameSources, plan: RenamePlan, *, progress: Progress = None, cancel: Cancel = None
) -> Moves:
    """Rename everything in ``plan``; the record ``undo_rename`` takes.

    Raises RenameError when anything is in the way, and then nothing has changed.
    """
    if plan.problems:
        raise RenameError(plan.problems[0])
    # The folder may have changed while the dialog was open, so look once more.
    try:
        listings = {g.folder: os.listdir(g.folder) for g in sources.groups}
    except OSError as exc:
        raise RenameError(_reason(str(exc.filename or ""), exc)) from exc
    spelling = {folder: _by_name(names) for folder, names in listings.items()}
    for g in sources.groups:
        g.sidecars = _find_sidecars(g.folder, g.photos, spelling[g.folder], g.alone)
    _note_files_that_stay(sources, listings)
    template, start, digits = plan.settings
    now = plan_batch(sources, template, start=start, digits=digits)
    if now.problems:
        raise RenameError(now.problems[0])
    _move_all(now.moves, progress, cancel)
    _forget_times()
    return now.moves


def _forget_times() -> None:
    """Sidecars that swapped names can have the same size and time of saving."""
    import photo_info

    photo_info._TIMES.clear()


def photo_moves(record: Moves) -> Moves:
    """The photos of a record, without their sidecars."""
    return [(old, new) for old, new in record if not _is_sidecar(old)]


def undo_rename(record: Moves, *, progress: Progress = None) -> Moves:
    """Give the files of ``rename_photos`` their old names back, all or none.

    Sidecars made since then go along. Returns the moves made: (from, to).
    """
    moves: Moves = [(new, old) for old, new in photo_moves(record)]
    known = {_place(new) for _old, new in record}
    moves += [(new, old) for old, new in record if _is_sidecar(old) and os.path.lexists(new)]
    for old, new in photo_moves(record):
        folder, name = os.path.split(new)
        home, old_name = os.path.split(old)
        for s in _companion_sidecars(Path(new)):
            if _place(str(s)) in known:
                continue
            known.add(_place(str(s)))
            back = _sidecar_dest_name(
                s, {name: old_name}, os.path.splitext(name)[0], os.path.splitext(old_name)[0]
            )
            moves.append((str(s), os.path.join(home, back)))
    _move_all(moves, progress)
    _forget_times()
    return moves
