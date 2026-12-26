"""Verified memory-card ingest with dated folder templates and SHA-256 verification.

Inspired by Photo Mechanic / RawSift: recursively scans an SD/CFexpress card
folder for supported RAW + standard images, copies into dated destination
subfolders (e.g. ``{date}`` -> ``2026-12-17``), verifies every copied byte
against the source SHA-256 digest (hardware-accelerated via OpenSSL), removes
any partial/corrupted target on mismatch or cancellation, and skips already-
ingested verified files. A different photo of the same name is never replaced:
the new one gets a ``_1`` style name.

Optionally writes a second, separately verified copy in the same pass and
renames the photos from a template.
"""

from __future__ import annotations

import datetime
import errno
import hashlib
import logging
import os
import re
import shutil
import stat
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Iterable, List, Optional, Sequence

from raw_file_extensions import RAW_FILE_EXTENSIONS, STANDARD_IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

_SUPPORTED_DOT_EXTS = frozenset(
    f".{ext}" for ext in (RAW_FILE_EXTENSIONS | STANDARD_IMAGE_EXTENSIONS)
)
_COPY_BUF_BYTES = 1024 * 1024  # 1 MiB streaming copy + simultaneous hash


class IngestCancelled(Exception):
    """Raised when the user cancels an active memory-card ingest."""


@dataclass
class IngestSummary:
    total_found: int = 0
    copied: int = 0
    renamed: int = 0  # copied under another name: a different photo had theirs
    skipped_existing: int = 0
    failed: int = 0
    verified_bytes: int = 0
    dest_folders: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    cancelled: bool = False
    # Sources without a good copy in the destination, sidecars included.
    missing: List[str] = field(default_factory=list)
    processed: int = 0  # photos dealt with before a cancel
    # The second copy, counted on its own; None = none was asked for.
    second: Optional["IngestSummary"] = None
    verified_twice: int = 0  # both copies compared with the card
    shortages: List["SpaceShortage"] = field(default_factory=list)
    not_started: bool = False  # no room for the first copy


def discover_ingest_files(src_dir: str) -> List[str]:
    """Recursively collect supported photo files under ``src_dir``."""
    found: List[str] = []
    if not src_dir or not os.path.isdir(src_dir):
        return found
    for root, dirs, files in os.walk(src_dir):
        # Skip macOS/Windows metadata/trash folders on cards.
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".") and d.lower() not in ("$recycle.bin", "system volume information")
        )
        for name in sorted(files):
            if name.startswith(".") or name.startswith("._"):
                continue
            ext = os.path.splitext(name)[1].lower()
            if ext in _SUPPORTED_DOT_EXTS:
                found.append(os.path.join(root, name))
    return found


# --------------------------------------------------------------------------
# Ingest filters: in-camera rating, protect flag, colour label, file type.
# --------------------------------------------------------------------------

KIND_RAW = "raw"
KIND_JPEG = "jpeg"
KIND_HEIF = "heif"
KIND_OTHER = "other"
INGEST_KINDS = (KIND_RAW, KIND_JPEG, KIND_HEIF, KIND_OTHER)
_JPEG_EXTS = frozenset({".jpg", ".jpeg"})
_HEIF_EXTS = frozenset({".heic", ".heif", ".hif", ".avif"})
_RAW_DOT_EXTS = frozenset(f".{e}" for e in RAW_FILE_EXTENSIONS)

# Where cameras put the in-camera star rating (first hit wins, highest kept):
#   Canon CR3 / Fujifilm RAF / Nikon Z: embedded XMP xmp:Rating
#   Sony ARW: MakerNote Sony2 Rating;  many bodies: EXIF 0x4746 Rating
_RATING_KEYS = ("Xmp.xmp.Rating", "Exif.Image.Rating", "Exif.Sony2.Rating", "Exif.Photo.Rating")
_LABEL_KEYS = ("Xmp.xmp.Label",)


def file_kind(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in _RAW_DOT_EXTS:
        return KIND_RAW
    if ext in _JPEG_EXTS:
        return KIND_JPEG
    if ext in _HEIF_EXTS:
        return KIND_HEIF
    return KIND_OTHER


def is_write_protected(path: str) -> bool:
    """In-camera "Protect" (DCF): the camera sets the FAT/exFAT read-only
    attribute on the file. Windows reports it as FILE_ATTRIBUTE_READONLY;
    macOS' msdos/exfat drivers present it as no write permission (or the
    user "locked" flag). No maker writes it to EXIF, so this is the only test.
    """
    try:
        st = os.stat(path)
    except OSError:
        return False
    if sys.platform == "win32":
        return bool(getattr(st, "st_file_attributes", 0) & 0x1)  # FILE_ATTRIBUTE_READONLY
    if getattr(st, "st_flags", 0) & getattr(stat, "UF_IMMUTABLE", 0x2):
        return True
    return not (st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _int_or_none(v) -> Optional[int]:
    try:
        return int(float(str(v).strip().split()[0]))
    except (TypeError, ValueError, IndexError):
        return None


@dataclass
class IngestFileInfo:
    path: str
    kind: str
    protected: bool = False
    rating: int = 0  # 0 = unrated, -1 = rejected, 1..5 stars
    label: str = ""
    meta_read: bool = False


def read_ingest_info(path: str, *, with_metadata: bool = True) -> IngestFileInfo:
    """Kind + protect flag (free), plus in-camera rating/label (reads metadata)."""
    info = IngestFileInfo(path=path, kind=file_kind(path), protected=is_write_protected(path))
    if not with_metadata:
        return info
    info.meta_read = True
    vals: dict = {}
    try:
        from metadata_backend import exiv2_image, has_metadata_engine

        if has_metadata_engine():
            with exiv2_image(path) as im:
                try:
                    vals.update(im.read_exif() or {})
                except Exception:
                    pass
                try:
                    vals.update(im.read_xmp() or {})
                except Exception:
                    pass
    except Exception:
        vals = {}
    ratings = [r for r in (_int_or_none(vals.get(k)) for k in _RATING_KEYS) if r is not None]
    if ratings:
        info.rating = -1 if min(ratings) < 0 else max(0, min(5, max(ratings)))
    # Card sidecars (some bodies / tethering apps write NAME.xmp next to it).
    if not ratings or not any(vals.get(k) for k in _LABEL_KEYS):
        for side in (os.path.splitext(path)[0] + ".xmp", path + ".xmp"):
            if os.path.isfile(side):
                try:
                    from raw_adjustments import parse_xmp_rating

                    if not ratings:
                        info.rating = int(parse_xmp_rating(side))
                    with open(side, "r", encoding="utf-8", errors="ignore") as fh:
                        txt = fh.read()
                    m = re.search(r'xmp:Label(?:="([^"]*)"|>([^<]*)<)', txt)
                    if m and not info.label:
                        info.label = (m.group(1) or m.group(2) or "").strip()
                except Exception:
                    pass
                break
    for k in _LABEL_KEYS:
        if vals.get(k) and not info.label:
            info.label = str(vals[k]).strip()
    return info


@dataclass(frozen=True)
class IngestFilter:
    """All conditions must hold. Empty ``kinds`` / ``labels`` = any."""

    min_rating: int = 0  # >= N stars (0 = no rating condition)
    protected_only: bool = False
    labels: FrozenSet[str] = frozenset()
    kinds: FrozenSet[str] = frozenset()
    skip_rejected: bool = False

    def needs_metadata(self) -> bool:
        return self.min_rating > 0 or bool(self.labels) or self.skip_rejected

    def is_empty(self) -> bool:
        return not (self.needs_metadata() or self.protected_only or self.kinds)

    def matches(self, info: IngestFileInfo) -> bool:
        if self.kinds and info.kind not in self.kinds:
            return False
        if self.protected_only and not info.protected:
            return False
        if self.skip_rejected and info.rating < 0:
            return False
        if self.min_rating > 0 and info.rating < self.min_rating:
            return False
        if self.labels and info.label.casefold() not in {l.casefold() for l in self.labels}:
            return False
        return True


def filter_ingest_files(
    files: Sequence[str],
    flt: IngestFilter,
    *,
    infos: Optional[dict] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[str]:
    """Paths in ``files`` that pass ``flt`` (order kept). ``infos`` caches
    IngestFileInfo per path across calls, so changing a filter in the dialog
    does not re-read the card."""
    if flt.is_empty():
        return list(files)
    cache = infos if infos is not None else {}
    out: List[str] = []
    meta = flt.needs_metadata()
    n = len(files)
    for i, p in enumerate(files):
        if cancel_check is not None and cancel_check():
            break
        info = cache.get(p)
        if info is None or (meta and not info.meta_read):
            info = read_ingest_info(p, with_metadata=meta)
            cache[p] = info
        if flt.matches(info):
            out.append(p)
        if progress_cb is not None and (i % 25 == 0 or i == n - 1):
            progress_cb(i + 1, n)
    return out


def _sha256_file(path: str, cancel_check: Optional[Callable[[], bool]] = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if cancel_check is not None and cancel_check():
                raise IngestCancelled()
            chunk = fh.read(_COPY_BUF_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fingerprint(path: str) -> tuple:
    """Size plus a digest of the first and last 256 KiB.

    The start holds the EXIF data and the end picture data, so this tells two
    photos apart without reading them whole.
    """
    n = 256 * 1024
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        h = hashlib.sha256(fh.read(n))
        fh.seek(max(0, size - n))
        h.update(fh.read(n))
    return size, h.digest()


# --------------------------------------------------------------------------
# Writing: one read of the card, any number of verified copies.
# --------------------------------------------------------------------------


def _open_part(dst_path: str):
    """A new temporary file beside ``dst_path``; never one that is already there."""
    n = 0
    while True:
        tmp = f"{dst_path}.part" if n == 0 else f"{dst_path}.{n}.part"
        try:
            return tmp, open(tmp, "xb")
        except FileExistsError:
            n += 1


def _remove_part(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        try:  # Windows keeps read-only files
            os.chmod(path, stat.S_IWUSR | stat.S_IRUSR)
            os.remove(path)
        except OSError:
            logger.warning("[INGEST] Could not remove %s", path)


def _move_into_place(tmp: str, dst: str, replace: bool) -> None:
    """Give the finished file its name, without ever replacing another file."""
    if replace:
        os.replace(tmp, dst)
    elif sys.platform == "win32":
        os.rename(tmp, dst)  # fails if the name is taken
    else:
        try:
            os.link(tmp, dst)  # same; os.rename would replace
        except FileExistsError:
            raise
        except OSError:  # exFAT and many network drives have no links
            if os.path.lexists(dst):
                raise FileExistsError(errno.EEXIST, "File exists", dst)
            os.rename(tmp, dst)
        else:
            os.unlink(tmp)


def _copy_to_all(
    read_from: str,
    targets: Sequence[str],
    *,
    verify: bool,
    pool: ThreadPoolExecutor,
    cancel_check: Optional[Callable[[], bool]] = None,
    expected: str = "",
    times_from: str = "",
    replace: bool = False,
) -> tuple:
    """Read a file once and write it to every target. Returns (bytes, errors).

    ``errors`` maps a target to what went wrong there; the others are not held
    up by it. A target gets its name only when its content was written, and with
    ``verify`` read back and compared. A problem reading the source is raised.
    """
    errors: dict = {}
    parts: dict = {}  # target -> (temporary path, open file or None)

    def alive() -> List[str]:
        return [t for t in targets if t not in errors]

    def drop(target: str) -> None:
        tmp, fh = parts.pop(target, (None, None))
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        if tmp is not None:
            _remove_part(tmp)

    def each(step: Callable[[str], None]) -> None:
        """Run ``step`` for every remaining target, all at the same time."""
        todo = alive()
        jobs = [(t, pool.submit(step, t).result) for t in todo[1:]]
        if todo:
            jobs.insert(0, (todo[0], lambda: step(todo[0])))
        cancelled = False
        for target, wait in jobs:
            try:
                wait()
            except IngestCancelled:
                cancelled = True
            except Exception as exc:
                errors[target] = exc
                drop(target)
        if cancelled:
            raise IngestCancelled()

    def start(target: str) -> None:
        parts[target] = _open_part(target)

    def finish(target: str) -> None:
        tmp, fh = parts[target]
        fh.flush()
        os.fsync(fh.fileno())
        fh.close()
        parts[target] = (tmp, None)
        if verify:
            got = _sha256_file(tmp, cancel_check)
            if got != digest:
                raise IOError(
                    f"SHA-256 verification failed for {os.path.basename(target)} "
                    f"(src={digest[:12]} dst={got[:12]})"
                )

    try:
        src_hash = hashlib.sha256()
        total = 0
        with open(read_from, "rb") as fsrc:
            each(start)
            while alive():
                if cancel_check is not None and cancel_check():
                    raise IngestCancelled()
                buf = fsrc.read(_COPY_BUF_BYTES)
                if not buf:
                    break
                src_hash.update(buf)
                total += len(buf)
                each(lambda t: parts[t][1].write(buf))
        digest = src_hash.hexdigest()
        if expected and alive() and digest != expected:
            raise IOError(f"{os.path.basename(read_from)} changed while it was copied")
        each(finish)
        for target in alive():
            tmp = parts[target][0]
            try:
                shutil.copystat(times_from or read_from, tmp)
            except OSError as exc:
                logger.info("[INGEST] Dates not kept for %s: %s", target, exc)
            try:
                _move_into_place(tmp, target, replace)
                parts.pop(target)
            except OSError as exc:
                errors[target] = exc
                drop(target)
        return total, errors
    finally:
        for target in list(parts):
            drop(target)


# --------------------------------------------------------------------------
# Where the copies may go, and whether they fit.
# --------------------------------------------------------------------------


class IngestDestinationError(ValueError):
    """The second folder is not a place for a second copy."""


MSG_SECOND_IN_SOURCE = (
    "The second folder and the source folder must be separate, not one inside the other."
)
MSG_SECOND_IN_FIRST = (
    "The second folder and the destination folder must be separate, not one inside the other."
)
MSG_SECOND_GONE = "The second folder is not available."
MSG_NO_ROOM = "Not enough free space."


def _is_same_or_inside(path: str, folder: str) -> bool:
    """Whether ``path`` is ``folder`` or below it, links and letter case resolved."""
    want = os.path.normcase(os.path.realpath(folder))
    try:
        want_id = os.stat(folder)
    except OSError:
        want_id = None
    cur = os.path.realpath(path)
    while True:
        if os.path.normcase(cur) == want:
            return True
        if want_id is not None and want_id.st_ino:
            try:
                if os.path.samestat(os.stat(cur), want_id):
                    return True
            except OSError:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent


def check_second_destination(src_dir: str, dst_root: str, second_dst_root: str) -> None:
    """Raise IngestDestinationError unless the second folder stands on its own."""
    for other, message in (
        (src_dir, MSG_SECOND_IN_SOURCE),
        (dst_root, MSG_SECOND_IN_FIRST),
    ):
        if other and (
            _is_same_or_inside(second_dst_root, other) or _is_same_or_inside(other, second_dst_root)
        ):
            raise IngestDestinationError(message)


@dataclass
class SpaceShortage:
    folder: str
    needed: int
    free: int
    second: bool  # the first copy still fits
    both: bool = False  # both folders are on this drive


def _existing_parent(path: str) -> str:
    cur = os.path.abspath(path)
    while not os.path.isdir(cur):
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return cur


def _free_bytes(path: str) -> Optional[int]:
    """Free space for ``path``, or None when the drive does not say."""
    try:
        usage = shutil.disk_usage(_existing_parent(path))
    except OSError:
        return None
    return usage.free if usage.total > 0 else None


# --------------------------------------------------------------------------
# Names.
# --------------------------------------------------------------------------

DEFAULT_IMPORT_TEMPLATE = "{yyyy}-{mm}-{dd}_{name}"
IMPORT_PLACEHOLDERS = frozenset(
    ("yyyy", "yy", "mm", "dd", "hh", "min", "ss", "name", "camera", "seq", "rating", "label", "ext")
)
_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"] + [f"{d}{i}" for d in ("COM", "LPT") for i in range(1, 10)]
)


@dataclass(frozen=True)
class ShotMeta:
    timestamp: float = 0.0  # capture time, 0 = not in the file
    camera: str = ""


def read_shot_meta(path: str) -> ShotMeta:
    """Capture time and camera model in one read of the file's EXIF."""
    try:
        import metadata_backend
        from common_image_loader import parse_capture_time_to_timestamp

        tags = metadata_backend.process_file_from_path(path, details=False)
    except Exception:
        return ShotMeta()
    ts = 0.0
    for name in (
        "EXIF DateTimeOriginal",
        "EXIF DateTimeDigitized",
        "Image DateTime",
        "EXIF DateTime",
    ):
        if name in tags:
            ts = parse_capture_time_to_timestamp(str(tags[name]))
            if ts > 0:
                break
    return ShotMeta(max(0.0, ts), str(tags.get("Image Model") or "").strip(" \0"))


def _file_timestamp(path: str) -> float:
    st = os.stat(path)
    return float(getattr(st, "st_birthtime", st.st_mtime) or st.st_mtime)


def unknown_placeholders(template: str) -> List[str]:
    """``{words}`` in a name template that stand for nothing."""
    return [t for t in re.findall(r"\{[^{}]*\}", template or "") if t[1:-1] not in IMPORT_PLACEHOLDERS]


def _short(text: str, max_bytes: int) -> str:
    return text.encode("utf-8")[:max_bytes].decode("utf-8", "ignore")


def import_stem(
    template: str,
    path: str,
    *,
    seq: int = 1,
    meta: ShotMeta = ShotMeta(),
    rating: int = 0,
    label: str = "",
) -> str:
    """The new name, without extension, that ``template`` gives the photo at ``path``."""
    from export_options import (
        format_export_filename,
        sanitize_filename_component,
        template_context_for_path,
    )

    tpl = (template or "").strip()
    if tpl.endswith(".{ext}"):  # as in the export dialog; the photo keeps its own
        tpl = tpl[: -len(".{ext}")]
    if not tpl:
        tpl = "{name}"
    camera = re.sub(r"[{}]", "", meta.camera)
    tpl = tpl.replace("{camera}", sanitize_filename_component(camera or "camera"))
    ctx = template_context_for_path(path, export_format="jpeg", seq=seq, rating=rating, label=label)
    ctx["ext"] = os.path.splitext(path)[1].lstrip(".").lower() or "x"
    ctx["name"] = _short(ctx["name"], 100)
    ts = meta.timestamp
    if ts <= 0:
        try:
            ts = _file_timestamp(path)
        except OSError:
            ts = 0.0
    if ts > 0:
        ctx["capture_time"] = datetime.datetime.fromtimestamp(ts)
    name = format_export_filename(tpl + ".{ext}", ctx)[: -(len(ctx["ext"]) + 1)]
    stem = sanitize_filename_component(re.sub(r"[\x00-\x1f]", "", name))
    stem = sanitize_filename_component(_short(stem, 180))
    if stem.split(".")[0].strip().upper() in _RESERVED_NAMES:
        stem = "_" + stem
    return stem


def _date_folder_for_file(file_path: str) -> str:
    """Resolve YYYY-MM-DD capture date (EXIF probe, else file mtime)."""
    try:
        from common_image_loader import probe_capture_timestamp_from_file

        ts = probe_capture_timestamp_from_file(file_path)
        if ts and ts > 0:
            return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        return datetime.datetime.fromtimestamp(_file_timestamp(file_path)).strftime("%Y-%m-%d")
    except Exception:
        return datetime.date.today().strftime("%Y-%m-%d")


def _shot_key(path: str) -> tuple:
    """RAW and JPEG of one shot share this: same folder, same name."""
    folder, name = os.path.split(path)
    return folder, os.path.splitext(name)[0].lower()


# --------------------------------------------------------------------------
# The import itself.
# --------------------------------------------------------------------------


class _DestError(Exception):
    """Something is wrong with one destination, not with the card."""

    def __init__(self, dest: "_Dest", cause: BaseException):
        super().__init__(str(cause))
        self.dest = dest
        self.cause = cause


class _Folder:
    """What is in one destination folder, listed once."""

    def __init__(self, path: str):
        self.path = path
        self.by_size: dict = {}  # (bytes, extension) -> names there before this import
        self.by_stem: dict = {}  # stem -> photo and sidecar names
        self.prints: dict = {}
        try:
            entries = list(os.scandir(path))
        except FileNotFoundError:
            entries = []
        for entry in entries:
            ext = os.path.splitext(entry.name)[1].lower()
            if ext not in _SUPPORTED_DOT_EXTS and ext != ".xmp":
                continue
            self.add(entry.name)
            if ext != ".xmp":
                try:
                    if entry.is_file():
                        self.by_size.setdefault((entry.stat().st_size, ext), []).append(entry.name)
                except OSError:
                    continue

    def add(self, name: str) -> None:
        stem, ext = os.path.splitext(name)
        if ext.lower() == ".xmp":  # NAME.xmp or NAME.CR3.xmp
            inner, inner_ext = os.path.splitext(stem)
            if inner_ext.lower() in _SUPPORTED_DOT_EXTS:
                stem = inner
        self.by_stem.setdefault(stem.lower(), set()).add(name)


@dataclass(eq=False)
class _Dest:
    root: str
    second: bool = False
    dead: str = ""  # why it was given up
    fails: int = 0  # in a row
    folders: dict = field(default_factory=dict)
    opened: set = field(default_factory=set)


@dataclass(eq=False)
class _Shot:
    key: tuple
    files: List[str]  # to be copied
    all: List[str] = field(default_factory=list)  # with partners left out by a filter, RAW first


_GIVE_UP_AFTER = 3  # failures in a row on the second drive


class _CardImport:
    def __init__(
        self,
        files: Sequence[str],
        dests: List[_Dest],
        *,
        subfolder_template: str,
        name_template: str,
        counter_start: int,
        verify: bool,
        skip_existing: bool,
        copy_sidecars: bool,
        match_content: bool,
        cancel_check: Optional[Callable[[], bool]],
    ):
        self.files = files
        self.dests = dests
        self.subfolder_template = subfolder_template
        self.name_template = (name_template or "").strip()
        self.seq = max(1, int(counter_start or 1))
        self.verify = verify
        self.skip_existing = skip_existing
        self.copy_sidecars = copy_sidecars
        self.match_content = match_content
        self.cancel_check = cancel_check
        self.shots: dict = {}
        for p in files:
            key = _shot_key(p)
            self.shots.setdefault(key, _Shot(key, [])).files.append(p)
        self.card_folders: dict = {}
        self.metas: dict = {}
        self.src_prints: dict = {}
        self.src_shas: dict = {}
        self.compared: dict = {}
        self.stems: dict = {}  # (shot, subfolder) -> (stem, wanted stem)
        self.reserved: dict = {}  # (subfolder, stem) -> shot
        self.suffix_from: dict = {}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="Ingest")

    # -- what a photo is ----------------------------------------------------

    def _partners(self, shot: _Shot) -> List[str]:
        """Every photo of this shot on the card, RAW first."""
        if not shot.all:
            folder = shot.key[0]
            if folder not in self.card_folders:
                by_stem: dict = {}
                try:
                    names = sorted(os.listdir(folder))
                except OSError:
                    names = []
                for name in names:
                    stem, ext = os.path.splitext(name)
                    if ext.lower() in _SUPPORTED_DOT_EXTS and not name.startswith("."):
                        by_stem.setdefault(stem.lower(), []).append(os.path.join(folder, name))
                self.card_folders[folder] = by_stem
            found = list(shot.files)
            found += [p for p in self.card_folders[folder].get(shot.key[1], []) if p not in found]
            shot.all = sorted(found, key=lambda p: file_kind(p) != KIND_RAW)
        return shot.all

    def _shot_meta(self, shot: _Shot) -> ShotMeta:
        if shot.key not in self.metas:
            best = ShotMeta()
            for p in self._partners(shot):
                best = read_shot_meta(p)
                if best.timestamp > 0:
                    break
            if best.timestamp <= 0:
                best = ShotMeta(_file_timestamp(shot.files[0]), best.camera)
            self.metas[shot.key] = best
        return self.metas[shot.key]

    def _subfolder(self, src: str) -> str:
        if not self.subfolder_template:
            return ""
        if self.name_template:
            ts = self._shot_meta(self.shots[_shot_key(src)]).timestamp
            date = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        else:
            date = _date_folder_for_file(src)
        return self.subfolder_template.format(date=date).strip().strip("/\\")

    # -- is it there already ------------------------------------------------

    def _folder(self, dest: _Dest, sub: str) -> _Folder:
        if sub not in dest.folders:
            dest.folders[sub] = _Folder(os.path.join(dest.root, sub) if sub else dest.root)
        return dest.folders[sub]

    def _src_print(self, src: str) -> tuple:
        if src not in self.src_prints:
            self.src_prints[src] = _fingerprint(src)
        return self.src_prints[src]

    def _same(self, dest: _Dest, src: str, dst: str, whole: bool = True) -> bool:
        """Whether two files are the same photo; ``whole`` compares every byte
        (when verifying), else size, start and end."""
        whole = whole and self.verify
        key = (src, dst, whole)
        if key in self.compared:
            return self.compared[key]
        size = os.path.getsize(src)
        try:
            same = os.path.getsize(dst) == size
            dst_print = _fingerprint(dst) if same else None
        except OSError as exc:
            raise _DestError(dest, exc)
        same = same and dst_print == self._src_print(src)
        if same and whole:
            job = self.pool.submit(_sha256_file, dst, self.cancel_check)
            try:
                if src not in self.src_shas:
                    self.src_shas[src] = _sha256_file(src, self.cancel_check)
            finally:
                wait([job])
            try:
                same = job.result() == self.src_shas[src]
            except OSError as exc:
                raise _DestError(dest, exc)
        self.compared[key] = same
        return same

    def _find(self, dest: _Dest, sub: str, src: str, whole: bool) -> str:
        """Path of this photo in the folder, whatever its name there, or ''."""
        folder = self._folder(dest, sub)
        ext = os.path.splitext(src)[1].lower()
        names = folder.by_size.get((os.path.getsize(src), ext))
        if not names:
            return ""
        wanted = self._src_print(src)
        for name in names:
            path = os.path.join(folder.path, name)
            if name not in folder.prints:
                try:
                    folder.prints[name] = _fingerprint(path)
                except OSError:
                    folder.prints[name] = None
            if folder.prints[name] == wanted and self._same(dest, src, path, whole):
                return path
        return ""

    # -- names --------------------------------------------------------------

    def _usable(self, stem: str, shot: _Shot, sub: str, dests: Sequence[_Dest]) -> bool:
        """Whether this shot can have that name in all of ``dests``."""
        if self.name_template and self.reserved.get((sub, stem.lower()), shot) is not shot:
            return False
        for dest in dests:
            folder = self._folder(dest, sub)
            for src in shot.files:
                dst = os.path.join(folder.path, stem + os.path.splitext(src)[1])
                if os.path.lexists(dst) and not (os.path.isfile(dst) and self._same(dest, src, dst)):
                    return False
            if not self.name_template:
                continue
            # A given name is for one shot only: another photo's RAW must not
            # end up beside this JPEG, nor its old edits beside this RAW.
            others = folder.by_stem.get(stem.lower(), ())
            mine = False
            for name in others:
                ext = os.path.splitext(name)[1].lower()
                if ext == ".xmp":
                    continue
                path = os.path.join(folder.path, name)
                if not any(
                    os.path.splitext(p)[1].lower() == ext and self._same(dest, p, path, p in shot.files)
                    for p in self._partners(shot)
                ):
                    return False
                mine = True
            if others and not mine:
                return False
        return True

    def _wanted(self, shot: _Shot) -> str:
        if not self.name_template:
            return os.path.splitext(os.path.basename(shot.files[0]))[0]
        best = self._partners(shot)[0]
        rating, label = 0, ""
        if "{rating}" in self.name_template or "{label}" in self.name_template:
            info = read_ingest_info(best)
            rating, label = info.rating, info.label
        return import_stem(
            self.name_template,
            best,
            seq=self.seq,
            meta=self._shot_meta(shot),
            rating=rating,
            label=label,
        )

    def _stem(self, shot: _Shot, sub: str, dests: Sequence[_Dest]) -> tuple:
        """(name for this shot, the name it would have if nothing were in the way)."""
        key = (shot.key, sub)
        if key not in self.stems:
            self.stems[key] = self._pick_stem(shot, sub, dests)
            self.reserved[(sub, self.stems[key][0].lower())] = shot
        return self.stems[key]

    def _pick_stem(self, shot: _Shot, sub: str, dests: Sequence[_Dest]) -> tuple:
        if self.match_content:
            # Imported before, maybe under another name: stay with that name.
            for dest in dests:
                for src in self._partners(shot):
                    path = self._find(dest, sub, src, whole=False)
                    stem = os.path.splitext(os.path.basename(path))[0]
                    if stem and self._usable(stem, shot, sub, dests):
                        return stem, stem
        wanted = self._wanted(shot)
        if "{seq}" in self.name_template:
            stem = wanted
            while True:
                self.seq += 1
                if self._usable(stem, shot, sub, dests):
                    return stem, stem
                before, stem = stem, self._wanted(shot)
                if stem == before:  # too long a name to show the number
                    break
        n = self.suffix_from.get((sub, wanted.lower()), 0)
        while True:
            stem = wanted if n == 0 else f"{wanted}_{n}"
            if self._usable(stem, shot, sub, dests):
                if self.name_template:  # bursts: do not count up from 0 every time
                    self.suffix_from[(sub, wanted.lower())] = n
                return stem, wanted
            n += 1

    # -- free space ---------------------------------------------------------

    def shortages(self) -> List[SpaceShortage]:
        """Drives without room for the photos that are not there yet."""
        room = 128 * 1024  # what a file may take beyond its size on a memory-card format
        sizes = {}
        for src in self.files:
            try:
                sizes[src] = os.path.getsize(src) + room
            except OSError:
                sizes[src] = 0
        total = sum(sizes.values())
        dests = [d for d in self.dests if not d.dead]
        free = {d: _free_bytes(d.root) for d in dests}
        try:
            one_drive = len(dests) > 1 and (
                os.stat(_existing_parent(dests[0].root)).st_dev
                == os.stat(_existing_parent(dests[1].root)).st_dev
            )
        except OSError:
            one_drive = False
        if all(f is None or f >= total * (2 if one_drive else 1) for f in free.values()):
            return []
        need = {}
        for dest in dests:  # close call: leave out what was imported before
            need[dest] = 0
            for src in self.files:
                if self.cancel_check is not None and self.cancel_check():
                    raise IngestCancelled()
                try:
                    if self._find(dest, self._subfolder(src), src, whole=False):
                        continue
                except (OSError, _DestError):
                    pass
                need[dest] += sizes[src]
        out = []
        for dest in dests:
            if free[dest] is None:
                continue
            if need[dest] > free[dest]:
                out.append(SpaceShortage(dest.root, need[dest], free[dest], dest.second))
            elif dest.second and one_drive and sum(need.values()) > free[dest]:
                out.append(SpaceShortage(dest.root, sum(need.values()), free[dest], True, True))
        return out

    # -- copying ------------------------------------------------------------

    def _open_folder(self, dest: _Dest, sub: str) -> str:
        path = os.path.join(dest.root, sub) if sub else dest.root
        if sub not in dest.opened:
            try:
                # Never recreate the root: an unplugged drive would then be
                # written to the system disk under the same name.
                if not os.path.isdir(dest.root):
                    raise FileNotFoundError(MSG_SECOND_GONE if dest.second else "The folder is gone.")
                os.makedirs(path, exist_ok=True)
                first = self.dests[0]
                if dest.second and sub in first.opened:
                    if _is_same_or_inside(path, os.path.join(first.root, sub)):
                        raise IngestDestinationError(MSG_SECOND_IN_FIRST)
                self._folder(dest, sub)
            except (OSError, IngestDestinationError) as exc:
                raise _DestError(dest, exc)
            dest.opened.add(sub)
        return path

    def _present(self, dest: _Dest, sub: str, stem: str, src: str) -> str:
        """Path of the verified copy that is already there, or ''."""
        if not self.skip_existing:
            return ""
        path = os.path.join(self._folder(dest, sub).path, stem + os.path.splitext(src)[1])
        if os.path.isfile(path) and self._same(dest, src, path):
            return path
        return self._find(dest, sub, src, whole=True) if self.match_content else ""

    def _write(
        self, read_from, src, paths: dict, sub: str, expected="", replace=False, cancel=None
    ) -> tuple:
        """Copy to ``paths`` {dest: path}; returns (bytes, {dest: error})."""
        errors: dict = {}
        size = os.path.getsize(read_from)
        for dest, path in paths.items():
            free = _free_bytes(os.path.dirname(path))
            if free is not None and free < size:
                errors[dest] = OSError(errno.ENOSPC, MSG_NO_ROOM)
        todo = {path: dest for dest, path in paths.items() if dest not in errors}
        if not todo:
            return 0, errors
        nbytes, failed = _copy_to_all(
            read_from,
            list(todo),
            verify=self.verify,
            pool=self.pool,
            cancel_check=cancel,
            expected=expected,
            times_from=src,
            replace=replace,
        )
        for path, dest in todo.items():
            if path in failed:
                errors[dest] = failed[path]
            else:
                self._folder(dest, sub).add(os.path.basename(path))
        return nbytes, errors

    def _sidecars(self, src: str, stem: str) -> List[tuple]:
        """(sidecar on the card, its name beside the copy)."""
        old, ext = os.path.splitext(src)
        pairs = ((old + ".xmp", stem + ".xmp"), (src + ".xmp", stem + ext + ".xmp"))
        return [(cand, name) for cand, name in pairs if os.path.isfile(cand)]

    def import_one(self, src: str, summary: IngestSummary) -> None:
        shot = self.shots[_shot_key(src)]
        sub = self._subfolder(src)
        errors: dict = {d: OSError(d.dead) for d in self.dests if d.dead}
        dests = [d for d in self.dests if not d.dead]
        stem = wanted = ""
        present: dict = {}
        while dests:
            try:
                for dest in dests:
                    path = self._open_folder(dest, sub)
                    if not dest.second and path not in summary.dest_folders:
                        summary.dest_folders.append(path)
                stem, wanted = self._stem(shot, sub, dests)
                present = {}
                for dest in dests:
                    there = self._present(dest, sub, stem, src)
                    if there:
                        present[dest] = there
                break
            except _DestError as exc:  # go on with the other one
                errors[exc.dest] = exc.cause
                dests = [d for d in dests if d is not exc.dest]

        ext = os.path.splitext(src)[1]
        todo = {
            d: os.path.join(self._folder(d, sub).path, stem + ext) for d in dests if d not in present
        }
        nbytes = 0
        if todo:
            # Already compared byte for byte with the card? Then the card need
            # not be read again for the missing copy.
            read_from, expected = src, ""
            if self.verify and present:
                read_from, expected = next(iter(present.values())), self.src_shas.get(src, "")
            nbytes, failed = self._write(
                read_from,
                src,
                todo,
                sub,
                expected=expected,
                replace=not self.skip_existing,
                cancel=self.cancel_check,
            )
            errors.update(failed)
        copied = [d for d in todo if d not in errors]

        for dest in self.dests:
            result = summary.second if dest.second else summary
            if dest in errors:
                self._failed(dest, src, errors[dest], summary)
                continue
            dest.fails = 0
            if dest in present:
                result.skipped_existing += 1
            else:
                result.copied += 1
                result.verified_bytes += nbytes
                if stem.lower() != wanted.lower():
                    result.renamed += 1
        if self.verify and len(self.dests) > 1 and not errors:
            summary.verified_twice += 1

        # The card's own XMP goes with a new copy, under the same name.
        if copied and self.copy_sidecars:
            for cand, name in self._sidecars(src, stem):
                paths = {d: os.path.join(self._folder(d, sub).path, name) for d in copied}
                paths = {d: p for d, p in paths.items() if not os.path.isfile(p)}
                if not paths:
                    continue
                try:
                    _n, failed = self._write(cand, cand, paths, sub)
                except OSError as exc:
                    failed = {d: exc for d in paths}
                for dest, exc in failed.items():
                    self._failed(dest, cand, exc, summary)

    def _failed(self, dest: _Dest, src: str, exc: BaseException, summary: IngestSummary) -> None:
        result = summary.second if dest.second else summary
        result.failed += 1
        result.missing.append(src)
        text = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        result.errors.append(f"{os.path.basename(src)}: {text}")
        logger.warning("[INGEST] Failed copying %s to %s: %s", src, dest.root, exc)
        if dest.second and not dest.dead:
            dest.fails += 1
            if not os.path.isdir(dest.root):
                dest.dead = MSG_SECOND_GONE
            elif dest.fails >= _GIVE_UP_AFTER and getattr(exc, "errno", None) != errno.ENOSPC:
                dest.dead = text


def _new_import(
    files, dst_root, second_dst_root, name_template, match_content, **options
) -> _CardImport:
    dests = [_Dest(dst_root)]
    if second_dst_root:
        dests.append(_Dest(second_dst_root, second=True))
    if match_content is None:
        match_content = bool(second_dst_root or (name_template or "").strip())
    return _CardImport(
        files, dests, name_template=name_template, match_content=match_content, **options
    )


def check_free_space(
    files: Sequence[str],
    dst_root: str,
    second_dst_root: str = "",
    *,
    subfolder_template: str = "{date}",
    name_template: str = "",
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[SpaceShortage]:
    """Which destination has too little room for ``files``. Photos that are
    there already are not counted. May read the card, so not for the UI thread."""
    job = _new_import(
        list(files),
        dst_root,
        second_dst_root,
        name_template,
        True,
        subfolder_template=subfolder_template,
        counter_start=1,
        verify=False,
        skip_existing=True,
        copy_sidecars=True,
        cancel_check=cancel_check,
    )
    try:
        return job.shortages()
    finally:
        job.pool.shutdown()


def ingest_card_folder(
    src_dir: str,
    dst_root: str,
    *,
    subfolder_template: str = "{date}",
    verify_sha256: bool = True,
    skip_existing: bool = True,
    copy_sidecars: bool = True,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    files: Optional[Iterable[str]] = None,
    second_dst_root: str = "",
    name_template: str = "",
    counter_start: int = 1,
    match_content: Optional[bool] = None,
    check_space: Optional[bool] = None,
) -> IngestSummary:
    """Copy and SHA-256-verify photos from ``src_dir`` into ``dst_root``.

    ``subfolder_template`` supports ``{date}`` (YYYY-MM-DD) or empty string for
    a flat copy directly into ``dst_root``.

    ``files`` restricts the copy to an already discovered (e.g. filtered)
    subset of the card; omitted = everything supported under ``src_dir``.

    ``second_dst_root`` is an existing folder for a second copy, written in the
    same pass. Trouble there never stops the first copy; ``summary.second``
    says what is missing. Raises IngestDestinationError if it is the same as,
    or not separate from, the source or ``dst_root``.

    ``name_template`` renames on import (see ``import_stem``); one shot keeps
    one name for RAW, JPEG and sidecars, in both folders. ``{seq}`` counts from
    ``counter_start`` and passes over numbers that are taken.

    ``match_content`` also recognises photos that are in the target folder
    under another name (default: when renaming or making a second copy).
    ``check_space`` looks for enough room before starting (default: with a
    second copy). Too little for the first copy: nothing is copied and
    ``summary.not_started`` is set.
    """
    if second_dst_root:
        check_second_destination(src_dir, dst_root, second_dst_root)
    summary = IngestSummary()
    if second_dst_root:
        summary.second = IngestSummary()
    files = list(files) if files is not None else discover_ingest_files(src_dir)
    summary.total_found = len(files)
    if not files:
        return summary

    os.makedirs(dst_root, exist_ok=True)
    job = _new_import(
        files,
        dst_root,
        second_dst_root,
        name_template,
        match_content,
        subfolder_template=subfolder_template,
        counter_start=counter_start,
        verify=verify_sha256,
        skip_existing=skip_existing,
        copy_sidecars=copy_sidecars,
        cancel_check=cancel_check,
    )
    try:
        if second_dst_root and not os.path.isdir(second_dst_root):
            job.dests[1].dead = MSG_SECOND_GONE
        if check_space or (check_space is None and second_dst_root):
            summary.shortages = job.shortages()
            if any(not s.second for s in summary.shortages):
                summary.not_started = True
                return summary
            if any(s.both for s in summary.shortages):
                # The second copy would take the room the first one needs.
                job.dests[1].dead = MSG_NO_ROOM
        for idx, src_path in enumerate(files):
            if cancel_check is not None and cancel_check():
                raise IngestCancelled()
            if progress_cb is not None:
                progress_cb(idx, summary.total_found, os.path.basename(src_path))
            try:
                job.import_one(src_path, summary)
            except OSError as exc:  # the card, so no copy anywhere
                for dest in job.dests:
                    job._failed(dest, src_path, exc, summary)
            summary.processed += 1
    except IngestCancelled:
        summary.cancelled = True
    finally:
        job.pool.shutdown()

    if progress_cb is not None:
        progress_cb(summary.total_found, summary.total_found, "Done")
    return summary
