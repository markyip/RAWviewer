"""Verified memory-card ingest with dated folder templates and SHA-256 verification.

Inspired by Photo Mechanic / RawSift: recursively scans an SD/CFexpress card
folder for supported RAW + standard images, copies into dated destination
subfolders (e.g. ``{date}`` -> ``2026-12-17``), verifies every copied byte
against the source SHA-256 digest (hardware-accelerated via OpenSSL), removes
any partial/corrupted target on mismatch or cancellation, and skips already-
ingested verified files. A different photo of the same name is never replaced:
the new one gets a ``_1`` style name.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import shutil
import stat
import sys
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
        from metadata_backend import has_pyexiv2

        if has_pyexiv2():
            import pyexiv2

            with pyexiv2.Image(path) as im:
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
                    import re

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


def _copy_with_sha256(
    src_path: str,
    dst_path: str,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> tuple[str, int]:
    """Stream-copy ``src_path`` -> ``dst_path`` (via ``.part``) and return (src_sha256, nbytes)."""
    tmp_path = dst_path + ".part"
    src_hash = hashlib.sha256()
    total = 0
    try:
        with open(src_path, "rb") as fsrc, open(tmp_path, "wb") as fdst:
            while True:
                if cancel_check is not None and cancel_check():
                    raise IngestCancelled()
                buf = fsrc.read(_COPY_BUF_BYTES)
                if not buf:
                    break
                src_hash.update(buf)
                fdst.write(buf)
                total += len(buf)
            fdst.flush()
            os.fsync(fdst.fileno())
        shutil.copystat(src_path, tmp_path)
        os.replace(tmp_path, dst_path)
        return src_hash.hexdigest(), total
    except BaseException:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _same_ends(a: str, b: str) -> bool:
    """Whether two files of equal size start and end alike.

    The start holds the EXIF data and the end picture data, so this tells two
    photos apart without reading both files whole.
    """
    n = 256 * 1024
    with open(a, "rb") as fa, open(b, "rb") as fb:
        if fa.read(n) != fb.read(n):
            return False
        back = max(0, os.path.getsize(a) - n)
        fa.seek(back)
        fb.seek(back)
        return fa.read(n) == fb.read(n)


def _same_photo(src: str, dst: str, verify: bool, cancel_check) -> bool:
    if os.path.getsize(src) != os.path.getsize(dst):
        return False
    if not verify:
        return _same_ends(src, dst)
    return _sha256_file(src, cancel_check) == _sha256_file(dst, cancel_check)


def _free_stem(members: List[str], target_dir: str, same: Callable[[str, str], bool]) -> str:
    """A name for one shot (RAW + JPEG alike) that no other photo has there."""
    stem = os.path.splitext(os.path.basename(members[0]))[0]
    n = 0
    while True:
        name = stem if n == 0 else f"{stem}_{n}"
        taken = False
        for src in members:
            dst = os.path.join(target_dir, name + os.path.splitext(src)[1])
            if os.path.lexists(dst) and not (os.path.isfile(dst) and same(src, dst)):
                taken = True
                break
        if not taken:
            return name
        n += 1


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
        st = os.stat(file_path)
        ts = float(getattr(st, "st_birthtime", st.st_mtime) or st.st_mtime)
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
    except Exception:
        return datetime.date.today().strftime("%Y-%m-%d")


def _shot_key(path: str) -> tuple:
    """RAW and JPEG of one shot share this: same folder, same name."""
    folder, name = os.path.split(path)
    return folder, os.path.splitext(name)[0].lower()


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
) -> IngestSummary:
    """Copy and SHA-256-verify photos from ``src_dir`` into ``dst_root``.

    ``subfolder_template`` supports ``{date}`` (YYYY-MM-DD) or empty string for
    a flat copy directly into ``dst_root``.

    ``files`` restricts the copy to an already discovered (e.g. filtered)
    subset of the card; omitted = everything supported under ``src_dir``.
    """
    summary = IngestSummary()
    files = list(files) if files is not None else discover_ingest_files(src_dir)
    summary.total_found = len(files)
    if not files:
        return summary

    os.makedirs(dst_root, exist_ok=True)
    seen_dirs: set[str] = set()
    shots: dict[tuple, List[str]] = {}
    for p in files:
        shots.setdefault(_shot_key(p), []).append(p)
    stems: dict[tuple, str] = {}
    compared: dict[tuple, bool] = {}

    def _same(src: str, dst: str) -> bool:
        if (src, dst) not in compared:
            compared[(src, dst)] = _same_photo(src, dst, verify_sha256, cancel_check)
        return compared[(src, dst)]

    for idx, src_path in enumerate(files):
        if cancel_check is not None and cancel_check():
            summary.cancelled = True
            break
        base = os.path.basename(src_path)
        if progress_cb is not None:
            progress_cb(idx, summary.total_found, base)

        try:
            sub = ""
            if subfolder_template:
                date_str = _date_folder_for_file(src_path)
                sub = subfolder_template.format(date=date_str).strip().strip("/\\")
            target_dir = os.path.join(dst_root, sub) if sub else dst_root
            os.makedirs(target_dir, exist_ok=True)
            if target_dir not in seen_dirs:
                seen_dirs.add(target_dir)
                summary.dest_folders.append(target_dir)

            shot = (_shot_key(src_path), target_dir)
            if shot not in stems:
                stems[shot] = _free_stem(shots[shot[0]], target_dir, _same)
            old_stem, ext = os.path.splitext(base)
            new_stem = stems[shot]
            dst_path = os.path.join(target_dir, new_stem + ext)
            # _free_stem only lets a name through that is free or this very photo.
            if skip_existing and os.path.isfile(dst_path):
                summary.skipped_existing += 1
                continue

            src_digest, nbytes = _copy_with_sha256(src_path, dst_path, cancel_check)
            if verify_sha256:
                dst_digest = _sha256_file(dst_path, cancel_check)
                if dst_digest != src_digest:
                    try:
                        os.remove(dst_path)
                    except OSError:
                        pass
                    raise IOError(
                        f"SHA-256 verification failed for {base} "
                        f"(src={src_digest[:12]} dst={dst_digest[:12]})"
                    )
            summary.copied += 1
            if new_stem.lower() != old_stem.lower():
                summary.renamed += 1
            summary.verified_bytes += nbytes

            # Preserve companion XMP sidecar if present on the card.
            if copy_sidecars:
                stem_xmp = os.path.splitext(src_path)[0] + ".xmp"
                full_xmp = src_path + ".xmp"
                for cand, name in (
                    (stem_xmp, new_stem + ".xmp"),
                    (full_xmp, new_stem + ext + ".xmp"),
                ):
                    if os.path.isfile(cand):
                        dst_xmp = os.path.join(target_dir, name)
                        if not os.path.isfile(dst_xmp):
                            shutil.copy2(cand, dst_xmp)
        except IngestCancelled:
            summary.cancelled = True
            break
        except Exception as exc:
            summary.failed += 1
            summary.errors.append(f"{base}: {exc}")
            logger.warning("[INGEST] Failed copying %s: %s", src_path, exc)

    if progress_cb is not None:
        progress_cb(summary.total_found, summary.total_found, "Done")
    return summary
