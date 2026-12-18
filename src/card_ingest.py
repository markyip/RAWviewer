"""Verified memory-card ingest with dated folder templates and SHA-256 verification.

Inspired by Photo Mechanic / RawSift: recursively scans an SD/CFexpress card
folder for supported RAW + standard images, copies into dated destination
subfolders (e.g. ``{date}`` -> ``2026-12-17``), verifies every copied byte
against the source SHA-256 digest (hardware-accelerated via OpenSSL), removes
any partial/corrupted target on mismatch or cancellation, and skips already-
ingested verified files.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import shutil
from dataclasses import dataclass, field
from typing import Callable, List, Optional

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
) -> IngestSummary:
    """Copy and SHA-256-verify photos from ``src_dir`` into ``dst_root``.

    ``subfolder_template`` supports ``{date}`` (YYYY-MM-DD) or empty string for
    a flat copy directly into ``dst_root``.
    """
    summary = IngestSummary()
    files = discover_ingest_files(src_dir)
    summary.total_found = len(files)
    if not files:
        return summary

    os.makedirs(dst_root, exist_ok=True)
    seen_dirs: set[str] = set()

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

            dst_path = os.path.join(target_dir, base)
            if skip_existing and os.path.isfile(dst_path):
                src_size = os.path.getsize(src_path)
                dst_size = os.path.getsize(dst_path)
                if src_size == dst_size:
                    if not verify_sha256 or (
                        _sha256_file(src_path, cancel_check)
                        == _sha256_file(dst_path, cancel_check)
                    ):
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
            summary.verified_bytes += nbytes

            # Preserve companion XMP sidecar if present on the card.
            if copy_sidecars:
                stem_xmp = os.path.splitext(src_path)[0] + ".xmp"
                full_xmp = src_path + ".xmp"
                for cand in (stem_xmp, full_xmp):
                    if os.path.isfile(cand):
                        dst_xmp = os.path.join(target_dir, os.path.basename(cand))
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
