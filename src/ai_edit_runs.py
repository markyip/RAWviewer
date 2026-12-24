"""Undo for what an AI assistant did: the sidecars as they were before a run.

The editing server calls :meth:`EditRun.writing` around every sidecar write. The
first time a run touches a photo its sidecar is copied byte for byte (or noted as
absent), so masks, ratings and other programs' data come back too. Undo leaves a
photo alone when its sidecar has changed since the assistant wrote it.

Runs are kept in ``~/.rawviewer/ai_runs``: the share folders are temporary, and
Clear Cache does not touch this one. No Qt here; the server and the app share it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from typing import Iterable, Optional

RUNS_KEPT = 20
_MANIFEST = "run.json"


def runs_dir() -> str:
    return os.path.join(os.path.expanduser("~"), ".rawviewer", "ai_runs")


def _digest(path: str) -> str:
    """Content hash, or "" when there is no file."""
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except FileNotFoundError:
        return ""


def _replace(path: str, data: bytes) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    from raw_adjustments import forget_cached_sidecar

    forget_cached_sidecar(path)


class EditRun:
    """One share, or one start of the server when it was set up by hand."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        self.data: dict = {"started": time.time(), "sidecars": {}}
        self._load()

    def _load(self) -> None:
        """Read the record again: the app may have undone it while the server runs."""
        try:
            with open(os.path.join(self.folder, _MANIFEST), encoding="utf-8") as fh:
                self.data = json.load(fh)
        except FileNotFoundError:
            pass

    @classmethod
    def open(cls, name: str) -> "EditRun":
        """The run called ``name``; the same one when an assistant restarts the server."""
        safe = re.sub(r"[^\w-]+", "_", name).strip("_")[:80] or "run"
        return cls(os.path.join(runs_dir(), safe))

    @property
    def sidecars(self) -> dict:
        return self.data["sidecars"]

    @property
    def changed(self) -> list[str]:
        """Photos that differ because of this run."""
        return [
            e["photo"] for e in self.sidecars.values() if e.get("after") is not None and e["after"] != e["before"]
        ]

    def _save(self) -> None:
        os.makedirs(self.folder, exist_ok=True)
        _replace(
            os.path.join(self.folder, _MANIFEST),
            json.dumps(self.data, ensure_ascii=False, indent=1).encode("utf-8"),
        )

    def _back_up(self, photo: str, sidecar: str, digest: str) -> None:
        entry = {"photo": photo, "before": digest, "after": None, "copy": ""}
        os.makedirs(self.folder, exist_ok=True)
        if digest:
            entry["copy"] = hashlib.sha256(sidecar.encode("utf-8")).hexdigest()[:24] + f"_{len(self.sidecars)}.xmp"
            shutil.copyfile(sidecar, os.path.join(self.folder, entry["copy"]))
        self.sidecars[sidecar] = entry
        self._save()

    @contextlib.contextmanager
    def writing(self, photo: str):
        """Wrap a sidecar write. If the copy cannot be made, nothing is written."""
        from raw_adjustments import _xmp_write_lock, resolve_xmp_path

        sidecar = os.path.abspath(resolve_xmp_path(photo))
        # Held throughout, or a star given meanwhile would count as the assistant's.
        with _xmp_write_lock(sidecar), self._recorded(photo, sidecar):
            yield

    @contextlib.contextmanager
    def _recorded(self, photo: str, sidecar: str):
        self._load()
        digest = _digest(sidecar)
        entry = self.sidecars.get(sidecar)
        if entry is None:
            if not self.sidecars:
                prune(keep=self.folder)
            self._back_up(photo, sidecar, digest)
        elif entry["after"] is not None and entry["after"] != digest:
            # The user edited it in between: that is now what undo returns to.
            self._back_up(photo, sidecar, digest)
        try:
            yield
        finally:
            self.sidecars[sidecar]["after"] = _digest(sidecar)
            self._save()

    def undo(self, photos: Optional[Iterable[str]] = None) -> dict:
        """Put sidecars back. Returns photos ``restored``, ``kept`` (changed since) and ``failed``."""
        from raw_adjustments import _xmp_write_lock

        wanted = None if photos is None else {os.path.normcase(os.path.realpath(p)) for p in photos}
        out: dict = {"restored": [], "kept": [], "failed": []}
        self._load()
        for sidecar, entry in list(self.sidecars.items()):
            photo = entry["photo"]
            if wanted is not None and os.path.normcase(os.path.realpath(photo)) not in wanted:
                continue
            try:
                with _xmp_write_lock(sidecar):
                    now = _digest(sidecar)
                    if now == entry["before"]:
                        pass
                    elif now != entry["after"]:
                        out["kept"].append(photo)
                    elif entry["before"]:
                        with open(os.path.join(self.folder, entry["copy"]), "rb") as fh:
                            _replace(sidecar, fh.read())
                        out["restored"].append(photo)
                    else:
                        os.remove(sidecar)
                        out["restored"].append(photo)
            except OSError:
                out["failed"].append(photo)
                continue
            del self.sidecars[sidecar]
        self._save()
        return out


def all_runs() -> list[EditRun]:
    """Newest first. Unreadable ones are skipped."""
    runs = []
    try:
        names = os.listdir(runs_dir())
    except OSError:
        return []
    for name in names:
        folder = os.path.join(runs_dir(), name)
        if os.path.isfile(os.path.join(folder, _MANIFEST)):
            try:
                runs.append(EditRun(folder))
            except (OSError, ValueError):
                continue
    return sorted(runs, key=lambda r: r.data.get("started", 0), reverse=True)


def latest_run(folder: str) -> Optional[EditRun]:
    """The last run whose changes to photos in ``folder`` can still be undone."""
    prefix = os.path.normcase(os.path.realpath(folder)).rstrip(os.sep) + os.sep
    for run in all_runs():
        if any(os.path.normcase(p).startswith(prefix) for p in run.changed):
            return run
    return None


def run_that_wrote(photo: str) -> Optional[EditRun]:
    """The run whose edit is what ``photo``'s sidecar holds now, or None."""
    from raw_adjustments import resolve_xmp_path

    sidecar = os.path.realpath(resolve_xmp_path(photo))
    try:
        digest = _digest(sidecar)
    except OSError:
        return None
    if not digest:
        return None
    wanted = os.path.normcase(sidecar)
    for run in all_runs():
        for path, entry in run.sidecars.items():
            if entry.get("after") == digest and os.path.normcase(os.path.realpath(path)) == wanted:
                return run
    return None


def prune(keep: str = "") -> None:
    """Drop the oldest runs beyond ``RUNS_KEPT``."""
    for run in all_runs()[RUNS_KEPT:]:
        if os.path.abspath(run.folder) != os.path.abspath(keep or os.curdir):
            shutil.rmtree(run.folder, ignore_errors=True)
