"""Short MobileCLIP / Hugging Face download progress helpers (installer + in-app)."""

from __future__ import annotations

from typing import Callable, Optional

INSTALLER_PROGRESS_PREFIX = "@RAWVIEWER_PROGRESS"

_last_installer_progress_pct: int | None = None


def download_status_text(pct: int) -> str:
    pct = max(0, min(100, int(pct)))
    return f"Downloading... {pct}%"


def reset_installer_progress_state() -> None:
    """Call at the start of each installer model download run."""
    global _last_installer_progress_pct
    _last_installer_progress_pct = None


def emit_installer_progress(pct: int) -> None:
    """Machine-readable line for bootstrap.py (Windows installer)."""
    global _last_installer_progress_pct
    pct = max(0, min(100, int(pct)))
    if _last_installer_progress_pct == pct:
        return
    _last_installer_progress_pct = pct
    msg = download_status_text(pct)
    print(f"{INSTALLER_PROGRESS_PREFIX} pct={pct} message={msg}", flush=True)


def report_progress(
    progress_callback: Optional[Callable[..., None]],
    pct: int,
    *,
    installer: bool = False,
) -> None:
    """Notify installer stdout or in-app callback with a short status line."""
    pct = max(0, min(100, int(pct)))
    if installer:
        emit_installer_progress(pct)
        return
    if progress_callback is None:
        return
    text = download_status_text(pct)
    try:
        progress_callback(pct, text)
    except TypeError:
        progress_callback(text)
