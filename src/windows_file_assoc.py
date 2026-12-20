"""Windows: repair or remove RAWviewer in Explorer's "Open with".

The installer (bootstrap._register_file_associations) registers these keys
and uninstall.bat removes them. Settings -> General -> Explorer offers the
same thing on demand: "Repair" after another app or a Windows update dropped
the entry, or "Remove" to take RAWviewer out of "Open with" without
uninstalling. Nothing runs automatically. The keys are the installer's, so
the two never disagree:

* ``Software\\Classes\\RAWviewer.Image``: ProgID whose open command starts the
  installed launcher with the file (``"...\\RAWviewer.exe" "%1"``);
* ``Software\\Classes\\.<ext>\\OpenWithProgids\\RAWviewer.Image``: lists
  RAWviewer under "Open with" for each supported extension;
* ``Software\\Classes\\Applications\\RAWviewer.exe``: open command +
  SupportedTypes, for "Choose another app";
* ``Software\\RAWviewer\\Capabilities`` + ``Software\\RegisteredApplications``:
  makes RAWviewer selectable in Settings > Apps > Default apps.

All under HKEY_CURRENT_USER (this user, no administrator rights).

It never takes over a default: since Windows 10 the user picks defaults in
Settings (or "Always use this app"), and Windows resets associations that a
program sets itself. Unregister removes exactly the keys above; extension
keys are only deleted when nothing else is left in them.

Written to the documented registry layout; not yet run on Windows.
"""

from __future__ import annotations

import os
import sys
from typing import Iterable, List, Optional

PROG_ID = "RAWviewer.Image"  # same as bootstrap.FILE_ASSOC_PROGID
APP_EXE_NAME = "RAWviewer.exe"
_CLASSES = r"Software\Classes"


def raw_extensions() -> List[str]:
    """The installer's list (raw_file_extensions.get_supported_extensions)."""
    try:
        from raw_file_extensions import get_supported_extensions

        exts = [e.lower() for e in get_supported_extensions()]
    except Exception:
        exts = [".cr2", ".cr3", ".nef", ".nrw", ".arw", ".srf", ".dng", ".orf", ".rw2", ".raf", ".pef", ".srw", ".x3f", ".3fr", ".iiq", ".erf", ".mos", ".rwl"]
    return sorted({e if e.startswith(".") else "." + e for e in exts})


def launcher_path() -> Optional[str]:
    """The installed RAWviewer.exe launcher (it starts the app's environment
    and forwards the file argument), or None when running from source."""
    cands = []
    exe_dir = os.path.dirname(os.path.abspath(sys.executable))
    here = os.path.dirname(os.path.abspath(__file__))
    for base in (exe_dir, os.path.dirname(here), os.path.dirname(os.path.dirname(here))):
        cands.append(os.path.join(base, APP_EXE_NAME))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def _winreg():
    import winreg  # noqa: PLC0415  (Windows only)

    return winreg


def _set(reg, root, subkey: str, name: Optional[str], value: str) -> None:
    with reg.CreateKeyEx(root, subkey, 0, reg.KEY_SET_VALUE) as k:
        reg.SetValueEx(k, name or "", 0, reg.REG_SZ, value)


def _notify_shell() -> None:
    try:
        import ctypes

        SHCNE_ASSOCCHANGED, SHCNF_IDLIST = 0x08000000, 0x0000
        ctypes.windll.shell32.SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None)
    except Exception:
        pass


def register(exe: Optional[str] = None, extensions: Optional[Iterable[str]] = None, *, reg=None) -> int:
    """Add RAWviewer to "Open with" for ``extensions``. Returns how many."""
    reg = reg or _winreg()
    exe = exe or launcher_path()
    if not exe:
        raise FileNotFoundError("RAWviewer.exe launcher not found (run from the installed app).")
    exts = list(extensions or raw_extensions())
    root = reg.HKEY_CURRENT_USER
    cmd = f'"{exe}" "%1"'
    pid = f"{_CLASSES}\\{PROG_ID}"
    _set(reg, root, pid, None, "RAWviewer Image")
    _set(reg, root, pid + r"\shell\open\command", None, cmd)
    app = f"{_CLASSES}\\Applications\\{APP_EXE_NAME}"
    _set(reg, root, app + r"\shell\open\command", None, cmd)
    caps = r"Software\RAWviewer\Capabilities"
    _set(reg, root, caps, "ApplicationName", "RAWviewer")
    _set(reg, root, caps, "ApplicationDescription", "RAW and photo viewer")
    for ext in exts:
        _set(reg, root, f"{_CLASSES}\\{ext}\\OpenWithProgids", PROG_ID, "")
        _set(reg, root, app + r"\SupportedTypes", ext, "")
        # Value must be the ProgID (Windows resolves it under Classes), not
        # the display name.
        _set(reg, root, caps + r"\FileAssociations", ext, PROG_ID)
    _set(reg, root, r"Software\RegisteredApplications", "RAWviewer", caps)
    _notify_shell()
    return len(exts)


def _delete_tree(reg, root, subkey: str) -> None:
    try:
        with reg.OpenKey(root, subkey, 0, reg.KEY_READ | reg.KEY_WRITE) as k:
            while True:
                try:
                    child = reg.EnumKey(k, 0)
                except OSError:
                    break
                _delete_tree(reg, root, subkey + "\\" + child)
        reg.DeleteKey(root, subkey)
    except FileNotFoundError:
        pass


def _key_empty(reg, root, subkey: str) -> bool:
    try:
        with reg.OpenKey(root, subkey, 0, reg.KEY_READ) as k:
            n_sub, n_val, _ = reg.QueryInfoKey(k)
            return n_sub == 0 and n_val == 0
    except FileNotFoundError:
        return False


def unregister(extensions: Optional[Iterable[str]] = None, *, reg=None) -> None:
    """Remove what register() wrote; other apps' entries stay."""
    reg = reg or _winreg()
    root = reg.HKEY_CURRENT_USER
    for ext in list(extensions or raw_extensions()):
        owp = f"{_CLASSES}\\{ext}\\OpenWithProgids"
        try:
            with reg.OpenKey(root, owp, 0, reg.KEY_SET_VALUE) as k:
                reg.DeleteValue(k, PROG_ID)
        except FileNotFoundError:
            pass
        for sub in (owp, f"{_CLASSES}\\{ext}"):
            if _key_empty(reg, root, sub):
                try:
                    reg.DeleteKey(root, sub)
                except OSError:
                    pass
    _delete_tree(reg, root, f"{_CLASSES}\\{PROG_ID}")
    _delete_tree(reg, root, f"{_CLASSES}\\Applications\\{APP_EXE_NAME}")
    _delete_tree(reg, root, r"Software\RAWviewer\Capabilities")
    try:
        with reg.OpenKey(root, r"Software\RegisteredApplications", 0, reg.KEY_SET_VALUE) as k:
            reg.DeleteValue(k, "RAWviewer")
    except FileNotFoundError:
        pass
    _notify_shell()


def is_registered(*, reg=None) -> bool:
    try:
        reg = reg or _winreg()
        with reg.OpenKey(reg.HKEY_CURRENT_USER, f"{_CLASSES}\\{PROG_ID}\\shell\\open\\command", 0, reg.KEY_READ):
            return True
    except Exception:
        return False
