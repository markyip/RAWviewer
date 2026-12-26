"""Working with the Linux desktop: other photo apps, links, folders and terminals.

Everything here starts another program, and all of it goes through ``run``: the
packaged app points the library and Qt plugin folders at its own copies, and a
program that inherited those would load them instead of its own and may crash.
"""

import configparser
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence
from urllib.parse import quote

IS_LINUX = sys.platform.startswith("linux")

# Desktop categories of programs that edit or develop photos.
_PHOTO_CATEGORIES = {"Photography", "RasterGraphics", "2DGraphics"}
_RAW_TYPES = ("image/x-dcraw", "image/x-adobe-dng", "image/x-canon-cr2", "image/x-nikon-nef", "image/x-sony-arw")

# (program, arguments that come before the command to run)
_TERMINALS = (
    ("x-terminal-emulator", ("-e",)),
    ("gnome-terminal", ("--",)),
    ("kgx", ("-e",)),
    ("ptyxis", ("--",)),
    ("konsole", ("-e",)),
    ("xfce4-terminal", ("-x",)),
    ("alacritty", ("-e",)),
    ("kitty", ()),
    ("foot", ()),
    ("xterm", ("-e",)),
)


@dataclass(frozen=True)
class DesktopApp:
    app_id: str
    name: str
    command: str  # the Exec line


def child_env() -> dict:
    """The environment for other programs: ours without the packaged app's folders."""
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        # PyInstaller keeps the user's own value under this name.
        original = env.pop("LD_LIBRARY_PATH_ORIG", None)
        env.pop("LD_LIBRARY_PATH", None)
        if original:
            env["LD_LIBRARY_PATH"] = original
        for name in ("QT_PLUGIN_PATH", "QML2_IMPORT_PATH"):
            env.pop(name, None)
    return env


def run(cmd: Sequence[str], **kwargs) -> bool:
    """Start a program without waiting for it. Tests replace this."""
    try:
        subprocess.Popen(
            list(cmd), env=child_env(), start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kwargs,
        )
        return True
    except OSError:
        return False


def open_default(target: str) -> bool:
    """Open a file, folder or web address with the program the user chose for it."""
    return run(["xdg-open", target])


def terminal_command(script: str) -> Optional[List[str]]:
    """The command that runs ``script`` in a terminal window, or None without one."""
    for program, args in _TERMINALS:
        found = shutil.which(program)
        if found:
            return [found, *args, script]
    return None


def _application_dirs() -> List[str]:
    home = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    system = os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share"
    roots = [
        home,
        os.path.join(os.path.expanduser("~"), ".local", "share", "flatpak", "exports", "share"),
        *system.split(":"),
        "/var/lib/flatpak/exports/share",
        "/var/lib/snapd/desktop",
    ]
    return list(dict.fromkeys(os.path.join(r, "applications") for r in roots if r))


def _read_entry(path: str) -> Optional[DesktopApp]:
    parser = configparser.RawConfigParser(strict=False, delimiters=("=",), comment_prefixes=("#",))
    parser.optionxform = str  # Name and name[ja] are case-sensitive keys.
    try:
        with open(path, encoding="utf-8") as fh:
            parser.read_file(fh)
        entry = parser["Desktop Entry"]
    except (OSError, UnicodeDecodeError, configparser.Error, KeyError):
        return None
    if entry.get("Type", "Application") != "Application" or not entry.get("Exec"):
        return None
    if "true" in (entry.get("NoDisplay", ""), entry.get("Hidden", ""), entry.get("Terminal", "")):
        return None
    types = set(entry.get("MimeType", "").split(";"))
    categories = set(entry.get("Categories", "").split(";"))
    edits_photos = bool(categories & _PHOTO_CATEGORIES) and "image/jpeg" in types
    if not edits_photos and not types.intersection(_RAW_TYPES):
        return None
    app_id = os.path.basename(path)[: -len(".desktop")]
    return DesktopApp(app_id, entry.get("Name") or app_id, entry["Exec"])


def photo_apps() -> List[DesktopApp]:
    """Installed programs that open photos, by name. RAWviewer itself is left out."""
    found: dict = {}
    for folder in _application_dirs():
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            # The first folder wins: the user's own entry replaces the system's.
            if not name.endswith(".desktop") or name in found:
                continue
            found[name] = _read_entry(os.path.join(folder, name))
    apps = [a for a in found.values() if a is not None and a.app_id != "rawviewer"]
    return sorted(apps, key=lambda a: a.name.casefold())


def expand_exec(command: str, paths: Sequence[str]) -> List[List[str]]:
    """The commands that open ``paths``: one, or one per photo if it takes only one."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return []
    if not parts:
        return []
    files = [os.path.abspath(p) for p in paths]

    def fill(args: Sequence[str], chosen: Sequence[str]) -> List[str]:
        out: List[str] = []
        used = False
        for arg in args:
            if arg in ("%F", "%f"):
                out += chosen
                used = True
            elif arg in ("%U", "%u"):
                out += ["file://" + quote(p) for p in chosen]
                used = True
            elif len(arg) == 2 and arg[0] == "%" and arg != "%%":
                continue  # %i, %c, %k: icon, name and file of the entry itself
            else:
                out.append(arg.replace("%%", "%"))
        return out if used else out + list(chosen)

    if "%f" in parts or "%u" in parts:
        return [fill(parts, [p]) for p in files]
    return [fill(parts, files)]


def open_with(app: DesktopApp, paths: Sequence[str]) -> bool:
    commands = expand_exec(app.command, paths)
    return bool(commands) and all([run(c) for c in commands])


def install_url_handler() -> None:
    """Send the links Qt opens through ``run`` as well."""
    from PyQt6.QtCore import QObject, QUrl, pyqtSlot
    from PyQt6.QtGui import QDesktopServices
    from PyQt6.QtWidgets import QApplication

    class _Opener(QObject):
        @pyqtSlot(QUrl)
        def open(self, url):
            open_default(url.toLocalFile() if url.isLocalFile() else url.toString(QUrl.ComponentFormattingOption.FullyEncoded))

    opener = _Opener(QApplication.instance())
    for scheme in ("http", "https", "file"):
        QDesktopServices.setUrlHandler(scheme, opener.open)


def menu_stylesheet() -> str:
    """Dark colours for the menu bar and its menus.

    Mac draws them itself and Windows hides the bar. Linux puts it inside the
    window in the system's colours, often a white strip above a dark photo.
    """
    import theme

    return f"""
        QMenuBar {{ background-color: {theme.VOID}; color: {theme.INK_MUTED}; border: none; }}
        QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 5px; }}
        QMenuBar::item:selected, QMenuBar::item:pressed {{ background-color: {theme.RAISED_HI}; color: {theme.INK}; }}
        QMenu {{ background-color: {theme.SURFACE}; color: {theme.INK}; border: 1px solid {theme.LINE}; padding: 4px; }}
        QMenu::item {{ background: transparent; padding: 6px 24px 6px 28px; border-radius: 5px; }}
        QMenu::item:selected {{ background-color: {theme.EMBER_DIM}; color: {theme.INK}; }}
        QMenu::item:disabled {{ color: {theme.INK_FAINT}; }}
        QMenu::separator {{ height: 1px; background-color: {theme.LINE}; margin: 4px 8px; }}
    """
