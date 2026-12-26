#!/usr/bin/env python3
"""The Linux pieces, testable on any system: opening photos in other programs, the
clipboard, links, terminals, the package and its install scripts, and the CI file."""
import os
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
failures = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'' if ok else f'  {detail}'}")
    if not ok:
        failures.append(label)


import linux_desktop as ld

tmp = Path(tempfile.mkdtemp(prefix="rv linux "))  # The space is deliberate.
KIT = ROOT / "scripts" / "packaging" / "linux"

# --- other photo programs ----------------------------------------------------
ENTRY = "[Desktop Entry]\nType=Application\n"
user, system = tmp / "user", tmp / "system"
for folder, name, text in (
    (system, "darktable", "Name=darktable\nExec=darktable %U\nMimeType=image/x-dcraw;\nCategories=Graphics;Photography;"),
    (system, "gimp", "Name=GIMP\nName[ja]=x\nExec=gimp-3.0 %U\nMimeType=image/jpeg;image/png;\nCategories=Graphics;2DGraphics;"),
    (user, "gimp", "Name=My GIMP\nExec=/opt/gimp %F\nMimeType=image/jpeg;\nCategories=2DGraphics;"),
    (system, "firefox", "Name=Firefox\nExec=firefox %u\nMimeType=text/html;image/jpeg;\nCategories=Network;"),
    (system, "hidden", "Name=Hidden\nNoDisplay=true\nExec=x %f\nMimeType=image/x-dcraw;"),
    (system, "rawviewer", "Name=RAWviewer\nExec=rawviewer %f\nMimeType=image/x-dcraw;"),
    (system, "broken", "no equals sign here"),
):
    (folder / "applications").mkdir(parents=True, exist_ok=True)
    (folder / "applications" / f"{name}.desktop").write_text(ENTRY + text + "\n", encoding="utf-8")
os.environ["XDG_DATA_HOME"], os.environ["XDG_DATA_DIRS"] = str(user), str(system)
apps = [a for a in ld.photo_apps() if a.app_id in ("darktable", "gimp", "firefox", "hidden", "rawviewer", "broken")]
check("photo programs are found, the user's entry first", [a.name for a in apps] == ["darktable", "My GIMP"], apps)

two = ["/a b/1.NEF", "/a b/2.NEF"]
native_abspath, os.path.abspath = os.path.abspath, posixpath.abspath  # Linux paths, on any system
check("a list of files", ld.expand_exec("gimp -n %F", two) == [["gimp", "-n", *two]])
check("a list of links", ld.expand_exec("darktable %U", two) == [["darktable", "file:///a%20b/1.NEF", "file:///a%20b/2.NEF"]])
check("one file at a time", ld.expand_exec("one %f", two) == [["one", two[0]], ["one", two[1]]])
check("no placeholder, icon codes and quotes", ld.expand_exec('"/x y/app" --name %c 5%%', two[:1]) == [["/x y/app", "--name", "5%", two[0]]])
check("a broken command starts nothing", ld.expand_exec('"open', two) == [] and not ld.open_with(ld.DesktopApp("x", "x", '"'), two))
os.path.abspath = native_abspath

# --- the environment of started programs --------------------------------------
saved = dict(os.environ)
os.environ.update(LD_LIBRARY_PATH="/app/_internal", LD_LIBRARY_PATH_ORIG="/mine", QT_PLUGIN_PATH="/app/plugins")
check("run from source, nothing changes", ld.child_env()["QT_PLUGIN_PATH"] == "/app/plugins")
sys.frozen = True
env = ld.child_env()
check("the packaged app hides its own folders", env["LD_LIBRARY_PATH"] == "/mine" and "QT_PLUGIN_PATH" not in env)
del os.environ["LD_LIBRARY_PATH_ORIG"]
check("and leaves no library folder behind", "LD_LIBRARY_PATH" not in ld.child_env())
del sys.frozen
os.environ.clear()
os.environ.update(saved)

started = []
ld.run = lambda cmd, **_k: started.append(list(cmd)) or True
real_which = shutil.which
shutil.which = lambda name, *a, **k: f"/usr/bin/{name}" if name == "konsole" else None
check("a terminal is found", ld.terminal_command("/s.sh") == ["/usr/bin/konsole", "-e", "/s.sh"])
shutil.which = lambda *_a, **_k: None
check("no terminal is said", ld.terminal_command("/s.sh") is None)
shutil.which = real_which

# --- the app -------------------------------------------------------------------
import main as mainmod
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QApplication, QMenu

app = QApplication.instance() or QApplication([])
ld.install_url_handler()
QDesktopServices.openUrl(QUrl("https://example.com/a?b=1"))
check("links go through the same door", started == [["xdg-open", "https://example.com/a?b=1"]], started)
for scheme in ("http", "https", "file"):
    QDesktopServices.unsetUrlHandler(scheme)

V = mainmod.RAWImageViewer
photo = tmp / "a b.jpg"
photo.write_bytes(b"x")
messages = []
platform, sys.platform = sys.platform, "linux"
try:
    check("the share button is shown", V._share_button_platform_enabled())
    window = SimpleNamespace(
        status_bar=SimpleNamespace(showMessage=lambda text, *_a: messages.append(text)),
        _share_path_for_messaging=lambda p: p,
    )
    window._copy_paths_to_clipboard = lambda paths: V._copy_paths_to_clipboard(window, paths)
    V._share_paths_os(window, [str(photo)])
    mime = QApplication.clipboard().mimeData()
    link = QUrl.fromLocalFile(str(photo)).toEncoded().data().decode()
    check("sharing copies the photo itself", [u.toLocalFile() for u in mime.urls()] == [photo.as_posix()])
    check("in the file managers' form too", bytes(mime.data("x-special/gnome-copied-files")).decode() == f"copy\n{link}", link)
    check("and reports success", messages and messages[-1].startswith("File copied to clipboard"), messages)

    from PyQt6.QtWidgets import QWidget

    host = QWidget()
    host._ui_tr = lambda t: t
    host._open_with_linux_app = lambda paths, a: started.append((a.app_id, paths))
    for name in ("_share_paths_os", "_share_paths_to_ai_agent", "_open_paths_in_editing_app"):
        setattr(host, name, lambda *_a: None)
    menu = QMenu()
    V._populate_share_open_actions(host, menu, [str(photo)])
    labels = [a.text() for a in menu.actions()]
    check("the menu lists the programs", {"Open with darktable", "Open with My GIMP"} <= set(labels), labels)
    next(a for a in menu.actions() if a.text() == "Open with darktable").trigger()
    check("and opens the photo in the chosen one", started[-1] == ("darktable", [str(photo)]), started[-1])

    import onnx_scunet
    import theme

    check("Chinese and Japanese fonts", {"Noto Sans CJK TC", "Noto Sans CJK JP"} <= set(theme.font_families()))
    sys.frozen = True
    check("downloaded models stay out of the app folder", ".rawviewer_cache" in onnx_scunet._models_dir())
finally:
    sys.platform = platform
    if hasattr(sys, "frozen"):
        del sys.frozen

from PyQt6.QtWidgets import QMainWindow
import theme

window = QMainWindow()
bar = window.menuBar()
bar.setNativeMenuBar(False)
menu = bar.addMenu("File")
menu.addAction("Open")
menu.addAction("Off").setEnabled(False)
menu.addSeparator()
for name in ("English", "日本語"):
    choice = menu.addAction(name)
    choice.setCheckable(True)
choice.setChecked(True)
bar.setStyleSheet(ld.menu_stylesheet())
window.resize(400, 100)
window.show()
menu.popup(window.mapToGlobal(bar.rect().bottomLeft()))
menu.setActiveAction(menu.actions()[0])
app.processEvents()
for label, widget, colour in (("menu bar", bar, theme.VOID), ("menu", menu, theme.SURFACE)):
    picture = widget.grab().toImage()
    corner = picture.pixelColor(picture.width() - 4, picture.height() - 4).name()
    check(f"the {label} is dark", corner == colour, corner)
    if os.environ.get("RAWVIEWER_TEST_SHOTS"):
        picture.save(os.path.join(os.environ["RAWVIEWER_TEST_SHOTS"], label + ".png"))
menu.close()
source = (ROOT / "src" / "main.py").read_text(encoding="utf-8")
check("only Linux restyles its menu bar", source.count("menu_stylesheet())") == 1
      and 'if sys.platform.startswith("linux"):\n            from linux_desktop import menu_stylesheet' in source)

import image_cache

check("LibRaw is recognised in a Linux wheel", image_cache._is_libraw_native_name("libraw_r-1a2b.so.25.0.0"))

# --- the package ----------------------------------------------------------------
import build as B

built = tmp / "dist" / "RAWviewer"
(built / "_internal" / "wheel.libs").mkdir(parents=True)
for name in ("libstdc++.so.6", "libglib-2.0.so.0", "libQt6Core.so.6", "wheel.libs/libstdc++.so.6"):
    (built / "_internal" / name).write_text("x")
(built / "RAWviewer").write_text("#!/bin/sh\n")
(built / "RAWviewer").chmod(0o755)
check("system libraries are left out, a wheel's own stay",
      B.drop_linux_system_libraries(built) == ["libglib-2.0.so.0", "libstdc++.so.6"]
      and (built / "_internal/wheel.libs/libstdc++.so.6").exists() and (built / "_internal/libQt6Core.so.6").exists())
env_lib = tmp / "env"
env_lib.mkdir()
for name in ("libexpat.so.1", "libQt6Core.so.6", "libstdc++.so.6", "libother.so"):
    (env_lib / name).write_text("newer")
check("Python gets the libraries it was built with, and no others",
      B.use_environment_libraries(built, env_lib) == ["libQt6Core.so.6", "libexpat.so.1"]
      and (built / "_internal/libexpat.so.1").read_text() == "newer"
      and not (built / "_internal/libstdc++.so.6").exists())
if os.name != "nt":
    with tarfile.open(B.package_linux(built)) as tar:
        tar.extractall(tmp / "kit", filter="data")
    kit = next((tmp / "kit").iterdir())
    from PIL import Image

    check("the package is complete", {p.name for p in kit.iterdir()} == {
        "RAWviewer", "LICENSE", "README.txt", "install.sh", "uninstall.sh", "rawviewer.desktop", "rawviewer.png"})
    check("the icon has its size", Image.open(kit / "rawviewer.png").size == (512, 512))

    home, stubs = tmp / "home dir", tmp / "bin"
    stubs.mkdir()
    for name in ("pkill", "sleep", "update-desktop-database", "gtk-update-icon-cache"):
        (stubs / name).write_text("#!/bin/sh\nexit 0\n")
        (stubs / name).chmod(0o755)
    USER = [".rawviewer/camera_profiles.json", ".rawviewer_cache/people_clusters.sqlite3",
            ".local/share/RAWviewer/luts/film.cube", ".config/RAWviewer/RAWviewer.conf"]
    OTHERS = ["Pictures/a.xmp", ".local/share/applications/gimp.desktop", ".config/other/x"]
    OURS = [".rawviewer_cache/thumbnails/a.jpg", ".cache/rawviewer/map_tiles/1.png", "RAWviewer/logs/a.log"]
    APP = [".local/opt/RAWviewer/RAWviewer", ".local/bin/rawviewer",
           ".local/share/applications/rawviewer.desktop", ".local/share/icons/hicolor/512x512/apps/rawviewer.png"]

    def bash(script, answers=""):
        return subprocess.run(
            ["/bin/bash", str(script)], input=answers, capture_output=True, text=True, timeout=60,
            env={"HOME": str(home), "PATH": f"{stubs}:/usr/bin:/bin", "TMPDIR": str(home / "tmp")})

    def left(names):
        return [n for n in names if os.path.lexists(home / n)]

    def fill():
        for name in USER + OTHERS + OURS:
            (home / name).parent.mkdir(parents=True, exist_ok=True)
            (home / name).write_text("x")

    fill()
    run = bash(kit / "install.sh")
    check("install puts everything in place", run.returncode == 0 and left(APP) == APP, run.stdout + run.stderr)
    entry = ld._read_entry(str(home / APP[2]))
    check("the menu entry starts it from a folder with a space",
          entry and ld.expand_exec(entry.command, ["/p.NEF"]) == [[str(home / APP[0]), "/p.NEF"]], entry)
    (home / ".local/opt/RAWviewer/old.txt").write_text("x")
    check("installing again replaces the old version", bash(kit / "install.sh").returncode == 0 and not left([".local/opt/RAWviewer/old.txt"]))

    script = home / ".local/opt/RAWviewer/uninstall.sh"
    bash(script, "")
    check("no answer removes nothing", left(APP + USER + OURS) == APP + USER + OURS)
    run = bash(script, "y\nn\n")
    check("uninstall removes the app and caches", run.returncode == 0 and not left(APP + OURS), left(APP + OURS))
    check("and keeps the user's own content", left(USER + OTHERS) == USER + OTHERS and "were kept" in run.stdout, run.stdout)
    fill()
    bash(kit / "install.sh")
    os.remove(home / APP[1])
    (home / APP[1]).symlink_to("/usr/bin/other")
    run = bash(home / ".local/opt/RAWviewer/uninstall.sh", "y\ny\n")
    check("a second yes removes that too", not left(USER + OURS) and "deleted too" in run.stdout, left(USER))
    check("but nothing of anyone else's", left(OTHERS + [APP[1]]) == OTHERS + [APP[1]])
    odd = tmp / "ho$me"
    odd.mkdir()
    home = odd
    check("a home folder menus cannot use is refused", bash(kit / "install.sh").returncode == 1 and not left(APP))

# --- CI -------------------------------------------------------------------------
workflow = (ROOT / ".github" / "workflows" / "linux.yml").read_text(encoding="utf-8")
try:
    import yaml

    job = yaml.safe_load(workflow)["jobs"]["build"]
    check("the CI file parses", len(job["steps"]) > 5)
except ImportError:
    pass
listed = [w for w in workflow.split() if w.startswith("t_") and w.replace("_", "").isalnum()]
check("CI runs tests that exist, this one too",
      "t_linux_integration" in listed and all((ROOT / f"testplan/auto/{t}.py").is_file() for t in listed), listed)
import tomllib

pixi = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
check("the environment covers Linux", any(isinstance(p, dict) and p["platform"] == "linux-64" for p in pixi["workspace"]["platforms"]))

shutil.rmtree(tmp)
print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
