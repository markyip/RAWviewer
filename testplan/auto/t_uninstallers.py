#!/usr/bin/env python3
"""Uninstall and Clear Cache delete RAWviewer's own files and keep the user's.

The Mac scripts run for real against a made-up home folder with stand-ins for every
command that could reach the real one. The Windows scripts are only read here."""
import ast
import ntpath
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
failures = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'' if ok else f'  {detail}'}")
    if not ok:
        failures.append(label)


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8", newline="") as f:
        return f.read()


# --- Windows -----------------------------------------------------------------
BAT = read("uninstall.bat")
CACHE_BAT = read("scripts", "Launch", "windows", "clear_cache_user.bat")
BOOT = read("src", "bootstrap.py")
tree = ast.parse(BOOT)


def top_level(name):
    for node in tree.body:
        target = getattr(node, "name", None) or (
            node.targets[0].id
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            else None
        )
        if target == name:
            return node
    raise AssertionError(name)


installed = set(ast.literal_eval(top_level("_INSTALLED_ITEMS").value))
in_cache = ast.literal_eval(top_level("_USER_FILES_IN_CACHE").value)
section = BAT[BAT.index(":REMOVE_APP") : BAT.index(":: Downloaded AI models")]
removed = set(re.findall(r'"([\w.]+)"', section.replace("%%~I", "")))
check("the uninstaller removes everything setup installs", installed <= removed, installed - removed)
check("and nothing else but one old settings file", removed - installed == {"torch_provider.json"}, removed - installed)
check("it never deletes the whole install folder", not re.search(r'rd /s /q "%TARGET_DIR%"', BAT))
check("it refuses a source checkout, twice", BAT.count(r"\.git") == 2)
for label, text in (("uninstall.bat", BAT), ("clear_cache_user.bat", CACHE_BAT)):
    check(f"{label} is plain ASCII with Windows line endings", text.isascii() and "\n" not in text.replace("\r\n", ""))
    labels = {m.lower() for m in re.findall(r"^:(\w+)", text, re.M)}
    used = {m.lower() for m in re.findall(r"(?:goto|call) :(\w+)", text)}
    check(f"{label} jumps only to labels it has", used <= labels, used - labels)
    check(f"{label} keeps the user's files in the cache folder", all(n in text for n in in_cache))
    prefix = re.search(r"~0,(\d+)%\"==\"people_clusters.sqlite3", text)
    check(f"{label} compares the full name", prefix and int(prefix[1]) == len("people_clusters.sqlite3"))

personal = BAT[BAT.index(r'if exist "%APPDATA%\RAWviewer\logs\"') :]
personal = personal[personal.index('if "%PERSONAL%"=="1"') :]
for path in (r'"%APPDATA%\RAWviewer" ', r'"%USERPROFILE%\.rawviewer" ', r"HKCU\Software\RAWviewer"+'"'):
    check(f"{path} goes only after a yes", BAT.count(path) == 1 and path in personal, BAT.count(path))
quiet = BAT[BAT.index('if "%QUIET%"=="1" goto :HAND_OVER') : BAT.index("\n:HAND_OVER")]
check("questions come after the quiet exit", BAT.count("MessageBox]::Show") == 3 and quiet.count("MessageBox]::Show") == 2)
check("Windows gets a quiet command", 'f"{uninstall_cmd} /quiet"' in BOOT)

from raw_file_extensions import get_supported_extensions

extensions = set(get_supported_extensions())
listed = set(re.findall(r"'(\.\w+)'", BAT))
check("Open With entries of every file type are removed", extensions <= listed, extensions - listed)
fallback = set(re.findall(r'"(\.\w+)"', ast.get_source_segment(BOOT, top_level("_file_association_extensions"))))
check("setup's own list of file types is complete", extensions <= fallback, extensions - fallback)


class FakeOs:
    """bootstrap's folder rule, with Windows paths and made-up files."""

    files = set()

    class path:
        join, basename, normpath = ntpath.join, ntpath.basename, ntpath.normpath
        exists = isfile = staticmethod(lambda p: p in FakeOs.files)


scope = {"os": FakeOs}
exec(ast.get_source_segment(BOOT, top_level("_resolve_install_dir")), scope)
resolve = scope["_resolve_install_dir"]
FakeOs.files = {
    r"D:\Old\uninstall.bat", r"D:\Old\pixi.toml",
    r"D:\dev\RAWviewer\.git", r"D:\dev\RAWviewer\uninstall.bat", r"D:\dev\RAWviewer\pixi.toml",
}
for chosen, expected in {
    r"D:\Photos": r"D:\Photos\RAWviewer",
    "D:/Photos/": r"D:\Photos\RAWviewer",
    "D:\\": r"D:\RAWviewer",
    "D:": r"D:\RAWviewer",
    r"C:\Users\a\AppData\Local\RAWviewer": r"C:\Users\a\AppData\Local\RAWviewer",
    r"D:\Old": r"D:\Old",
    r"D:\dev\RAWviewer": r"D:\dev\RAWviewer\RAWviewer",
    "  ": "",
}.items():
    check(f"install folder for {chosen!r}", resolve(chosen) == expected, resolve(chosen))
    check("choosing it again changes nothing", not expected or resolve(resolve(chosen)) == expected)


# --- macOS -------------------------------------------------------------------
USER = [
    ".rawviewer/custom_models/mine/a.onnx",
    ".rawviewer/camera_profiles.json",
    ".rawviewer_cache/people_clusters.sqlite3",
    ".rawviewer_cache/people_clusters.sqlite3-wal",
    ".rawviewer_cache/export_signature.png",
    "Library/Application Support/RAWviewer/luts/film.cube",
    "Library/Application Support/RAWviewer/presets/warm.xmp",
]
SETTINGS = ["Library/Preferences/com.rawviewer.RAWviewer.plist"]
OTHERS = [
    "Pictures/a.ARW",
    "Pictures/a.xmp",
    "Library/Preferences/com.other.rawviewerpro.plist",
    ".cache/huggingface/hub/models--someone--else/x",
]
CACHE = [
    ".rawviewer_cache/thumbnails/a.jpg",
    ".rawviewer_cache/siglip2_onnx/m.onnx",
    ".rawviewer_cache/semantic_index.db",
    ".rawviewer_cache/.hidden",
    "Library/Caches/RAWviewer/tiles/1.png",
    "Library/Application Support/RAWviewer/logs/a.log",
]
OURS = CACHE + [
    "Library/Caches/com.markyip.rawviewer/x",
    "Library/HTTPStorages/com.markyip.rawviewer/x",
    ".cache/huggingface/hub/models--plhery--mobileclip2-onnx/x",
    "RAWviewer/logs/a.log",
    "Applications/RAWviewer.app/Contents/x",
    "tmp/rawviewer_ai_share/a/prompt.md",
]


def rehearse(script, answers=(), locked=False):
    """Run a Mac script in a made-up home. Returns (home path test, output, calls)."""
    tmp = tempfile.mkdtemp(prefix="rv unin ")  # The space is deliberate.
    home, apps, stubs = (os.path.join(tmp, n) for n in ("home", "SysApps", "bin"))
    for name in USER + SETTINGS + OTHERS + OURS:
        path = os.path.join(home, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    os.makedirs(os.path.join(apps, "RAWviewer.app", "Contents"))
    os.makedirs(stubs)
    for name in ("defaults", "killall", "pkill", "xattr", "sleep"):
        with open(os.path.join(stubs, name), "w") as f:
            f.write(f'#!/bin/sh\necho "{name} $*" >> "{tmp}/calls"\nexit 0\n')
    with open(os.path.join(tmp, "answers"), "w") as f:
        f.writelines(a + "\n" for a in answers)
    # Each dialog takes the next answer; Cancel fails as the real one does.
    with open(os.path.join(stubs, "osascript"), "w") as f:
        f.write(
            f'#!/bin/sh\ncat > /dev/null\necho "osascript $*" >> "{tmp}/calls"\n'
            f'a=$(head -1 "{tmp}/answers"); tail -n +2 "{tmp}/answers" > "{tmp}/rest"; mv "{tmp}/rest" "{tmp}/answers"\n'
            '[ "$a" = Cancel ] && exit 1\necho "button returned:$a"\n'
        )
    for name in os.listdir(stubs):
        os.chmod(os.path.join(stubs, name), 0o755)
    text = read("scripts", "Launch", "macos", "release", script).replace('"/Applications"', f'"{apps}"')
    assert '"/Applications' not in text, "the script would reach the real Applications folder"
    copy = os.path.join(tmp, script)
    with open(copy, "w") as f:
        f.write(text)
    if locked:
        os.chmod(apps, 0o555)
    run = subprocess.run(
        ["/bin/bash", copy], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        env={"HOME": home, "PATH": f"{stubs}:/usr/bin:/bin", "TMPDIR": os.path.join(home, "tmp")},
    )
    os.chmod(apps, 0o755)
    left = lambda names: [n for n in names if os.path.lexists(os.path.join(home, n))]
    app_left = os.path.exists(os.path.join(apps, "RAWviewer.app"))
    calls_path = os.path.join(tmp, "calls")
    calls = open(calls_path).read() if os.path.exists(calls_path) else ""
    result = (
        {"user": left(USER), "settings": left(SETTINGS), "others": left(OTHERS), "ours": left(OURS), "cache": left(CACHE)},
        app_left, run, calls,
    )
    shutil.rmtree(tmp)
    return result


if sys.platform == "darwin":
    left, app_left, run, calls = rehearse("uninstall_macos_app.sh", ["Cancel"])
    check("Cancel removes nothing", app_left and left["ours"] == OURS and left["user"] == USER and "killall" not in calls)

    left, app_left, run, calls = rehearse("uninstall_macos_app.sh", ["Uninstall", "Keep", "OK"])
    check("uninstall removes the app and its caches", not app_left and not left["ours"], left["ours"])
    check("Keep leaves the user's content and settings", left["user"] == USER and left["settings"] == SETTINGS, left)
    check("and says so", "were kept" in run.stdout and run.returncode == 0 and "defaults" not in calls, run.stdout + run.stderr)
    check("other programs are not closed", "pkill" not in calls)
    check("other people's files stay", left["others"] == OTHERS, left["others"])

    left, app_left, run, calls = rehearse("uninstall_macos_app.sh", ["Uninstall", "Delete", "OK"])
    check("Delete removes them", not app_left and not left["user"] + left["settings"] + left["ours"], left)
    check("but still nothing of anyone else's", left["others"] == OTHERS and "were deleted too" in run.stdout, left["others"])

    left, app_left, run, calls = rehearse("uninstall_macos_app.sh", ["Uninstall", "Cancel", "OK"])
    check("an unclear answer keeps the user's content", left["user"] == USER and not left["ours"])

    left, app_left, run, calls = rehearse("uninstall_macos_app.sh", ["Uninstall", "Keep", "OK"], locked=True)
    check("an app that cannot be removed is reported", app_left and run.returncode == 1 and "RAWviewer.app" in run.stdout, run.stdout)
    check("and the rest is still cleaned", not left["ours"], left["ours"])

    left, app_left, run, calls = rehearse("clear_macos_cache.sh")
    check("Clear Cache removes the cache and settings", not left["cache"] and not left["settings"], left)
    check("Clear Cache leaves other apps' files", left["others"] == OTHERS, left["others"])
    check("Clear Cache keeps the app and the user's content", app_left and left["user"] == USER, left["user"])
else:
    print("SKIP  Mac scripts run only on a Mac")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
