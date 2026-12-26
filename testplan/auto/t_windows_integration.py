"""Windows integration pieces, testable on any OS.

* "Open with" registration (windows_file_assoc) against an in-memory
  registry: writes only under HKCU\\Software\\Classes, quotes the launcher
  path, lists every RAW extension, never touches a default, and unregister
  removes exactly its own keys (another app's OpenWithProgids entry stays).
* Share fallback chain returns a bool, so a multi-file share that falls
  through does not report success after only copying one path.
* DPI change handler: gallery tiles re-fit in gallery view, the image
  re-fits in single view.
* build.py's share-helper step degrades to a warning without the .NET SDK.
* The Windows CI workflow parses and runs this suite.
"""

import os
import sys
from pathlib import Path
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


class FakeReg:
    """Just enough of winreg: keys are lower-cased paths -> {value: data}."""

    HKEY_CURRENT_USER = "HKCU"
    HKEY_LOCAL_MACHINE = "HKLM"
    KEY_READ, KEY_WRITE, KEY_SET_VALUE, REG_SZ = 1, 2, 4, 1

    def __init__(self):
        self.keys = {}

    class _K:
        def __init__(self, reg, path):
            self.reg, self.path = reg, path

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _p(self, root, sub):
        return (root + "\\" + sub).lower()

    def CreateKeyEx(self, root, sub, _r=0, _a=0):  # noqa: N802
        p = self._p(root, sub)
        parts = p.split("\\")
        for i in range(2, len(parts) + 1):
            self.keys.setdefault("\\".join(parts[:i]), {})
        return self._K(self, p)

    def OpenKey(self, root, sub, _r=0, _a=0):  # noqa: N802
        p = self._p(root, sub)
        if p not in self.keys:
            raise FileNotFoundError(p)
        return self._K(self, p)

    def SetValueEx(self, k, name, _r, _t, val):  # noqa: N802
        self.keys[k.path][name] = val

    def DeleteValue(self, k, name):  # noqa: N802
        if name not in self.keys[k.path]:
            raise FileNotFoundError(name)
        del self.keys[k.path][name]

    def _children(self, p):
        return sorted({k[len(p) + 1 :].split("\\")[0] for k in self.keys if k.startswith(p + "\\")})

    def EnumKey(self, k, i):  # noqa: N802
        ch = self._children(k.path)
        if i >= len(ch):
            raise OSError("no more")
        return ch[i]

    def QueryInfoKey(self, k):  # noqa: N802
        return len(self._children(k.path)), len(self.keys[k.path]), 0

    def DeleteKey(self, root, sub):  # noqa: N802
        p = self._p(root, sub)
        if self._children(p):
            raise OSError("has subkeys")
        self.keys.pop(p, None)


def main() -> int:
    import windows_file_assoc as W

    reg = FakeReg()
    # Another app already listed for .nef: must survive our unregister.
    reg.SetValueEx(reg.CreateKeyEx("HKCU", r"Software\Classes\.nef\OpenWithProgids"), "Other.App", 0, 1, "")
    exe = r"C:\Program Files\RAWviewer\RAWviewer.exe"
    n = W.register(exe, [".cr3", ".nef", ".arw"], reg=reg)
    k = reg.keys
    check("register reports 3 types", n == 3)
    check("only HKCU written", all(p.startswith("hkcu") for p in k))
    check("Default Apps capability registered", k.get(r"hkcu\software\registeredapplications", {}).get("RAWviewer") == r"Software\RAWviewer\Capabilities")
    fa = k.get(r"hkcu\software\rawviewer\capabilities\fileassociations", {})
    check(
        "Default Apps FileAssociations point at the ProgID (not the display name)",
        set(fa) == {".cr3", ".nef", ".arw"} and set(fa.values()) == {W.PROG_ID},
        str(fa),
    )

    # Same keys as the installer and uninstall.bat.
    import re

    bs = open(os.path.join(ROOT, "src", "bootstrap.py"), encoding="utf-8").read()
    un = open(os.path.join(ROOT, "uninstall.bat"), encoding="utf-8", errors="replace").read()
    check("ProgID matches the installer", f'FILE_ASSOC_PROGID = "{W.PROG_ID}"' in bs)
    check("uninstall.bat removes the same ProgID", f"Classes\\{W.PROG_ID}" in un)
    check(
        "installer's FileAssociations also write the ProgID",
        "REG_SZ, FILE_ASSOC_PROGID)" in bs and 'REG_SZ, "RAWviewer Image")\n\n        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\\RegisteredApplications")' not in bs,
    )
    cmd = k.get(r"hkcu\software\classes\rawviewer.image\shell\open\command", {}).get("")
    check("open command quotes exe and %1", cmd == f'"{exe}" "%1"', str(cmd))
    check("listed in OpenWithProgids per ext", all(W.PROG_ID in k.get(f"hkcu\\software\\classes\\{e}\\openwithprogids", {}) for e in (".cr3", ".nef", ".arw")))
    check("no default handler set", all("" not in k.get(f"hkcu\\software\\classes\\{e}", {}) for e in (".cr3", ".nef", ".arw")))
    check("Applications entry has SupportedTypes", set(k.get(r"hkcu\software\classes\applications\rawviewer.exe\supportedtypes", {})) == {".cr3", ".nef", ".arw"})
    check("is_registered after register", W.is_registered(reg=reg))
    W.unregister([".cr3", ".nef", ".arw"], reg=reg)
    check("is_registered false after unregister", not W.is_registered(reg=reg))
    check("other app's .nef entry kept", "Other.App" in k.get(r"hkcu\software\classes\.nef\openwithprogids", {}))
    left = [p for p in k if p != r"hkcu\software\rawviewer" and ("rawviewer" in p) or p.endswith((".cr3", ".arw")) or ".cr3\\" in p]
    check("our keys all removed", not left, str(left))
    check("Default Apps entry removed", "RAWviewer" not in k.get(r"hkcu\software\registeredapplications", {}))
    check("full RAW extension list", {".cr3", ".nef", ".arw", ".raf", ".dng"} <= set(W.raw_extensions()), str(len(W.raw_extensions())))

    # Share chain return value (stand-ins for the Windows-only fallbacks).
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    import numpy as np

    import main as M

    M.np = np
    msgs = []
    copied = []

    class Win:
        _share_windows_ui_chain = M.RAWImageViewer._share_windows_ui_chain
        status_bar = types.SimpleNamespace(showMessage=lambda m, *a: msgs.append(m))

        def _share_windows_owner_hwnd(self):
            return 0

        def _share_windows_shell(self, p, o):
            return False

        def _copy_file_path_to_clipboard(self, p):
            copied.append(p)

    for name in ("_share_windows_via_helper", "_share_windows_via_winrt"):
        setattr(M, name, lambda *a: False)
    M._share_windows_clipboard_cf_hdrop = lambda p: False
    M._share_windows_clipboard_file_via_powershell = lambda p: False
    w = Win()
    check("chain returns False when only the path was copied", w._share_windows_ui_chain("C:/a.cr3") is False and copied == ["C:/a.cr3"], str(copied))
    M._share_windows_via_helper = lambda *a: True
    check("chain returns True when the share sheet opened", w._share_windows_ui_chain("C:/a.cr3") is True)

    # DPI change handler.
    calls = []

    class Viewer:
        _apply_screen_dpi_change = M.RAWImageViewer._apply_screen_dpi_change

        def windowHandle(self):  # noqa: N802
            return None

        def scale_image_to_fit(self):
            calls.append("fit")

    v = Viewer()
    v.view_mode = "gallery"
    v.gallery_justified = types.SimpleNamespace(refresh_for_screen_change=lambda: calls.append("gallery"))
    v._apply_screen_dpi_change()
    v.view_mode, v.current_pixmap, v.fit_to_window = "single", object(), True
    v._apply_screen_dpi_change()
    check("DPI change: gallery refresh, then single-view re-fit", calls == ["gallery", "fit"], str(calls))
    from rawviewer_ui.gallery_view import JustifiedGallery

    check("JustifiedGallery.refresh_for_screen_change exists", callable(getattr(JustifiedGallery, "refresh_for_screen_change", None)))

    # build.py helper step without dotnet.
    import shutil

    import build as B

    real_which = shutil.which
    shutil.which = lambda name: None if name == "dotnet" else real_which(name)
    try:
        out = B.build_windows_share_helper()
        exists = (B.REPO_ROOT / "src/windows_share_helper/bin/Release/net8.0-windows10.0.19041.0/WindowsShareHelper.exe").is_file()
        check("share helper step: no SDK -> warning, no exception", out is None or exists)
    finally:
        shutil.which = real_which

    # CI workflow.
    wf = os.path.join(ROOT, ".github", "workflows", "windows.yml")
    try:
        import yaml

        doc = yaml.safe_load(open(wf, encoding="utf-8"))
        jobs = doc.get("jobs", {})
        job = next(iter(jobs.values()))
        steps = " ".join(str(s.get("run", "")) for s in job.get("steps", []))
        check("Windows CI workflow parses, runs on windows", "windows" in str(job.get("runs-on")), str(job.get("runs-on")))
        check("CI runs this suite", "t_windows_integration.py" in steps)
    except ImportError:
        check("Windows CI workflow present", os.path.isfile(wf))
    del app
    # Installer ships rawpy built with the pinned LibRaw, in every edition.
    import tomllib

    fake = Path("rawpy-0.28.0+rawviewer.abc123-cp312-cp312-win_amd64.whl")
    for accel, profile in (("cuda", "full"), ("directml", "full"), ("directml", "lite")):
        manifest = tomllib.loads(
            B._prepare_windows_pixi_manifest(accel, profile=profile, rawpy_wheel=fake).read_text(encoding="utf-8")
        )
        win = manifest["target"]["win-64"]
        check(
            f"{accel}/{profile} manifest installs the bundled rawpy",
            win["pypi-dependencies"].get("rawpy") == {"path": f"wheels/{fake.name}"},
            str(win["pypi-dependencies"].get("rawpy")),
        )
        check(
            f"{accel}/{profile} manifest pins the wheel's Python",
            win["dependencies"]["python"] == f"{B.WINDOWS_APP_PYTHON}.*",
        )
    ps1 = open(os.path.join(ROOT, "scripts", "libraw", "build_libraw_windows.ps1"), encoding="utf-8").read()
    check("wheel script targets the same Python", f'$AppPython = "{B.WINDOWS_APP_PYTHON}"' in ps1)
    check("LibRaw Windows build finds Visual Studio with vswhere", "vswhere" in ps1)
    check("LibRaw Windows build honors RAWVIEWER_VSDEVCMD", "RAWVIEWER_VSDEVCMD" in ps1)
    check(
        "setup copies wheels/ before pixi install",
        0 < bs.find('os.path.join(BUNDLE_DIR, "wheels"), wheels_dir)') < bs.find('[pixi_exe, "install", '),
    )

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
