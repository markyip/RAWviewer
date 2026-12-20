"""Dev env and packaged app use the same LibRaw, and the app runs on its minimum macOS.

1. The pixi env's rawpy carries the pinned OpenMP LibRaw (scripts/libraw/PIN.txt)
   built for the app's minimum macOS, with a stamp matching the installed files
   (what scripts/libraw/ensure_libraw.sh checks before every dev run and build).
2. If dist/RAWviewer.app exists: no bundled Mach-O targets a newer macOS than
   the app's LSMinimumSystemVersion (dyld refuses such libraries, so one stray
   Homebrew dylib stops the app launching on its advertised minimum), and the
   bundled LibRaw is the same build as the dev env's.

macOS arm64 only; skipped elsewhere.
"""

import os
import platform
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def minos(path: Path):
    try:
        out = subprocess.check_output(["otool", "-l", str(path)], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.strip() in ("cmd LC_BUILD_VERSION", "cmd LC_VERSION_MIN_MACOSX"):
            for nxt in lines[i + 1 : i + 6]:
                parts = nxt.split()
                if parts and parts[0] in ("minos", "version"):
                    return parts[1]
    return None


def sdk_of(path: Path):
    try:
        out = subprocess.check_output(["otool", "-l", str(path)], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "cmd LC_BUILD_VERSION":
            for nxt in lines[i + 1 : i + 6]:
                parts = nxt.split()
                if parts and parts[0] == "sdk":
                    return parts[1]
    return None


def uuid_of(path: Path):
    try:
        out = subprocess.check_output(["dwarfdump", "--uuid", str(path)], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return None
    parts = out.split()
    return parts[1] if len(parts) > 1 else None


def vt(v):
    return tuple(int(x) for x in v.split("."))


def main() -> int:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        print("SKIP  macOS arm64 only")
        return 0
    import rawpy

    sys.path.insert(0, str(ROOT))
    import build  # noqa: E402  -- MACOS_MIN_VERSION lives there

    target = build.MACOS_MIN_VERSION
    pin = ""
    for line in (ROOT / "scripts/libraw/PIN.txt").read_text().splitlines():
        if line.startswith("LibRaw="):
            pin = line.split("=", 1)[1].strip()
    rdir = Path(rawpy.__file__).parent
    lib = rdir / "libraw_r.25.dylib"
    stamp = rdir / "RAWVIEWER_LIBRAW_STAMP"

    check("dev rawpy runs LibRaw 0.23+ (pinned snapshot, not stock 0.22)",
          rawpy.libraw_version >= (0, 23, 0), str(rawpy.libraw_version))
    st = stamp.read_text().strip() if stamp.is_file() else ""
    check("dev LibRaw stamp matches PIN.txt + macOS target",
          st.split("|")[0] == f"{pin}@macos{target}", st or "no stamp: run `pixi run ensure-libraw`")
    if st.count("|") == 2:
        fp = f"{lib.stat().st_size}-{int(lib.stat().st_mtime)}"
        check("stamp fingerprint matches the installed libraw_r", st.split("|")[1] == fp)
    m = minos(lib)
    check(f"dev libraw_r built for macOS <= {target}", bool(m) and vt(m) <= vt(target), str(m))

    app = ROOT / "dist" / "RAWviewer.app"
    if not app.is_dir():
        print("SKIP  dist/RAWviewer.app not built")
    else:
        with open(app / "Contents" / "Info.plist", "rb") as f:
            declared = plistlib.load(f).get("LSMinimumSystemVersion", "")
        check("app declares the build's minimum macOS", declared == target, f"{declared} vs {target}")
        newer = []
        for p in app.rglob("*"):
            if p.is_symlink() or not p.is_file():
                continue
            if p.suffix not in (".dylib", ".so") and not os.access(p, os.X_OK):
                continue
            v = minos(p)
            if v and vt(v) > vt(declared or target):
                newer.append(f"{p.relative_to(app)} ({v})")
        check("no bundled binary needs a newer macOS than declared", not newer,
              "; ".join(newer[:6]))
        app_lib = next(app.rglob("rawpy/libraw_r.25.dylib"), None)
        # Compare the linker's build UUID: PyInstaller rewrites load commands
        # and the bundle is re-signed, so the bytes differ but the UUID doesn't.
        u_app, u_dev = (uuid_of(app_lib) if app_lib else None), uuid_of(lib)
        check("app bundles the same LibRaw build as the dev env",
              bool(u_dev) and u_app == u_dev, f"{u_app} vs {u_dev}")
        # macOS chooses malloc defaults from the main executable's SDK; the
        # PyInstaller bootloader's macOS 11 SDK means no large-allocation
        # cache (edit renders ~30 % slower). build.py re-tags it.
        launcher = app / "Contents" / "MacOS" / "RAWviewer"
        sdk = sdk_of(launcher)
        check("app launcher tagged for the minimum macOS SDK (modern malloc)",
              bool(sdk) and vt(sdk) >= vt(target), str(sdk))
    py_sdk = sdk_of(Path(os.path.realpath(sys.executable)))
    check("dev python tagged for the minimum macOS SDK (matches the app)",
          bool(py_sdk) and vt(py_sdk) >= vt(target), str(py_sdk))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
