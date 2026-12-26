"""Keep the Windows dev environment on the LibRaw the installer ships.

``pixi install`` brings the stock rawpy wheel, with an older LibRaw. This puts the
wheel of ``build_libraw_windows.ps1`` in its place, if it has been built. Quick when
nothing is to be done; never stops the app from starting.
"""

import re
import subprocess
import sys
import sysconfig
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WHEELS = ROOT / ".cache" / "libraw_master" / "windows" / "wheels"


def pinned() -> str:
    found = re.search(r"^LibRaw=([0-9a-fA-F]+)", (ROOT / "scripts/libraw/PIN.txt").read_text("utf-8"), re.M)
    return found.group(1) if found else ""


def main() -> int:
    if sys.platform != "win32":
        return 0
    try:
        pin = pinned()
        # This environment only: a rawpy among the user's own packages is not ours.
        have = next(d.version for d in distributions(name="rawpy", path=[sysconfig.get_path("purelib")]))
    except (OSError, StopIteration):
        return 0
    if not pin or have.endswith(f"+rawviewer.{pin}"):
        return 0
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(WHEELS.glob(f"rawpy-*+rawviewer.{pin}-{tag}-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        print(f"[libraw] rawpy {have} has an older LibRaw than the installer. To build the pinned one:\n"
              "  powershell -ExecutionPolicy Bypass -File scripts\\libraw\\build_libraw_windows.ps1")
        return 0
    done = subprocess.run([sys.executable, "-s", "-m", "pip", "install", "--quiet", "--no-deps", "--no-index",
                           "--force-reinstall", str(wheels[-1])], check=False)
    print(f"[libraw] rawpy {have} -> {wheels[-1].name}" if done.returncode == 0
          else "[libraw] Could not install the pinned LibRaw; is RAWviewer running?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
