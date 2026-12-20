"""RAW colour: viewer (RAW mode) vs Adjust panel at default sliders, per camera.

Opening Adjust must not change the picture, and a pure exposure change must
not rotate hue. Runs scripts/test/raw_color_render_audit.py on one file per
camera model found under RAWVIEWER_COLOR_SAMPLES (':'-separated globs; the
default covers the local Canon / Nikon incl. HE/HE* / Sony / Pixel DNG sets).
Skips when no samples exist.
"""

import glob
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
DEFAULT = ":".join(
    [
        "/Volumes/Development/Development/Canon_Sample/*.CR3",
        "/Volumes/Development/Development/Canon_Sample/*.cr3",
        "/Volumes/Development/Development/Canon_Sample/*.NEF",
        "/Volumes/Development/London/*.ARW",
        "/Volumes/Development/Wales Aug 2025/Mark's Camera Edited/*.dng",
        "/Volumes/Development/Development/Canon_Sample/*.RAF",
    ]
)


def _model(path):
    try:
        import exifread

        with open(path, "rb") as fh:
            t = exifread.process_file(fh, details=False, stop_tag="Image Model")
        m = str(t.get("Image Model", "")).strip()
    except Exception:
        m = ""
    if not m and sys.platform == "darwin":
        try:
            m = subprocess.run(["mdls", "-raw", "-name", "kMDItemAcquisitionModel", path],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            m = ""
    return m or os.path.splitext(path)[1].lower()


files, seen = [], set()
for g in os.environ.get("RAWVIEWER_COLOR_SAMPLES", DEFAULT).split(":"):
    for f in sorted(glob.glob(g)):
        m = _model(f)
        if m not in seen:
            seen.add(m)
            files.append(f)
if not files:
    print("SKIP: no RAW samples")
    sys.exit(0)
print(f"  {len(files)} camera models")
env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"), QT_QPA_PLATFORM="offscreen")
r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/test/raw_color_render_audit.py"), *files],
                   env=env, capture_output=True, text=True)
for line in r.stdout.splitlines():
    if line.startswith(("LibRaw", "model")) or " ok" in line or "FAIL" in line or "ERROR" in line:
        print("  " + line)
if r.returncode != 0:
    print("FAIL: viewer vs Adjust colour mismatch (see rows above)")
    sys.exit(1)
print("ALL RAW COLOR BEFORE/AFTER CHECKS PASSED")
