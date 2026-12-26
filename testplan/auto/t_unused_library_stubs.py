"""Packaging swaps unused libraries for same-name stubs and leaves the rest.

The live environment is not changed: tests that write HEIC still need the real
encoder. Copies of the shipped libraries are stubbed instead.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

FAILED = False


def check(name, ok, detail=""):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


src_hits = [
    p.name
    for p in (ROOT / "src").rglob("*.py")
    if any(
        word in p.read_text(encoding="utf-8-sig")
        for word in ("VideoCapture", "VideoWriter", "pillow_heif.encode", 'format="HEIF"')
    )
]
check("the app itself uses neither video nor HEIC writing", not src_hits, str(src_hits))

site = Path(sys.prefix) / ("Lib/site-packages" if os.name == "nt" else f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")


def copy_matches(src_root: Path, dest_root: Path, patterns):
    copied = []
    for pattern in patterns:
        for path in src_root.glob(pattern):
            target = dest_root / path.relative_to(src_root)
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
            copied.append(target)
    return copied


if sys.platform.startswith("linux"):
    if not shutil.which("gcc"):
        print("SKIP  gcc is needed to stub Linux libraries")
        sys.exit(FAILED)
    from unused_library_stub import stub_unused_libraries

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        copy_matches(
            site,
            dest,
            (
                "cv2",
                "opencv_contrib_python_headless.libs",
                "pillow_heif",
                "pillow_heif.libs",
                "_pillow_heif*.so",
            ),
        )
        before = {
            path.name: path.stat().st_size
            for path in dest.rglob("*")
            if path.is_file()
        }
        replaced = stub_unused_libraries(dest)
        names = {Path(path).name for path in replaced}
        check("libx265 is stubbed", any(name.startswith("libx265") for name in names), str(names))
        for prefix in ("libavcodec", "libavformat", "libavutil", "libswscale"):
            check(f"{prefix} is stubbed", any(name.startswith(prefix) for name in names), str(names))
        check("libavdevice is not shipped", not any(site.rglob("libavdevice*")))
        left = dest / "opencv_contrib_python_headless.libs"
        check("AVIF decoder stays", any(left.glob("libavif*")))
        check("HEIC decoder stays", any((dest / "pillow_heif.libs").glob("libde265*")))
        check("libheif stays", any((dest / "pillow_heif.libs").glob("libheif*")))
        qt = site / "PyQt6" / "Qt6" / "lib" / "libavcodec.so.63"
        qt_before = qt.stat().st_size if qt.is_file() else 0
        check("Qt's own FFmpeg copy is left alone", qt.is_file() and qt.stat().st_size == qt_before and qt_before > 1_000_000)
        for path in dest.rglob("*"):
            if path.is_file() and path.name.startswith(("libx265", "libavcodec", "libavformat", "libavutil", "libswscale")):
                check(f"{path.name} shrank", path.stat().st_size < before[path.name], f"{before[path.name]} -> {path.stat().st_size}")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(dest)
        env.pop("LD_LIBRARY_PATH", None)
        probe = r"""
import cv2, numpy as np, pillow_heif
img = cv2.imread(%r)
assert img is not None and img.shape[:2] == (640, 480)
assert cv2.resize(img, (32, 24)).shape[:2] == (24, 32)
photo = pillow_heif.open_heif(%r)
assert photo.size == (640, 480)
print("decoded")
""" % (str(ROOT / "testplan/fixtures/phone_portrait.jpg"), str(ROOT / "testplan/fixtures/phone_portrait.heic"))
        import subprocess
        ran = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
        check("JPEG and HEIC still decode after the swap", ran.returncode == 0 and "decoded" in ran.stdout, ran.stderr[-400:])

elif sys.platform == "win32":
    from unused_library_stub import _pe_exports, stub_unused_libraries

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        copy_matches(
            site,
            dest,
            (
                "cv2/cv2.pyd",
                "cv2/opencv_videoio_ffmpeg*.dll",
                "libx265*.dll",
                "libheif*.dll",
                "libde265*.dll",
                "_pillow_heif*.pyd",
            ),
        )
        replaced = stub_unused_libraries(dest)
        names = {Path(path).name for path in replaced}
        check("libx265 is stubbed", any(name.startswith("libx265") for name in names), str(names))
        check(
            "OpenCV video plugin is stubbed",
            any(name.startswith("opencv_videoio_ffmpeg") for name in names),
            str(names),
        )
        check("Windows OpenCV ships no separate libavcodec", not any(site.rglob("libavcodec*")))
        x265 = next(dest.glob("libx265*.dll"))
        check("x265 stub still exports what libheif imports", {"x265_api_get_217", "x265_cleanup"} <= _pe_exports(x265))
        check("HEIC decoder stays", any(dest.glob("libde265*.dll")))
        check("libheif stays", any(dest.glob("libheif*.dll")))
else:
    print("SKIP  Linux and Windows stub copies")

sys.exit(FAILED)
