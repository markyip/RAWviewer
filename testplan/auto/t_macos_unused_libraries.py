"""build.py swaps libraries the app links but never uses for do-nothing ones.

Builds a tiny app folder: a program library that uses `keep` and `codec`, where
`codec` hands on a function from `extra`, and `helper` serves only `codec`.
"""

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

if platform.system() != "Darwin" or not shutil.which("clang"):
    print("SKIP  macOS build step")
    sys.exit(0)

import build  # noqa: E402

FAILED = False


def check(name, ok, detail=""):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def lib(folder, name, code, *args):
    src = folder / (name + ".c")
    src.write_text(code)
    out = folder / name
    subprocess.run(["clang", "-dynamiclib", "-w", "-install_name", f"@loader_path/{name}",
                    "-o", str(out), str(src), *map(str, args)], check=True)
    src.unlink()
    return out


with tempfile.TemporaryDirectory() as tmp:
    app = Path(tmp) / "X.app"
    d = app / "Contents" / "Frameworks" / "cv2"
    d.mkdir(parents=True)
    helper = lib(d, "libhelper.1.dylib", "int helper(void) { return 7; }")
    extra = lib(d, "libavutil.1.dylib", "int extra(void) { return 5; }")
    codec = lib(d, "libavcodec.1.dylib", "int helper(void); int codec(void) { return helper(); }",
                helper, f"-Wl,-reexport_library,{extra}")
    keep = lib(d, "libkeep.1.dylib", "int keep(void) { return 3; }")
    lib(d, "cv2.abi3.so", "int keep(void), codec(void), extra(void);"
        "int real(void) { return keep(); } int video(void) { return codec() + extra(); }", keep, codec)
    os.symlink("nowhere", app / "Contents" / "dangling")
    build._darwin_stub_unused_libraries(app)

    check("the library only the video part used is gone", not helper.exists())
    check("a library the program uses stays", keep.exists())
    check("dangling links are gone", not (app / "Contents" / "dangling").is_symlink())
    loaded = ctypes.CDLL(str(d / "cv2.abi3.so"), mode=os.RTLD_NOW)
    check("the program loads and works", loaded.real() == 3)
    check("unused functions do nothing, handed-on ones too", loaded.video() == 0, str(loaded.video()))

    d2 = Path(tmp) / "Y.app" / "Contents" / "Frameworks" / "pillow_heif"
    d2.mkdir(parents=True)
    enc = lib(d2, "libx265.1.dylib", "int version = 9;")
    lib(d2, "libheif.1.dylib", "extern int version; int heif(void) { return version; }", enc)
    build._darwin_stub_unused_libraries(Path(tmp) / "Y.app")
    check("a library sharing a variable is left alone", ctypes.CDLL(str(d2 / "libheif.1.dylib")).heif() == 9)

face = build._haar_face_file()
check("the last-resort face finder's data is packaged", bool(face) and "_haar_face_file()" in
      (ROOT / "build.py").read_text(encoding="utf-8").split("def main")[1], str(face))

src = (ROOT / "src").rglob("*.py")
video = [p.name for p in src if any(w in p.read_text(encoding="utf-8-sig") for w in
         ("VideoCapture", "VideoWriter", "pillow_heif.encode", 'format="HEIF"'))]
check("the app itself uses neither video nor HEIC writing", not video, str(video))
sys.exit(FAILED)
