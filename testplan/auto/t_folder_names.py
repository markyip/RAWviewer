#!/usr/bin/env python3
"""Photos in folders named in other alphabets can be edited and saved, faces are found
when the user name is in another alphabet, and Adjust does not go round a folder forever when none of its photos can be opened."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))
tmp = tempfile.mkdtemp(prefix="rv names ")
os.environ["HOME"] = os.environ["USERPROFILE"] = tmp
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image

from common_image_loader import cv2_imread, cv2_imwrite
from unified_image_processor import UnifiedImageProcessor

failures = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'' if ok else f'  {detail}'}")
    if not ok:
        failures.append(label)


y, x = np.mgrid[0:120, 0:200]
picture = np.stack([x, y * 2, (x + y) // 2], -1).astype(np.uint8)
deep = picture.astype(np.uint16) * 257 + 3
turned = Image.Exif()
turned[0x0112] = 6

results = {}
for folder in ("plain", "照片", "Фото é", "写真 😀"):
    where = os.path.join(tmp, folder)
    os.makedirs(where)
    jpg, tif = os.path.join(where, "a.jpg"), os.path.join(where, "b.tif")
    Image.fromarray(picture).save(jpg, quality=95, exif=turned)
    check(f"{folder}: a 16-bit TIFF is saved", cv2_imwrite(tif, deep[..., ::-1]) and os.path.getsize(tif) > 0)
    proc = UnifiedImageProcessor()
    results[folder] = [
        cv2_imread(tif, cv2.IMREAD_UNCHANGED),
        cv2_imread(jpg, cv2.IMREAD_COLOR),
        proc.decode_raw_edit_base(jpg),
        proc.decode_raw_edit_base(tif),
    ]
    same = [a is not None and np.array_equal(a, b) for a, b in zip(results[folder], results["plain"])]
    check(f"{folder}: photos open for editing, the same as anywhere else", all(same), same)
check("the TIFF keeps its 16 bits", np.array_equal(results["照片"][0][..., ::-1], deep))
check("the JPEG is turned upright", results["照片"][2].shape[:2] == (200, 120), results["照片"][2].shape)
broken = os.path.join(tmp, "照片", "broken.jpg")
open(broken, "wb").write(b"not a picture")
empty = os.path.join(tmp, "照片", "empty.jpg")
open(empty, "wb").close()
check("unreadable, empty and missing files give None", all(cv2_imread(p, cv2.IMREAD_COLOR) is None for p in (broken, empty, broken + "x")))

# --- Face models under a user name in another alphabet --------------------------
# OpenCV on Windows cannot open such a path, so it must never be given one.
import shutil
import types

import face_analysis
import people_clustering as people
import semantic_search as search
from common_image_loader import cv2_cascade


def field(number, value):
    """One protobuf field: a number, or anything with a length."""
    if isinstance(value, int):
        return bytes([number << 3, value])
    value = value.encode() if isinstance(value, str) else value
    return bytes([number << 3 | 2, len(value)]) + value


def tiny_model():
    """The smallest ONNX file: one picture in, the same picture out."""
    shape = b"".join(field(1, field(1, n)) for n in (1, 3, 32, 32))
    value = lambda name: field(1, name) + field(2, field(1, field(1, 1) + field(2, shape)))
    node = field(1, "x") + field(2, "y") + field(4, "Identity")
    graph = field(1, node) + field(2, "g") + field(11, value("x")) + field(12, value("y"))
    return field(1, 8) + field(7, graph) + field(8, field(2, 13))


home = os.path.join(tmp, "使用者")
os.makedirs(home)
model = os.path.join(home, "model.onnx")
open(model, "wb").write(tiny_model())
xml = os.path.join(home, "haar.xml")
bundled = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
shutil.copyfile(bundled, xml)

opened = []
real = {name: getattr(cv2, name) for name in ("FaceDetectorYN", "FaceRecognizerSF", "CascadeClassifier")}


def like_windows(name):
    def create(*args, **kwargs):
        paths = [a for a in (*args, *kwargs.values()) if isinstance(a, str) and a != "onnx"]
        opened.append((name, paths))
        if paths:
            raise cv2.error(f"cannot open {paths}")
        return getattr(real[name], "create", real[name])(*args, **kwargs)

    return create


cv2.FaceDetectorYN = types.SimpleNamespace(create=like_windows("FaceDetectorYN"))
cv2.FaceRecognizerSF = types.SimpleNamespace(create=like_windows("FaceRecognizerSF"))
cv2.CascadeClassifier = like_windows("CascadeClassifier")
search._yunet_model_path = lambda: model
people._sface_model_path = lambda: model
people._detect_faces_vision_macos = lambda rgb: None
size, os.path.getsize = os.path.getsize, lambda p: 1 << 20 if p == model else size(p)
face = np.full((160, 160, 3), 128, np.uint8)


def loads(name, run):
    """``run`` gets as far as a working ``name``. The tiny model finds no faces, so
    what happens after loading does not matter."""
    del opened[:]
    try:
        run()
    except Exception:
        pass
    return any(n == name for n, _ in opened) and not any(paths for _, paths in opened)


check("search loads its face finder", loads("FaceDetectorYN", lambda: search._yunet_detect_faces_bgr(face)) and search._YUNET_SINGLETON is not None, opened)
check("people grouping loads its face finder", loads("FaceDetectorYN", lambda: people.detect_faces_in_rgb(face)), opened)
check("face masks load their face finder", loads("FaceDetectorYN", lambda: face_analysis._detect_with_opencv_fallback(face)), opened)
check("face recognition loads", loads("FaceRecognizerSF", people._get_sface_recognizer) and people._SFACE_REC is not None, opened)
people._HAAR_CASCADE = None
check("the backup face finder loads", loads("CascadeClassifier", people._get_haar_cascade) and people._HAAR_CASCADE is not None, opened)
os.path.getsize = size
for name, value in real.items():
    setattr(cv2, name, value)

rng = np.random.default_rng(3)
grey = cv2.GaussianBlur(rng.integers(0, 255, (400, 600), np.uint8), (0, 0), 6)
grey = cv2.equalizeHist(grey)
ours, theirs = (sorted(c.detectMultiScale(grey, scaleFactor=1.05, minNeighbors=0).tolist()) for c in (cv2_cascade(xml), cv2.CascadeClassifier(bundled)))
check("and finds the same as when OpenCV opens it", len(theirs) > 0 and ours == theirs, (len(ours), len(theirs)))

# --- Adjust on photos that cannot be opened -----------------------------------
import main as mainmod


def walk(files, bad, limit=50):
    """Open Adjust on the first file. Returns the files tried, and whether Adjust stayed open."""
    v = type("Viewer", (), {})()
    v.image_files, v.current_file_path = files, files[0]
    v.open, tried = True, []
    v._refresh_camera_profile_banner = lambda *a: None
    v._adjust_panel_active = lambda: v.open
    v._close_adjust_panel_from_ui = lambda: setattr(v, "open", False)
    v._set_edit_loading_overlay = lambda norm: None

    def following():
        v.current_file_path = files[(files.index(v.current_file_path) + 1) % len(files)]
        v.moved = True

    v.navigate_to_next_image = following
    while len(tried) < limit:
        v.moved = False
        tried.append(v.current_file_path)
        if v.current_file_path not in bad:
            break
        mainmod.RAWImageViewer._on_adjust_edit_base_ready(v, v.current_file_path, None, False, "")
        if not v.moved:
            break
    return tried, v.open


names = [os.path.join(tmp, f"{n}.jpg") for n in "abc"]
tried, still_open = walk(names, names)
check("each photo is tried, then Adjust closes", tried == names + names[:1] and not still_open, (len(tried), still_open))
tried, still_open = walk(names, names[:2])
check("a broken photo is still skipped for a good one", tried == names and still_open, (tried, still_open))
tried, still_open = walk(names[:1], names[:1])
check("a single broken photo stays put", len(tried) == 1, tried)

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
