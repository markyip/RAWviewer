#!/usr/bin/env python3
"""Photos in folders named in other alphabets can be edited and saved, and Adjust does
not go round a folder forever when none of its photos can be opened."""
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
