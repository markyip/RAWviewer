#!/usr/bin/env python3
"""Saved edits survive what goes on around them: a star on a calibrated photo, the AI
server saving at the same moment, a file that is only half there, two quick saves."""
import os
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import MagicMock

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if len(sys.argv) > 1:  # the other program in the test of simultaneous saves
    import raw_adjustments as ra

    folder, count, start = sys.argv[1], int(sys.argv[2]), os.path.join(sys.argv[1], "go")
    print("ready", flush=True)
    while not os.path.exists(start):
        time.sleep(0.001)
    begin = os.path.getmtime(start) + 0.3
    for i in range(count):
        while time.time() < begin + i * 0.03:
            pass
        ra.write_xmp_adjustments(os.path.join(folder, f"p{i}.jpg.xmp"), {"Exposure2012": 1.0})
    sys.exit(0)

tmp = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = tmp

import ai_edit_runs
import color_calibration
import raw_adjustments as ra
import raw_versions
from share_payload import has_active_xmp_edits

failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


def photo(name):
    path = os.path.join(tmp, name)
    open(path, "wb").close()
    return path


load, save = ra.load_adjustments_for_file, ra.write_xmp_adjustments_for_file

# --- A calibrated camera's colours are not lost to a star -----------------------
real = color_calibration.camera_identity_for_file, color_calibration.get_camera_profile
color_calibration.camera_identity_for_file = lambda path: ("Maker", "Model", 100)
color_calibration.get_camera_profile = lambda *a, **k: {"tint_shift": 6.0, "hsl_sat": {"Red": 12.0}}
ra._warn_if_profile_decode_stale = lambda *a: None


def calibrated(path):
    adj = load(path)
    return adj["Tint"] == 6.0 and adj["SaturationAdjustmentRed"] == 12.0


p = photo("star.jpg")
check("a photo without edits has the calibration", calibrated(p))
marks = {
    "a star": lambda q: ra.write_rating_for_file(q, 3),
    "a colour label": lambda q: ra.write_label_for_file(q, "Red"),
    "a keyword": lambda q: ra.write_keywords_for_file(q, ["sea"]),
    "a saved version": lambda q: raw_versions.save_versions(q, [raw_versions.make_version("one", load(q))]),
}
for name, mark in marks.items():
    q = photo(name.replace(" ", "_") + ".jpg")
    mark(q)
    check(f"{name} keeps it", os.path.isfile(ra.resolve_xmp_path(q)) and calibrated(q))
    check(f"{name} is not an edit to share", not has_active_xmp_edits(q))
save(p, {**load(p), "Tint": 2.0, "SaturationAdjustmentRed": 0.0, "Exposure2012": 0.5})
adj = load(p)
check("an edited photo keeps its own settings", (adj["Tint"], adj["SaturationAdjustmentRed"], adj["Exposure2012"]) == (2.0, 0.0, 0.5))
save(p, {**ra.DEFAULT_ADJUSTMENTS, "Contrast2012": 5.0})
check("also where they are the calibration's", load(p)["Tint"] == 0.0)
color_calibration.camera_identity_for_file, color_calibration.get_camera_profile = real

# --- Two programs saving the same photo at the same moment ----------------------
COUNT = 60
other = subprocess.Popen([sys.executable, "-s", os.path.abspath(__file__), tmp, str(COUNT)], stdout=subprocess.PIPE, text=True)
other.stdout.readline()
start = os.path.join(tmp, "go")
open(start, "w").close()
begin = os.path.getmtime(start) + 0.3
for i in range(COUNT):
    while time.time() < begin + i * 0.03:
        pass
    ra.write_xmp_rating(os.path.join(tmp, f"p{i}.jpg.xmp"), 4)
other.wait(30)
lost = [
    i
    for i in range(COUNT)
    if ra.parse_xmp_rating(os.path.join(tmp, f"p{i}.jpg.xmp")) != 4
    or ra.parse_xmp_adjustments(os.path.join(tmp, f"p{i}.jpg.xmp")).get("Exposure2012") != 1.0
]
check("both the star and the edit are kept every time", not lost, lost)

hold = subprocess.Popen(
    [sys.executable, "-s", "-c", "import sys,time\nsys.path.insert(0,sys.argv[1])\nimport raw_adjustments as r\nr._xmp_write_lock(sys.argv[2]).__enter__()\nprint('held',flush=True)\ntime.sleep(60)", SRC, p + ".xmp"],
    stdout=subprocess.PIPE,
    text=True,
)
hold.stdout.readline()
threading.Timer(0.3, hold.kill).start()
t = time.monotonic()
ra.write_rating_for_file(p, 5)
took = time.monotonic() - t
hold.wait()
check("a save waits for the other program, not for one that has ended", 0.1 < took < 3 and ra.load_rating_for_file(p) == 5, took)

run = ai_edit_runs.EditRun.open("test")
q = photo("ai.jpg")
star = threading.Thread(target=ra.write_rating_for_file, args=(q, 2))
with run.writing(q):
    save(q, {"Exposure2012": 1.0})
    star.start()
    time.sleep(0.05)
star.join()
check("a star given during an AI edit is not taken for the assistant's", run.undo()["kept"] == [q] and ra.load_rating_for_file(q) == 2)

# --- A sidecar that is only half there ------------------------------------------
q = photo("half.jpg")
x = ra.resolve_xmp_path(q)
save(q, {"Exposure2012": 1.2, "Contrast2012": 30.0})
x = ra.resolve_xmp_path(q)
whole = open(x, "rb").read()


def put(data):
    with open(x, "wb") as fh:
        fh.write(data)


put(whole[: len(whole) // 2])
threading.Timer(0.04, put, [whole]).start()
check("loading waits for the rest", load(q)["Exposure2012"] == 1.2)
put(whole[: len(whole) // 2])
check("a damaged one is known as such", ra.sidecar_unreadable(q) and load(q)["Exposure2012"] == 0.0)
t = time.monotonic()
for _ in range(5):
    load(q)
check("and is waited for once only", time.monotonic() - t < 0.1, time.monotonic() - t)

import main as mainmod

V = mainmod.RAWImageViewer
calls = []


class Viewer:
    current_file_path = q
    status_bar = MagicMock()
    _adjust_export_in_progress = False
    _adjust_unread_norm = mainmod._norm_path(q)
    _reload_edit_that_was_unreadable = getattr(V, "_reload_edit_that_was_unreadable", lambda *a: False)

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_dodge_burn_mask", "_spot_heal_mask", "_mask_layer_stack"):
            raise AttributeError(name)
        return lambda *a, **k: calls.append(name)

    _adjustments_match = staticmethod(V._adjustments_match)


put(whole)
V._on_adjust_panel_editing_finished(Viewer(), {**ra.DEFAULT_ADJUSTMENTS, "Vibrance": 10.0})
check("a slider moved over a missed edit does not replace it", open(x, "rb").read() == whole)
check("the edit is loaded instead", "_reload_externally_edited_photo" in calls, calls)
del calls[:]
V._on_adjust_panel_export_requested(Viewer(), "jpeg", dict(ra.DEFAULT_ADJUSTMENTS))
check("nor is it exported without the edit", calls == ["_reload_externally_edited_photo", "_show_status"], calls)
viewer = Viewer()
viewer._adjust_unread_norm = None
V._on_adjust_panel_editing_finished(viewer, {**load(q), "Vibrance": 10.0})
adj = load(q)
check("after that it saves as usual", (adj["Vibrance"], adj["Exposure2012"], adj["Contrast2012"]) == (10.0, 1.2, 30.0))

# --- Two saves within one step of a memory card's clock --------------------------
q = photo("card.jpg")
stamp = (1_700_000_000, 1_700_000_000)
replace = os.replace


def replace_on_card(src, dst):
    """FAT32: times in steps of two seconds, and no lasting file number."""
    replace(src, dst)
    os.utime(dst, stamp)


real_stat = os.stat


def stat_on_card(path, *a, **k):
    st = real_stat(path, *a, **k)
    if not str(path).endswith("card.jpg.xmp"):
        return st
    return type("Stat", (), {n: getattr(st, n) for n in dir(st) if n.startswith("st_")} | {"st_ino": 0})()


os.replace, os.stat = replace_on_card, stat_on_card
try:
    got = []
    for value in (0.5, 0.6, 0.5, 0.7):
        save(q, {"Exposure2012": value})
        got.append(load(q)["Exposure2012"])
    check("each save is what is read back", got == [0.5, 0.6, 0.5, 0.7], got)
    run = ai_edit_runs.EditRun.open("card")
    with run.writing(q):
        save(q, {"Exposure2012": 0.9})
    load(q)
    run.undo()
    check("also after an AI edit is undone", load(q)["Exposure2012"] == 0.7, load(q)["Exposure2012"])
finally:
    os.replace, os.stat = replace, real_stat

print(f"{failures} failure(s)")
sys.stdout.flush()
os._exit(1 if failures else 0)
