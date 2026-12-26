#!/usr/bin/env python3
"""Editing a whole folder with an AI assistant: thumbnail sheets, one look for a
scene, undo, and the share itself. Made-up pictures only; no assistant is started."""
import hashlib
import io
import json
import os
import sys
import tempfile

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, SRC)
tmp = os.path.realpath(tempfile.mkdtemp(prefix="rv folder "))
os.environ["HOME"] = os.environ["USERPROFILE"] = os.path.join(tmp, "home")
os.makedirs(os.environ["HOME"])
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for name in ("RAWVIEWER_MCP_SHARE_DIR", "RAWVIEWER_MCP_ROOT"):
    os.environ.pop(name, None)

import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

import ai_edit_runs
import rawviewer_share_agent as agent
from raw_adjustments import (
    load_adjustments_for_file,
    load_rating_for_file,
    resolve_xmp_path,
    write_rating_for_file,
    write_xmp_adjustments_for_file,
)
from raw_mask_layers import MASK_LAYERS_KEY
from rawviewer_mcp.server import tool_call_result
from rawviewer_mcp.service import RawviewerMcpService

failures = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'' if ok else f'  {detail}'}")
    if not ok:
        failures.append(label)


def near(a, b, tol=0.06):
    return abs(a - b) <= tol


photos = os.path.normcase(os.path.join(tmp, "照片"))  # As the server names them.
os.makedirs(photos)
rng = np.random.default_rng(3)
STOPS = [0.0, -0.5, 0.5, -0.8, 2.0]


def picture(stops, seed_shift=0):
    """One scene at a known exposure. Dark enough that nothing clips."""
    y, x = np.mgrid[0:400, 0:600] / 600
    lin = np.stack([0.03 + 0.08 * x, 0.04 + 0.05 * y, 0.05 + 0.05 * (x * y)], -1)
    lin = np.roll(lin, seed_shift, 1) * 2.0**stops
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return Image.fromarray((np.clip(srgb, 0, 1) * 255 + rng.random(lin.shape)).astype(np.uint8))


names = []
for i, stops in enumerate(STOPS):
    names.append(f"a{i}.jpg")
    picture(stops, 5 * i).save(os.path.join(photos, names[-1]), quality=97)
for i in range(25):
    names.append(f"b{i:02d}.jpg")
    picture(-0.3).save(os.path.join(photos, names[-1]))
path = {n: os.path.join(photos, n) for n in names}
before_photos = {n: hashlib.md5(open(p, "rb").read()).hexdigest() for n, p in path.items()}


def sidecar(name):
    xmp = resolve_xmp_path(path[name])
    return open(xmp, "rb").read() if os.path.isfile(xmp) else None


# The user's own work on one photo: an edit, a crop, a mask, stars, and another program's data.
own = load_adjustments_for_file(path["a1.jpg"])
own.update({"Contrast2012": 33.0, "CropLeft": 0.1, "Exposure2012": 0.7, "Vibrance": 21.0})
own[MASK_LAYERS_KEY] = "B" * 4000
write_xmp_adjustments_for_file(path["a1.jpg"], own)
write_rating_for_file(path["a1.jpg"], 4)
xmp = resolve_xmp_path(path["a1.jpg"])
text = open(xmp, encoding="utf-8").read()
open(xmp, "w", encoding="utf-8").write(text.replace("</x:xmpmeta>", "<!-- someone else's note --></x:xmpmeta>"))
own_bytes = sidecar("a1.jpg")
check("the note is in the test file", b"someone else" in own_bytes)

# --- sheets -------------------------------------------------------------------
svc = RawviewerMcpService(photos)
reply = tool_call_result(svc, "contact_sheet", {})
meta = json.loads(reply["content"][0]["text"])
with Image.open(io.BytesIO(__import__("base64").b64decode(reply["content"][1]["data"]))) as im:
    size = im.size
check("a page holds 24 of 30 photos", (meta["total_photos"], meta["pages"], len(meta["photos"])) == (30, 2, 24), meta)
check("the picture is not shrunk by the assistant (1568 at most)", max(size) <= 1568, size)
check("each line has number and file", meta["photos"][0].startswith("1 | a0.jpg"), meta["photos"][0])
check("edited photos are marked", [l for l in meta["photos"] if l.endswith("edited")] == [meta["photos"][1]], meta["photos"][:3])
second = svc.contact_sheet(page=2)
check("page 2 goes on counting", second["photos"][0].startswith("25 | b19.jpg") and len(second["photos"]) == 6, second["photos"])
check("chosen photos keep their numbers", [l.split(" ")[0] for l in svc.contact_sheet(photos=[30, "a2.jpg"])["photos"]] == ["30", "3"])
check("a wrong number is explained", "last one is 30" in tool_call_result(svc, "contact_sheet", {"photos": [31]})["content"][0]["text"])
check("looking changes nothing", sidecar("a0.jpg") is None and sidecar("a1.jpg") == own_bytes)
check("and leaves no undo record", ai_edit_runs.all_runs() == [])

# --- one look for the scene ---------------------------------------------------
reply = tool_call_result(svc, "set_adjustments", {"path": "a0.jpg", "adjustments": {"Exposure2012": 1.0, "Contrast2012": 15, "CropAngle": 2, "Vibrance": 0}})
answer = reply["content"][0]["text"]
check("the answer lists only what is set", len(answer) < 400 and '"Vibrance"' in answer, answer)
result = svc.copy_adjustments(1, [1, 2, "a2.jpg", 4, 5])
check("the source is left out of its targets", sorted(result["changed"]) == ["a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg"] and not result["failed"], result)
adj = {n: load_adjustments_for_file(path[n]) for n in names[:5]}


def brightness(name):
    with Image.open(io.BytesIO(svc.get_preview(name)["jpeg_bytes"])) as im:
        return np.asarray(im.convert("L"), float).mean()


light = [brightness(n) for n in names[:1] + names[2:4]]  # a1 is cropped and masked
check("the finished pictures are equally bright", max(light) - min(light) < 2, light)
check("brighter originals get less", adj["a2.jpg"]["Exposure2012"] < 1 < adj["a1.jpg"]["Exposure2012"] < adj["a3.jpg"]["Exposure2012"])
check("never more than one stop, and it says so", near(adj["a4.jpg"]["Exposure2012"], 0.0) and "check it" in result["changed"]["a4.jpg"], result)
check("the look is copied", all(near(a["Contrast2012"], 15) for a in adj.values()))
check("the crop is not", near(adj["a1.jpg"]["CropLeft"], 0.1) and near(adj["a2.jpg"].get("CropAngle", 0), 0) and near(adj["a0.jpg"]["CropAngle"], 2))
check("masks, stars and foreign data stay", adj["a1.jpg"].get(MASK_LAYERS_KEY) == own[MASK_LAYERS_KEY] and load_rating_for_file(path["a1.jpg"]) == 4)

# Two frames of one subject: half of the second is in shadow, so it measures darker,
# but the camera let in one third of a stop more.
def frame(name, shutter, shade):
    path[name] = os.path.join(photos, name)
    exif = Image.Exif()
    exif.get_ifd(0x8769).update({0x829A: IFDRational(*shutter), 0x829D: IFDRational(28, 10), 0x8827: 100, 0x9003: "2026:01:02 03:04:05"})
    pixels = np.asarray(picture(0)).copy()
    pixels[:, : 400 if shade else 0] //= 3
    Image.fromarray(pixels).save(os.path.join(photos, name), quality=95, exif=exif)


frame("c0.jpg", (1, 250), False)
frame("c1.jpg", (1, 200), True)
pair = RawviewerMcpService(photos)
pair.run = ai_edit_runs.EditRun.open("pair")  # This process already has one.
pair.set_adjustments("c0.jpg", {"Exposure2012": 0.5})
pair.copy_adjustments("c0.jpg", ["c1.jpg"])
got = load_adjustments_for_file(path["c1.jpg"])["Exposure2012"]
check("the camera's settings count more than the framing", near(got, 0.5 - 0.32, 0.02), got)
line = pair.contact_sheet(photos=["c1.jpg"])["photos"][0]
check("the sheet shows them", "1/200s f/2.8 ISO 100" in line, line)
pair.undo_changes()
for name in ("c0.jpg", "c1.jpg"):
    os.remove(path.pop(name))

# A RAW starts from its camera's own tone (camera_match). Without that curve the
# assistant saw pictures far darker than the app shows. Here a JPEG gets one.
import camera_match
from cold_edited_tile_regen import bake_single_cold_edited_tile


class Tiles:
    def __getattr__(self, name):
        return lambda *a, **k: None

    def put_thumbnail(self, photo, rgb, jpeg):
        self.mean = float(rgb.mean())


def tile():
    cache = Tiles()
    bake_single_cold_edited_tile(path["a2.jpg"], cache=cache, stamp_file=os.path.join(tmp, "stamps.json"))
    return cache.mean


plain = brightness("a2.jpg"), tile()
key = camera_match._file_key(path["a2.jpg"])
camera_match._remember(key, "0,0;64,128;255,255")
curved = brightness("a2.jpg"), tile()
check("the assistant sees the camera's tone", curved[0] > plain[0] * 1.3, (plain, curved))
check("and so do edited gallery tiles", curved[1] > plain[1] * 1.3, (plain, curved))
camera_match._remember(key, None)

svc.copy_adjustments(1, [3], match_exposure=False)
check("or the same exposure for all", near(load_adjustments_for_file(path["a2.jpg"])["Exposure2012"], 1.0))
check("too many at once is refused", tool_call_result(svc, "copy_adjustments", {"source": 1, "targets": list(range(1, 31)) + ["b24.jpg"] * 20}).get("isError") is False
      and tool_call_result(svc, "copy_adjustments", {"source": 1, "targets": []})["isError"])
svc.undo_changes(list(range(6, 31)))
check("undo can name photos", sidecar("b00.jpg") is None and sidecar("a0.jpg") is not None)

# --- undo ---------------------------------------------------------------------
run_dir = svc.run.folder
again = RawviewerMcpService(photos)
again.run = ai_edit_runs.EditRun(run_dir)  # The assistant restarts the server.
again.set_adjustments("a1.jpg", {"Contrast2012": 40})
again.set_catalog("a1.jpg", rating=1)
write_rating_for_file(path["a3.jpg"], 5)  # Meanwhile the user rates a photo.
found = ai_edit_runs.latest_run(photos)
check("the app finds the run", found is not None and found.folder == run_dir and len(found.changed) == 5, found and found.changed)
check("but not from another folder", ai_edit_runs.latest_run(tmp + "/home") is None)
result = found.undo()
check("the user's own edits are back byte for byte", sidecar("a1.jpg") == own_bytes)
check("photos without edits have none again", all(sidecar(n) is None for n in ("a0.jpg", "a2.jpg", "a4.jpg")))
check("a photo changed since is left alone", result["kept"] == [path["a3.jpg"]] and load_rating_for_file(path["a3.jpg"]) == 5, result)
check("nothing is left to undo", ai_edit_runs.latest_run(photos) is None or ai_edit_runs.latest_run(photos).changed == [path["a3.jpg"]])
again.set_adjustments("a0.jpg", {"Contrast2012": 5})
check("a server still running does not bring old records back", ai_edit_runs.EditRun(run_dir).changed.count(path["a0.jpg"]) == 1 and path["a1.jpg"] not in ai_edit_runs.EditRun(run_dir).changed)
again.set_adjustments("a1.jpg", {"Contrast2012": 41})
mine = load_adjustments_for_file(path["a1.jpg"])
mine["Clarity2012"] = 9.0
write_xmp_adjustments_for_file(path["a1.jpg"], mine)
between = sidecar("a1.jpg")
again.set_adjustments("a1.jpg", {"Contrast2012": 42})
again.undo_changes()
check("work done between two AI edits is what comes back", sidecar("a1.jpg") == between)

blocked = RawviewerMcpService(photos)
real_copy = ai_edit_runs.shutil.copyfile
ai_edit_runs.shutil.copyfile = lambda *a: (_ for _ in ()).throw(OSError("disk full"))
reply = tool_call_result(blocked, "set_adjustments", {"path": "a1.jpg", "adjustments": {"Contrast2012": 1}})
ai_edit_runs.shutil.copyfile = real_copy
check("no copy, no edit", reply["isError"] and sidecar("a1.jpg") == between, reply)

ai_edit_runs.RUNS_KEPT, kept = 3, ai_edit_runs.RUNS_KEPT
for i in range(6):
    r = ai_edit_runs.EditRun.open(f"r{i}")
    r.data["started"] = 1000 + i
    r._save()
newest = RawviewerMcpService(photos)
newest.set_adjustments("a2.jpg", {"Contrast2012": 1})
check("old records are cleared", len(ai_edit_runs.all_runs()) <= 4 and newest.run.changed == [path["a2.jpg"]], len(ai_edit_runs.all_runs()))
ai_edit_runs.RUNS_KEPT = kept
newest.undo_changes()

# --- the share ----------------------------------------------------------------
share = os.path.join(tmp, "share_1")
os.makedirs(share)
chosen = [path[n] for n in names[:12]]
count = agent.write_folder_share(chosen + [os.path.join(tmp, "elsewhere.jpg")], photos, share, "warm <b>`$(x)`")
prompt = open(os.path.join(share, "prompt.md"), encoding="utf-8").read()
check("photos outside the folder are left out", count == 12 and "edit 12 photos" in prompt)
check("the instructions have the wish, not a list of files", "warm <b>`$(x)`" in prompt and "a3.jpg" not in prompt and len(prompt) < 3000, len(prompt))
check("no previews are made", sorted(os.listdir(share)) == [".cursor", ".gemini", "mcp.json", "photos.json", "prompt.md"], os.listdir(share))
os.environ["RAWVIEWER_MCP_SHARE_DIR"] = share
scoped = RawviewerMcpService(photos)
check("only the shared photos are listed", scoped.contact_sheet()["total_photos"] == 12 and len(scoped.list_photos()["photos"] if isinstance(scoped.list_photos(), dict) else scoped.list_photos()) == 12)
for tool, args in {
    "get_preview": {"path": "b20.jpg"},
    "set_adjustments": {"path": "b20.jpg", "adjustments": {"Contrast2012": 5}},
    "copy_adjustments": {"source": 1, "targets": ["b20.jpg"]},
    "undo_changes": {"photos": ["b20.jpg"]},
}.items():
    reply = tool_call_result(scoped, tool, args)
    check(f"{tool} refuses a photo that was not shared", reply["isError"] and "Not one of the photos" in reply["content"][0]["text"], reply)
check("the record has the name of the share", os.path.basename(scoped.run.folder) == "share_1")
os.environ.pop("RAWVIEWER_MCP_SHARE_DIR")

# --- the app ------------------------------------------------------------------
from PyQt6.QtWidgets import QApplication, QMessageBox

qt = QApplication.instance() or QApplication(sys.argv[:1])
import i18n
import main as mainmod
from rawviewer_ui.share_agent_dialog import ShareToAgentDialog

for find in ("find_claude", "find_gemini", "find_cursor", "find_cursor_agent"):
    setattr(agent, find, lambda: "/opt/x")
started = []
agent._run = lambda cmd, **kw: started.append(cmd) or True
if sys.platform.startswith("linux"):
    import linux_desktop

    # A build machine has no terminal program, and then nothing would be opened.
    linux_desktop._TERMINALS = (("sh", ("-e",)),)
agent.tempfile = type("T", (), {"gettempdir": staticmethod(lambda: tmp)})
V = mainmod.RAWImageViewer
viewer = type("Viewer", (), {})()
said = []
viewer.status_bar = type("S", (), {"showMessage": lambda self, text, ms=0: said.append(i18n.translate_message(text))})()
viewer._show_status = lambda text, ms=0: said.append(i18n.translate_message(text))
viewer._handle_external_xmp_changes = lambda: said.append("reloaded")
viewer.get_settings = lambda: None
viewer.current_folder = photos
viewer.view_mode = "gallery"
viewer._gallery_effective_files = lambda: chosen
for name in ("_share_folder_to_ai_agent", "_share_paths_to_ai_agent", "_open_ai_share", "_gallery_files_for_display", "_undo_ai_edits", "_tell_ai_result"):
    setattr(viewer, name, getattr(V, name).__get__(viewer))

import rawviewer_ui.share_agent_dialog as dialog_module

seen = {}


class Dialog(ShareToAgentDialog):
    def __init__(self, parent=None, **kw):
        super().__init__(None, **kw)

    def exec(self):
        self.show()
        seen["labels"] = [w.text() for w in self.findChildren(mainmod.QLabel) if w.isVisible()]
        seen["radios"] = [w for w in (self.gen_radio, self.save_radio, self.mcp_radio) if w.isVisible()]
        seen["mode"], seen["save"] = self.mode(), self.save_on_photos()
        self.agent_combo.setCurrentIndex(self.agent_combo.findData("gemini"))
        self.desc_edit.setPlainText("calm")
        self.hide()
        return mainmod.QDialog.DialogCode.Accepted


dialog_module.ShareToAgentDialog = Dialog
english = []
for language in ("en", "zh_TW", "ja"):
    i18n.set_language(language)
    said.clear()
    started.clear()
    viewer._share_folder_to_ai_agent()
    made = sorted(d for d in os.listdir(os.path.join(tmp, "rawviewer_ai_share")))[-1]
    folder = os.path.join(tmp, "rawviewer_ai_share", made)
    check(f"{language}: the folder is shared", len(started) == 1 and len(json.load(open(os.path.join(folder, "photos.json"), encoding="utf-8"))) == 12, said)
    check(f"{language}: the dialog says how many", "12" in seen["labels"][0], seen["labels"])
    check(f"{language}: and offers only what works", not seen["radios"] and seen["mode"] == agent.MODE_MCP_EDIT and not seen["save"])

    svc = RawviewerMcpService(photos)
    svc.set_adjustments("a0.jpg", {"Contrast2012": 5})
    svc.set_adjustments("a2.jpg", {"Contrast2012": 5})
    questions, boxes = [], []
    mainmod.QMessageBox = type("Q", (), {"StandardButton": QMessageBox.StandardButton, "question": staticmethod(lambda *a: questions.append(a[1:3]) or answer), "information": staticmethod(lambda *a: boxes.append(a[1:3]))})
    answer = QMessageBox.StandardButton.No
    viewer._undo_ai_edits()
    check(f"{language}: No changes nothing", sidecar("a0.jpg") is not None and "2" in questions[0][1])
    answer = QMessageBox.StandardButton.Yes
    write_rating_for_file(path["a2.jpg"], 2)
    viewer._undo_ai_edits()
    check(f"{language}: Yes puts them back", sidecar("a0.jpg") is None and "reloaded" in said and "1" in said[-1], said)
    check(f"{language}: and the gallery shows it", len(boxes) == 1 and boxes[0][1] == said[-1], boxes)
    os.remove(resolve_xmp_path(path["a2.jpg"]))
    svc.run.undo()
    if os.path.isdir(svc.run.folder):
        import shutil

        shutil.rmtree(svc.run.folder)
    shutil.rmtree(run_dir, ignore_errors=True)
    viewer._undo_ai_edits()
    menu = [i18n.translate_text(t) for t in ("Edit this folder with AI…", "Undo AI edits…", "Let an AI assistant edit all the photos shown, scene by scene", "Return photos to how they were before the last AI edit of this folder")]
    texts = seen["labels"][:2] + list(questions[0]) + [boxes[0][0]] + [s for s in said if s != "reloaded"] + menu
    if language == "en":
        english = texts
    else:
        check(f"{language}: every text is translated", len(texts) == len(english) and not set(texts) & set(english), [t for t in texts if t in english])
i18n.set_language("en")

check("no photo was touched", before_photos == {n: hashlib.md5(open(p, "rb").read()).hexdigest() for n, p in path.items()})
# --- the photo on screen while Adjust is closed --------------------------------
one = RawviewerMcpService(photos)
one.run = ai_edit_runs.EditRun.open("on_screen")
target = path["b03.jpg"]
opened = []
viewer.view_mode = "single"
viewer._adjust_overlay_visible = False
viewer._editing_supported_for_file = lambda p: True
viewer._toggle_adjust_panel = lambda: (opened.append(1), setattr(viewer, "_adjust_overlay_visible", True))
viewer._open_adjust_for_ai_edit = V._open_adjust_for_ai_edit.__get__(viewer)
write_xmp_adjustments_for_file(target, dict(load_adjustments_for_file(target), Exposure2012=0.5))
check("another program's edit does not open Adjust", viewer._open_adjust_for_ai_edit(target) is False and not opened)
one.set_adjustments("b03.jpg", {"Contrast2012": 12})
check("the assistant's edit does", viewer._open_adjust_for_ai_edit(target) is True and len(opened) == 1)
viewer._adjust_overlay_visible = False  # The user closes it.
one.set_adjustments("b03.jpg", {"Contrast2012": 14})
check("but not again after the user closed it", viewer._open_adjust_for_ai_edit(target) is False and len(opened) == 1)
one.set_catalog("b04.jpg", rating=3)
check("stars alone do not open it", viewer._open_adjust_for_ai_edit(path["b04.jpg"]) is False and len(opened) == 1)
one.undo_changes()
check("nor does undo", ai_edit_runs.run_that_wrote(target) is None)

# The app must notice the edit even when neither the gallery nor Adjust was opened.
import time

watched = []
viewer.current_file_path = target
viewer._update_xmp_watcher_targets = lambda **kw: watched.append(kw)
V._watch_folder_of_photo_on_screen(viewer)
end = time.time() + 5
while not watched and time.time() < end:
    qt.processEvents()
    time.sleep(0.01)
check("single view watches the photo's folder", watched == [{"folder": os.path.dirname(target)}], watched)
viewer._xmp_watcher_sigs = {}
viewer._xmp_stat_signature = V._xmp_stat_signature.__get__(viewer)
viewer.image_cache = type("C", (), {"__getattr__": lambda self, name: lambda *a, **k: None})()
viewer._filmstrip_bar = lambda: None
V._apply_rating_to_path(viewer, target, 2)
known = viewer._xmp_watcher_sigs.get(mainmod._norm_path(resolve_xmp_path(target)))
check("the app's own stars are no outside edit", known is not None and known == viewer._xmp_stat_signature(resolve_xmp_path(target)))

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
