#!/usr/bin/env python3
"""While one photo is edited the next RAW is decoded, so it opens at once: which photo
that is, when it is not done, and that the photo itself is no different for it."""
import inspect
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
tmp = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["USERPROFILE"] = tmp

import numpy as np

import main as mainmod
import raw_adjustments as ra
import unified_image_processor as uip

mainmod._lazy_import_heavy_modules()
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


def photo(name):
    path = os.path.join(tmp, name)
    with open(path, "wb") as fh:
        fh.write(b"x")
    return path


names = ["a.nef", "b.nef", "anim.gif", "c.cr3", "d.jpg"]
files = [photo(n) for n in names]
decoded = []


def decode(self, path, skip_key, **kw):
    decoded.append((os.path.basename(path), kw["use_full_resolution"], kw["apply_lens_correction"]))
    return np.full((4, 6, 3), len(decoded), np.float32)


uip.UnifiedImageProcessor._decode_raw_edit_base_impl = decode
started, later = [], []
mainmod._get_bg_thread_pool = lambda: types.SimpleNamespace(start=lambda worker, priority=0: started.append((worker, priority)))
mainmod.QTimer = types.SimpleNamespace(singleShot=lambda ms, call: later.append(call))
V = mainmod.RAWImageViewer


class Viewer:
    image_files = files
    _adjust_overlay_visible = True
    is_animated_image = staticmethod(lambda p: p.endswith(".gif"))
    _adjust_panel_active = lambda self: self._adjust_overlay_visible
    _editing_supported_for_file = V._editing_supported_for_file
    _advance_index_past_unsupported_for_editing = V._advance_index_past_unsupported_for_editing
    _next_photo_to_edit = V._next_photo_to_edit
    _prepare_next_photo_to_edit = V._prepare_next_photo_to_edit

    def __init__(self, index):
        self.go(index)

    def go(self, index):
        self.current_file_index = index
        self.current_file_path = files[index]

    def prepare(self):
        started.clear()
        later.clear()
        decoded.clear()
        self._prepare_next_photo_to_edit(mainmod._norm_path(self.current_file_path))
        return [os.path.basename(w.file_path) for w, _ in started]


def cached():
    return [os.path.basename(k[0]) for k in uip._EDIT_BASE_LRU]


os.environ["RAWVIEWER_EDIT_BASE_LRU_MAX"] = "2"
v = Viewer(0)
check("the next photo is prepared", v.prepare() == ["b.nef"])
check("after the work for the photo on screen", started[0][1] < 0)
v.go(1)
check("photos the editor skips are skipped", v.prepare() == ["c.cr3"])
v.go(3)
check("only RAW photos, the rest open fast anyway", v.prepare() == [])
v.current_file_index = 2
v._advance_index_past_unsupported_for_editing(-1)
check("going back prepares the one before", v.current_file_index == 1 and (v.go(1) or v.prepare() == ["a.nef"]))
v = Viewer(0)
v._adjust_overlay_visible = False
check("nothing with the editor closed", v.prepare() == [])
v._adjust_overlay_visible = v._adjust_export_in_progress = True
check("nothing during an export", v.prepare() == [])
v._adjust_export_in_progress = False
v._adjust_preview_busy = True
check("it waits while this photo is being drawn", v.prepare() == [] and len(later) == 1)
v._adjust_preview_busy = False
later[0]()
check("and then goes on", len(started) == 1)
os.environ["RAWVIEWER_EDIT_BASE_LRU_MAX"] = "1"
check("nothing when memory is short", v.prepare() == [])
os.environ["RAWVIEWER_EDIT_BASE_LRU_MAX"] = "2"

# --- What the editor gets ---------------------------------------------------------
# A helper process took seconds to start, so photos opened late.
check("no helper process can be handed in",
      "executor" not in inspect.signature(uip.UnifiedImageProcessor.decode_raw_edit_base).parameters)
proc = uip.UnifiedImageProcessor()
ra.write_xmp_adjustments_for_file(files[1], {"LensCorrectionEnabled": 1.0, "Exposure2012": 0.5})
v = Viewer(0)
proc.decode_raw_edit_base(files[3])
proc.decode_raw_edit_base(files[0])
v.prepare()
started[0][0].run()
check("the same decode as the editor's, with the photo's own lens setting", decoded == [("b.nef", False, True)], decoded)
check("the photo before stays ready too", cached() == ["c.cr3", "a.nef", "b.nef"], cached())
proc.decode_raw_edit_base(files[1], apply_lens_correction=True)
check("opening it decodes nothing", len(decoded) == 1, decoded)
v.go(1)
v.prepare()
started[0][0].run()
check("never more than three are kept", cached() == ["a.nef", "b.nef", "c.cr3"], cached())
with open(files[3], "ab") as fh:
    fh.write(b"changed")
decoded.clear()
proc.decode_raw_edit_base(files[3])
check("a photo changed meanwhile is decoded again", len(decoded) == 1, decoded)

uip.release_edit_base_cache()
v = Viewer(0)
v.prepare()
v.go(3)
started[0][0].run()
check("a photo moved on from in the meantime is not decoded", decoded == [], decoded)
v = Viewer(0)
v.prepare()
real = decode


def decode_and_close(self, path, skip_key, **kw):
    v._adjust_overlay_visible = False
    return real(self, path, skip_key, **kw)


uip.UnifiedImageProcessor._decode_raw_edit_base_impl = decode_and_close
started[0][0].run()
check("nothing is left behind if the editor closes meanwhile", decoded and cached() == [], cached())

print(f"{failures} failure(s)")
sys.stdout.flush()
os._exit(1 if failures else 0)
