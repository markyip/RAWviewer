"""Auto-sort and Face-mask detection run off the UI thread and finish cleanly.

Auto-sort moves files on the bg pool behind a progress dialog (RAW+JPEG pair
and sidecar move together); face detection runs on the bg pool behind the
shared AI-mask busy dialog, and a result that lands after Cancel is dropped.
"""
import os, sys, types, tempfile, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src")); os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np
from PyQt6.QtWidgets import QApplication, QWidget
app = QApplication.instance() or QApplication([])
import main as M

def pump(cond, secs=20):
    t = time.time()
    while not cond() and time.time() - t < secs:
        app.processEvents(); time.sleep(0.01)
    return cond()

# --- auto-sort in background with progress dialog ---
tmp = Path(tempfile.mkdtemp())
for n in ("A.CR3", "A.JPG", "B.jpg"):
    (tmp / n).write_bytes(b"x")
(tmp / "A.xmp").write_text("x")
v = QWidget(); v.status = []; v.loaded = []
v._show_status = lambda m, t=0: v.status.append(m)
v.load_folder_images = lambda f: v.loaded.append(f)
v._start_auto_sort_moves = types.MethodType(M.RAWImageViewer._start_auto_sort_moves, v)
moved = {}
idx = types.SimpleNamespace(move_custom_prediction_paths=lambda m: moved.update(m))
labels = {str(tmp / "A.CR3"): "Jet", str(tmp / "B.jpg"): "Prop"}
v._start_auto_sort_moves(str(tmp), labels, idx, 2)
assert v._auto_sort_busy is True
assert pump(lambda: not v._auto_sort_busy), "auto-sort never finished"
assert (tmp / "Jet" / "A.CR3").is_file() and (tmp / "Jet" / "A.JPG").is_file() and (tmp / "Jet" / "A.xmp").is_file()
assert (tmp / "Prop" / "B.jpg").is_file()
assert len(moved) == 3 and v.loaded == [str(tmp)], (moved, v.loaded)
print("auto-sort OK:", v.status[-1])

# --- face analysis worker + finished handler ---
import face_analysis as fa
v2 = QWidget(); v2.status = []
for name in ("_on_mask_face_requested", "_on_face_analysis_finished", "_begin_ai_mask_busy",
             "_end_ai_mask_busy", "_on_ai_mask_cancelled", "_on_ai_mask_timeout"):
    setattr(v2, name, types.MethodType(getattr(M.RAWImageViewer, name), v2))
v2._show_status = lambda m, t=0: v2.status.append(m)
v2.single_image_adjust_panel = object()
v2._dodge_burn_mask_shape = lambda: (64, 96)
v2._ai_mask_source_rgb = lambda: np.full((64, 96, 3), 0.2, dtype=np.float32)
v2.enabled = []
v2._set_ai_mask_buttons_enabled = lambda e: v2.enabled.append(e)
v2.current_file_path = "/x/a.CR3"
v2._pending_mask_component_target = None
v2._on_mask_face_requested()
assert v2._ai_mask_busy and v2._ai_mask_dialog is not None
assert pump(lambda: not v2._ai_mask_busy), "face analysis never finished"
assert v2._ai_mask_dialog is None and v2.enabled[-1] is True
print("face worker OK:", v2.status[-1])

# cancel path: result arriving after cancel is dropped
v2._on_mask_face_requested(); v2._on_ai_mask_cancelled()
n = len(v2.status); pump(lambda: False, 2)
assert all("No faces" not in s for s in v2.status[n:]), v2.status[n:]
print("face cancel OK")

# --- burst ranking on the bg pool ---
v3 = QWidget(); v3.msgs = []
v3.status_bar = types.SimpleNamespace(showMessage=lambda m, t=0: v3.msgs.append(m))
v3._burst_group_view_active = True
members = ["/b/soft.jpg", "/b/sharp.jpg", "/b/miss.jpg"]
v3._burst_group_view_visible_members = lambda: list(members)
rng = np.random.default_rng(0)
sharp = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
import cv2
soft = cv2.GaussianBlur(sharp, (0, 0), 4)


class _Cache:
    def get_preview(self, p):
        return {"/b/soft.jpg": soft, "/b/sharp.jpg": sharp}.get(p)

    def get_thumbnail(self, p):  # ndarray, as the real cache returns
        return soft if p == "/b/miss.jpg" else None


v3.image_cache = _Cache()
v3._burst_stack_covers = {}
v3._rank_current_burst_by_sharpness = types.MethodType(M.RAWImageViewer._rank_current_burst_by_sharpness, v3)
assert v3._rank_current_burst_by_sharpness() is True
assert v3._burst_rank_busy is True  # returned before scoring finished
assert pump(lambda: not v3._burst_rank_busy, 60), "burst ranking never finished"
cover = v3._burst_stack_covers.get(M._norm_path(members[0]))
assert cover == "/b/sharp.jpg", (cover, v3.msgs)
assert "sharpest of 3" in v3.msgs[-1], v3.msgs
print("burst ranking OK:", v3.msgs[-1])
import shutil
shutil.rmtree(tmp, ignore_errors=True)
print("ALL ASYNC AUTO-SORT / FACE TESTS PASSED")
