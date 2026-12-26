"""Merge worker: success, Cancel, timeout watchdog and write failure.

Drives the real RAWImageViewer._start_hdr_panorama_worker (Noise Reduction
Stack mode on small PNG frames) through a stand-in window:
  * success writes NoiseStack_*.tif and registers it, no partial file left;
  * Cancel in the progress dialog stops the job quietly (no error dialog);
  * an over-deadline job is ended by the watchdog with a timeout message,
    the UI unlocks, and the late result is ignored;
  * an unwritable folder reports a save error instead of a phantom success.
"""

import glob
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

import main as M  # noqa: E402

M.np = np  # bound lazily at app startup in main.py
app = QApplication.instance() or QApplication(sys.argv)
dialogs = []


class _Dialog:
    """Stands in for the app's own pop-up: records (heading, text), shows nothing."""

    def __init__(self, parent=None, title="", message="", informative_text=""):
        kind = "info" if message.startswith("Created ") else "warning"
        dialogs.append((kind, f"{message}\n{informative_text}"))

    def exec(self):
        return 1


M.CustomWarningDialog = _Dialog


class _Bar:
    def __init__(self):
        self.msgs = []

    def showMessage(self, m, *_a):  # noqa: N802
        self.msgs.append(m)


class Win(QWidget):
    _start_hdr_panorama_worker = M.RAWImageViewer._start_hdr_panorama_worker
    _free_memory_for_merge = M.RAWImageViewer._free_memory_for_merge
    _on_stitch_progress = M.RAWImageViewer._on_stitch_progress
    _on_stitch_finished = M.RAWImageViewer._on_stitch_finished

    def __init__(self):
        super().__init__()
        self.status_bar = _Bar()
        self.registered = []

    def register_new_file(self, p, select=True):
        self.registered.append(p)
        return True

    def _show_created_file(self, p):
        pass

    def _update_gallery_view(self):
        pass


def wait(cond, secs=120):
    end = time.time() + secs
    while time.time() < end and not cond():
        app.processEvents()
        time.sleep(0.02)
    return cond()


tmp = tempfile.mkdtemp(prefix="merge_t_")
rng = np.random.default_rng(3)
yy, xx = np.mgrid[:240, :320]
scene = (120 + 60 * np.sin(xx / 11.0) * np.cos(yy / 7.0)).astype(np.float32)
paths = []
for i in range(4):
    f = np.clip(scene + rng.normal(0, 12, scene.shape), 0, 255).astype(np.uint8)
    p = os.path.join(tmp, f"frame_{i}.png")
    cv2.imwrite(p, cv2.merge([f, f, f]))
    paths.append(p)

try:
    # 1. success
    w = Win()
    w._start_hdr_panorama_worker("noise_stack", paths, True, {})
    assert wait(lambda: not w._stitch_in_progress), "merge did not finish"
    assert w.registered and w.registered[0].endswith(".tif"), (w.registered, dialogs, w.status_bar.msgs[-3:])
    out = cv2.imread(w.registered[0], cv2.IMREAD_UNCHANGED)
    assert out is not None and out.dtype == np.uint16
    noise_in = float(np.std(cv2.imread(paths[0], 0).astype(np.float32) - scene))
    noise_out = float(np.std(out[..., 1].astype(np.float32) / 257.0 - scene))
    assert noise_out < noise_in * 0.7, (noise_in, noise_out)
    assert not glob.glob(os.path.join(tmp, "*.partial.tif"))
    assert not [d for d in dialogs if d[0] == "warning"], dialogs
    print(f"  OK   noise stack saved {os.path.basename(w.registered[0])}; noise {noise_in:.1f} -> {noise_out:.1f}")
    os.remove(w.registered[0])

    # 1b. the same kind of merge saved as a JPEG: small, 8-bit, same picture
    files = {}
    for fmt in ("tiff", "jpeg"):
        w = Win()
        w._start_hdr_panorama_worker("hdr", paths, True, {}, False, output_format=fmt)
        assert wait(lambda: not w._stitch_in_progress) and w.registered, (fmt, dialogs)
        files[fmt] = w.registered[0]
    assert files["tiff"].endswith(".tif") and files["jpeg"].endswith(".jpg"), files
    a = cv2.imread(files["tiff"], cv2.IMREAD_UNCHANGED)
    a = a.astype(np.float32) / (257.0 if a.dtype == np.uint16 else 1.0)
    b = cv2.imread(files["jpeg"], cv2.IMREAD_UNCHANGED)
    assert b.dtype == np.uint8 and a.shape == b.shape
    assert float(np.abs(a - b).mean()) < 2.0, float(np.abs(a - b).mean())
    assert os.path.getsize(files["jpeg"]) < os.path.getsize(files["tiff"])
    assert not glob.glob(os.path.join(tmp, "*.partial.*"))
    for f in files.values():
        os.remove(f)
    print("  OK   HDR merge saved as JPEG matches the TIFF")

    # 2. cancel: press Cancel as soon as the dialog exists
    dialogs.clear()
    w = Win()
    w._start_hdr_panorama_worker("noise_stack", paths, True, {})
    dlg = w._stitch_progress_dlg
    assert dlg is not None, "progress dialog with Cancel must be shown"
    dlg.canceled.emit()
    assert wait(lambda: not w._stitch_in_progress)
    assert not w.registered and not dialogs, (w.registered, dialogs)
    assert any("cancel" in m.lower() for m in w.status_bar.msgs), w.status_bar.msgs[-3:]
    print("  OK   Cancel stops the merge quietly")

    # 3. timeout: tiny deadline; watchdog unlocks UI and reports
    dialogs.clear()
    os.environ["RAWVIEWER_MERGE_TIMEOUT_S"] = "0.001"
    w = Win()
    w._start_hdr_panorama_worker("noise_stack", paths, True, {})
    assert wait(lambda: not w._stitch_in_progress, 30)
    assert not w.registered
    assert dialogs and "time" in dialogs[-1][1].lower(), dialogs
    n_before = len(dialogs)
    wait(lambda: False, 3)  # let a late worker result arrive: must be ignored
    assert len(dialogs) == n_before, dialogs
    os.environ.pop("RAWVIEWER_MERGE_TIMEOUT_S")
    print("  OK   cooperative deadline ends the merge with a message")

    # 3b. a step that blocks WITHOUT progress (like cv2.Stitcher): the
    # watchdog must unlock the UI, refuse a new merge while the old worker
    # unwinds, and the abandoned job must not write a file or a 2nd dialog.
    import noise_stacking as NS

    real_stack = NS.noise_stack
    release = {"t": 0.0}

    def blocking_stack(images, **kw):
        time.sleep(4.0)
        release["t"] = time.time()
        return real_stack(images, **kw)

    NS.noise_stack = blocking_stack
    dialogs.clear()
    os.environ["RAWVIEWER_MERGE_TIMEOUT_S"] = "1"
    try:
        w = Win()
        w._start_hdr_panorama_worker("noise_stack", paths, True, {})
        t0 = time.time()
        assert wait(lambda: not w._stitch_in_progress, 15)
        assert time.time() - t0 < 3.9, "watchdog must fire before the blocked step returns"
        assert dialogs and "no progress" in dialogs[-1][1].lower(), dialogs
        n_before = len(dialogs)
        w._start_hdr_panorama_worker("noise_stack", paths, True, {})
        assert not w._stitch_in_progress, "must refuse while the old worker unwinds"
        assert any("still stopping" in m for m in w.status_bar.msgs), w.status_bar.msgs[-2:]
        assert wait(lambda: w._stitch_worker_done.is_set(), 30)
        wait(lambda: False, 1)
        assert len(dialogs) == n_before, dialogs
        assert not glob.glob(os.path.join(tmp, "NoiseStack_*")), os.listdir(tmp)
    finally:
        NS.noise_stack = real_stack
        os.environ.pop("RAWVIEWER_MERGE_TIMEOUT_S", None)
    print("  OK   stall watchdog unlocks UI; abandoned job writes nothing; no double merge")

    # 3c. Cancel raised from the progress callback must escape the real
    # merges' broad ``except Exception`` (panorama, focus stack, HDR pano).
    from focus_stacking import focus_stack
    from raw_stitching import merge_hdr_panorama, stitch_panorama

    calls = {"n": 0}

    def cancel_on_second(pct, msg):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise M._MergeCancelled("Merge cancelled.")

    frames16 = []
    for dx in (0, 60, 120, 180):
        f = (np.clip(scene[:, :], 0, 255)).astype(np.uint8)
        f = np.roll(f, -dx, axis=1)
        frames16.append(np.repeat(f[..., None], 3, axis=2).astype(np.uint16) * 257)
    for name, fn in (
        ("panorama", lambda: stitch_panorama(frames16, paths=paths, progress_callback=cancel_on_second)),
        ("focus stack", lambda: focus_stack(frames16, paths=paths, progress_callback=cancel_on_second)),
        ("hdr panorama", lambda: merge_hdr_panorama(frames16, paths=paths, weights={}, group_size=2, progress_callback=cancel_on_second)),
    ):
        calls["n"] = 0
        try:
            fn()
        except M._MergeCancelled:
            print(f"  OK   Cancel escapes {name}")
            continue
        raise AssertionError(f"{name}: cancel was swallowed (progress calls: {calls['n']})")

    # 4. unwritable folder
    # Windows ignores the write bit of a folder; there it takes a deny entry
    # (S-1-1-0 is Everyone in every language, WD/AD: new files and folders).
    def deny(on):
        if os.name == "nt":
            args = ["/deny", "*S-1-1-0:(WD,AD)"] if on else ["/remove:d", "*S-1-1-0"]
            subprocess.run(["icacls", tmp, *args], check=True, capture_output=True)
        else:
            os.chmod(tmp, stat.S_IRUSR | stat.S_IXUSR if on else stat.S_IRWXU)

    if os.name == "nt" or os.geteuid() != 0:
        dialogs.clear()
        deny(True)
        try:
            w = Win()
            w._start_hdr_panorama_worker("noise_stack", paths, True, {})
            assert wait(lambda: not w._stitch_in_progress)
        finally:
            deny(False)
        assert not w.registered, w.registered
        assert dialogs and "could not save" in dialogs[-1][1].lower(), dialogs
        print("  OK   read-only folder reports a save error")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL MERGE FAILURE/TIMEOUT TESTS PASSED")
