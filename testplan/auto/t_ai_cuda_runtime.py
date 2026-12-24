#!/usr/bin/env python3
"""The optional CUDA build is used only when it works; otherwise the app warns and uses DirectML."""
import os
import re
import sys
import tempfile
import threading
import time
import types

if sys.platform != "win32":
    print("SKIP  Windows only")
    sys.exit(0)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
os.environ.pop("RAWVIEWER_AI_CUDA", None)

import ai_runtime

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


CUDA, DML, CPU = "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"


class Session:
    """Stands in for onnxruntime.InferenceSession."""

    providers = [CUDA, CPU]

    def __init__(self, path, sess_options=None, providers=()):
        self.asked = providers

    def get_providers(self):
        return self.providers

    def run(self, *args):
        return "result"


fake_ort = types.ModuleType("onnxruntime")
fake_ort.InferenceSession = Session
problems = []


def reset(reason, dll_error=None, slow=0.0):
    ai_runtime._check_started = ai_runtime._cuda_active = ai_runtime._dlls_loaded = False
    ai_runtime._problem = ""
    ai_runtime._check_done.clear()
    sys.modules.pop("onnxruntime", None)
    problems.clear()

    def run_check(path):
        time.sleep(slow)
        return reason

    def load(path):
        if dll_error:
            raise RuntimeError(dll_error)
        sys.modules["onnxruntime"] = fake_ort

    ai_runtime._run_check, ai_runtime._load_cuda_dlls = run_check, load


with tempfile.TemporaryDirectory() as tmp:
    os.environ["RAWVIEWER_AI_CUDA_DIR"] = tmp
    check("an empty folder is not a CUDA build", ai_runtime.cuda_pack_dir() == "")
    os.makedirs(os.path.join(tmp, "onnxruntime"))
    dll_dir = os.path.join(tmp, "nvidia", "cudnn", "bin")
    os.makedirs(dll_dir)
    open(os.path.join(dll_dir, "cudnn64_9.dll"), "w").close()
    check("a complete one is found", ai_runtime.cuda_pack_dir() == tmp)

    real_check = ai_runtime._run_check
    reason = real_check(tmp)
    check("the real check rejects a broken build and says why", "is missing" in reason)
    ai_runtime.prepare_dll_path()
    ai_runtime.prepare_dll_path()
    check("its libraries come first on PATH, once", os.environ["PATH"].startswith(dll_dir) and os.environ["PATH"].count(dll_dir) == 1)

    ai_runtime.set_problem_listener(problems.append)
    reset("", slow=0.3)
    ai_runtime.start_check()
    check("the app does not wait for the check", ai_runtime.check_running())
    check("but loading a model does", ai_runtime.import_onnxruntime() is fake_ort and ai_runtime.cuda_active())
    session = ai_runtime.create_session("m", None, [CUDA, CPU])
    check("models run on CUDA", session.asked[0][0] == CUDA and session.asked[1] == CPU)
    check("with no warning", session.run() == "result" and problems == [])
    Session.providers = [CPU]
    session.run()
    session.run()
    check("a later drop to the processor warns once", len(problems) == 1 and "processor" in problems[0])
    Session.providers = [CUDA, CPU]
    sys.path[:] = [p for p in sys.path if p != tmp]

    for label, kwargs in (
        ("CUDA that cannot start", {"reason": "no driver"}),
        ("a clash with other NVIDIA libraries", {"reason": "", "dll_error": "wrong version"}),
    ):
        reset(**kwargs)
        ort = ai_runtime.import_onnxruntime()
        check(f"{label} falls back to the normal build", ort is not fake_ort and tmp not in sys.path and not ai_runtime.cuda_active())
        check(f"{label} warns once with the reason", problems == [kwargs["reason"] or kwargs["dll_error"]])
        check(f"{label} leaves the reason for Settings", ai_runtime.cuda_problem() == problems[0])

    # The warning the user sees.
    from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

    app = QApplication.instance() or QApplication(sys.argv)
    import main

    for active, words in ((False, "DirectML"), (True, "Restart")):
        ai_runtime._cuda_active = active
        window = QWidget()
        main.RAWImageViewer._warn_ai_cuda_problem(window, "no driver")
        main.RAWImageViewer._warn_ai_cuda_problem(window, "no driver")
        boxes = window.findChildren(QMessageBox)
        check(f"one warning is shown ({words})", len(boxes) == 1 and words in boxes[0].text() and "no driver" in boxes[0].informativeText())
        for box in boxes:
            box.close()

# Any other import could load the wrong build.
stray = []
for folder, _, names in os.walk(SRC):
    for name in names:
        if name.endswith(".py") and name != "ai_runtime.py":
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                if re.search(r"^\s*(import onnxruntime|from onnxruntime)", f.read(), re.M):
                    stray.append(name)
check(f"every AI feature uses the shared import {stray}", not stray)

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.stdout.flush()
os._exit(1 if failures else 0)
