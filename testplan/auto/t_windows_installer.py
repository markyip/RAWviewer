#!/usr/bin/env python3
"""The Windows installer has one edition, detects the GPU and never deletes AI models."""
import os
import sys
import tempfile

if sys.platform != "win32":
    print("SKIP  Windows only")
    sys.exit(0)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtWidgets import QApplication, QLabel, QRadioButton

app = QApplication.instance() or QApplication(sys.argv)

import bootstrap

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


Window = next(
    c for c in vars(bootstrap).values() if isinstance(c, type) and hasattr(c, "init_welcome_page")
)
modes = []


class Signal:
    def connect(self, *_):
        pass


class NoWorker:
    finished = log_signal = progress_signal = progress_label_signal = Signal()

    def __init__(self, target, mode, clear_cache=False, ai_cuda=False):
        modes.append((mode, ai_cuda))

    def moveToThread(self, _):
        pass

    def run(self):
        pass


class NoThread(NoWorker):
    started = Signal()

    def __init__(self):
        pass

    def start(self):
        pass


real_worker, real_thread = bootstrap.InstallWorker, bootstrap.QThread
real_detect = bootstrap._nvidia_gpu_available
for has_gpu in (True, False):
    bootstrap._nvidia_gpu_available = lambda: has_gpu
    window = Window()
    text = " ".join(w.text() for w in window.findChildren(QLabel))
    check(f"no edition to choose (NVIDIA: {has_gpu})", not window.findChildren(QRadioButton) and "dition" not in text)
    check("the GPU option shows only with an NVIDIA card", window.gpu_cb.isHidden() is not has_gpu)
    check("it starts unticked", not window.gpu_cb.isChecked())
    check("so does CUDA for AI, and it starts unticked", window.ai_cuda_cb.isHidden() is not has_gpu and not window.ai_cuda_cb.isChecked())
    bootstrap.InstallWorker, bootstrap.QThread = NoWorker, NoThread
    window.start_install()
    check("the standard version is installed by default", modes[-1] == ("directml", False))
    window.gpu_cb.setChecked(has_gpu)
    window.start_install()
    bootstrap.InstallWorker, bootstrap.QThread = real_worker, real_thread
    check("the NVIDIA version is installed when ticked", modes[-1] == ("cuda" if has_gpu else "directml", False))
    window._on_progress(-1)
    busy = window.progress_bar.maximum() == 0
    window._on_progress(100)
    check("the bar shows activity, then finishes", busy and window.progress_bar.value() == 100)
bootstrap._nvidia_gpu_available = real_detect
check("GPU detection answers yes or no", isinstance(real_detect(), bool))

# Cleaning up after the install.
import re

SRC = os.path.join(ROOT, "src")
used = set()
for folder, _, names in os.walk(SRC):
    for name in names:
        if name.endswith(".py"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                text = f.read()
            used.update(re.findall(r"PyQt6\.Qt(\w+)", text))
            for line in re.findall(r"from PyQt6 import ([^\n]+)", text):
                used.update(re.findall(r"Qt(\w+)", line))
check(f"every Qt module the app uses is kept {sorted(used)}", used <= set(bootstrap.QT_MODULES_KEPT))
with tempfile.TemporaryDirectory() as tmp:
    env = os.path.join(tmp, ".pixi", "envs", "default")
    site = "Lib/site-packages/"
    kept = (
        "python.exe",
        "Library/bin/libssl-3-x64.dll",
        site + "PyQt6/Qt6/bin/Qt6Core.dll",
        site + "PyQt6/Qt6/bin/opengl32sw.dll",
        site + "PyQt6/Qt6/plugins/platforms/qwindows.dll",
        site + "PyQt6/Qt6/plugins/imageformats/qwebp.dll",
        site + "PyQt6/QtGui.pyd",
        # CuPy compiles against these headers.
        site + "cupy/_core/include/cupy/atomics.cuh",
        site + "nvidia/cuda_runtime/include/cuda.h",
        site + "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll",
    )
    removed = (
        "python312.pdb",
        "include/Python.h",
        site + "sympy/core/a.py",
        site + "pip/a.py",
        site + "PyQt6/Qt6/bin/Qt6Quick3D.dll",
        site + "PyQt6/Qt6/qml/a.qml",
        site + "PyQt6/Qt6/plugins/sceneparsers/a.dll",
        site + "PyQt6/QtQuick.pyd",
        site + "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.alt.dll",
    )
    for name in kept + removed:
        path = os.path.join(env, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    log = []
    bootstrap._remove_unused_files(tmp, log.append)
    check("needed files stay", all(os.path.isfile(os.path.join(env, n)) for n in kept))
    check("unused files go", not any(os.path.exists(os.path.join(env, n)) for n in removed) and len(log) == 1)

# CUDA for AI features: a stand-in for pip creates the files.
with tempfile.TemporaryDirectory() as tmp:
    calls = []
    outcome = 0

    def fake_pip(cmd, cwd, log, label, cancelled, extra_env=None):
        calls.append(cmd)
        files = cmd[cmd.index("--target") + 1]
        for name in ("nvidia/cudnn/bin/cudnn64_9.dll", "nvidia/cudnn/bin/cudnn_adv64_9.dll", "onnxruntime/a.lib"):
            path = os.path.join(files, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
        check("its temporary files stay in the install folder", extra_env["TEMP"].startswith(tmp))
        return outcome

    real_run, bootstrap._run_subprocess_with_retry = bootstrap._run_subprocess_with_retry, fake_pip
    real_sets, bootstrap._nvidia_library_sets = bootstrap._nvidia_library_sets, lambda: []
    install = lambda: bootstrap._install_ai_cuda(tmp, lambda _: None, lambda: False)
    outcome = 1
    check("a failed CUDA download is reported and leaves nothing", install() is False and not os.listdir(tmp))
    outcome = None
    check("so is a cancelled one", install() is None and not os.listdir(tmp))
    outcome = 0
    check("a finished one is installed", install() is True and os.listdir(tmp) == ["ai_cuda"])
    kept = [f for _, _, fs in os.walk(os.path.join(tmp, "ai_cuda")) for f in fs]
    check("without the unused files", sorted(kept) == ["cudnn64_9.dll", "packages.txt"])
    count = len(calls)
    check("setup does not download it twice", install() is True and len(calls) == count)

    # Libraries already on the PC: used only when the engine really runs with them.
    import subprocess
    import types

    target = os.path.join(tmp, "reuse")
    os.makedirs(target)
    install = lambda: bootstrap._install_ai_cuda(target, lambda _: None, lambda: False)
    bootstrap._nvidia_library_sets = lambda: [["new cuDNN", "new CUDA"], ["old cuDNN", "old CUDA"]]
    marker = os.path.join(target, "ai_cuda", "system_libs.txt")
    real_subprocess_run = subprocess.run
    for label, answers, downloads in (
        ("working libraries on the PC are reused", [b"bad", b"CUDA OK"], 1),
        ("libraries that fail the test are not", [b"bad", b"bad"], 2),
    ):
        calls.clear()
        subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=answers.pop(0))
        done = install()
        check(label, done and len(calls) == downloads and os.path.exists(marker) is (downloads == 1))
        if downloads == 1:
            check("the set that passed is remembered", open(marker).read().split("\n") == ["old cuDNN", "old CUDA"])
            check("and tested again by the next setup", not bootstrap._ai_cuda_installed(target))
    subprocess.run = real_subprocess_run

    # Which folders count as NVIDIA's own, newest version first.
    files = os.path.join(tmp, "Program Files")
    for name in (
        "NVIDIA GPU Computing Toolkit/CUDA/v12.2/bin/cublas64_12.dll",
        "NVIDIA GPU Computing Toolkit/CUDA/v12.10/bin/cublas64_12.dll",
        "NVIDIA GPU Computing Toolkit/CUDA/v11.8/bin/cublas64_11.dll",
        "NVIDIA/CUDNN/v9.3/bin/12.6/cudnn64_9.dll",
        "NVIDIA/CUDNN/v9.3/bin/11.8/cudnn64_9.dll",
    ):
        path = os.path.join(files, name)
        os.makedirs(os.path.dirname(path))
        open(path, "w").close()
    saved = dict(os.environ)
    for name in [n for n in os.environ if n.upper().startswith("CUDA_PATH")]:
        del os.environ[name]
    os.environ["ProgramFiles"] = files
    found = [[os.path.relpath(p, files).replace("\\", "/") for p in pair] for pair in real_sets()]
    os.environ.clear()
    os.environ.update(saved)
    check(
        "it finds matching CUDA 12 and cuDNN 9 folders, newest first",
        found == [["NVIDIA/CUDNN/v9.3/bin/12.6", f"NVIDIA GPU Computing Toolkit/CUDA/{v}/bin"] for v in ("v12.10", "v12.2")],
    )
    bootstrap._nvidia_library_sets = real_sets
    bootstrap._run_subprocess_with_retry = real_run

# Upgrade over an old install whose component download then fails. Stops
# before shortcuts and the registry.
with tempfile.TemporaryDirectory() as tmp:
    target = os.path.join(tmp, "RAWviewer")
    for name in ("models/scunet.onnx", "my notes.txt", "_internal/pixi/pixi.exe", "src/old.py"):
        path = os.path.join(target, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
    state = {}

    def fail_dependencies(cmd, cwd, log, label, cancelled, extra_env=None):
        state["cache"] = extra_env["PIXI_CACHE_DIR"]
        os.makedirs(state["cache"])
        state["commands"] = state.get("commands", []) + [cmd[1:]]
        state["profile"] = open(os.path.join(cwd, "src", "build_profile.py")).read()
        state["i18n"] = os.path.isfile(os.path.join(cwd, "i18n", "catalog.json"))
        return 1

    real_run, real_kill = bootstrap._run_subprocess_with_retry, bootstrap._kill_running_app_processes
    bootstrap._run_subprocess_with_retry = fail_dependencies
    bootstrap._kill_running_app_processes = lambda *_: None
    results = []
    worker = bootstrap.InstallWorker(target, "directml")
    worker.finished.connect(lambda ok, note: results.append(ok))
    worker.run()
    bootstrap._run_subprocess_with_retry, bootstrap._kill_running_app_processes = real_run, real_kill
    check("setup reached the component download, with fixed versions", state.get("commands") == [["install", "--frozen", "-v"]])
    check("the full app is installed", state.get("profile") == 'PROFILE = "full"\n')
    check("translations are installed", state.get("i18n"))
    check("the failure is reported", results == [False])
    check("the download cache is inside the install folder", state["cache"].startswith(target))
    check(
        "a failed upgrade keeps downloaded models and other files",
        sorted(os.listdir(target)) == ["models", "my notes.txt"]
        and os.path.isfile(os.path.join(target, "models", "scunet.onnx")),
    )

# Library versions come from the lock file next to the chosen manifest.
with tempfile.TemporaryDirectory() as tmp:
    bundle, target = os.path.join(tmp, "bundle"), os.path.join(tmp, "app")
    os.makedirs(bundle)
    os.makedirs(target)

    def put(folder, name, text):
        with open(os.path.join(folder, name), "w") as f:
            f.write(text)

    def have(name):
        path = os.path.join(target, name)
        return open(path).read() if os.path.isfile(path) else None

    for mode in ("cuda", "directml"):
        put(bundle, f"pixi-{mode}.toml", f"{mode} list")
        put(bundle, f"pixi-{mode}.lock", f"{mode} versions")
    put(target, "pixi.lock", "versions of an older app")
    real_bundle, bootstrap.BUNDLE_DIR = bootstrap.BUNDLE_DIR, bundle
    for mode in ("cuda", "directml"):
        fixed = bootstrap._copy_library_list(mode, target)
        check(f"{mode}: its own list and versions replace the old ones",
              fixed and have("pixi.toml") == f"{mode} list" and have("pixi.lock") == f"{mode} versions")
    os.remove(os.path.join(bundle, "pixi-cuda.lock"))
    check("without a lock file the old one is removed",
          not bootstrap._copy_library_list("cuda", target) and have("pixi.toml") == "cuda list" and have("pixi.lock") is None)
    bootstrap.BUNDLE_DIR = real_bundle

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.stdout.flush()
os._exit(1 if failures else 0)
