"""Chooses the ONNX Runtime build that runs the AI features.

The app always has a default build (DirectML on Windows, Core ML / CPU on
macOS). On Windows, setup can also install a CUDA build for NVIDIA cards in
``ai_cuda`` next to ``src``. Only one build can be loaded per process, and ONNX
Runtime quietly uses the CPU when CUDA cannot start, so CUDA is first tried in
a separate process. If that fails, the default build is used and the problem
is reported.

Import ONNX Runtime with ``import_onnxruntime()`` and open models with
``create_session()``; a plain ``import onnxruntime`` could load the wrong build.
"""

from __future__ import annotations

import glob
import logging
import os
import subprocess
import sys
import threading
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

CUDA_PROVIDER = "CUDAExecutionProvider"
_CHECK_TIMEOUT_SEC = 60
# In load order. Loaded by name so that a missing one is noticed: some models
# need parts that a small test model does not.
SYSTEM_LIBS_FILE = "system_libs.txt"
_CUDA_DLLS = (
    "cudart64_12",
    "cublasLt64_12",
    "cublas64_12",
    "cufft64_11",
    "cudnn64_9",
    "cudnn_graph64_9",
    "cudnn_ops64_9",
    "cudnn_heuristic64_9",
    "cudnn_engines_tensor_ir64_9",
    "cudnn_engines_runtime_compiled64_9",
    "cudnn_engines_precompiled64_9",
)

_lock = threading.Lock()
_import_lock = threading.Lock()
_check_done = threading.Event()
_check_started = False
_cuda_active = False
_dlls_loaded = False
_problem = ""
_listener: Optional[Callable[[str], None]] = None


def cuda_pack_dir() -> str:
    """Folder of the optional CUDA build, or "" when it is not installed."""
    if sys.platform != "win32" or os.environ.get("RAWVIEWER_AI_CUDA") == "0":
        return ""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.environ.get("RAWVIEWER_AI_CUDA_DIR") or os.path.join(root, "ai_cuda")
    return path if os.path.isdir(os.path.join(path, "onnxruntime")) else ""


def _library_dirs(path: str) -> list:
    """Folders with NVIDIA's libraries: the build's own, or ones already on the PC.

    Setup writes SYSTEM_LIBS_FILE when NVIDIA's CUDA toolkit and cuDNN are
    installed and pass the self-test, instead of downloading them again.
    """
    try:
        with open(os.path.join(path, SYSTEM_LIBS_FILE), encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        pass
    pattern = os.path.join(glob.escape(path), "nvidia", "*", "bin", "**", "*.dll")
    return sorted({os.path.normpath(os.path.dirname(dll)) for dll in glob.glob(pattern, recursive=True)})


def prepare_dll_path() -> None:
    """Call before CuPy is imported.

    CuPy takes NVIDIA's libraries from PATH, and an older copy there (Conda, the
    CUDA toolkit) would clash with the ones the AI features need.
    """
    path = cuda_pack_dir()
    if path:
        _add_dll_dirs(path)


def _add_dll_dirs(path: str) -> None:
    dll_dirs = _library_dirs(path)
    # cuDNN loads its own parts by name, so they must be on PATH.
    current = os.environ.get("PATH", "")
    if not current.startswith(os.pathsep.join(dll_dirs)):
        os.environ["PATH"] = os.pathsep.join(dll_dirs + [current])


def _load_cuda_dlls(path: str) -> None:
    import ctypes

    dirs = _library_dirs(path)
    uses_system_libs = os.path.isfile(os.path.join(path, SYSTEM_LIBS_FILE))
    for name in _CUDA_DLLS:
        found = [p for p in (os.path.join(d, name + ".dll") for d in dirs) if os.path.isfile(p)]
        if not found:
            if uses_system_libs and name == "cudnn_engines_tensor_ir64_9":
                continue  # Older cuDNN 9 versions do not have this part.
            raise RuntimeError(f"{name}.dll is missing")
        try:
            ctypes.WinDLL(os.path.normpath(found[0]))
        except OSError as exc:
            raise RuntimeError(f"{name}.dll could not be loaded ({exc})") from exc



def _report(problem: str) -> None:
    global _problem
    _problem = problem
    logger.warning("[AI] %s", problem)
    if _listener is not None:
        try:
            _listener(problem)
        except Exception:
            logger.debug("[AI] problem listener failed", exc_info=True)


def _run_check(path: str) -> str:
    """Try CUDA in a separate process. Returns "" or why it failed."""
    try:
        result = subprocess.run(
            [sys.executable, "-s", os.path.abspath(__file__), path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=_CHECK_TIMEOUT_SEC,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return "CUDA did not respond"
    except OSError as exc:
        return str(exc)
    output = result.stdout.decode("utf-8", "replace").replace("\0", "").strip()
    if result.returncode == 0 and output.endswith("CUDA OK"):
        return ""
    lines = output.splitlines()
    return (lines[-1] if lines else f"exit code {result.returncode}")[:300]


def start_check() -> None:
    """Start checking CUDA in the background. Safe to call more than once."""
    global _check_started
    with _lock:
        if _check_started:
            return
        _check_started = True
    path = cuda_pack_dir()
    if not path:
        _check_done.set()
        return

    def _work() -> None:
        global _cuda_active
        try:
            reason = _run_check(path)
            if not reason and "onnxruntime" in sys.modules:
                reason = "another AI engine was already loaded"
            if reason:
                _report(reason)
            else:
                _cuda_active = True
                logger.info("[AI] CUDA is working; AI features use it")
        except Exception as exc:
            _report(str(exc) or type(exc).__name__)
        finally:
            _check_done.set()

    threading.Thread(target=_work, name="ai-cuda-check", daemon=True).start()


def check_running() -> bool:
    """True while it is not yet known whether CUDA works (never blocks)."""
    return bool(cuda_pack_dir()) and not _check_done.is_set()


def cuda_active() -> bool:
    return _cuda_active


def cuda_problem() -> str:
    """Why CUDA is installed but not in use, or ""."""
    return _problem


def set_problem_listener(listener: Optional[Callable[[str], None]]) -> None:
    """``listener(reason)`` runs on a worker thread, or here if CUDA already failed."""
    global _listener
    _listener = listener
    if listener is not None and _problem:
        listener(_problem)


def import_onnxruntime() -> Any:
    """Import the right ONNX Runtime build, waiting for the CUDA check if needed."""
    global _cuda_active, _dlls_loaded
    start_check()
    _check_done.wait()
    with _import_lock:
        if _cuda_active and not _dlls_loaded:
            path = cuda_pack_dir()
            try:
                _add_dll_dirs(path)
                _load_cuda_dlls(path)
                sys.path.insert(0, path)
                _dlls_loaded = True
            except Exception as exc:
                # E.g. another version of the same libraries is already loaded.
                _cuda_active = False
                _report(str(exc))
        import onnxruntime as ort
    return ort


def create_session(path: str, options: Any = None, providers: Sequence[Any] = ()) -> Any:
    """Open a model. Reports it if CUDA should run it but the CPU does."""
    ort = import_onnxruntime()
    if not (_cuda_active and CUDA_PROVIDER in providers):
        return ort.InferenceSession(path, sess_options=options, providers=list(providers))

    class _CudaSession(ort.InferenceSession):
        _reported = False

        def _check(self) -> None:
            if not self._reported and CUDA_PROVIDER not in self.get_providers():
                self._reported = True
                _report("CUDA stopped working, so an AI feature is running on the processor")

        def run(self, *args: Any, **kwargs: Any) -> Any:
            result = super().run(*args, **kwargs)
            self._check()
            return result

    # HEURISTIC: same speed as the default search, but a much quicker first run.
    chosen = [
        (p, {"cudnn_conv_algo_search": "HEURISTIC"}) if p == CUDA_PROVIDER else p
        for p in providers
    ]
    session = _CudaSession(path, sess_options=options, providers=chosen)
    session._check()
    return session


# Features with a large model of their own: module -> what frees its models.
_LARGE_MODEL_FEATURES = {
    "raw_ai_masks": "release_sessions",
    "onnx_scunet": "release_scunet_sessions",
    "onnx_realesrgan": "release_realesrgan_sessions",
}


def make_room_for(feature: str) -> None:
    """Free the graphics card memory other AI features hold before ``feature`` runs.

    A loaded model keeps its working memory, and the mask model alone can fill a
    12 GB card. The next feature then ran more than 10 times slower. Reloading a model
    takes a few seconds and is only needed after switching features. A feature that
    is still running keeps its model until it is done.
    """
    if sys.platform == "darwin":
        return
    for name, release in _LARGE_MODEL_FEATURES.items():
        module = sys.modules.get(name) if name != feature else None
        if module is None:
            continue
        try:
            getattr(module, release)()
        except Exception:
            logger.warning("[AI] Could not free the models of %s", name, exc_info=True)


def _test_model() -> bytes:
    """A tiny ONNX model with the operations the AI features rely on."""

    def varint(n: int) -> bytes:
        out = b""
        while n > 127:
            out += bytes([n & 127 | 128])
            n >>= 7
        return out + bytes([n])

    def num(field: int, value: int) -> bytes:
        return varint(field << 3) + varint(value)

    def data(field: int, value: Any) -> bytes:
        value = value.encode() if isinstance(value, str) else value
        return varint(field << 3 | 2) + varint(len(value)) + value

    def tensor_info(name: str, dims: Sequence[int]) -> bytes:
        shape = b"".join(data(1, num(1, d)) for d in dims)
        return data(1, name) + data(2, data(1, num(1, 1) + data(2, shape)))

    import struct

    weights = b"".join(num(1, d) for d in (8, 3, 3, 3)) + num(2, 1) + data(8, "w")
    weights += data(9, struct.pack("<216f", *(((i * 37) % 101 - 50) / 100 for i in range(216))))
    graph = b""
    for inputs, output, op in (("xw", "a", "Conv"), ("a", "b", "Relu"), ("bw", "c", "ConvTranspose"), ("cc", "y", "MatMul")):
        graph += data(1, b"".join(data(1, i) for i in inputs) + data(2, output) + data(4, op))
    graph += data(2, "check") + data(5, weights)
    graph += data(11, tensor_info("x", (1, 3, 64, 64))) + data(12, tensor_info("y", (1, 3, 64, 64)))
    return num(1, 8) + data(7, graph) + data(8, data(1, "") + num(2, 13))


def _self_test(path: str) -> int:
    """Runs in its own process: prints "CUDA OK", or the reason as the last line."""
    try:
        _add_dll_dirs(path)
        sys.path.insert(0, path)
        import numpy as np
        import onnxruntime as ort

        _load_cuda_dlls(path)
        options = ort.SessionOptions()
        options.log_severity_level = 4
        session = ort.InferenceSession(_test_model(), options, providers=[CUDA_PROVIDER])
        if CUDA_PROVIDER not in session.get_providers():
            raise RuntimeError("CUDA could not be loaded")
        session.disable_fallback()
        image = {"x": np.random.default_rng(0).random((1, 3, 64, 64), np.float32)}
        result = session.run(None, image)[0]
        cpu = ort.InferenceSession(_test_model(), options, providers=["CPUExecutionProvider"])
        expected = cpu.run(None, image)[0]
        if not np.allclose(result, expected, rtol=1e-2, atol=1e-2 * float(np.abs(expected).max())):
            raise RuntimeError("CUDA gave a wrong result")
        print("CUDA OK", flush=True)
        return 0
    except BaseException as exc:
        print(" ".join((str(exc) or type(exc).__name__).split()), flush=True)
        return 1


if __name__ == "__main__":
    # Skip interpreter shutdown: unloading CUDA can hang or crash there.
    os._exit(_self_test(sys.argv[1]))
