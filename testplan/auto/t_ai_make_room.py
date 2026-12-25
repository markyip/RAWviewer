#!/usr/bin/env python3
"""Each AI feature frees the graphics card memory of the others before it loads its own model."""
import os
import sys
import types

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
sys.path.insert(0, SRC)
os.environ["RAWVIEWER_AI_CUDA"] = "0"

import numpy as np

import ai_runtime

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


real_platform = sys.platform
loaded = []
during_load = {}


class Session:
    """Stands in for a loaded model; returns its input."""

    def __init__(self, path):
        self.path = path
        loaded.append(os.path.basename(path))
        during_load[os.path.basename(path)] = held()

    def get_inputs(self):
        return [types.SimpleNamespace(name="in", shape=[1, 3, 512, 512])]

    get_outputs = get_inputs

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feed):
        on_run()
        return [next(iter(feed.values()))]


# A feature that was never used must not be loaded just to free it.
sys.platform = "win32"
ai_runtime.make_room_for("raw_ai_masks")
check("freeing memory does not load unused features", not {"raw_ai_masks", "onnx_scunet", "onnx_realesrgan"} & set(sys.modules))
sys.platform = real_platform

import onnx_realesrgan as upscale
import onnx_scunet as denoise
import raw_ai_masks as masks


def held():
    return {
        name
        for name, cache in (
            ("masks", masks._SESSIONS),
            ("denoise", denoise._SHARED_SESSIONS),
            ("upscale", upscale._SHARED_SESSIONS),
        )
        if cache
    }


def on_run():
    pass


ai_runtime.create_session = lambda path, *args, **kwargs: Session(path)
masks.ensure_model_downloaded = lambda kind: True
picture = np.full((64, 64, 3), 0.25, np.float32)


def use_masks():
    return masks._get_session("subject")


def use_denoise():
    return denoise.SCUNetONNX("denoise.onnx").process(picture)


def use_upscale():
    upscale.RealESRGANONNX("upscale.onnx")._init_session()


for name, release in ai_runtime._LARGE_MODEL_FEATURES.items():
    check(f"{name} can be freed", callable(getattr(sys.modules[name], release, None)))

sys.platform = "win32"
try:
    for name, use in (("masks", use_masks), ("denoise", use_denoise), ("upscale", use_upscale), ("denoise", use_denoise), ("masks", use_masks)):
        use()
        check(f"{name}: only its own model stays loaded", held() == {name})
    check("the others are freed before a model loads, not after", not any(during_load.values()))

    del loaded[:]
    first = use_masks()
    check("using the same feature again does not reload it", use_masks() is first and not loaded)

    # A mask is asked for while denoise is still running.
    on_run = use_masks
    out = use_denoise()
    check("a running feature finishes correctly when another starts", np.allclose(out, picture, atol=1e-3) and held() == {"masks"})
    on_run = lambda: None

    # A model that cannot be freed must not stop the feature.
    real_release = masks.release_sessions
    masks.release_sessions = lambda: 1 / 0
    use_denoise()
    check("a failure to free memory does not stop the feature", "denoise" in held())
    masks.release_sessions = real_release

    sys.platform = "darwin"
    use_denoise()
    use_masks()
    check("nothing changes on a Mac", held() == {"masks", "denoise"})
finally:
    sys.platform = real_platform

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
