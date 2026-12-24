#!/usr/bin/env python3
"""AI denoise and upscale are offered before their model exists, and fetch it on first use."""
import hashlib
import http.server
import os
import sys
import tempfile
import threading

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.pop("RAWVIEWER_BUILD_PROFILE", None)

import export_options
import onnx_realesrgan as up
import onnx_scunet as dn
import rawviewer_profile as profile

failures = []


def check(label, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {label}")
    if not ok:
        failures.append(label)


MODEL = os.urandom(1024) * 2048  # 2 MB
requests = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        requests.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", str(len(MODEL)))
        self.end_headers()
        try:
            self.wfile.write(MODEL)
        except OSError:
            pass  # The client cancelled.

    def log_message(self, *args):
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/"
digest = hashlib.sha256(MODEL).hexdigest()

# The packaged Mac app must not keep them inside itself: an update would delete them.
import people_clustering
import raw_ai_masks

was = sys.platform
sys.frozen, sys.platform = True, "darwin"
home = os.path.join(os.path.expanduser("~"), ".rawviewer_cache", "models")
folders = [dn.scunet_model_path(), up.realesrgan_model_path(), raw_ai_masks.model_path("sky"), people_clustering._sface_model_path()]
check("Mac app: models live in the user's folder", {os.path.dirname(p) for p in folders} == {home})
sys.platform = "win32"
check("Windows: models stay in the install folder", os.path.abspath(dn._models_dir()) == os.path.abspath(os.path.join(ROOT, "models")))
del sys.frozen
sys.platform = was

with tempfile.TemporaryDirectory() as tmp:
    models = os.path.join(tmp, "models")  # Setup no longer creates this folder.
    dn._models_dir = lambda: models
    dn.DENOISE_MODEL_URL = dn.NAFNET_MODEL_URL = dn.LEGACY_DENOISE_MODEL_URL = url + "denoise"
    dn.DENOISE_MODEL_SHA256 = dn.NAFNET_MODEL_SHA256 = dn.LEGACY_DENOISE_MODEL_SHA256 = digest
    up.UPSCALE_MODEL_URL, up.UPSCALE_MODEL_SHA256 = url + "upscale", digest

    try:
        import onnxruntime  # noqa: F401

        have_runtime = True
    except ImportError:
        have_runtime = False
    check("offered with no model on disk", profile.ai_export_available() is have_runtime)
    check(
        "the export queue offers them too",
        export_options.queue_ai_export_availability() == (have_runtime, have_runtime),
    )
    os.environ["RAWVIEWER_ENABLE_AI_EXPORT"] = "0"
    check("turning AI export off still hides them", not profile.ai_export_available())
    del os.environ["RAWVIEWER_ENABLE_AI_EXPORT"]

    for name, ensure, ready in (
        ("denoise", dn.ensure_scunet_model_downloaded, lambda: dn.is_valid_onnx_model_file(dn.scunet_model_path())),
        ("upscale", up.ensure_realesrgan_model_downloaded, up.realesrgan_model_available),
    ):
        requests.clear()
        seen = []
        stopped = ensure(cancel_check=lambda: bool(seen), progress=lambda d, t: seen.append(d))
        check(f"{name}: cancelling stops the download", not stopped and not ready())
        check(f"{name}: and tries no other address", requests == [f"/{name}"])
        check(f"{name}: and leaves nothing behind", not any(f.endswith(".part") for f in os.listdir(models)))

        seen = []
        check(f"{name}: downloads on first use", ensure(progress=lambda d, t: seen.append((d, t))) and ready())
        check(f"{name}: reports progress to the end", seen[-1] == (len(MODEL), len(MODEL)) and len(seen) > 2)
        requests.clear()
        check(f"{name}: and only once", ensure() and not requests)

# Turning on AI search must not also fetch the denoise model.
import semantic_search

fetched = []
dn.ensure_scunet_model_downloaded = lambda *a, **k: fetched.append(1)


class Backend:
    def download_assets(self, progress_callback=None):
        return "models"


class Index:
    model_name = semantic_search._EMBEDDING_MODEL_PREFIXES[0]
    _mobileclip_backend = Backend()


semantic_search.SemanticImageIndex.download_semantic_backend_assets(Index()) if hasattr(
    semantic_search, "SemanticImageIndex"
) else next(
    c for c in vars(semantic_search).values() if hasattr(c, "download_semantic_backend_assets")
).download_semantic_backend_assets(Index())
check("AI search downloads only its own model", not fetched)

print("ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
