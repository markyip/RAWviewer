#!/usr/bin/env python3
"""What the app does itself instead of with a library: model downloads, country names,
icons, and the camera's white balance without decoding the photo."""
import glob
import hashlib
import http.server
import os
import re
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


# --- Downloads, from a server of our own --------------------------------------------
import hub_download

DATA = os.urandom(1_500_000)
seen, drops = [], []


class Server(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        seen.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
        if self.path.startswith("/r/"):
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/files" + self.path[2:])
            self.end_headers()
            return
        if "missing" in self.path:
            self.send_error(404)
            return
        start = 0
        if self.headers.get("Range") and "noresume" not in self.path:
            start = int(re.match(r"bytes=(\d+)-", self.headers["Range"])[1])
            self.send_response(206)
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(DATA) - start))
        self.end_headers()
        if drops:
            drops.pop()
            self.wfile.write(DATA[start : start + 600_000])
            self.connection.close()
            return
        self.wfile.write(DATA[start:])


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
server.handle_error = lambda *a: None
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ["HF_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}"
os.environ["HF_TOKEN"] = "test-token"
hub_download.RETRY_SECONDS = 0
tmp = tempfile.mkdtemp()
sha = hashlib.sha256(DATA).hexdigest()


def fetch(name, **kw):
    """Whether it was saved whole, and what went wrong if it was not."""
    dest = os.path.join(tmp, "模型", name)
    if os.path.exists(dest):
        os.remove(dest)
    seen.clear()
    error = None
    try:
        hub_download.download_from_hub("r", "rev1", f"dir/{name}", dest, **kw)
    except Exception as exc:
        error = exc
    whole = os.path.exists(dest) and open(dest, "rb").read() == DATA
    check(f"{name}: no half file left behind", not os.path.exists(dest + ".part"))
    return whole, error


steps = []
whole, error = fetch("model.bin", sha256=sha, progress=steps.append)
check("a file is saved, also in a folder with Chinese letters", whole, error)
check("from the pinned version", seen[0][0] == "/r/resolve/rev1/dir/model.bin", seen)
check("progress rises to 1", steps == sorted(steps) and steps[-1] == 1.0 and len(steps) > 2, steps)
check("the access token stays with the Hub", seen[0][2] == "Bearer test-token" and seen[-1][2] is None, seen)
drops.extend([1, 1])
whole, error = fetch("dropped.bin", sha256=sha)
resumed = [r for path, r, _ in seen if path.startswith("/files") and r]
check("a dropped connection goes on where it stopped", whole and resumed == ["bytes=600000-", "bytes=1200000-"], (error, seen))
drops.append(1)
check("also from a server that cannot do that", fetch("noresume.bin", sha256=sha)[0])
drops.extend([1] * 20)
whole, error = fetch("never.bin")
drops.clear()
check("it gives up in the end, or finishes", whole or error is not None)
whole, error = fetch("missing.bin")
check("a missing file is not tried again", not whole and error is not None and len([s for s in seen if s[0].startswith("/files")]) == 1, seen)
whole, error = fetch("wrong.bin", sha256="0" * 64)
check("a file that is not the expected one is not kept", not whole and "SHA-256" in str(error), error)

# --- Country names --------------------------------------------------------------------
import semantic_search as ss

name = ss.SemanticImageIndex._country_name_from_code
got = {c: name(c) for c in ("JP", "gb", "UK", "TW", "FR", "CI", "ZZ", "")}
want = {"JP": "Japan", "gb": "United Kingdom", "UK": "United Kingdom", "TW": "Taiwan", "FR": "France",
        "CI": "Côte d'Ivoire", "ZZ": "ZZ", "": ""}
check("country codes become names", got == want, got)
index = ss._country_name_index()
check("short and official names are recognised", {"france", "french republic", "vietnam", "viet nam"} <= index)

# --- Icons -----------------------------------------------------------------------------
from PyQt6.QtWidgets import QApplication

app = QApplication([])
from rawviewer_ui import chrome_icons

names = set()
for path in glob.glob(os.path.join(SRC, "**", "*.py"), recursive=True):
    with open(path, encoding="utf-8-sig") as fh:
        names |= set(re.findall(r"""["']((?:fa5[srb]?|mdi)\.[a-z0-9-]+)["']""", fh.read()))
missing = sorted(n for n in names if chrome_icons.icon(n).isNull())
check(f"all {len(names)} icons are the app's own", names and not missing, missing)

# --- White balance -----------------------------------------------------------------------
import rawpy
from rawpy_gil import read_white_balance

check("the fast white balance reader is there", read_white_balance.__globals__["_white_balance_library"]() is not None)
bad = os.path.join(tmp, "bad.nef")
with open(bad, "wb") as fh:
    fh.write(b"not a photo")
check("a broken photo gives none", read_white_balance(bad) is None)
check("nor does a missing one", read_white_balance(os.path.join(tmp, "none.nef")) is None)
samples = os.environ.get("RAWVIEWER_SAMPLE_DIRS", "").split(os.pathsep)
for folder in filter(os.path.isdir, samples):
    files = [f for f in sorted(os.listdir(folder)) if f.lower().endswith((".cr3", ".nef", ".arw", ".raf", ".dng"))]
    for f in files[:4]:
        path = os.path.join(folder, f)
        with rawpy.imread(path) as raw:
            old = tuple(raw.camera_whitebalance[:3]), tuple(raw.daylight_whitebalance[:3])
        check(f"{f}: same numbers as from the decoded photo", read_white_balance(path) == old, old)

# --- The app starts without the libraries it no longer uses --------------------------------
code = """
import sys
GONE = {"qtawesome", "pycountry", "huggingface_hub", "natsort", "requests", "tqdm"}
class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in GONE:
            raise ModuleNotFoundError("needs " + name)
sys.meta_path.insert(0, Blocked())
sys.path.insert(0, sys.argv[1])
import main
main._lazy_import_heavy_modules()
import semantic_search, hub_download, mobileclip_download_progress
import rawviewer_ui.adjust_panel, rawviewer_ui.gallery_search_overlay, rawviewer_app.widgets
"""
run = subprocess.run([sys.executable, "-c", code, SRC], capture_output=True, text=True, errors="replace")
check("the app loads without them", run.returncode == 0, run.stderr[-400:])

print(f"{failures} failure(s)")
sys.stdout.flush()
os._exit(1 if failures else 0)
