"""macOS Share uses the real system Share menu, hosted out of process.

Builds the osascript helper, parses its one-line result, and checks the
routing: "Share as JPEG…" reopens the picker with JPEG copies, "More Options…"
opens RAWviewer's own menu, a failed helper falls back to that menu.
Set RAWVIEWER_TEST_GUI_SHARE=1 on a Mac to also pop the real picker (it times
out after ~2s without a click).
"""

import os
import posixpath
import subprocess
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from macos_share import build_share_picker_jxa_script, parse_share_picker_result  # noqa: E402

native_abspath, os.path.abspath = os.path.abspath, posixpath.abspath  # Mac paths, on any system
js = build_share_picker_jxa_script(
    ["/tmp/a b.CR3"], (120.5, 900.0), extras=[{"id": "jpeg", "title": "Share as JPEG…"}],
    open_upward=True, timeout_sec=2,
)
os.path.abspath = native_abspath
assert '"/tmp/a b.CR3"' in js and "Share as JPEG" in js and "$.NSMaxYEdge" in js
assert "__" not in js.replace("__n", ""), "unfilled template placeholder"
assert parse_share_picker_result("CHOSEN:AirDrop\n") == ("chosen", "AirDrop")
assert parse_share_picker_result("ACTION:jpeg") == ("action", "jpeg")
assert parse_share_picker_result("CANCEL") == ("cancel", "")
assert parse_share_picker_result("") == ("error", "")
print("  OK   script + result protocol")

from PyQt6.QtWidgets import QApplication, QWidget  # noqa: E402

app = QApplication.instance() or QApplication([])
import main as M  # noqa: E402

v = QWidget()
calls = []
v.status_bar = types.SimpleNamespace(showMessage=lambda *a: calls.append(("status",) + a))
v._macos_share_picker_paths = ["/x/a.CR3"]
v._share_write_jpeg_proxy = lambda p: "/tmp/a_proxy.jpg"
v._share_macos_system_picker = lambda ps, offer_jpeg=True: calls.append(("picker", ps, offer_jpeg)) or True
v._share_macos_services_menu = lambda ps: calls.append(("menu", ps)) or True
fin = types.MethodType(M.RAWImageViewer._on_macos_system_picker_finished, v)


class P:
    def __init__(self, out):
        self.out = out

    def readAllStandardOutput(self):
        return self.out.encode()

    def readAllStandardError(self):
        return b""


for out, want in (
    ("ACTION:jpeg", ("picker", ["/tmp/a_proxy.jpg"], False)),
    ("ACTION:more", ("menu", ["/x/a.CR3"])),
    ("garbage", ("menu", ["/x/a.CR3"])),
):
    calls.clear()
    pr = P(out)
    v._macos_share_picker_proc = pr
    fin(pr, 0)
    assert calls and calls[0] == want, (out, calls)
print("  OK   JPEG / More / error routing")

if sys.platform == "darwin" and os.environ.get("RAWVIEWER_TEST_GUI_SHARE") == "1":
    # Same as the app: the script goes in on stdin.
    r = subprocess.run(["osascript", "-l", "JavaScript", "-"], input=build_share_picker_jxa_script(
        [os.path.abspath(__file__)], (400, 300), timeout_sec=2), capture_output=True, text=True, timeout=30)
    assert parse_share_picker_result(r.stdout)[0] == "timeout", (r.stdout, r.stderr)
    print("  OK   real picker opened and timed out")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py"), encoding="utf-8").read()
assert 'proc.start("osascript", ["-l", "JavaScript", "-"])' in src and "proc.closeWriteChannel()" in src
assert "picker.kill()" in src  # closeEvent ends an open picker
print("  OK   script sent on stdin; open picker ended on quit")
print("ALL SYSTEM SHARE PICKER TESTS PASSED")
