#!/usr/bin/env python3
"""Share to AI agent: the server answers a real client over stdin/stdout, and each
assistant is opened the way it needs. No assistant is ever started here."""
import json
import os
import shlex
import subprocess
import sys
import tempfile

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, SRC)
from PIL import Image

import rawviewer_share_agent as agent

failures = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}{'' if ok else f'  {detail}'}")
    if not ok:
        failures.append(label)


# Awkward on purpose; Windows does not allow the double quote.
tmp = tempfile.mkdtemp(prefix="rv share ' " if sys.platform == "win32" else "rv share '\" ")
home = os.path.join(tmp, "home")
photos = os.path.join(tmp, "照片 a&b")
os.makedirs(home)
os.makedirs(photos)
photo = os.path.join(photos, "a.jpg")

# A made-up photo with a made-up place in EXIF and XMP.
exif = Image.Exif()
exif.get_ifd(0x8825).update({1: "N", 2: (1.0, 2.0, 3.0), 3: "E", 4: (4.0, 5.0, 6.0)})
XMP = b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><p exif:GPSLatitude="1,2N"/></x:xmpmeta>'
Image.effect_noise((3000, 2000), 40).convert("RGB").save(photo, exif=exif, xmp=XMP)
raw = open(photo, "rb").read()
check("the test photo has a place", b"GPSLatitude" in raw and Image.open(photo).getexif().get_ifd(0x8825))

share = os.path.join(tmp, "share")
preview = os.path.join(share, "preview_01.jpg")
check("a preview is made", agent.bake_preview_jpeg(photo, preview))
with Image.open(preview) as im:
    check("it is preview size", max(im.size) == agent.PREVIEW_LONG_EDGE, im.size)
    check("without EXIF or XMP", not im.getexif() and "xmp" not in im.info and "exif" not in im.info, im.info.keys())
check("and no trace of the place", b"GPSLatitude" not in open(preview, "rb").read())
bad = os.path.join(share, "bad.jpg")
with open(bad, "wb") as f:
    f.write(b"\xff\xd8 broken" + XMP)
check("a preview that cannot be cleaned is removed", not agent.write_clean_preview(bad, bad) and not os.path.exists(bad))

SECRET = 'make it warm"; touch INJECTED; `x` $(y) %PATH%'
ticket = agent.build_ticket(source_path=photo, preview_path=preview, folder_root=photos, description=SECRET)
agent.write_ticket_sidecars(ticket, share)
config = json.load(open(os.path.join(share, "mcp.json")))
check("nothing Gemini CLI blocks is needed", "PYTHONPATH" not in config["mcpServers"]["rawviewer"]["env"])
for own in (".cursor/mcp.json", ".gemini/settings.json"):
    check(f"{own} has the same settings", config == json.load(open(os.path.join(share, own))))
check("nothing is written next to the photos", os.listdir(photos) == ["a.jpg"], os.listdir(photos))
prompt = open(os.path.join(share, "prompt.md"), encoding="utf-8").read()
check("the prompt has the description and says where the settings are", SECRET in prompt and os.path.join(share, "mcp.json") in prompt)


# --- the server, started exactly as the settings file says --------------------
def start(spec):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RAWVIEWER", "PYTHON"))}
    env.update({"HOME": home, "USERPROFILE": home, "QT_QPA_PLATFORM": "offscreen"}, **spec["env"])
    return subprocess.Popen(
        [spec["command"], *spec["args"]], cwd=home, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def talk(spec, messages):
    server = start(spec)
    out, err = server.communicate(b"".join(messages), timeout=120)
    return out, err.decode("utf-8", "replace"), server.returncode


def line(method=None, id=None, **params):
    msg = {"jsonrpc": "2.0", "method": method, "params": params}
    if id is not None:
        msg["id"] = id
    return json.dumps(msg).encode() + b"\n"


def session(spec, label):
    out, err, code = talk(spec, [
        line("initialize", 1, protocolVersion="2025-06-18", capabilities={}, clientInfo={"name": "t", "version": "1"}),
        line("notifications/initialized"),
        line("tools/list", 2),
        line("tools/call", 3, name="list_photos", arguments={}),
        line("tools/call", 4, name="set_adjustments", arguments={"path": "a.jpg", "adjustments": {"Exposure2012": 1.0}}),
        line("tools/call", 5, name="get_preview", arguments={"path": "a.jpg", "long_edge": 300}),
        b"not json\n",
        line("no/such", 6),
        line("initialize", 7, protocolVersion="1999-01-01"),
        b'[{"jsonrpc":"2.0","id":8,"method":"ping"}]\n',
        line("tools/call", 9, name="get_photo", arguments={"path": "../secret"}),
    ])
    lines = out.split(b"\n")
    check(f"{label}: ends cleanly when the client leaves", code == 0 and lines[-1] == b"", err[-600:])
    try:
        replies = [json.loads(x) for x in lines[:-1]]
    except ValueError:
        check(f"{label}: every line is one message", False, out[:300])
        return
    check(f"{label}: one line per answer", len(replies) == 10, len(replies))
    by_id = {r.get("id"): r for r in replies if isinstance(r, dict)}
    check(f"{label}: agrees on the version asked for", by_id[1]["result"]["protocolVersion"] == "2025-06-18")
    check(f"{label}: or offers its own", by_id[7]["result"]["protocolVersion"] == "2025-06-18")
    tools = by_id[2]["result"]["tools"]
    check(f"{label}: lists its tools", len(tools) == 13 and all(t["inputSchema"]["type"] == "object" for t in tools))
    check(f"{label}: finds the photo", '"a.jpg"' in by_id[3]["result"]["content"][0]["text"])
    sidecars = [n for n in os.listdir(photos) if n.lower().endswith(".xmp")]
    edited = sidecars and "Exposure2012" in open(os.path.join(photos, sidecars[0]), encoding="utf-8").read()
    check(f"{label}: edits it", edited and not by_id[4]["result"]["isError"], os.listdir(photos))
    check(f"{label}: never touches the photo", open(photo, "rb").read() == raw)
    image = by_id[5]["result"]["content"][-1]
    check(f"{label}: returns a picture", image.get("mimeType") == "image/jpeg" and image["data"].startswith("/9j/"), str(by_id[5])[:300])
    check(f"{label}: reports broken JSON", by_id[None]["error"]["code"] == -32700)
    check(f"{label}: and unknown requests", by_id[6]["error"]["code"] == -32601)
    check(f"{label}: accepts a batch", [r["id"] for r in replies if isinstance(r, list) for r in r] == [8])
    check(f"{label}: stays inside the photo folder", by_id[9]["result"]["isError"])


spec = config["mcpServers"]["rawviewer"]
session(spec, "server")
app = os.environ.get("RAWVIEWER_TEST_APP")  # A packaged app, to try the same on it.
packaged = {"command": app or sys.executable, "args": ([] if app else [os.path.join(SRC, "main.py")]) + ["--mcp-server", "--root", photos], "env": {}}
session(packaged, "app --mcp-server")

body = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
out, err, _ = talk(spec, [b"Content-Length: %d\r\n\r\n" % len(body) + body])
check("clients made for 3.2 still get headers", out.startswith(b"Content-Length: ") and out.endswith(b'"result":{}}'), out)

noisy = (
    "from rawviewer_mcp.stdio_guard import claim_stdout\n"
    "import os, sys\ns = claim_stdout()\nprint('noise')\nos.write(1, b'native noise')\ns.write(b'message')\ns.flush()\n"
)
run = subprocess.run([sys.executable, "-c", noisy], env=dict(os.environ, PYTHONPATH=SRC), capture_output=True)
check("stray output goes to stderr", run.stdout == b"message" and b"native noise" in run.stderr, run)

# --- opening the assistants (nothing is started) ------------------------------
started = []
if sys.platform.startswith("linux"):
    import linux_desktop

    # A build machine has no terminal program, and then nothing would be opened.
    linux_desktop._TERMINALS = (("sh", ("-e",)),)
real_run = agent._run
agent._run = lambda cmd, **kw: started.append((list(cmd), kw)) or True
agent.find_claude = lambda: "/opt/my tools/claude"
agent.find_cursor_agent = lambda: "/opt/my tools/cursor-agent"
agent.find_cursor = lambda: "/opt/my tools/cursor"
agent.find_gemini = lambda: "/opt/my tools/gemini"
real_platform = sys.platform
check("installed assistants are offered, then copying", [a for a, _ in agent.available_agents()] == ["claude", "gemini", "cursor", "cursor-agent", "copy"])

agent.sys.platform = "darwin"
for name, expected in {
    "claude": ["/opt/my tools/claude", agent._READ_PROMPT, "--mcp-config", "mcp.json"],
    "cursor-agent": ["/opt/my tools/cursor-agent", agent._READ_PROMPT],
    "gemini": ["/opt/my tools/gemini", "-i", agent._READ_PROMPT],
}.items():
    started.clear()
    result = agent.launch_agent(share, name)
    text = open(os.path.join(share, "start.command"), encoding="utf-8").read().splitlines()
    check(f"Mac: {name} opens in Terminal", started[0][0][:3] == ["/usr/bin/open", "-a", "Terminal"] and result == {"method": name, "clipboard": ""})
    check(f"Mac: {name} gets its arguments whole", shlex.split(text[-1]) == ["exec", *expected], text[-1])
    check(f"Mac: {name} starts in the share folder", shlex.split(text[1])[1] == share)
    check(f"{name}: the description is not in a command", "INJECTED" not in "\n".join(text) + str(started))

agent.sys.platform = "win32"
started.clear()
agent.launch_agent(share, "claude")
cmd, kw = started[0]
text = open(os.path.join(share, "start.cmd"), "rb").read()
check("Windows: opens a console in the share folder", cmd[1:] == ["/k", ".\\start.cmd"] and kw["console"] and kw["cwd"] == share)
check("Windows: the program comes from the environment", kw["env"]["RAWVIEWER_AGENT"] == "/opt/my tools/claude" and b'call "%RAWVIEWER_AGENT%"' in text and b"INJECTED" not in text)
if real_platform == "win32":
    # A stand-in assistant, really started, on a PC that does not look for programs
    # in the current folder.
    tools = os.path.join(tmp, "工具 a&b")
    os.makedirs(tools)
    with open(os.path.join(tools, "claude.cmd"), "w", newline="\r\n") as f:
        f.write('@echo off\n(echo %~1\necho %~2\necho %~3)> "%~dp0got.txt"\nexit\n')
    env = dict(kw["env"], RAWVIEWER_AGENT=os.path.join(tools, "claude.cmd"), NoDefaultCurrentDirectoryInExePath="1")
    subprocess.run(cmd, cwd=share, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    got = os.path.join(tools, "got.txt")
    got = open(got).read().splitlines() if os.path.exists(got) else None
    check("Windows: the assistant starts with its arguments whole", got == [agent._READ_PROMPT, "--mcp-config", "mcp.json"], got)
agent.sys.platform = real_platform

started.clear()
result = agent.launch_agent(share, "cursor")
check("Cursor opens the share folder", started[0][0] == ["/opt/my tools/cursor", "--new-window", share, os.path.join(share, "prompt.md")])
check("and there is something to paste", result == {"method": "cursor", "clipboard": agent._READ_PROMPT})
started.clear()
result = agent.launch_agent(share, "copy")
check("Copy starts nothing", not started and result["method"] == "copy" and result["clipboard"] == prompt)
agent._run = lambda *a, **k: False
check("a failed start is not called a success", agent.launch_agent(share, "claude")["method"] == "copy")
agent._run = real_run
check("a missing program is not a crash", agent._run([os.path.join(tmp, "missing")]) is False)

# --- the whole path behind the Share button -----------------------------------
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication, QDialog

qt = QApplication.instance() or QApplication(sys.argv[:1])
import i18n
import main as mainmod
import rawviewer_ui.share_agent_dialog as dialog_module

agent._run = lambda cmd, **kw: started.append((list(cmd), kw)) or True
agent.tempfile = type("T", (), {"gettempdir": staticmethod(lambda: tmp)})
second = os.path.join(photos, "b.jpg")
Image.new("RGB", (400, 300), (10, 90, 160)).save(second)


class Settings(dict):
    def value(self, key, default=None):
        return self.get(key, default)

    setValue = dict.__setitem__


class Status:
    text = ""

    def showMessage(self, text, ms=0):
        self.text = i18n.translate_message(text)


class RunNow:
    def start(self, worker):
        worker.run()


settings = Settings()
viewer = type("Viewer", (), {})()
viewer.status_bar = Status()
viewer.get_settings = lambda: settings
viewer.current_folder = photos
viewer.current_file_path = photo
viewer.current_pixmap = QPixmap(photo)
V = mainmod.RAWImageViewer
for name in ("_share_paths_to_ai_agent", "_ai_share_preview_from_current_pixmap", "_pixmap_as_seen", "_finish_ai_share", "_on_ai_share_previews_ready", "_open_ai_share", "_tell_ai_result"):
    setattr(viewer, name, getattr(V, name).__get__(viewer))
mainmod._get_bg_thread_pool = lambda: RunNow()
Dialog = dialog_module.ShareToAgentDialog


def press_share(choice, paths):
    def accept(self):
        self.agent_combo.setCurrentIndex(self.agent_combo.findData(choice))
        self.desc_edit.setPlainText("made-up wish")
        self.share_only_radio.setChecked(True)
        return QDialog.DialogCode.Accepted

    Dialog.exec = accept
    # The worker's result is a Qt signal to a plain object, so parent it to nothing.
    ShareDialog = type("D", (Dialog,), {"__init__": lambda self, parent=None, **kw: Dialog.__init__(self, None, **kw)})
    dialog_module.ShareToAgentDialog = ShareDialog
    started.clear()
    QApplication.clipboard().clear()
    viewer._share_paths_to_ai_agent(paths)
    qt.processEvents()


for language in ("en", "zh_TW", "ja"):
    i18n.set_language(language)
    seen = {}
    for choice in ("claude", "gemini", "cursor-agent", "cursor", "copy"):
        press_share(choice, [photo])
        seen[choice] = viewer.status_bar.text
        copied = QApplication.clipboard().text()
        check(f"{language}: {choice} is opened", bool(started) == (choice != "copy"), started)
        check(f"{language}: {choice} copies what it needs", ("made-up wish" in copied, copied == agent._READ_PROMPT) == (choice == "copy", choice == "cursor"), copied[:80])
        check(f"{language}: {choice} is remembered", settings[agent.SETTINGS_AGENT_KEY] == choice)
    if language == "en":
        english = seen
    else:
        check(f"{language}: every message is translated", all(seen[c] != english[c] for c in seen), seen)
i18n.set_language("en")

made = sorted(os.listdir(os.path.join(tmp, "rawviewer_ai_share")))
with Image.open(os.path.join(tmp, "rawviewer_ai_share", made[-1], "preview_01.jpg")) as im:
    check("the photo on screen is shared at preview size, clean", max(im.size) == agent.PREVIEW_LONG_EDGE and not im.getexif())
broken = os.path.join(photos, "c.jpg")
with open(broken, "wb") as f:
    f.write(b"\xff\xd8 broken")
press_share("claude", [photo, second, broken])
check("a photo without a preview is mentioned", "Shared 2 of 3" in viewer.status_bar.text, viewer.status_bar.text)
i18n.set_language("zh_TW")
press_share("claude", [photo, second, broken])
check("in Chinese too", "Shared" not in viewer.status_bar.text and "Opening" not in viewer.status_bar.text, viewer.status_bar.text)
i18n.set_language("en")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
