"""Share the current photo(s) to an AI agent: preview JPEG + ticket, never the RAW.

Editing instructions are **per photo** (or a group override for this share),
not an app-wide style preset. Persistence is a small JSON sidecar next to the
file (``DSC01234.ARW.rawviewer-ai.json``). Catalog XMP already owns rating /
label / ``dc:subject`` keywords and does **not** write ``dc:description``;
using that field would collide with camera/IPTC captions, so this sidecar is
the source of truth.

QSettings ``ai_share/style_brief`` is only an optional *template* the user
can insert — it is not applied to every share.

Qt-free so tests can round-trip tickets without a GUI.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, MutableMapping, Optional, Sequence

SETTINGS_TEMPLATE_KEY = "ai_share/style_brief"
DESCRIPTION_MAX = 4096
SIDECAR_SUFFIX = ".rawviewer-ai.json"

MODE_MCP_EDIT = "mcp_edit"
MODE_GENERATE = "generate"
SHARE_MODES = (MODE_MCP_EDIT, MODE_GENERATE)

INSTRUCTIONS_MCP_EDIT = (
    "Mode: mcp_edit. Use the rawviewer MCP server only: get_photo, get_preview, "
    "set_adjustments, auto_adjust, export_jpeg. Non-destructive XMP. "
    "Follow the description for this photo or group (how to grade). "
    "Do not generate pixels, delete files, or overwrite the RAW."
)
INSTRUCTIONS_GENERATE = (
    "Mode: generate. Use the attached/preview JPEG plus the description as "
    "the brief. You (the model) generate a NEW derivative image — RAWviewer "
    "is not running a generative model. Save as a new JPEG next to the source "
    "(e.g. {name}_gen.jpg) with the rawviewer MCP tool save_derivative: "
    "write the picture into this share folder and pass its name as image_file. "
    "Do not overwrite the RAW."
)
DEFAULT_INSTRUCTIONS = INSTRUCTIONS_MCP_EDIT

TICKET_FILENAME = "ticket.json"
PROMPT_FILENAME = "prompt.md"
MCP_CONFIG_FILENAME = "mcp.json"
MCP_SERVER_NAME = "rawviewer"
SHARED_PHOTOS_FILENAME = "photos.json"  # As in rawviewer_mcp.paths.

# With more photos than this the assistant works from thumbnail sheets, and no
# preview files are made.
BATCH_ABOVE = 8

# Where a share can go, in the order offered.
AGENT_CLAUDE = "claude"
AGENT_CURSOR_CLI = "cursor-agent"
AGENT_CURSOR = "cursor"
AGENT_GEMINI = "gemini"
AGENT_COPY = "copy"
SETTINGS_AGENT_KEY = "ai_share/agent"

PREVIEW_LONG_EDGE = 2048

# Back-compat aliases (template clamp / old call sites).
STYLE_BRIEF_MAX = DESCRIPTION_MAX
NOTE_MAX = DESCRIPTION_MAX
SETTINGS_STYLE_BRIEF_KEY = SETTINGS_TEMPLATE_KEY


class SharePathError(ValueError):
    """Source photo is missing or outside the folder root."""


def _norm_real(path: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def is_within_root(root: str, path: str) -> bool:
    root_n = _norm_real(root)
    path_n = _norm_real(path)
    if path_n == root_n:
        return True
    return path_n.startswith(root_n + os.sep)


def folder_root_for_photo(source_path: str, current_folder: str | None = None) -> str:
    """Folder MCP should sandbox to: open folder if the photo is inside it."""
    source = os.path.abspath(source_path)
    if current_folder:
        folder = os.path.abspath(current_folder)
        if os.path.isdir(folder) and is_within_root(folder, source):
            return _norm_real(folder)
    parent = os.path.dirname(source)
    if not parent or not os.path.isdir(parent):
        raise SharePathError(f"Photo folder is missing: {source_path}")
    return _norm_real(parent)


def folder_root_for_photos(
    source_paths: Sequence[str], current_folder: str | None = None
) -> str:
    paths = [os.path.abspath(p) for p in source_paths if p]
    if not paths:
        raise SharePathError("No photos to share")
    if current_folder:
        folder = os.path.abspath(current_folder)
        if os.path.isdir(folder) and all(is_within_root(folder, p) for p in paths):
            return _norm_real(folder)
    return folder_root_for_photo(paths[0], current_folder)


def assert_source_in_folder(source_path: str, folder_root: str) -> str:
    if not source_path or not str(source_path).strip():
        raise SharePathError("Source path is required")
    if not os.path.isfile(source_path):
        raise SharePathError(f"Source photo does not exist: {source_path}")
    if not folder_root or not os.path.isdir(folder_root):
        raise SharePathError(f"Folder root is not a directory: {folder_root}")
    resolved = _norm_real(source_path)
    if not is_within_root(folder_root, resolved):
        raise SharePathError("Source photo is outside the folder root")
    return resolved


def clamp_description(text: str | None) -> str:
    return str(text or "").strip()[:DESCRIPTION_MAX]


def normalize_share_mode(mode: str | None) -> str:
    text = str(mode or MODE_MCP_EDIT).strip().lower()
    if text in ("generate", "gen", "image_gen", "image-generation"):
        return MODE_GENERATE
    return MODE_MCP_EDIT


def instructions_for_mode(mode: str | None) -> str:
    if normalize_share_mode(mode) == MODE_GENERATE:
        return INSTRUCTIONS_GENERATE
    return INSTRUCTIONS_MCP_EDIT


def suggested_derivative_path(source_path: str) -> str:
    raw = os.path.abspath(source_path)
    if os.path.lexists(raw):
        raw = _norm_real(raw)
    stem, _ext = os.path.splitext(raw)
    return stem + "_gen.jpg"


def clamp_style_brief(text: str | None) -> str:
    return clamp_description(text)


def clamp_note(text: str | None) -> str:
    return clamp_description(text)


def description_template_from_store(store: Any) -> str:
    """Optional insert-only template (QSettings or dict). Not auto-applied."""
    raw = ""
    if store is None:
        raw = ""
    elif hasattr(store, "value"):
        raw = store.value(SETTINGS_TEMPLATE_KEY, "") or ""
    elif isinstance(store, Mapping):
        raw = store.get(SETTINGS_TEMPLATE_KEY, "") or ""
    return clamp_description(str(raw))


def save_description_template_to_store(store: Any, text: str | None) -> str:
    value = clamp_description(text)
    if store is None:
        return value
    if hasattr(store, "setValue"):
        store.setValue(SETTINGS_TEMPLATE_KEY, value)
        sync = getattr(store, "sync", None)
        if callable(sync):
            sync()
    elif isinstance(store, MutableMapping):
        store[SETTINGS_TEMPLATE_KEY] = value
    return value


def style_brief_from_store(store: Any) -> str:
    return description_template_from_store(store)


def save_style_brief_to_store(store: Any, text: str | None) -> str:
    return save_description_template_to_store(store, text)


def ai_sidecar_path(photo_path: str) -> str:
    """``photo.ext.rawviewer-ai.json`` next to the file (not the XMP sidecar)."""
    return os.path.abspath(photo_path) + SIDECAR_SUFFIX


def load_photo_description(photo_path: str) -> str:
    sidecar = ai_sidecar_path(photo_path)
    if not os.path.isfile(sidecar):
        return ""
    try:
        with open(sidecar, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return ""
    if isinstance(data, dict):
        return clamp_description(data.get("description"))
    return ""


def save_photo_description(photo_path: str, text: str | None) -> str:
    """Write or remove the per-photo AI description sidecar. Does not touch XMP."""
    value = clamp_description(text)
    sidecar = ai_sidecar_path(photo_path)
    if not value:
        try:
            if os.path.isfile(sidecar):
                os.remove(sidecar)
        except OSError:
            pass
        return ""
    payload = {"description": value}
    dest_dir = os.path.dirname(sidecar)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)
    tmp = sidecar + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, sidecar)
    return value


def load_photo_descriptions(photo_paths: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in photo_paths:
        if not path:
            continue
        key = os.path.abspath(path)
        out[key] = load_photo_description(key)
    return out


def suggest_share_description(photo_paths: Sequence[str]) -> str:
    """Prefill: the shared sidecar text if every member has the same non-empty one."""
    texts = [load_photo_description(p) for p in photo_paths if p]
    nonempty = [t for t in texts if t]
    if not texts or not nonempty:
        return ""
    first = nonempty[0]
    if all(t == first for t in texts):
        return first
    return ""


def member_description_lines(photo_paths: Sequence[str], *, limit: int = 6) -> list[str]:
    lines: list[str] = []
    for path in photo_paths:
        if not path:
            continue
        text = load_photo_description(path)
        if not text:
            continue
        name = os.path.basename(path)
        one = " ".join(text.split())
        if len(one) > 100:
            one = one[:97] + "…"
        lines.append(f"{name}: {one}")
        if len(lines) >= limit:
            break
    return lines


def repo_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    if os.path.isdir(os.path.join(parent, "src")):
        return parent
    return here


def mcp_module_available() -> bool:
    try:
        import rawviewer_mcp  # noqa: F401

        return True
    except Exception:
        return os.path.isdir(os.path.join(repo_root(), "src", "rawviewer_mcp"))


def _python_executable() -> str:
    """The interpreter running RAWviewer, in its form that has stdin and stdout."""
    exe = sys.executable or "python3"
    folder, name = os.path.split(exe)
    if name.lower() == "pythonw.exe":
        console = os.path.join(folder, "python.exe")
        if os.path.isfile(console):
            return console
    return exe


def mcp_server_config(folder_root: str, share_dir: str = "") -> dict[str, Any]:
    """How an assistant starts RAWviewer's editing server: command, args, env."""
    folder = os.path.abspath(folder_root)
    env: dict[str, str] = {}
    if share_dir:
        env["RAWVIEWER_MCP_SHARE_DIR"] = os.path.abspath(share_dir)
    if getattr(sys, "frozen", False):
        return {
            "command": sys.executable,
            "args": ["--mcp-server", "--root", folder],
            "env": env,
        }
    if sys.platform == "win32":
        # The environment's DLL folders, which activation put on PATH.
        env["PATH"] = os.environ.get("PATH", "")
    return {
        "command": _python_executable(),
        # Not "-m rawviewer_mcp": that needs PYTHONPATH, which Gemini CLI refuses to set.
        "args": [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py"),
            "--mcp-server", "--root", folder,
        ],
        "env": env,
    }


def mcp_config(folder_root: str, share_dir: str = "") -> dict[str, Any]:
    """The file format Cursor and Claude Code share."""
    return {"mcpServers": {MCP_SERVER_NAME: mcp_server_config(folder_root, share_dir)}}


def cache_dir() -> str:
    path = os.path.join(tempfile.gettempdir(), "rawviewer_ai_share")
    os.makedirs(path, exist_ok=True)
    return path


def _cleanup_old_cache(max_age_sec: float = 48 * 3600) -> None:
    root = cache_dir()
    now = time.time()
    try:
        names = os.listdir(root)
    except OSError:
        return
    for name in names:
        path = os.path.join(root, name)
        try:
            if now - os.path.getmtime(path) > max_age_sec:
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
        except OSError:
            pass


def new_share_dir(stem: str = "photo") -> str:
    _cleanup_old_cache()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (stem or "photo"))[:40]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(cache_dir(), f"{safe}_{stamp}_{os.getpid()}")
    os.makedirs(path, exist_ok=True)
    return path


def write_clean_preview(src_path: str, dest_path: str) -> bool:
    """Write a preview-size JPEG holding pixels and color profile only.

    No EXIF or XMP is copied, so the place a photo was taken never reaches the
    assistant. On any failure ``dest_path`` is removed: nothing is shared.
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(src_path) as im:
            profile = im.info.get("icc_profile")
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.thumbnail((PREVIEW_LONG_EDGE, PREVIEW_LONG_EDGE), Image.Resampling.LANCZOS)
            clean = Image.new("RGB", im.size)
            clean.paste(im)
        extra = {"icc_profile": profile} if profile else {}
        clean.save(dest_path, format="JPEG", quality=90, optimize=True, **extra)
        return is_jpeg_file(dest_path)
    except Exception:
        try:
            os.remove(dest_path)
        except OSError:
            pass
        return False


def bake_preview_jpeg(src_path: str, dest_path: str) -> bool:
    """Write an attachable JPEG. Never copies RAW bytes to dest."""
    if not src_path or not os.path.isfile(src_path):
        return False
    dest_dir = os.path.dirname(dest_path)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)
    try:
        from share_payload import needs_jpeg_proxy, write_jpeg_proxy

        if needs_jpeg_proxy(src_path):
            if not write_jpeg_proxy(src_path, dest_path):
                return False
            src_path = dest_path
    except Exception:
        return False
    return write_clean_preview(src_path, dest_path)


def is_jpeg_file(path: str) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(2) == b"\xff\xd8"
    except OSError:
        return False


def _relpath_under(source: str, folder: str) -> str:
    try:
        rel = os.path.relpath(source, folder)
    except ValueError:
        rel = os.path.basename(source)
    return rel.replace("\\", "/")


def build_ticket(
    *,
    source_path: str,
    preview_path: str,
    folder_root: str | None = None,
    current_folder: str | None = None,
    description: str | None = "",
    photo_description: str | None = None,
    note: str | None = None,
    instructions: str | None = None,
    mode: str | None = MODE_MCP_EDIT,
) -> dict[str, Any]:
    """One-photo share ticket. ``description`` is what the agent should follow."""
    source = os.path.abspath(source_path)
    folder = folder_root or folder_root_for_photo(source, current_folder)
    source = assert_source_in_folder(source, folder)
    preview = os.path.abspath(preview_path)
    if not is_jpeg_file(preview):
        raise SharePathError("Preview JPEG is required; RAW bytes are not shared")
    desc = clamp_description(description)
    if not desc:
        desc = clamp_description(note)
    stored = (
        clamp_description(photo_description)
        if photo_description is not None
        else load_photo_description(source)
    )
    share_mode = normalize_share_mode(mode)
    instr = (instructions or instructions_for_mode(share_mode)).strip()
    return {
        "source_path": source,
        "preview_path": preview,
        "folder_root": os.path.abspath(folder),
        "description": desc,
        "photo_description": stored,
        "mode": share_mode,
        "instructions": instr,
        "derivative_path": suggested_derivative_path(source),
        "source_relpath": _relpath_under(source, folder),
        "mcp_available": mcp_module_available(),
    }


def build_share_tickets(
    items: Sequence[tuple[str, str]],
    *,
    description: str,
    folder_root: str | None = None,
    current_folder: str | None = None,
    instructions: str | None = None,
    mode: str | None = MODE_MCP_EDIT,
) -> list[dict[str, Any]]:
    """Tickets for a share batch. Every ticket gets the same share ``description``."""
    if not items:
        raise SharePathError("No photos to share")
    sources = [src for src, _prev in items]
    folder = folder_root or folder_root_for_photos(sources, current_folder)
    desc = clamp_description(description)
    share_mode = normalize_share_mode(mode)
    instr = instructions or instructions_for_mode(share_mode)
    tickets: list[dict[str, Any]] = []
    for source, preview in items:
        tickets.append(
            build_ticket(
                source_path=source,
                preview_path=preview,
                folder_root=folder,
                description=desc,
                instructions=instr,
                mode=share_mode,
            )
        )
    return tickets


def build_batch_ticket(tickets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not tickets:
        raise SharePathError("No photos to share")
    first = dict(tickets[0])
    desc = clamp_description(first.get("description"))
    folder = str(first.get("folder_root") or "")
    share_mode = normalize_share_mode(first.get("mode"))
    return {
        "description": desc,
        "folder_root": folder,
        "mode": share_mode,
        "instructions": first.get("instructions") or instructions_for_mode(share_mode),
        "mcp_available": bool(first.get("mcp_available")),
        "photos": [dict(t) for t in tickets],
    }


def render_prompt_markdown(ticket: Mapping[str, Any]) -> str:
    desc = str(ticket.get("description") or "").strip() or "(none — ask the user)"
    photos = ticket.get("photos")
    if not isinstance(photos, list) or not photos:
        photos = [ticket]
    share_mode = normalize_share_mode(ticket.get("mode"))
    share_dir = str(ticket.get("share_dir") or "")
    if share_mode == MODE_GENERATE:
        loop = (
            "Use the preview JPEG(s) below as image input. Follow the "
            f"description. Write the new picture into the share folder `{share_dir}`, "
            "then copy it next to the photo with the MCP tool `save_derivative` "
            "(`source` = the photo, `image_file` = the picture's name). Do not "
            "overwrite the RAW. RAWviewer is not running a generative model."
        )
        title = "# RAWviewer — generate a new image\n"
    else:
        loop = (
            "Typical loop: `get_photo` → `get_preview` → `set_adjustments` or "
            "`auto_adjust` → `get_preview`. Optional `export_jpeg` (new file, "
            "do not replace the original). No generative pixels; sliders via XMP only.\n"
            "RAWviewer shows each change on the open photo within a moment."
        )
        title = "# RAWviewer — edit this photo (MCP)\n"
    lines = [
        title,
        f"mode: `{share_mode}`\n",
        f"{ticket.get('instructions') or instructions_for_mode(share_mode)}\n",
        f"{loop}\n",
        "## Description (this share)\n",
        f"{desc}\n",
        "## Paths\n",
    ]
    for i, photo in enumerate(photos, start=1):
        stored = str(photo.get("photo_description") or "").strip()
        extra = f"\n  - saved on photo: {stored}" if stored and stored != desc else ""
        deriv = photo.get("derivative_path") or suggested_derivative_path(
            str(photo.get("source_path") or "")
        )
        lines.append(
            f"{i}. `{photo.get('source_path')}`\n"
            f"  - preview JPEG: `{photo.get('preview_path')}`\n"
            f"  - MCP path: `{photo.get('source_relpath') or photo.get('source_path')}`\n"
            f"  - derivative (generate): `{deriv}`"
            f"{extra}\n"
        )
    lines.extend(
        [
            f"- folder root (`RAWVIEWER_MCP_ROOT`): `{ticket.get('folder_root')}`\n",
            f"## The `{MCP_SERVER_NAME}` MCP server\n",
            "It is already set up when RAWviewer opened this conversation. If its "
            "tools are missing, ask the user to add the configuration in "
            f"`{os.path.join(share_dir, MCP_CONFIG_FILENAME)}`; do not edit the photo "
            "files directly.\n",
        ]
    )
    return "\n".join(lines)


def write_connection_files(folder_root: str, share_dir: str, photos: Sequence[str]) -> None:
    """How each assistant finds the server, and the only photos it may open."""
    config = mcp_config(folder_root, share_dir)
    # Claude Code gets the first by name; the others read theirs in the folder they open.
    for name in (
        MCP_CONFIG_FILENAME,
        os.path.join(".cursor", MCP_CONFIG_FILENAME),
        os.path.join(".gemini", "settings.json"),
    ):
        path = os.path.join(share_dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)
            fh.write("\n")
    with open(os.path.join(share_dir, SHARED_PHOTOS_FILENAME), "w", encoding="utf-8") as fh:
        root = _norm_real(folder_root)
        json.dump([_relpath_under(_norm_real(p), root) for p in photos], fh, ensure_ascii=False)


def write_folder_share(
    photos: Sequence[str], folder_root: str, share_dir: str, description: str
) -> int:
    """A share of many photos: instructions only, the assistant asks for thumbnails.

    Returns how many photos are in it; those outside ``folder_root`` are left out.
    """
    inside = [p for p in photos if is_within_root(folder_root, p)]
    if not inside:
        raise SharePathError("No photos to share")
    write_connection_files(folder_root, share_dir, inside)
    desc = clamp_description(description) or (
        "(none: ask the user what look they want before changing anything)"
    )
    text = f"""# RAWviewer: edit {len(inside)} photos

Use only the `{MCP_SERVER_NAME}` MCP tools. They change XMP files, never the photos.

## What the user wants

{desc}

## How to work

1. Look at every page of `contact_sheet`. Group the photos by scene and light.
2. In each group pick one typical, well exposed photo. Edit it with `set_adjustments`
   (or start with `auto_adjust`) and check it with `get_preview` until it is right.
3. Give that look to the rest of the group with `copy_adjustments`. It evens out the
   exposure. Photos taken in different light are separate groups. Do not edit similar photos one by one.
4. Check the results with `contact_sheet`. Compare groups too, so the set belongs
   together. Correct only the photos that stand out.
5. Tell the user in a few lines what you did and which photos deserve a look.

- Leave ratings, labels and keywords alone, and do not export, unless the user asks.
- Photos marked "edited" already have the user's edits. Copying replaces their color
  and light. If many are, ask the user first whether to include them.
- `undo_changes` returns photos to how they were, and so does Tools > Undo AI edits
  in RAWviewer. Photos the user changed in the meantime stay as they are.
- If the tools are missing, ask the user to add the server in
  `{os.path.join(share_dir, MCP_CONFIG_FILENAME)}`. Do not edit the files directly.
"""
    with open(os.path.join(share_dir, PROMPT_FILENAME), "w", encoding="utf-8") as fh:
        fh.write(text)
    return len(inside)


def write_ticket_sidecars(ticket: Mapping[str, Any], dest_dir: str) -> dict[str, str]:
    os.makedirs(dest_dir, exist_ok=True)
    ticket = dict(ticket)
    ticket["share_dir"] = os.path.abspath(dest_dir)
    members = ticket.get("photos") or [ticket]
    write_connection_files(
        str(ticket.get("folder_root") or ""), dest_dir, [str(m["source_path"]) for m in members]
    )
    ticket_path = os.path.join(dest_dir, TICKET_FILENAME)
    prompt_path = os.path.join(dest_dir, PROMPT_FILENAME)
    with open(ticket_path, "w", encoding="utf-8") as fh:
        json.dump(dict(ticket), fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    photos = ticket.get("photos") if isinstance(ticket.get("photos"), list) else None
    extra: list[str] = []
    if photos and len(photos) > 1:
        for i, photo in enumerate(photos, start=1):
            per = os.path.join(dest_dir, f"ticket_{i:02d}.json")
            with open(per, "w", encoding="utf-8") as fh:
                json.dump(dict(photo), fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            extra.append(per)
    with open(prompt_path, "w", encoding="utf-8") as fh:
        fh.write(render_prompt_markdown(ticket))
    out = {"ticket_path": ticket_path, "prompt_path": prompt_path}
    if extra:
        out["per_photo_tickets"] = extra
    return out


def persist_share_descriptions(
    source_paths: Sequence[str], description: str, *, save_on_photos: bool
) -> None:
    if not save_on_photos:
        return
    text = clamp_description(description)
    for path in source_paths:
        if path and os.path.isfile(path):
            save_photo_description(path, text)


def _find_program(name: str, *extras: str) -> Optional[str]:
    """Look on PATH, then in the usual places: apps opened from the Dock or
    Start menu do not get the PATH a terminal has."""
    found = shutil.which(name)
    if found:
        return found
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, ".local", "bin", name),
        os.path.join("/usr/local/bin", name),
        os.path.join("/opt/homebrew/bin", name),
        *extras,
    ]
    if sys.platform == "win32":
        candidates = [
            os.path.join(home, ".local", "bin", name + ".exe"),
            os.path.join(os.environ.get("APPDATA", ""), "npm", name + ".cmd"),
            *extras,
        ]
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def find_claude() -> Optional[str]:
    return _find_program("claude", os.path.expanduser("~/.claude/local/claude"))


def find_cursor_agent() -> Optional[str]:
    return _find_program("cursor-agent")


def find_gemini() -> Optional[str]:
    return _find_program("gemini")


def find_cursor() -> Optional[str]:
    if sys.platform == "win32":
        return _find_program(
            "cursor",
            os.path.join(
                os.environ.get("LOCALAPPDATA", ""),
                "Programs", "cursor", "resources", "app", "bin", "cursor.cmd",
            ),
        )
    return _find_program("cursor", "/Applications/Cursor.app/Contents/Resources/app/bin/cursor")


def available_agents() -> list[tuple[str, str]]:
    """(id, name) of the assistants on this computer, then copying by hand."""
    out: list[tuple[str, str]] = []
    if find_claude():
        out.append((AGENT_CLAUDE, "Claude Code"))
    if find_gemini():
        out.append((AGENT_GEMINI, "Gemini CLI"))
    if find_cursor():
        out.append((AGENT_CURSOR, "Cursor"))
    if find_cursor_agent():
        out.append((AGENT_CURSOR_CLI, "Cursor Agent"))
    out.append((AGENT_COPY, "Copy the instructions"))
    return out


# Constant on purpose: the user's description stays in prompt.md, so nothing they
# type is ever part of a command line.
_READ_PROMPT = f"Read {PROMPT_FILENAME} in this folder and do what it says."


def _run(cmd: Sequence[str], *, console: bool = False, **kwargs: Any) -> bool:
    """Start a program without waiting for it. Tests replace this."""
    if sys.platform == "win32":
        flag = "CREATE_NEW_CONSOLE" if console else "CREATE_NO_WINDOW"
        kwargs["creationflags"] = getattr(subprocess, flag, 0)
    else:
        kwargs["start_new_session"] = True  # It outlives RAWviewer.
        if sys.platform.startswith("linux"):
            from linux_desktop import child_env

            kwargs.setdefault("env", child_env())
    if not console:
        for stream in ("stdin", "stdout", "stderr"):
            kwargs[stream] = subprocess.DEVNULL
    try:
        subprocess.Popen(list(cmd), **kwargs)
        return True
    except OSError:
        return False


def _open_in_terminal(program: str, args: Sequence[str], share_dir: str) -> bool:
    """Run an assistant in a terminal window the user sees and can answer."""
    if sys.platform == "win32":
        script = os.path.join(share_dir, "start.cmd")
        # The program's path comes from the environment: batch files cannot
        # reliably hold folder names in other alphabets.
        with open(script, "w", encoding="ascii", newline="\r\n") as fh:
            quoted = " ".join(f'"{a}"' for a in args)
            fh.write(f'@echo off\ncall "%RAWVIEWER_AGENT%" {quoted}\n')
        env = dict(os.environ, RAWVIEWER_AGENT=program)
        return _run(
            # ".\\": some PCs are set not to look for programs in the current folder.
            [os.environ.get("ComSpec", "cmd.exe"), "/k", ".\\start.cmd"],
            console=True,
            cwd=share_dir,
            env=env,
        )
    script = os.path.join(share_dir, "start.command")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(
            "#!/bin/bash\n"
            f"cd {shlex.quote(share_dir)} || exit 1\n"
            f"exec {shlex.join([program, *args])}\n"
        )
    os.chmod(script, 0o700)
    if sys.platform == "darwin":
        return _run(["/usr/bin/open", "-a", "Terminal", script])
    from linux_desktop import terminal_command

    command = terminal_command(script)
    return bool(command) and _run(command, cwd=share_dir)


def launch_agent(share_dir: str, agent: str = "") -> dict[str, Any]:
    """Open the chosen assistant on ``share_dir``.

    ``method`` is where the share really went (``copy`` when nothing could be
    opened). ``clipboard`` is text the caller must put on the clipboard.
    """
    agents = [a for a, _name in available_agents()]
    if agent not in agents:
        agent = agents[0]
    if agent == AGENT_CLAUDE:
        program = find_claude()
        # The prompt goes first: --mcp-config takes every argument after it.
        args = [_READ_PROMPT, "--mcp-config", MCP_CONFIG_FILENAME]
        if program and _open_in_terminal(program, args, share_dir):
            return {"method": agent, "clipboard": ""}
    elif agent == AGENT_GEMINI:
        program = find_gemini()
        # -i starts with the prompt and stays open for the user's answers.
        if program and _open_in_terminal(program, ["-i", _READ_PROMPT], share_dir):
            return {"method": agent, "clipboard": ""}
    elif agent == AGENT_CURSOR_CLI:
        program = find_cursor_agent()
        if program and _open_in_terminal(program, [_READ_PROMPT], share_dir):
            return {"method": agent, "clipboard": ""}
    elif agent == AGENT_CURSOR:
        program = find_cursor()
        prompt_path = os.path.join(share_dir, PROMPT_FILENAME)
        if program and _run([program, "--new-window", share_dir, prompt_path]):
            # Cursor cannot be handed a message, so the user pastes it.
            return {"method": agent, "clipboard": _READ_PROMPT}
    with open(os.path.join(share_dir, PROMPT_FILENAME), encoding="utf-8") as fh:
        return {"method": AGENT_COPY, "clipboard": fh.read()}
