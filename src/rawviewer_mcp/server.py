"""MCP over stdio: one JSON message per line (specification 2025-06-18, transports)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from typing import Any

from . import __version__
from .paths import ENV_ROOT, PathSandboxError, resolve_root
from .service import McpToolError, RawviewerMcpService
from .stdio_guard import claim_stdout

# Stdio MCP must not write logs to stdout.
def _log(msg: str) -> None:
    sys.stderr.write(msg.rstrip() + "\n")
    sys.stderr.flush()


_PHOTO_REFS = {
    "type": "array",
    "items": {"type": ["string", "integer"]},
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "contact_sheet",
        "description": (
            "Start here with more than a few photos. One picture with up to 24 small numbered "
            "thumbnails, plus each number's file, time and exposure. Edited photos show "
            "their edits. Pass page for the next ones, or photos for chosen ones. The "
            "numbers stay the same during this conversation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "page": {"type": "integer", "description": "1 for the first (default)"},
                "photos": dict(_PHOTO_REFS, description="Sheet numbers or paths, at most 24"),
            },
        },
    },
    {
        "name": "copy_adjustments",
        "description": (
            "Copy one photo's edits to others of the same scene and light, and even out their "
            "exposure (up to 1 stop) from the camera settings, or measured brightness if there are "
            "none. Crop, straightening, masks and retouching of the others stay as "
            "they are. Far quicker than editing each photo. At most 40 targets per call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": ["string", "integer"],
                    "description": "Sheet number or path of the edited photo",
                },
                "targets": dict(_PHOTO_REFS, description="Sheet numbers or paths to change"),
                "match_exposure": {
                    "type": "boolean",
                    "default": True,
                    "description": "False keeps the source's exposure value for all, "
                    "e.g. when some are meant to be darker",
                },
            },
            "required": ["source", "targets"],
        },
    },
    {
        "name": "undo_changes",
        "description": (
            "Return photos to exactly how they were before this conversation, including "
            "the user's earlier edits. Leave photos out to undo everything."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"photos": dict(_PHOTO_REFS, description="Sheet numbers or paths")},
        },
    },
    {
        "name": "list_photos",
        "description": (
            "List photo files under the rooted folder (RAW + JPEG/TIFF/etc. "
            "the app already treats as photos). Optional glob and limit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "glob": {
                    "type": "string",
                    "description": "Optional glob relative to the folder root, e.g. '**/*.CR3'",
                },
                "limit": {"type": "integer", "description": "Max number of paths to return"},
            },
        },
    },
    {
        "name": "get_photo",
        "description": (
            "EXIF summary, rating, color label, keywords, and current adjustment "
            "dict (numeric sliders + notable string keys). Does not modify files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Photo path relative to the folder root"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "get_preview",
        "description": (
            "JPEG of the current edit (or as-shot if defaults). Long edge ~800–1200. "
            "Call after list/get and again after set_adjustments or auto_adjust."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "long_edge": {
                    "type": "integer",
                    "description": "Preview long edge in pixels (default 1000)",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "set_adjustments",
        "description": (
            "Partial patch of slider keys, clamped to SLIDER_SPECS ranges, written "
            "to the XMP sidecar. Never writes RAW pixels. No brush/heal masks in v1."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "adjustments": {
                    "type": "object",
                    "description": "Slider key → numeric value (partial patch)",
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["path", "adjustments"],
        },
    },
    {
        "name": "auto_adjust",
        "description": (
            "Same Auto as the app: white balance + Light (PV2012) + straighten. "
            "Does not bake P-key Reconstruct. Persists to XMP."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "reset_adjustments",
        "description": (
            "Write default sliders to XMP. Keeps rating, color label, and keywords."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "apply_preset",
        "description": "Apply a named XMP preset from the managed preset library.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "name": {"type": "string", "description": "Preset basename, e.g. look.xmp"},
            },
            "required": ["path", "name"],
        },
    },
    {
        "name": "set_catalog",
        "description": "Set rating (0–5), Lightroom color label, and/or keywords on the sidecar.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "rating": {"type": "integer", "minimum": 0, "maximum": 5},
                "label": {
                    "type": "string",
                    "description": "Red, Yellow, Green, Blue, Purple, or empty to clear",
                },
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "export_jpeg",
        "description": (
            "Bake a JPEG of the current edit to a path inside the folder root. "
            "Does not overwrite the original. GPS stripped by default (matches the app)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "dest": {
                    "type": "string",
                    "description": "Destination JPEG path relative to the folder root",
                },
                "strip_gps": {"type": "boolean", "default": True},
                "long_edge": {
                    "type": "integer",
                    "minimum": 16,
                    "description": "Longest side in pixels; the photo is only made smaller. Omit for full size",
                },
                "quality": {"type": "integer", "minimum": 1, "maximum": 100, "default": 92},
            },
            "required": ["path", "dest"],
        },
    },
    {
        "name": "save_derivative",
        "description": (
            "Save a generated JPEG/WebP as a NEW file under the folder root "
            "(e.g. {name}_gen.jpg). Never overwrites the RAW/source. Size cap 25 MB. "
            "Pass the picture as image_file (a file in the RAWviewer share folder; other "
            "formats are converted) or image_base64. Pass dest, or source to default to "
            "{name}_gen.jpg next to the photo."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "dest": {
                    "type": "string",
                    "description": "Destination path relative to the folder root (.jpg/.webp)",
                },
                "image_file": {
                    "type": "string",
                    "description": "Picture file inside the share folder, e.g. generated.png",
                },
                "image_base64": {
                    "type": "string",
                    "description": "JPEG or WebP bytes, base64-encoded",
                },
                "source": {
                    "type": "string",
                    "description": "Original photo; used to refuse overwrite and default dest",
                },
            },
        },
    },
]


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if k != "jpeg_bytes"}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, bytes):
        return None
    if isinstance(obj, float) and not math.isfinite(obj):
        return None  # JSON has no NaN or infinity.
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def dispatch_tool(svc: RawviewerMcpService, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = arguments or {}
    if name == "contact_sheet":
        return svc.contact_sheet(page=args.get("page"), photos=args.get("photos"))
    if name == "copy_adjustments":
        match = args.get("match_exposure")
        return svc.copy_adjustments(
            args.get("source", ""),
            args.get("targets") or [],
            match_exposure=match is None or bool(match),
        )
    if name == "undo_changes":
        return svc.undo_changes(args.get("photos"))
    if name == "list_photos":
        return svc.list_photos(glob=args.get("glob"), limit=args.get("limit"))
    if name == "get_photo":
        return svc.get_photo(args.get("path", ""))
    if name == "get_preview":
        return svc.get_preview(args.get("path", ""), long_edge=int(args.get("long_edge") or 1000))
    if name == "set_adjustments":
        return svc.set_adjustments(args.get("path", ""), args.get("adjustments") or {})
    if name == "auto_adjust":
        return svc.auto_adjust(args.get("path", ""))
    if name == "reset_adjustments":
        return svc.reset_adjustments(args.get("path", ""))
    if name == "apply_preset":
        return svc.apply_preset(args.get("path", ""), args.get("name", ""))
    if name == "set_catalog":
        return svc.set_catalog(
            args.get("path", ""),
            rating=args.get("rating"),
            label=args.get("label"),
            keywords=args.get("keywords"),
        )
    if name == "export_jpeg":
        strip = args.get("strip_gps")
        if strip is None:
            strip = True
        return svc.export_jpeg(
            args.get("path", ""),
            args.get("dest", ""),
            strip_gps=bool(strip),
            long_edge=args.get("long_edge"),
            quality=args.get("quality"),
        )
    if name == "save_derivative":
        return svc.save_derivative(
            str(args.get("dest") or ""),
            str(args.get("image_base64") or ""),
            source=str(args.get("source") or ""),
            image_file=str(args.get("image_file") or ""),
        )
    raise McpToolError(f"Unknown tool: {name}")


def _preview_content(result: dict[str, Any]) -> list[dict[str, Any]]:
    jpeg = result.get("jpeg_bytes") or b""
    meta = _json_safe(result)
    import base64

    return [
        {"type": "text", "text": json.dumps(meta, ensure_ascii=False)},
        {
            "type": "image",
            "data": base64.b64encode(jpeg).decode("ascii"),
            "mimeType": "image/jpeg",
        },
    ]


def tool_call_result(svc: RawviewerMcpService, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    try:
        result = dispatch_tool(svc, name, arguments)
    except (PathSandboxError, McpToolError, ValueError, FileNotFoundError) as exc:
        return {
            "content": [{"type": "text", "text": str(exc)}],
            "isError": True,
        }
    except Exception as exc:
        _log(traceback.format_exc())
        return {
            "content": [{"type": "text", "text": f"Internal error: {exc}"}],
            "isError": True,
        }
    if name in ("get_preview", "contact_sheet"):
        return {"content": _preview_content(result), "isError": False}
    return {
        "content": [{"type": "text", "text": json.dumps(_json_safe(result), ensure_ascii=False)}],
        "isError": False,
    }


# Newest first. A client asking for anything else is offered the first.
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


def _read_message(stdin) -> tuple[bytes | None, bool]:
    """Next raw message and whether it came with a ``Content-Length`` header.

    The specification uses one message per line. Earlier RAWviewer versions
    expected headers, so clients written for those still work.
    """
    while True:
        line = stdin.readline()
        if not line:
            return None, False
        if not line.strip():
            continue
        if not line.lower().startswith(b"content-"):
            return line, False
        length = 0
        while line.strip():
            key, _, value = line.partition(b":")
            if key.strip().lower() == b"content-length":
                length = int(value.strip() or b"0")
            line = stdin.readline()
        return stdin.read(length), True


def _write_message(stdout, payload: Any, *, headers: bool = False) -> None:
    # json.dumps escapes line breaks, so a message is always a single line.
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if headers:
        stdout.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stdout.write(raw + b"\n")
    stdout.flush()


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle_message(svc: RawviewerMcpService, msg: Any) -> dict[str, Any] | None:
    """Answer one request. Notifications and responses get no answer."""
    if not isinstance(msg, dict):
        return _error(None, -32600, "Invalid request")
    method = msg.get("method")
    if not isinstance(method, str) or "id" not in msg:
        return None
    msg_id = msg["id"]
    params = msg.get("params") or {}
    if not isinstance(params, dict):
        return _error(msg_id, -32602, "params must be an object")
    try:
        if method == "initialize":
            wanted = params.get("protocolVersion")
            result: dict[str, Any] = {
                "protocolVersion": wanted if wanted in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "rawviewer", "version": __version__},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOL_SCHEMAS}
        elif method == "tools/call":
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                return _error(msg_id, -32602, "arguments must be an object")
            result = tool_call_result(svc, str(params.get("name") or ""), arguments)
        else:
            return _error(msg_id, -32601, f"Method not found: {method}")
    except Exception as exc:
        _log(traceback.format_exc())
        return _error(msg_id, -32603, str(exc))
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def serve(svc: RawviewerMcpService, stdin, stdout) -> None:
    while True:
        headers = False
        try:
            raw, headers = _read_message(stdin)
            if raw is None:
                return
            msg = json.loads(raw)
        except ValueError:
            _write_message(stdout, _error(None, -32700, "Parse error"), headers=headers)
            continue
        if isinstance(msg, list):  # 2025-03-26 allows batches.
            reply: Any = [r for r in (handle_message(svc, m) for m in msg) if r is not None]
        else:
            reply = handle_message(svc, msg)
        if reply:
            _write_message(stdout, reply, headers=headers)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RAWviewer headless MCP server (stdio). Edits XMP sidecars only."
    )
    p.add_argument(
        "--root",
        default=os.environ.get(ENV_ROOT, ""),
        help=f"Folder root for all photo paths (or env {ENV_ROOT})",
    )
    p.add_argument(
        "--jsonrpc",
        action="store_true",
        help=argparse.SUPPRESS,  # Accepted for configurations from test builds of 4.0.
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        root = resolve_root(args.root or None)
    except PathSandboxError as exc:
        _log(str(exc))
        return 2
    stdout = claim_stdout()
    os.environ[ENV_ROOT] = root
    os.environ.setdefault("RAWVIEWER_ENABLE_EDITING", "1")
    _log(f"rawviewer MCP root={root}")
    try:
        # Presets are looked up under the application name, as in the app.
        from PyQt6.QtCore import QCoreApplication

        QCoreApplication.setApplicationName("RAWviewer")
    except Exception:
        pass
    try:
        serve(RawviewerMcpService(root), sys.stdin.buffer, stdout)
    except BrokenPipeError:
        pass  # The assistant closed the connection.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
