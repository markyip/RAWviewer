"""macOS native sharing: AirDrop (JPEG + RAW), Messages, and desktop messaging apps.

Why this module exists:
- ``NSSharingService.sharingServicesForItems_()`` on modern macOS omits
  Messages.app unless explicitly requested via
  ``NSSharingServiceNameComposeMessage``, and omits desktop messengers that do
  not register macOS Share Extensions (Signal Desktop, LINE Desktop, most
  WhatsApp / Telegram / WeChat builds).
- In-process ``NSSharingService.performWithItems_()`` for AirDrop fails to
  present the recipient sheet when hosted inside a Qt6 window; an out-of-process
  AppKit accessory JXA helper with a completion delegate presents the real
  AirDrop sheet and exits cleanly as soon as the transfer finishes or cancels.
- Messaging targets should always receive right-side-up sRGB JPEGs (with Adjust
  edits baked when present), never 50 MB camera RAWs.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Minimal valid 1x1 JPEG used only to probe public.jpeg Share Extensions in <1ms
# without decoding RAW files just to populate the Share menu.
_PROBE_JPEG_BYTES = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    b"\xff\xdb\x00C\x00\x03\x02\x02\x03\x02\x02\x03\x03\x03\x03\x04\x03\x03\x04\x05"
    b"\x08\x05\x05\x04\x04\x05\n\x07\x07\x06\x08\x0c\n\x0c\x0c\x0b\n\x0b\x0b\r\x0e"
    b"\x12\x10\r\x0e\x11\x0e\x0b\x0b\x10\x16\x10\x11\x13\x14\x15\x15\x15\x0c\x0f\x17"
    b"\x18\x16\x14\x18\x12\x14\x15\x14\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01"
    b"\x11\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x09\xff\xc4\x00\x14\x10\x01\x00\x00\x00\x00\x00\x00\x00\x00"
    b"\x00\x00\x00\x00\x00\x00\x00\x00\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xd2\xcf"
    b" \xff\xd9"
)


def get_jpeg_probe_url() -> Any:
    """Return a reusable local file NSURL for a 1x1 probe JPEG (or None)."""
    try:
        from AppKit import NSURL

        probe_path = os.path.join(tempfile.gettempdir(), "rawviewer_share_probe.jpg")
        if not os.path.isfile(probe_path) or os.path.getsize(probe_path) < 32:
            with open(probe_path, "wb") as fh:
                fh.write(_PROBE_JPEG_BYTES)
        return NSURL.fileURLWithPath_(probe_path)
    except Exception:
        return None


@dataclass(frozen=True)
class MessagingAppTarget:
    """An installed macOS messaging app surfaced in RAWviewer's Share menu."""

    name: str
    app_path: str
    bundle_id: str = ""


# Ordered by popularity for photo sharing. Each tuple is
# (Display name, candidate .app bundle names, primary bundle identifier).
_KNOWN_MESSAGING_APPS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("WhatsApp", ("WhatsApp.app", "WhatsApp Beta.app"), "net.whatsapp.WhatsApp"),
    ("LINE", ("LINE.app",), "jp.naver.line.mac"),
    ("Signal", ("Signal.app", "Signal Beta.app"), "org.whispersystems.signal-desktop"),
    (
        "Telegram",
        ("Telegram.app", "Telegram Desktop.app", "Telegram Lite.app"),
        "ru.keepcoder.Telegram",
    ),
    ("WeChat", ("WeChat.app",), "com.tencent.xinWeChat"),
)

# Share service title fragments that should ALWAYS receive oriented JPEG proxies
# rather than raw .NEF/.ARW/.CR3 files (even if canPerformWithItems_ returns True
# because the extension advertises generic public.item).
_JPEG_PREFERRED_SERVICE_KEYWORDS = (
    "message",
    "whatsapp",
    "line",
    "signal",
    "telegram",
    "wechat",
    "slack",
    "discord",
    "messenger",
    "notes",
    "freeform",
    "reminders",
)

# Out-of-process JXA AirDrop helper:
# - Initializes NSApplication with Accessory activation policy so the AirDrop
#   person-picker sheet reliably foregrounds.
# - Attaches an NSSharingServiceDelegate so the runloop exits immediately when
#   the user finishes or cancels instead of lingering for 90s.
_AIRDROP_JXA_TEMPLATE = """\
ObjC.import("AppKit");
ObjC.import("Foundation");

var app = $.NSApplication.sharedApplication;
app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
app.activateIgnoringOtherApps(true);

var paths = __PATHS_JSON__;
var urls = $.NSMutableArray.alloc.init;
for (var i = 0; i < paths.length; i++) {
  urls.addObject($.NSURL.fileURLWithPath(paths[i]));
}

var svc = $.NSSharingService.sharingServiceNamed("com.apple.share.AirDrop.send");
if (!svc || svc.isNil()) {
  throw new Error("AirDrop sharing service unavailable");
}

var done = false;
ObjC.registerSubclass({
  name: "RAWViewerAirDropDelegate",
  superclass: "NSObject",
  protocols: ["NSSharingServiceDelegate"],
  methods: {
    "sharingService:didShareItems:": {
      types: ["void", ["id", "id"]],
      implementation: function(s, items) { done = true; }
    },
    "sharingService:didFailToShareItems:error:": {
      types: ["void", ["id", "id", "id"]],
      implementation: function(s, items, err) { done = true; }
    }
  }
});

var delegate = $.RAWViewerAirDropDelegate.alloc.init;
svc.setDelegate(delegate);
svc.performWithItems(urls);

var maxTicks = __MAX_TICKS__;
var rl = $.NSRunLoop.currentRunLoop;
for (var tick = 0; tick < maxTicks && !done; tick++) {
  rl.runUntilDate($.NSDate.dateWithTimeIntervalSinceNow(0.25));
}
"""


def default_application_search_dirs() -> List[str]:
    """Standard macOS application directories."""
    return [
        "/Applications",
        os.path.expanduser("~/Applications"),
        "/System/Applications",
    ]


def detect_installed_messaging_apps(
    search_dirs: Optional[Sequence[str]] = None,
) -> List[MessagingAppTarget]:
    """Discover installed desktop messaging apps (WhatsApp, LINE, Signal, Telegram, WeChat)."""
    dirs = list(search_dirs) if search_dirs is not None else default_application_search_dirs()
    found: List[MessagingAppTarget] = []
    seen_names: set[str] = set()

    for display_name, bundle_names, bundle_id in _KNOWN_MESSAGING_APPS:
        if display_name.lower() in seen_names:
            continue
        matched_path = ""
        for base_dir in dirs:
            if not base_dir or not os.path.isdir(base_dir):
                continue
            for bname in bundle_names:
                candidate = os.path.join(base_dir, bname)
                if os.path.isdir(candidate):
                    matched_path = candidate
                    break
            if matched_path:
                break
        if matched_path:
            seen_names.add(display_name.lower())
            found.append(
                MessagingAppTarget(
                    name=display_name,
                    app_path=matched_path,
                    bundle_id=bundle_id,
                )
            )
    return found


def service_prefers_jpeg(title: str) -> bool:
    """True when a sharing service should always receive JPEG proxies instead of RAW."""
    low = (title or "").strip().lower()
    if not low:
        return False
    return any(kw in low for kw in _JPEG_PREFERRED_SERVICE_KEYWORDS)


def safe_service_title(service: Any) -> str:
    """Extract a readable title from an NSSharingService without throwing."""
    try:
        t = service.title()
        if t:
            return str(t).strip()
    except Exception:
        pass
    try:
        t = service.menuItemTitle()
        if t:
            return str(t).strip()
    except Exception:
        pass
    return "Share"


def is_airdrop_service(service: Any) -> bool:
    """Safe AirDrop check (never calls valueForKey_('NSSharingServiceName'))."""
    if service is None:
        return False
    if "airdrop" in safe_service_title(service).lower():
        return True
    try:
        if "airdrop" in str(service).lower():
            return True
    except Exception:
        pass
    return False


def is_messages_service(service: Any) -> bool:
    """Safe Messages.app sharing-service check."""
    if service is None:
        return False
    low_title = safe_service_title(service).lower()
    if low_title == "messages" or "composemessage" in low_title:
        return True
    try:
        if "com.apple.share.messages" in str(service).lower():
            return True
    except Exception:
        pass
    return False


def discover_native_share_services(items: Any) -> List[Any]:
    """Return deduplicated NSSharingServices for ``items``, ensuring Messages is included.

    AirDrop is intentionally omitted from this list because the Share menu
    presents dedicated AirDrop actions (JPEG vs Original RAW) routed through
    the out-of-process AppKit helper.
    """
    try:
        from AppKit import NSSharingService
    except Exception:
        return []

    raw_services: List[Any] = []
    # Explicitly query Messages.app (omitted by sharingServicesForItems_ on modern macOS).
    try:
        from AppKit import NSSharingServiceNameComposeMessage

        msg_svc = NSSharingService.sharingServiceNamed_(NSSharingServiceNameComposeMessage)
    except Exception:
        try:
            msg_svc = NSSharingService.sharingServiceNamed_("com.apple.share.Messages.window")
        except Exception:
            msg_svc = None

    if msg_svc is not None:
        can_msg = True
        try:
            if items is not None:
                can_msg = bool(msg_svc.canPerformWithItems_(items))
        except Exception:
            can_msg = True
        if can_msg:
            raw_services.append(msg_svc)

    try:
        queried = NSSharingService.sharingServicesForItems_(items) or []
        raw_services.extend(queried)
    except Exception:
        pass

    result: List[Any] = []
    seen_titles: set[str] = set()
    for svc in raw_services:
        if is_airdrop_service(svc):
            continue
        title = safe_service_title(svc)
        key = title.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        result.append(svc)
    return result


def build_airdrop_jxa_script(paths: Sequence[str], *, timeout_sec: float = 120.0) -> str:
    """Build the out-of-process JXA AirDrop script for ``paths``."""
    files = [os.path.abspath(p) for p in paths if p]
    max_ticks = max(4, int(round(max(1.0, float(timeout_sec)) / 0.25)))
    return (
        _AIRDROP_JXA_TEMPLATE
        .replace("__PATHS_JSON__", json.dumps(files))
        .replace("__MAX_TICKS__", str(max_ticks))
    )


def airdrop_via_osascript(
    paths: Sequence[str],
    *,
    timeout_sec: float = 120.0,
    log_fn: Optional[Callable[..., None]] = None,
) -> bool:
    """Present the native macOS AirDrop sheet via an out-of-process JXA helper.

    Returns True if the helper launched and stayed alive (or exited cleanly with 0).
    Returns False if osascript failed immediately so the caller can fall back to Finder.
    """
    files = [os.path.abspath(p) for p in paths if p and os.path.isfile(p)]
    if not files:
        return False

    script = build_airdrop_jxa_script(files, timeout_sec=timeout_sec)
    try:
        proc = subprocess.Popen(
            ["osascript", "-l", "JavaScript", "-e", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            from PyQt6.QtWidgets import QApplication

            app = QApplication.instance()
        except Exception:
            app = None

        # Syntax / missing-service failures exit within ~150 ms; a live AirDrop
        # sheet stays running until the delegate fires.
        deadline = time.monotonic() + 0.35
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                if rc == 0:
                    break
                if log_fn:
                    log_fn(logging.WARNING, "AirDrop osascript exited %s", rc)
                return False
            if app is not None:
                app.processEvents()
            time.sleep(0.02)

        if log_fn:
            log_fn(logging.INFO, "AirDrop JXA helper launched for %d file(s)", len(files))
        return True
    except Exception as exc:
        if log_fn:
            log_fn(logging.WARNING, "AirDrop osascript launch failed: %s", exc)
        return False


# Out-of-process system Share picker (the real macOS share menu).
#
# NSSharingServicePicker hosted inside the Qt 6 NSWindow often shows an empty,
# spinning popover (see docs/macos-sharing.md), which is why the app grew its
# own Qt menu of NSSharingService titles. Hosted by osascript instead -- a
# plain AppKit process, like the AirDrop helper above -- it populates and
# behaves exactly like Finder's Share menu. A tiny borderless window at the
# Share button's screen position anchors the popover.
#
# Protocol: the script's result (printed by osascript on exit) is one line:
#   CHOSEN:<service title>   a system service ran (or was started)
#   ACTION:<id>              one of our extra entries (e.g. "jpeg")
#   CANCEL | TIMEOUT
_SHARE_PICKER_JXA_TEMPLATE = """\
ObjC.import("AppKit");
ObjC.import("Foundation");

var app = $.NSApplication.sharedApplication;
app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
app.activateIgnoringOtherApps(true);

var paths = __PATHS_JSON__;
var extras = __EXTRAS_JSON__;
var urls = $.NSMutableArray.alloc.init;
for (var i = 0; i < paths.length; i++) {
  urls.addObject($.NSURL.fileURLWithPath(paths[i]));
}

// Qt global coordinates (top-left origin, points) -> Cocoa (bottom-left).
var scrH = $.NSScreen.screens.objectAtIndex(0).frame.size.height;
var ax = __ANCHOR_X__, ay = __ANCHOR_Y__;
var win = $.NSWindow.alloc.initWithContentRectStyleMaskBackingDefer(
  $.NSMakeRect(ax - 1, scrH - ay - 1, 2, 2),
  $.NSWindowStyleMaskBorderless, $.NSBackingStoreBuffered, false);
win.setOpaque(false);
win.setBackgroundColor($.NSColor.clearColor);
win.setLevel($.NSPopUpMenuWindowLevel);
win.makeKeyAndOrderFront(null);

var result = "TIMEOUT";
var done = false;
var waitingForService = false;

ObjC.registerSubclass({
  name: "RVSharePickerDelegate",
  superclass: "NSObject",
  protocols: ["NSSharingServicePickerDelegate", "NSSharingServiceDelegate"],
  methods: {
    "sharingServicePicker:sharingServicesForItems:proposedSharingServices:": {
      types: ["id", ["id", "id", "id"]],
      implementation: function(p, items, proposed) {
        var out = $.NSMutableArray.arrayWithArray(proposed);
        for (var k = 0; k < extras.length; k++) {
          (function(ex) {
            var img = $.NSImage.imageWithSystemSymbolNameAccessibilityDescription(ex.symbol || "photo", ex.title);
            var svc = $.NSSharingService.alloc.initWithTitleImageAlternateImageHandler(
              ex.title, img, img,
              function() { result = "ACTION:" + ex.id; done = true; });
            out.addObject(svc);
          })(extras[k]);
        }
        return out;
      }
    },
    "sharingServicePicker:didChooseSharingService:": {
      types: ["void", ["id", "id"]],
      implementation: function(p, svc) {
        if (!svc || svc.isNil()) {
          if (result.indexOf("ACTION:") !== 0) { result = "CANCEL"; }
          if (!waitingForService) { done = true; }
          return;
        }
        var t = ObjC.unwrap(svc.title) || "";
        if (result.indexOf("ACTION:") === 0) { return; }
        result = "CHOSEN:" + t;
        waitingForService = true;
      }
    },
    "sharingServicePicker:delegateForSharingService:": {
      types: ["id", ["id", "id"]],
      implementation: function(p, svc) { return $.RVShareDelegateSingleton; }
    },
    "sharingService:didShareItems:": {
      types: ["void", ["id", "id"]],
      implementation: function(s, items) { done = true; }
    },
    "sharingService:didFailToShareItems:error:": {
      types: ["void", ["id", "id", "id"]],
      implementation: function(s, items, err) { done = true; }
    }
  }
});

var delegate = $.RVSharePickerDelegate.alloc.init;
$.RVShareDelegateSingleton = delegate;
var picker = $.NSSharingServicePicker.alloc.initWithItems(urls);
picker.delegate = delegate;
picker.showRelativeToRectOfViewPreferredEdge(
  win.contentView.bounds, win.contentView, __EDGE__);

var maxTicks = __MAX_TICKS__;
var rl = $.NSRunLoop.currentRunLoop;
for (var tick = 0; tick < maxTicks && !done; tick++) {
  rl.runUntilDate($.NSDate.dateWithTimeIntervalSinceNow(0.25));
}
win.orderOut(null);
result;
"""


def build_share_picker_jxa_script(
    paths: Sequence[str],
    anchor_xy: Tuple[float, float],
    *,
    extras: Sequence[dict] = (),
    open_upward: bool = True,
    timeout_sec: float = 300.0,
) -> str:
    """JXA for the out-of-process system Share picker.

    ``anchor_xy`` is a Qt global position (logical points, top-left origin).
    ``extras`` are ``{"id", "title", "symbol"}`` entries appended to the
    system list; choosing one ends the helper with ``ACTION:<id>``.
    """
    files = [os.path.abspath(p) for p in paths if p]
    max_ticks = max(4, int(round(max(1.0, float(timeout_sec)) / 0.25)))
    edge = "$.NSMaxYEdge" if open_upward else "$.NSMinYEdge"
    return (
        _SHARE_PICKER_JXA_TEMPLATE
        .replace("__PATHS_JSON__", json.dumps(files))
        .replace("__EXTRAS_JSON__", json.dumps(list(extras)))
        .replace("__ANCHOR_X__", repr(float(anchor_xy[0])))
        .replace("__ANCHOR_Y__", repr(float(anchor_xy[1])))
        .replace("__EDGE__", edge)
        .replace("__MAX_TICKS__", str(max_ticks))
    )


def parse_share_picker_result(text: str) -> Tuple[str, str]:
    """``("chosen"|"action"|"cancel"|"timeout"|"error", detail)`` from helper output."""
    line = (text or "").strip().splitlines()[-1].strip() if (text or "").strip() else ""
    for prefix, kind in (("CHOSEN:", "chosen"), ("ACTION:", "action")):
        if line.startswith(prefix):
            return kind, line[len(prefix):]
    if line == "CANCEL":
        return "cancel", ""
    if line == "TIMEOUT":
        return "timeout", ""
    return "error", line


def copy_jpegs_to_macos_pasteboard(
    jpeg_paths: Sequence[str],
    *,
    pasteboard: Any = None,
) -> bool:
    """Write JPEG file URL(s) + image bytes to macOS NSPasteboard.

    Putting ``public.file-url`` AND ``public.jpeg`` on the ``NSPasteboardItem``
    (macOS automatically synthesizes ``public.tiff``) lets users paste directly
    with ⌘V into WhatsApp, LINE, Signal, Telegram, WeChat, WhatsApp Web,
    Discord, Slack, Mail, and Finder.
    """
    files = [os.path.abspath(p) for p in jpeg_paths if p and os.path.isfile(p)]
    if not files:
        return False

    try:
        from AppKit import NSData, NSPasteboard, NSPasteboardItem, NSURL

        pb = pasteboard if pasteboard is not None else NSPasteboard.generalPasteboard()
        if pb is None:
            return False

        pb.clearContents()
        pb_items = []
        for idx, fpath in enumerate(files):
            item = NSPasteboardItem.alloc().init()
            url = NSURL.fileURLWithPath_(fpath)
            if url is None:
                continue
            item.setString_forType_(str(url.absoluteString()), "public.file-url")
            # Attach raw JPEG bytes on the lead item (or single photo) so
            # image-only composers (WhatsApp Web, LINE, Signal) paste inline.
            if idx == 0:
                try:
                    with open(fpath, "rb") as fh:
                        raw_bytes = fh.read()
                    if raw_bytes:
                        ns_data = NSData.dataWithBytes_length_(raw_bytes, len(raw_bytes))
                        item.setData_forType_(ns_data, "public.jpeg")
                except OSError:
                    pass
            pb_items.append(item)

        if not pb_items:
            return False
        return bool(pb.writeObjects_(pb_items))
    except Exception as exc:
        logger.warning("copy_jpegs_to_macos_pasteboard failed: %s", exc)
        return False


def open_messaging_app(app_path: str) -> bool:
    """Launch or bring an installed macOS messaging app to the foreground."""
    if not app_path or not os.path.isdir(app_path):
        return False
    try:
        subprocess.Popen(
            ["open", "-a", app_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except Exception as exc:
        logger.warning("Failed to open messaging app %s: %s", app_path, exc)
        return False


def share_to_messaging_app(
    target: MessagingAppTarget,
    jpeg_paths: Sequence[str],
    *,
    pasteboard: Any = None,
    launch: bool = True,
) -> Tuple[bool, str]:
    """Copy oriented JPEG(s) to macOS clipboard and activate ``target``."""
    files = [os.path.abspath(p) for p in jpeg_paths if p and os.path.isfile(p)]
    if not files:
        return False, f"Could not prepare JPEG for {target.name}"

    copied = copy_jpegs_to_macos_pasteboard(files, pasteboard=pasteboard)
    if not copied:
        return False, f"Could not copy photo to clipboard for {target.name}"

    if launch:
        open_messaging_app(target.app_path)

    if len(files) == 1:
        msg = f"JPEG copied & {target.name} opened — press ⌘V in a chat"
    else:
        msg = f"{len(files)} JPEGs copied & {target.name} opened — press ⌘V in a chat"
    return True, msg


def get_app_qicon(app_path: str):
    """Return a QIcon for a macOS .app bundle (or empty QIcon if unavailable)."""
    try:
        from PyQt6.QtCore import QFileInfo
        from PyQt6.QtWidgets import QFileIconProvider

        if app_path and os.path.exists(app_path):
            return QFileIconProvider().icon(QFileInfo(app_path))
    except Exception:
        pass
    return None


def cleanup_share_temps(temp_entries: Sequence[str]) -> None:
    """Remove temporary share files and directories safely."""
    for entry in temp_entries or ():
        if not entry:
            continue
        try:
            if os.path.isdir(entry):
                shutil.rmtree(entry, ignore_errors=True)
            elif os.path.exists(entry):
                os.remove(entry)
        except OSError:
            pass
