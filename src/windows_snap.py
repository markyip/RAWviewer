"""Windows Aero Snap / Win+Arrow participation for the frameless main window.

The Windows UI uses a custom title bar and ``Qt.FramelessWindowHint``. That
normally produces a WS_POPUP without ``WS_THICKFRAME``, so DWM will not snap
the window to halves/corners, and a Qt-side ``QWidget.move()`` drag never
shows the snap overlay.

This module:
- Adds the Win32 style bits DWM expects of a resizable overlapped window.
- Hides the native caption via ``WM_NCCALCSIZE`` so the custom chrome stays.
- Starts a *system* move/resize so drag-to-edge snap works (``QWindow.startSystemMove``).

Keyboard snap (Win+Left/Right/Up/Down) is handled by DWM once the style bits
are present; this file does not synthesize those geometries at runtime.
"""
from __future__ import annotations

import sys
from typing import Any

# Win32
GWL_STYLE = -16
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_MAXIMIZEBOX = 0x00010000
WS_MINIMIZEBOX = 0x00020000
WS_SYSMENU = 0x00080000
WM_NCCALCSIZE = 0x0083
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
MONITOR_DEFAULTTONEAREST = 2

SNAP_STYLE_BITS = (
    WS_CAPTION | WS_THICKFRAME | WS_MAXIMIZEBOX | WS_MINIMIZEBOX | WS_SYSMENU
)

_RESIZE_EDGES = {
    "left": "LeftEdge",
    "right": "RightEdge",
    "top": "TopEdge",
    "bottom": "BottomEdge",
    "top_left": ("TopEdge", "LeftEdge"),
    "top_right": ("TopEdge", "RightEdge"),
    "bottom_left": ("BottomEdge", "LeftEdge"),
    "bottom_right": ("BottomEdge", "RightEdge"),
}


def resize_edge_names(edge: str) -> tuple[str, ...]:
    """Map the app's resize-edge token to Qt ``Qt.Edge`` member name(s)."""
    names = _RESIZE_EDGES.get(edge)
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    return names


def _top_level_window_handle(widget: Any):
    if widget is None:
        return None
    top = widget.window() if hasattr(widget, "window") else widget
    handle = None
    if top is not None and hasattr(top, "windowHandle"):
        try:
            handle = top.windowHandle()
        except Exception:
            handle = None
    if handle is None and top is not widget and hasattr(widget, "windowHandle"):
        try:
            handle = widget.windowHandle()
        except Exception:
            handle = None
    return handle


def start_system_move(widget: Any) -> bool:
    """Hand the drag to the OS so Aero Snap / snap overlay can run."""
    handle = _top_level_window_handle(widget)
    if handle is None:
        return False
    try:
        return bool(handle.startSystemMove())
    except Exception:
        return False


def start_system_resize(widget: Any, edge: str) -> bool:
    """Hand an edge/corner resize to the OS (native snap during resize)."""
    handle = _top_level_window_handle(widget)
    if handle is None:
        return False
    names = resize_edge_names(edge)
    if not names:
        return False
    try:
        from PyQt6.QtCore import Qt

        flags = Qt.Edge(0)
        for name in names:
            flags |= getattr(Qt.Edge, name)
        return bool(handle.startSystemResize(flags))
    except Exception:
        return False


def _user32_style_funcs():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
    else:
        get_long = user32.GetWindowLongW
        set_long = user32.SetWindowLongW
    get_long.argtypes = [wintypes.HWND, ctypes.c_int]
    get_long.restype = ctypes.c_ssize_t
    set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_long.restype = ctypes.c_ssize_t
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    return user32, get_long, set_long


def enable_frameless_snap_styles(widget: Any) -> bool:
    """OR in WS_THICKFRAME / min / max so DWM treats the HWND as snappable.

    The native caption is not drawn: ``handle_native_event`` eats
    ``WM_NCCALCSIZE`` so the custom title bar remains the only chrome.
    """
    if sys.platform != "win32" or widget is None:
        return False
    try:
        from ctypes import wintypes

        hwnd = int(widget.winId())
        if not hwnd:
            return False
        user32, get_long, set_long = _user32_style_funcs()
        handle = wintypes.HWND(hwnd)
        style = int(get_long(handle, GWL_STYLE))
        new_style = style | SNAP_STYLE_BITS
        if new_style != style:
            set_long(handle, GWL_STYLE, new_style)
            user32.SetWindowPos(
                handle,
                None,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        return True
    except Exception:
        return False


def _fill_maximized_work_area(hwnd: int, lparam: int) -> None:
    """Keep a WS_THICKFRAME maximize in the monitor work area (above the taskbar)."""
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    class NCCALCSIZE_PARAMS(ctypes.Structure):
        _fields_ = [("rgrc", wintypes.RECT * 3), ("lppos", ctypes.c_void_p)]

    user32 = ctypes.windll.user32
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = ctypes.c_void_p
    user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    mi = MONITORINFO()
    mi.cbSize = ctypes.sizeof(MONITORINFO)
    hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), MONITOR_DEFAULTTONEAREST)
    if not hmon or not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
        return
    params = NCCALCSIZE_PARAMS.from_address(int(lparam))
    params.rgrc[0].left = mi.rcWork.left
    params.rgrc[0].top = mi.rcWork.top
    params.rgrc[0].right = mi.rcWork.right
    params.rgrc[0].bottom = mi.rcWork.bottom


def handle_native_event(event_type: Any, message: Any):
    """Handle ``WM_NCCALCSIZE`` so WS_CAPTION does not draw a second title bar.

    Returns ``(True, 0)`` when handled, otherwise ``None``. Runs for every
    message the window gets, so anything else must fall through quickly.
    """
    if event_type != b"windows_generic_MSG":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        msg = wintypes.MSG.from_address(int(message))
        if msg.message != WM_NCCALCSIZE:
            return None
        # Ask Windows, not Qt: Qt's isMaximized() is updated only after this
        # message, so the first maximize would hang over the screen edges.
        if msg.wParam and ctypes.windll.user32.IsZoomed(wintypes.HWND(msg.hWnd)):
            _fill_maximized_work_area(int(msg.hWnd), int(msg.lParam))
        return True, 0
    except Exception:
        return None
