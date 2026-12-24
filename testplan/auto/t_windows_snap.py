#!/usr/bin/env python3
"""Windows Aero Snap wiring for the frameless custom title bar.

Does not drive a live DWM session. Asserts the Qt/Win32 hooks that make
drag-to-edge and Win+Arrow snap possible.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    extra = f"  {detail}" if detail else ""
    print(f"{'PASS' if ok else 'FAIL'}  {name}{extra}")
    if not ok:
        FAILURES.append(name)


def _read(rel: str) -> str:
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return f.read()


def test_style_bits():
    from windows_snap import (
        SNAP_STYLE_BITS,
        WS_CAPTION,
        WS_MAXIMIZEBOX,
        WS_MINIMIZEBOX,
        WS_THICKFRAME,
    )

    check("thick frame bit", bool(SNAP_STYLE_BITS & WS_THICKFRAME))
    check("maximize box bit", bool(SNAP_STYLE_BITS & WS_MAXIMIZEBOX))
    check("minimize box bit", bool(SNAP_STYLE_BITS & WS_MINIMIZEBOX))
    check("caption bit (hidden via NCCALCSIZE)", bool(SNAP_STYLE_BITS & WS_CAPTION))


def test_resize_edge_names():
    from windows_snap import resize_edge_names

    check("left", resize_edge_names("left") == ("LeftEdge",))
    check("top right", resize_edge_names("top_right") == ("TopEdge", "RightEdge"))
    check("unknown is empty", resize_edge_names("diagonal") == ())


def test_handle_native_event_ignores_other_types():
    from windows_snap import handle_native_event

    check(
        "unknown event type is ignored",
        handle_native_event(b"not_a_win_msg", 0) is None,
    )


def test_enable_styles_no_widget():
    from windows_snap import enable_frameless_snap_styles

    check("None widget is a no-op", enable_frameless_snap_styles(None) is False)


def test_start_system_move_without_handle():
    from windows_snap import start_system_move, start_system_resize

    check("move without a window is False", start_system_move(None) is False)
    check("resize without a window is False", start_system_resize(None, "left") is False)
    check("resize unknown edge is False", start_system_resize(object(), "nope") is False)


def test_system_resize_passes_edges_to_qt():
    from PyQt6.QtCore import Qt

    from windows_snap import start_system_resize

    seen = []

    class Handle:
        def startSystemResize(self, edges):
            seen.append(edges)
            return True

    class Widget:
        def window(self):
            return self

        def windowHandle(self):
            return Handle()

    ok = start_system_resize(Widget(), "bottom_right")
    want = Qt.Edge.BottomEdge | Qt.Edge.RightEdge
    check("corner resize reaches Qt with both edges", ok and seen == [want], repr(seen))


def test_main_window_wires_native_snap():
    src = _read(os.path.join("src", "main.py"))
    check("showEvent enables snap styles", "enable_frameless_snap_styles(self)" in src)
    check("nativeEvent delegates to windows_snap", "_windows_snap_native_event(" in src)
    check("edge resize tries start_system_resize", "start_system_resize(self, edge)" in src)


def test_title_bar_drag_and_double_click():
    if sys.platform != "win32":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QEvent, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication, QMainWindow

    import windows_snap
    from rawviewer_app.widgets import CustomTitleBar

    app = QApplication.instance() or QApplication([])
    host = QMainWindow()
    bar = CustomTitleBar(host)
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton

    def send(kind, handler, x, y, button=left):
        at = QPointF(x, y)
        handler(QMouseEvent(kind, at, at, button, left, Qt.KeyboardModifier.NoModifier))

    moves = []
    real = windows_snap.start_system_move
    windows_snap.start_system_move = lambda w: moves.append(w) or True
    try:
        press, move = QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove
        send(press, bar.mousePressEvent, 100, 5)
        send(move, bar.mouseMoveEvent, 101, 5, none)
        check("a press that barely moves does not drag", not moves)
        send(move, bar.mouseMoveEvent, 160, 40, none)
        check("dragging hands the window to the system once", moves == [host], repr(moves))
        send(move, bar.mouseMoveEvent, 200, 60, none)
        check("no second move while the system has it", len(moves) == 1 and not bar._dragging)

        toggled = []
        bar._toggle_maximize = lambda: toggled.append(1)
        send(press, bar.mousePressEvent, 100, 20)
        send(QEvent.Type.MouseButtonDblClick, bar.mouseDoubleClickEvent, 100, 20)
        send(move, bar.mouseMoveEvent, 160, 40, none)
        check("double-click maximizes and does not drag", toggled == [1] and len(moves) == 1)
    finally:
        windows_snap.start_system_move = real
    host.deleteLater()
    _ = app


def test_enable_styles_sets_thick_frame_on_windows():
    if sys.platform != "win32":
        print("SKIP  HWND style bits (not Windows)")
        return
    from ctypes import wintypes

    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication, QMainWindow

    from windows_snap import (
        GWL_STYLE,
        SNAP_STYLE_BITS,
        WS_THICKFRAME,
        _user32_style_funcs,
        enable_frameless_snap_styles,
    )

    app = QApplication.instance() or QApplication([])
    win = QMainWindow()
    win.setWindowFlags(
        Qt.WindowType.Window
        | Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowMaximizeButtonHint
    )
    win.resize(400, 300)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.show()
    app.processEvents()
    ok = enable_frameless_snap_styles(win)
    check("enable_frameless_snap_styles returns True", ok)
    hwnd = int(win.winId())
    _user32, get_long, _set_long = _user32_style_funcs()
    style = int(get_long(wintypes.HWND(hwnd), GWL_STYLE))
    if style == 0:
        print(f"SKIP  HWND style bits (QPA HWND is not a real Win32 window, style=0)")
    else:
        check("HWND has WS_THICKFRAME after enable", bool(style & WS_THICKFRAME), hex(style))
        check(
            "HWND has SNAP_STYLE_BITS subset",
            (style & SNAP_STYLE_BITS) == SNAP_STYLE_BITS,
            hex(style),
        )
    handle = win.windowHandle()
    check("QWindow.startSystemMove exists", handle is not None and hasattr(handle, "startSystemMove"))
    check("QWindow.startSystemResize exists", handle is not None and hasattr(handle, "startSystemResize"))
    win.close()
    win.deleteLater()
    _ = app


def main() -> int:
    test_style_bits()
    test_resize_edge_names()
    test_handle_native_event_ignores_other_types()
    test_enable_styles_no_widget()
    test_start_system_move_without_handle()
    test_system_resize_passes_edges_to_qt()
    test_main_window_wires_native_snap()
    test_title_bar_drag_and_double_click()
    test_enable_styles_sets_thick_frame_on_windows()
    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): {FAILURES}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
