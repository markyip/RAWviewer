"""Take the main window's application-wide event filter off while scrolling.

That filter is Python, and Qt calls it for every event of every widget. While
the gallery scrolls that is each tile's paint and move, some fifty calls a
frame, and each one may wait for a thumbnail worker to give up the GIL. None
of those events matter to the filter; keys, clicks and gestures do.
"""

from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, QTimer
from PyQt6.QtWidgets import QApplication

# Input reaches the window before any widget, so the filter is back in place
# in time to see the very event that ended the pause.
_WAKE = frozenset(
    {
        QEvent.Type.KeyPress,
        QEvent.Type.KeyRelease,
        QEvent.Type.ShortcutOverride,
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonRelease,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.NativeGesture,
        QEvent.Type.TouchBegin,
        QEvent.Type.DragEnter,
        QEvent.Type.FocusOut,
        QEvent.Type.Leave,
        QEvent.Type.Close,
    }
)


class AppEventFilterPause(QObject):
    IDLE_MS = 150

    def __init__(self, viewer):
        super().__init__(viewer)
        self._viewer = viewer
        self._window = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.IDLE_MS)
        self._timer.timeout.connect(self.resume)

    @property
    def paused(self) -> bool:
        return self._window is not None

    def pause(self) -> None:
        """Pause until input arrives or ``IDLE_MS`` passes without a call."""
        if not self.paused:
            app = QApplication.instance()
            window = self._viewer.windowHandle()
            if app is None or window is None:
                return
            # Input to a dialog or menu of ours would not wake us.
            if (
                app.activeWindow() not in (None, self._viewer)
                or app.activePopupWidget() is not None
                or app.activeModalWidget() is not None
            ):
                return
            window.installEventFilter(self)
            app.removeEventFilter(self._viewer)
            self._window = window
        self._timer.start()

    def resume(self) -> None:
        window, self._window = self._window, None
        self._timer.stop()
        if window is None:
            return
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self._viewer)
        try:
            window.removeEventFilter(self)
        except RuntimeError:
            pass  # the native window was replaced meanwhile

    def eventFilter(self, _obj, event) -> bool:
        if event.type() in _WAKE:
            self.resume()
        return False
