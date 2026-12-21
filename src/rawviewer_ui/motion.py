"""Small shared pieces for micro-interactions.

Motion here is paint only. Values, crop frames and section state change at
once, so what is rendered or saved never depends on an animation finishing.
"""

from __future__ import annotations

import os
import sys

from PyQt6.QtCore import QEasingCurve, QObject, QVariantAnimation

FAST_MS = 120  # hover, press
GLIDE_MS = 180  # something moves to a new place

_reduced: bool | None = None


def reduced_motion() -> bool:
    """The system's Reduce Motion setting (read once), or RAWVIEWER_MOTION=0."""
    global _reduced
    if _reduced is None:
        _reduced = _read_reduced_motion()
    return _reduced


def _read_reduced_motion() -> bool:
    if os.environ.get("RAWVIEWER_MOTION", "1").strip().lower() in ("0", "false", "off"):
        return True
    try:
        if sys.platform == "darwin":
            from AppKit import NSWorkspace

            ws = NSWorkspace.sharedWorkspace()
            return bool(ws.accessibilityDisplayShouldReduceMotion())
        if sys.platform == "win32":
            import ctypes

            on = ctypes.c_int(1)
            SPI_GETCLIENTAREAANIMATION = 0x1042
            if ctypes.windll.user32.SystemParametersInfoW(
                SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(on), 0
            ):
                return not on.value
    except Exception:
        pass
    return False


class Tween(QObject):
    """A float eased towards a target; ``changed`` is called for every step.

    Costs nothing while idle, and starting it again mid-way continues from
    the current value.
    """

    def __init__(self, owner: QObject, changed, value: float = 0.0, finished=None):
        super().__init__(owner)
        self.value = float(value)
        self._changed = changed
        self._finished = finished
        self._anim: QVariantAnimation | None = None

    def running(self) -> bool:
        return (
            self._anim is not None
            and self._anim.state() == QVariantAnimation.State.Running
        )

    def to(self, target: float, ms: int = FAST_MS) -> None:
        if self._anim is not None:
            self._anim.stop()
        if reduced_motion() or ms <= 0 or abs(target - self.value) < 1e-6:
            self.jump(target)
            return
        if self._anim is None:
            self._anim = QVariantAnimation(self)
            self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            self._anim.valueChanged.connect(self._step)
            if self._finished is not None:
                self._anim.finished.connect(self._finished)
        self._anim.setDuration(int(ms))
        self._anim.setStartValue(self.value)
        self._anim.setEndValue(float(target))
        self._anim.start()

    def jump(self, target: float) -> None:
        if self._anim is not None:
            self._anim.stop()
        self.value = float(target)
        self._changed(self.value)
        if self._finished is not None:
            self._finished()

    def _step(self, v) -> None:
        self.value = float(v)
        self._changed(self.value)
