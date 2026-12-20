"""Zoom / pan input mapping in GpuImageView.

- Pinch tracks the fingers 1:1 and is symmetric (in then out = same scale).
- Ctrl+wheel zoom is proportional to the delta: one notch = 1.25x, a
  trackpad's many small deltas add up to the same, not 25% per event.
- Fit-mode scroll navigates ONE photo per trackpad gesture and ignores
  momentum; classic wheel notches still navigate per notch.
"""

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from rawviewer_ui.gpu_image_view import WheelNavGate, pinch_zoom_factor, wheel_zoom_factor  # noqa: E402

# Pinch: 1:1 and symmetric.
assert abs(pinch_zoom_factor(0.1) * pinch_zoom_factor(-0.1) - 1.0) < 1e-9
assert pinch_zoom_factor(0.1) > 1.1 - 1e-3, "pinch should not be damped to half speed"
assert pinch_zoom_factor(50) == math.e, "runaway value clamped"
print("  OK   pinch 1:1, symmetric, clamped")

# Ctrl+wheel: notch = 1.25x; 12 x 10-unit deltas == one notch.
assert abs(wheel_zoom_factor(120) - 1.25) < 1e-9
assert abs(wheel_zoom_factor(-120) - 0.8) < 1e-9
acc = 1.0
for _ in range(12):
    acc *= wheel_zoom_factor(10)
assert abs(acc - 1.25) < 1e-9, acc
assert wheel_zoom_factor(0, 0) == 1.0 and wheel_zoom_factor(0, 80) > 1.0
print("  OK   ctrl+wheel proportional to delta")

# Trackpad flick: begin, updates, end, then 1 s of momentum -> one photo.
P = Qt.ScrollPhase
g = WheelNavGate()
fired = [g.feed(P.ScrollBegin, 0)]
fired += [g.feed(P.ScrollUpdate, -15) for _ in range(20)]
fired.append(g.feed(P.ScrollEnd, 0))
fired += [g.feed(P.ScrollMomentum, -30) for _ in range(60)]
assert [f for f in fired if f] == [1], fired
# Tiny accidental brush of the trackpad: nothing.
g.feed(P.ScrollBegin, 0)
assert not any(g.feed(P.ScrollUpdate, 5) for _ in range(5))
g.feed(P.ScrollEnd, 0)
# Next deliberate gesture the other way fires again.
g.feed(P.ScrollBegin, 0)
assert [f for f in (g.feed(P.ScrollUpdate, 40) for _ in range(3)) if f] == [-1]
# Mouse wheel notches: one each.
assert g.feed(P.NoScrollPhase, 120) == -1 and g.feed(P.NoScrollPhase, -120) == 1
print("  OK   one photo per trackpad gesture, momentum ignored, wheel per notch")
print("ALL ZOOM / PAN GESTURE TESTS PASSED")
