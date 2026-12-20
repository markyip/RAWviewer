"""Zoom / pan input mapping in GpuImageView.

- Pinch tracks the fingers 1:1 and is symmetric (in then out = same scale).
- Ctrl+wheel zoom is proportional to the delta: one notch = 1.25x, a
  trackpad's many small deltas add up to the same, not 25% per event.
- Fit-mode scroll navigates ONE photo per trackpad gesture and ignores
  momentum; classic wheel notches still navigate per notch.
- Pinch / wheel zoom keeps the supplied viewport point fixed, with no
  prior click required to choose that anchor.
"""

import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtCore import Qt, QPoint  # noqa: E402
from PyQt6.QtGui import QColor, QPixmap  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from rawviewer_ui.gpu_image_view import (  # noqa: E402
    GpuImageView,
    WheelNavGate,
    pinch_zoom_factor,
    wheel_zoom_factor,
)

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

# Zoom anchor: the viewport point stays put even though the view never
# received a click or mouse-move. That is the "pinch grows out of a corner
# until I click the photo" failure.
view = GpuImageView()
view.resize(800, 600)
view.show()
pm = QPixmap(400, 300)
pm.fill(QColor("red"))
view.set_pixmap(pm)
view.fit_to_window()
app.processEvents()

def _assert_anchor_holds(anchor: QPoint, factor: float) -> None:
    scene = view.mapToScene(anchor)
    view.zoom_by(factor, anchor)
    app.processEvents()
    landed = view.mapFromScene(scene)
    assert abs(landed.x() - anchor.x()) <= 1 and abs(landed.y() - anchor.y()) <= 1, (
        f"anchor {anchor} moved to {landed} after zoom {factor}"
    )

_assert_anchor_holds(QPoint(120, 80), 2.0)
view.fit_to_window()
app.processEvents()
_assert_anchor_holds(QPoint(20, 560), 2.2)
_assert_anchor_holds(QPoint(20, 560), 0.7)
# An anchor outside the viewport falls back to the centre, still with no click.
center = view.viewport().rect().center()
center_scene = view.mapToScene(center)
view.zoom_by(1.3, QPoint(-40, -40))
app.processEvents()
landed_center = view.mapFromScene(center_scene)
assert abs(landed_center.x() - center.x()) <= 1 and abs(landed_center.y() - center.y()) <= 1, (
    f"off-view anchor should zoom about the centre, centre moved to {landed_center}"
)
view.close()

# A wide photo fitted in the view is letterboxed. The first small zoom
# leaves only a few pixels of overflow, which used to clamp the pan and
# slide an off-centre anchor sideways.
wide = GpuImageView()
wide.resize(800, 600)
wide.show()
wide_pm = QPixmap(1600, 900)
wide_pm.fill(QColor("blue"))
wide.set_pixmap(wide_pm)
wide.fit_to_window()
app.processEvents()
fit_center_before = wide.mapToScene(wide.viewport().rect().center())
wide_anchor = QPoint(620, 280)
wide_scene = wide.mapToScene(wide_anchor)
wide.zoom_by(1.13, wide_anchor)
app.processEvents()
wide_landed = wide.mapFromScene(wide_scene)
assert abs(wide_landed.x() - wide_anchor.x()) <= 1 and abs(wide_landed.y() - wide_anchor.y()) <= 1, (
    f"first zoom from fit moved anchor {wide_anchor} to {wide_landed}"
)
wide.fit_to_window()
app.processEvents()
fit_center = wide.mapToScene(wide.viewport().rect().center())
assert abs(fit_center.x() - fit_center_before.x()) <= 1 and abs(fit_center.y() - fit_center_before.y()) <= 1, (
    f"fit after a zoom should recenter the photo, centre moved from {fit_center_before} to {fit_center}"
)
wide.close()
print("  OK   zoom keeps the pointer anchor without a prior click")
print("ALL ZOOM / PAN GESTURE TESTS PASSED")
