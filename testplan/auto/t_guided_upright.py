#!/usr/bin/env python3
"""Guided Upright: drawn lines become true verticals and horizontals."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok and str(detail) else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import cv2
    import numpy as np

    from raw_transform import _warped_quad, apply_geometry
    from raw_upright import solve_guides

    W, H = 1500, 1000
    src = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)

    def leaning(angle, pv, ph, lines):
        """Where square lines sit in a photo that needs these settings."""
        m = np.linalg.inv(cv2.getPerspectiveTransform(src, _warped_quad(W, H, angle, pv / 100, ph / 100)))
        out = []
        for x0, y0, x1, y1 in lines:
            q = np.c_[np.array([[x0, y0], [x1, y1]], float), [1, 1]] @ m.T
            q = q[:, :2] / q[:, 2:]
            out.append((q[0, 0] / W, q[0, 1] / H, q[1, 0] / W, q[1, 1] / H))
        return out

    V = [(400, 200, 400, 800), (1100, 800, 1100, 250)]  # the second drawn upwards
    HZ = [(350, 300, 1150, 300), (1100, 750, 400, 750)]
    for want, lines in (
        ((3.0, 40.0, 0.0), V), ((-5.0, -60.0, 0.0), V), ((2.0, 0.0, 35.0), HZ),
        ((-4.0, 30.0, -25.0), V + HZ), ((0.0, 0.0, 0.0), V + HZ),
    ):
        got = solve_guides(leaning(*want, lines), W, H)
        near = abs(got["CropAngle"] - want[0]) <= 0.2 and abs(got["PerspectiveVertical"] - want[1]) <= 2 \
            and abs(got["PerspectiveHorizontal"] - want[2]) <= 2
        check(f"finds {want}", near and got["error"] < 0.25, got)
    one = solve_guides(leaning(6.0, 0, 0, V[:1]), W, H)
    check("one line only turns the photo", one["CropAngle"] == 6.0 and one["PerspectiveVertical"] == 0
          and one["PerspectiveHorizontal"] == 0, one)
    far = solve_guides([(0.3, 0.9, 0.45, 0.1), (0.7, 0.9, 0.55, 0.1)], W, H)
    check("past the sliders' reach it stops at the limit and says so",
          abs(far["PerspectiveVertical"]) == 100 and far["error"] > 0.5, far)
    check("no lines, no answer", solve_guides([], W, H) is None)

    # Pixels: the line itself, through the real photo path.
    img = np.zeros((H, W, 3), np.uint8)
    lines = leaning(3.0, 40.0, 0.0, V)
    for x0, y0, x1, y1 in lines:
        cv2.line(img, (round(x0 * W), round(y0 * H)), (round(x1 * W), round(y1 * H)), (255,) * 3, 3)
    found = solve_guides(lines, W, H)
    out = apply_geometry(img, found)[..., 0]
    half = out[:, : out.shape[1] // 2]
    rows = np.flatnonzero(half.max(1) > 200)
    xs = [half[r].astype(float) @ np.arange(half.shape[1]) / half[r].sum() for r in (rows[20], rows[-20])]
    check("the drawn edge ends up vertical in the photo", abs(xs[0] - xs[1]) < 2.0, xs)

    # Drawing
    from PyQt6.QtCore import QEvent, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent, QPixmap
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.gpu_image_view import GpuImageView

    v = GpuImageView()
    v.resize(900, 600)
    v.show()
    pm = QPixmap(1500, 1000)
    pm.fill()
    v.set_pixmap(pm)
    v.fit_to_window()
    app.processEvents()
    vp = v.viewport()

    def mouse(kind, pos, button=Qt.MouseButton.LeftButton):
        held = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseButtonRelease else button
        QApplication.sendEvent(vp, QMouseEvent(
            kind, QPointF(pos), QPointF(vp.mapToGlobal(pos)), button, held, Qt.KeyboardModifier.NoModifier))

    def drag(a, b):
        a, b = (v.mapFromScene(QPointF(x * 1500, y * 1000)) for x, y in (a, b))
        mouse(QEvent.Type.MouseButtonPress, a)
        mouse(QEvent.Type.MouseMove, b)
        mouse(QEvent.Type.MouseButtonRelease, b)

    counts = []
    v.guidesChanged.connect(counts.append)
    drag((0.2, 0.2), (0.25, 0.8))
    check("nothing is drawn while the tool is away", v.guides() == [])
    v.set_guide_tool(True)
    drag((0.2, 0.2), (0.25, 0.8))
    g = v.guides()
    check("a drag draws a line in shares of the photo",
          len(g) == 1 and np.allclose(g[0], (0.2, 0.2, 0.25, 0.8), atol=0.01), g)
    drag((0.5, 0.5), (0.505, 0.505))
    check("a click or a tiny drag does not", len(v.guides()) == 1)
    for y in (0.3, 0.5, 0.7, 0.9):
        drag((0.4, y), (0.9, y))
    check("four at most", len(v.guides()) == 4)
    mouse(QEvent.Type.MouseButtonPress, v.mapFromScene(QPointF(0.225 * 1500, 500)), Qt.MouseButton.RightButton)
    check("right-click removes the one under the pointer", len(v.guides()) == 3 and counts[-1] == 3)
    v.set_guide_tool(False)
    check("putting it away forgets them", v.guides() == [] and not v._guides_item.isVisible())

    # Panel
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    p.show()
    seen = []
    p.upright_toggled.connect(seen.append)
    p._upright_btn.click()
    check("Apply waits for a line", seen == [True] and not p._upright_apply_btn.isEnabled())
    p.set_upright_guide_count(1)
    check("then it is on", p._upright_apply_btn.isEnabled())
    for name, act in (
        ("Crop", lambda: p._crop_btn.click()), ("another tab", p.show_masks_tab),
        ("another photo", lambda: p.set_adjustments({})), ("closing the panel", p.hide),
        ("a transform slider", lambda: p.transform_interaction.emit(True)),
    ):
        p.show()
        if not p.is_upright_active():
            p._upright_btn.click()
        act()
        check(f"{name} puts the tool away", not p.is_upright_active() and seen[-1] is False)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
