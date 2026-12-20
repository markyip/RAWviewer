"""Placed gradients are editable: move, rotate, feather, resize, Shift snap.

Covers the geometry (rawviewer_ui/gradient_handles.py), the photo view's
handle drag (press on a handle -> gradientHandleDragged), and the host
rebuilding the mask -- keeping any painting the user did on the gradient.
"""
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, Qt
from PyQt6.QtGui import QImage, QMouseEvent, QPixmap
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv[:1])

from rawviewer_ui import gradient_handles as gh  # noqa: E402

W, H = 400.0, 200.0
LIN = {"x0": 0.25, "y0": 0.5, "x1": 0.75, "y1": 0.5}  # left->right, start x=100, end x=300
RAD = {"cx": 0.5, "cy": 0.5, "rx": 0.2, "ry": 0.3, "feather": 0.5}  # rx=80px, ry=60px


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


# ------------------------------------------------------------------ geometry
def test_linear_hits():
    s = 1.0
    assert gh.linear_hit(LIN, W, H, (200, 100), s) == gh.MOVE
    assert gh.linear_hit(LIN, W, H, (200, 20), s) == gh.ROTATE  # centre line, away from pin
    assert gh.linear_hit(LIN, W, H, (102, 150), s) == gh.LINEAR_START
    assert gh.linear_hit(LIN, W, H, (299, 40), s) == gh.LINEAR_END
    assert gh.linear_hit(LIN, W, H, (150, 100), s) is None
    # Tolerances are screen pixels: zoomed out 4x, 3 image px is 0.75 screen px.
    assert gh.linear_hit(LIN, W, H, (124, 150), 0.25) == gh.LINEAR_START
    print("  OK   linear: pin moves, centre line rotates, outer lines feather")


def test_linear_drags():
    moved = gh.linear_drag(gh.MOVE, LIN, W, H, (200, 100), (240, 120))
    assert close(moved["x0"], 140 / W) and close(moved["y0"], 120 / H)
    assert close(moved["x1"], 340 / W) and close(moved["y1"], 120 / H)

    # Rotate 90 degrees about the centre: grab right of centre on the line,
    # drag to below the centre.
    rot = gh.linear_drag(gh.ROTATE, LIN, W, H, (250, 100), (200, 150))
    p0, p1 = gh.linear_points(rot, W, H)
    assert close(p0[0], 200, 1e-6) and close(p0[1], 0, 1e-6), p0
    assert close(p1[0], 200, 1e-6) and close(p1[1], 200, 1e-6), p1

    # Shift snaps to 15 degrees: a 40-degree turn lands on 45.
    q = (200 + 50 * math.cos(math.radians(40)), 100 + 50 * math.sin(math.radians(40)))
    snapped = gh.linear_drag(gh.ROTATE, LIN, W, H, (250, 100), q, shift=True)
    p0, p1 = gh.linear_points(snapped, W, H)
    assert close(math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])), 45.0, 1e-6)

    # Feather: the start line slides along the axis; the end line stays.
    wide = gh.linear_drag(gh.LINEAR_START, LIN, W, H, (100, 100), (40, 170))
    assert close(wide["x0"], 40 / W) and close(wide["y0"], 0.5) and close(wide["x1"], 0.75)
    # ... and cannot cross the other line (that would flip the effect).
    flipped = gh.linear_drag(gh.LINEAR_START, LIN, W, H, (100, 100), (380, 100))
    assert flipped["x0"] < flipped["x1"], flipped
    print("  OK   linear: move, rotate (+Shift 15 degree snap), feather without flipping")


def test_radial_hits_and_drags():
    s = 1.0
    assert gh.radial_hit(RAD, W, H, (200, 100), s) == gh.MOVE
    assert gh.radial_hit(RAD, W, H, (280, 100), s) == gh.RADIAL_RX_POS
    assert gh.radial_hit(RAD, W, H, (200, 40), s) == gh.RADIAL_RY_NEG
    # On the outline between handles: uniform scale.
    ang = math.radians(45)
    on = (200 + 80 * math.cos(ang), 100 + 60 * math.sin(ang))
    assert gh.radial_hit(RAD, W, H, on, s) == gh.RADIAL_SCALE
    inner = (200 + 40 * math.cos(ang), 100 + 30 * math.sin(ang))  # feather 0.5 -> d=0.5
    assert gh.radial_hit(RAD, W, H, inner, s) == gh.RADIAL_FEATHER
    outside = (200 + 80 * 1.2 * math.cos(ang), 100 + 60 * 1.2 * math.sin(ang))
    assert gh.radial_hit(RAD, W, H, outside, s) == gh.ROTATE

    wider = gh.radial_drag(gh.RADIAL_RX_POS, RAD, W, H, (280, 100), (320, 100))
    assert close(wider["rx"], 120 / W) and close(wider["ry"], 0.3)
    prop = gh.radial_drag(gh.RADIAL_RX_POS, RAD, W, H, (280, 100), (320, 100), shift=True)
    assert close(prop["ry"] * H, 60 * 1.5, 1e-6), "Shift did not keep the proportion"
    turned = gh.radial_drag(gh.ROTATE, RAD, W, H, (300, 100), (200, 200))
    assert close(turned["angle"], 90.0, 1e-4)
    soft = gh.radial_drag(gh.RADIAL_FEATHER, RAD, W, H, inner, (200 + 64 * math.cos(ang), 100 + 48 * math.sin(ang)))
    assert close(soft["feather"], 0.2, 1e-3), soft
    # Rotated handles follow the angle.
    pts = gh.radial_side_points(turned, W, H)
    assert close(pts[gh.RADIAL_RX_POS][0], 200, 1e-6) and close(pts[gh.RADIAL_RX_POS][1], 180, 1e-6)
    print("  OK   radial: move, side resize (+Shift proportional), scale, feather, rotate")


def test_creation_shift_snap():
    x, y = gh.snap_direction((0, 0), (100, 9))  # ~5 degrees -> 0
    assert close(y, 0.0, 1e-9) and x > 100
    x, y = gh.snap_direction((0, 0), (10, 100))  # ~84 degrees -> 90
    assert close(x, 0.0, 1e-9) and y > 100
    print("  OK   Shift while drawing snaps to 15 degrees")


# ------------------------------------------------------------------ view
def _view():
    from rawviewer_ui.gpu_image_view import GpuImageView

    v = GpuImageView()
    v.resize(800, 500)
    img = QImage(int(W), int(H), QImage.Format.Format_RGB888)
    img.fill(0x808080)
    v.set_pixmap(QPixmap.fromImage(img))
    v.show()
    app.processEvents()
    return v


def _mouse(v, etype, scene_pt, buttons, button=Qt.MouseButton.LeftButton, mods=Qt.KeyboardModifier.NoModifier):
    vp = v.mapFromScene(QPointF(*scene_pt))
    return QMouseEvent(
        etype, QPointF(vp), QPointF(v.viewport().mapToGlobal(vp)), button, buttons, mods
    )


def test_view_drag_emits_new_params():
    v = _view()
    v.set_gradient_handles("linear", dict(LIN))
    assert v.has_gradient_handles() and v._gh_items, "no handles drawn"
    got = []
    v.gradientHandleDragged.connect(lambda k, p, end: got.append((k, p, end)))
    L = Qt.MouseButton.LeftButton
    v.mousePressEvent(_mouse(v, QEvent.Type.MouseButtonPress, (200, 100), L))
    v.mouseMoveEvent(_mouse(v, QEvent.Type.MouseMove, (230, 110), L, Qt.MouseButton.NoButton))
    v.mouseReleaseEvent(_mouse(v, QEvent.Type.MouseButtonRelease, (230, 110), Qt.MouseButton.NoButton))
    assert got and got[-1][2] is True, got
    kind, params, _ = got[-1]
    assert kind == "linear"
    assert abs(params["x0"] * W - 130) < 1.0 and abs(params["y0"] * H - 110) < 1.0, params
    # An armed tool owns the photo: handles take no press.
    v.set_dodge_burn_mode(True)
    got.clear()
    v.mousePressEvent(_mouse(v, QEvent.Type.MouseButtonPress, (230, 110), L))
    assert v._gh_drag is None, "handle grabbed while a brush is armed"
    v.set_dodge_burn_mode(False)
    v.clear_gradient_handles()
    assert not v._gh_items
    print("  OK   view: dragging the pin moves the gradient; tools take precedence")


# ------------------------------------------------------------------ host
def test_host_rebuild_keeps_painting():
    import main as M
    from raw_mask_layers import MaskLayer, MaskLayerStack
    from raw_range_masks import linear_gradient_alpha

    h, w = 100, 200
    params = {"x0": 0.0, "y0": 0.5, "x1": 0.5, "y1": 0.5}  # left half fades out
    alpha = linear_gradient_alpha(h, w, **params)
    alpha[10:20, 180:190] = 1.0  # a dab painted on the far right
    layer = MaskLayer(alpha.copy(), name="Linear Gradient", kind="linear")
    layer.gradient_params = dict(params)
    stack = MaskLayerStack([layer])

    class _Panel:
        def active_mask_index(self):
            return 0

        def active_component_index(self):
            return None

        def force_mask_overlay_visible(self):
            pass

        def refresh_mask_row_icon(self):
            pass

        def get_adjustments(self):
            return {}

    class _Host:
        _MASK_OVERLAY_STROKE_MAX_DIM = 0
        _gradient_alpha_from_params = staticmethod(M.RAWImageViewer._gradient_alpha_from_params)
        _selected_gradient_target = M.RAWImageViewer._selected_gradient_target
        _on_gradient_handle_dragged = M.RAWImageViewer._on_gradient_handle_dragged

        def __init__(self):
            self.single_image_adjust_panel = _Panel()
            self._mask_layer_stack = stack
            self._gradient_edit = None
            self.committed = 0

        def _dodge_burn_mask_shape(self):
            return (h, w)

        def _sync_mask_layer_overlay(self, **_k):
            pass

        def _on_adjust_panel_editing_finished(self, _adj):
            self.committed += 1

        def _sync_gradient_handles(self):
            pass

    host = _Host()
    moved = dict(params, x0=0.5, x1=1.0)  # gradient now on the right half
    host._on_gradient_handle_dragged("linear", moved, False)
    host._on_gradient_handle_dragged("linear", moved, True)
    assert host.committed == 1 and host._gradient_edit is None
    assert layer.gradient_params == moved
    out = layer.alpha
    assert out.shape == (h, w)
    # Full effect behind the new start line, half way at its centre.
    assert out[50, 100] > 0.99, "new gradient not built"
    assert abs(float(out[50, 150]) - 0.5) < 0.02, float(out[50, 150])
    assert np.all(out[10:20, 180:190] > 0.99), "the painted dab was wiped by the move"
    print("  OK   host: moving a gradient rebuilds it and keeps painting on it")


def main() -> int:
    test_linear_hits()
    test_linear_drags()
    test_radial_hits_and_drags()
    test_creation_shift_snap()
    test_view_drag_emits_new_params()
    test_host_rebuild_keeps_painting()
    print("ALL GRADIENT HANDLE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
