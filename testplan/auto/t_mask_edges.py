#!/usr/bin/env python3
"""Mask Feather and Grow / Shrink, and the luminance map."""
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
    import numpy as np

    import mask_layers_xmp as mx
    import raw_edit_pipeline as rp
    from raw_adjustments import DEFAULT_ADJUSTMENTS as D
    from raw_mask_layers import (
        MASK_LAYERS_OBJ_KEY, MaskLayer, MaskLayerStack, _nonzero_bbox, apply_mask_layers,
    )

    H, W = 800, 1200
    square = np.zeros((H, W), np.float32)
    square[300:500, 500:700] = 1.0

    def layer(**kw):
        return MaskLayer(square.copy(), adjustments={"Exposure2012": 1.0}, **kw)

    area = lambda m: float(m.effective_alpha_at(H, W).sum())
    plain = area(layer())
    check("untouched masks are returned as they were", layer().alpha_at(H, W) is not None
          and np.array_equal(layer().alpha_at(H, W), square))
    check("grow makes it larger", area(layer(grow=50.0)) > plain * 1.15, area(layer(grow=50.0)) / plain)
    check("shrink makes it smaller", area(layer(grow=-50.0)) < plain * 0.85)
    steps = [area(layer(grow=float(g))) for g in range(0, 30, 3)]
    check("every slider step moves the edge", all(b > a for a, b in zip(steps, steps[1:])), steps)
    f = layer(feather=60.0).alpha_at(H, W)
    check("feather softens the edge", 0.3 < f[400, 500] < 0.7 and 0 < f[400, 480] < 0.5, f[400, 480])
    check("feather keeps the middle", f[400, 600] > 0.98, f[400, 600])
    edge = np.zeros((H, W), np.float32)
    edge[:, :600] = 1.0
    e = MaskLayer(edge, feather=100.0, grow=-20.0).alpha_at(H, W)
    check("the frame border is not an edge", e[400, 0] > 0.99 and e[0, 100] > 0.99, (e[400, 0], e[0, 100]))
    soft = np.tile(np.linspace(1, 0, W, dtype=np.float32), (H, 1))
    g = MaskLayer(soft, grow=60.0).alpha_at(H, W)
    check("growing a gradient keeps it a gradient", 0.4 < g[400, 600] < 0.62 and len(np.unique(g[400].round(2))) > 60)

    small, big = layer(feather=40, grow=40).alpha_at(400, 600), layer(feather=40, grow=40).alpha_at(1600, 2400)
    check("the same at any size", float(np.abs(small - big[2::4, 2::4]).max()) < 0.12,
          float(np.abs(small - big[2::4, 2::4]).max()))

    for name, m in {
        "plain": layer(feather=80.0, grow=80.0),
        "group": MaskLayer(np.zeros((H, W), np.float32), adjustments={"Exposure2012": 1.0},
                           components=[MaskLayer(square.copy(), grow=60.0), MaskLayer(square.copy() * 0)],
                           feather=80.0),
        "inverted": layer(feather=80.0, grow=80.0, invert=True),
    }.items():
        y0, y1, x0, x1 = m.effective_bbox()
        a = m.effective_alpha_at(H, W)
        inside = a[y0:y1, x0:x1]
        check(f"{name}: nothing is cut off", abs(float(inside.sum()) - float(a.sum())) < 1.0,
              float(a.sum() - inside.sum()))
        stack = MaskLayerStack([m])
        back = mx.deserialize_stack(mx.serialize_stack(stack))
        check(f"{name}: saved and loaded", float(np.abs(
            back.layers[0].effective_alpha_at(H, W) - a).max()) < 0.02)
        img = np.full((H, W, 3), 0.2, np.float32)
        one = apply_mask_layers(img, stack)
        parts = [apply_mask_layers(img[y:y + 100], stack, row_offset=y, full_height=H) for y in range(0, H, 100)]
        check(f"{name}: no seams in bands", float(np.abs(one - np.concatenate(parts)).max()) < 1e-5)

    s = MaskLayerStack([layer()])
    adj = {**D, MASK_LAYERS_OBJ_KEY: s}
    base = np.full((H, W, 3), 0.2, np.float32)
    cache = rp.PreviewStageCache()
    p0 = rp.render_adjust_preview_uint16(base, adj, cache).copy()
    s.layers[0].grow = 70.0
    p1 = rp.render_adjust_preview_uint16(base, adj, cache)
    check("moving the slider changes the picture", not np.array_equal(p0, p1))
    s.layers[0].grow = 0.0
    check("and back again", np.array_equal(p0, rp.render_adjust_preview_uint16(base, adj, cache)))

    a, b = layer(feather=30.0, grow=-10.0), MaskLayer(square.copy())
    b.take_edge_from(a)
    check("combining masks moves the edge once", (a.has_edge, b.feather, b.grow) == (False, 30.0, -10.0))

    # -- panel ---------------------------------------------------------------
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget
    from rawviewer_ui.gpu_image_view import GpuImageView

    panel = ImageAdjustPanelWidget()
    panel.show()
    group = MaskLayer(np.zeros((H, W), np.float32), components=[layer(grow=20.0), layer()])
    stack = MaskLayerStack([layer(feather=25.0), group])
    panel.set_mask_layer_stack(stack)
    panel.select_mask_index(0)
    sl = panel._mask_edge_sliders
    check("sliders show the mask's edge", (sl["feather"].value(), sl["grow"].value()) == (25, 0))
    got = []
    panel.mask_edge_changed.connect(lambda: got.append(1))
    sl["grow"].setValue(-40)
    check("moving one edits the mask", stack.layers[0].grow == -40.0 and got)
    panel.select_mask_component(1, 0)
    check("a selected part has its own edge", sl["grow"].value() == 20)
    sl["feather"].setValue(33)
    check("and is edited on its own", group.components[0].feather == 33.0 and group.feather == 0.0)
    panel.select_mask_index(0)
    panel._reset_mask_edge("grow")
    check("clicking the value resets", stack.layers[0].grow == 0.0 and sl["grow"].value() == 0)

    asked = []
    panel.inspection_requested.connect(asked.append)
    panel.set_mask_layer_mode("luma")
    check("the map is offered while picking a tone", not panel._mask_luma_map_btn.isHidden() and asked == [])
    panel._mask_luma_map_btn.setChecked(True)
    panel.disarm_mask_layer_tools()
    check("shown on request, gone with the tool", asked == ["luma", ""], asked)

    gv = GpuImageView()
    gv.resize(400, 300)
    img = np.zeros((60, 90, 3), np.uint8)
    img[..., 0] = 200
    gv.set_pixmap(QPixmap.fromImage(QImage(img.data, 90, 60, 270, QImage.Format.Format_RGB888).copy()))
    gv.set_inspection(lambda gray: gray)
    item = gv._inspection_item
    px = item.pixmap().toImage().pixelColor(5, 5)
    check("the map is grey", item.isVisible() and px.red() == px.green() == px.blue() and 50 < px.red() < 70, px.getRgb())
    img16 = np.full((60, 90, 3), 40000, np.uint16)
    gv.set_rgb_numpy(img16)
    px = item.pixmap().toImage().pixelColor(5, 5)
    check("it follows a new render, 16-bit too", 150 < px.red() < 162, px.getRgb())
    gv.set_inspection(None)
    check("and goes away", not item.isVisible())
    app.processEvents()

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
