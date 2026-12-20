"""Regression suite for All-Tier Lightroom-grade Masking:
- Tier 1: 5 Lightroom overlay verification modes, overlay colors, truthful linear
  alpha (no double attenuation / +45 floor), erase auto-show, Global Dodge/Burn
  overlay de-collision, Hover-to-Peek on MaskTreeWidget.
- Tier 2: Intersect (∩) blend mode + XMP round-trip, explicit + Add / − Subtract /
  ∩ Intersect component menu, Linear & Radial Gradient alpha generators + XMP
  persistence + interactive canvas drag tool, dual-ring brush cursor (+/−),
  Alt-hold temporary Paint ↔ Erase flip.
- Tier 3: Master Amount slider (0–200%) scaling & XMP round-trip, Duplicate &
  Invert Mask, Reset Mask Sliders, Copy/Paste Masks across frames.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)


def _pixmap_rgba(pm: QPixmap) -> np.ndarray:
    img = pm.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    ptr.setsize(h * img.bytesPerLine())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, img.bytesPerLine()))
    return arr[:, : w * 4].reshape((h, w, 4)).copy()


def _make_view_with_photo(h: int = 80, w: int = 120):
    from rawviewer_ui.gpu_image_view import GpuImageView

    v = GpuImageView()
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    rgb[:, :, 1] = 120
    rgb[:, :, 2] = 60
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    v.set_pixmap(QPixmap.fromImage(qimg))
    return v


def test_intersect_blend_and_xmp():
    from mask_layers_xmp import deserialize_stack, serialize_stack
    from raw_mask_layers import MaskLayer, MaskLayerStack

    h, w = 40, 60
    a = np.zeros((h, w), dtype=np.float32)
    a[:, :40] = 1.0  # left 2/3
    b = np.zeros((h, w), dtype=np.float32)
    b[:, 20:] = 1.0  # right 2/3

    c1 = MaskLayer(a, name="Left", blend="add")
    c2 = MaskLayer(b, name="Right", blend="intersect")
    grp = MaskLayer(np.zeros((h, w), dtype=np.float32), name="Overlap", components=[c1, c2])
    eff = grp.effective_alpha_at(h, w)
    assert eff[20, 10] < 0.01, f"left-only should be 0 after intersect, got {eff[20, 10]}"
    assert eff[20, 30] > 0.99, f"overlap should be 1 after intersect, got {eff[20, 30]}"
    assert eff[20, 50] < 0.01, f"right-only should be 0 after intersect, got {eff[20, 50]}"

    stack = MaskLayerStack(layers=[grp])
    serial = serialize_stack(stack)
    restored = deserialize_stack(serial)
    assert restored is not None and len(restored.layers) == 1
    rgrp = restored.layers[0]
    assert rgrp.is_group and len(rgrp.components) == 2
    assert rgrp.components[1].blend == "intersect"
    reff = rgrp.effective_alpha_at(h, w)
    assert np.allclose(eff, reff, atol=0.02)
    print("  OK   intersect blend mode & XMP round-trip")


def test_master_amount_scaling_and_xmp():
    from mask_layers_xmp import deserialize_stack, serialize_stack
    from raw_mask_layers import MaskLayer, MaskLayerStack, apply_mask_layers

    h, w = 32, 32
    base = np.full((h, w, 3), 0.25, dtype=np.float32)
    alpha = np.ones((h, w), dtype=np.float32)

    l_zero = MaskLayer(alpha.copy(), adjustments={"Exposure2012": 1.0}, amount=0.0)
    l_one = MaskLayer(alpha.copy(), adjustments={"Exposure2012": 1.0}, amount=1.0)
    l_two = MaskLayer(alpha.copy(), adjustments={"Exposure2012": 1.0}, amount=2.0)

    out0 = apply_mask_layers(base.copy(), MaskLayerStack(layers=[l_zero]))
    out1 = apply_mask_layers(base.copy(), MaskLayerStack(layers=[l_one]))
    out2 = apply_mask_layers(base.copy(), MaskLayerStack(layers=[l_two]))

    assert np.allclose(out0, base, atol=1e-5), "amount=0 must be a no-op"
    assert float(out1.mean()) > float(base.mean()) + 0.15
    assert float(out2.mean()) > float(out1.mean()) + 0.15, "amount=2.0 must amplify Exposure"

    # XMP round-trip
    serial = serialize_stack(MaskLayerStack(layers=[l_two]))
    restored = deserialize_stack(serial)
    assert restored is not None
    assert abs(restored.layers[0].amount - 2.0) < 1e-3
    print("  OK   master Amount slider scaling (0%/100%/200%) & XMP round-trip")


def test_linear_and_radial_gradient_generators_and_xmp():
    from mask_layers_xmp import deserialize_stack, serialize_stack
    from raw_mask_layers import MaskLayer, MaskLayerStack
    from raw_range_masks import linear_gradient_alpha, radial_gradient_alpha

    h, w = 60, 100
    lin = linear_gradient_alpha(h, w, x0=0.5, y0=0.1, x1=0.5, y1=0.9)
    assert lin.shape == (h, w) and lin.dtype == np.float32
    assert lin[0, 50] > 0.99, f"top should be masked, got {lin[0, 50]}"
    assert 0.4 < lin[30, 50] < 0.6, f"midpoint should be ~0.5, got {lin[30, 50]}"
    assert lin[59, 50] < 0.01, f"bottom should be unmasked, got {lin[59, 50]}"

    rad = radial_gradient_alpha(h, w, cx=0.5, cy=0.5, rx=0.25, ry=0.25, feather=0.5)
    assert rad.shape == (h, w) and rad.dtype == np.float32
    assert rad[30, 50] > 0.99, f"center should be 1, got {rad[30, 50]}"
    assert rad[0, 0] < 0.01, f"corner should be 0, got {rad[0, 0]}"

    rad_inv = radial_gradient_alpha(h, w, cx=0.5, cy=0.5, rx=0.25, ry=0.25, feather=0.5, invert=True)
    assert np.allclose(rad + rad_inv, 1.0, atol=1e-5)

    params = {"x0": 0.5, "y0": 0.1, "x1": 0.5, "y1": 0.9}
    layer = MaskLayer(lin, name="Sky Grad", kind="linear", gradient_params=params)
    serial = serialize_stack(MaskLayerStack(layers=[layer]))
    restored = deserialize_stack(serial)
    assert restored is not None
    rl = restored.layers[0]
    assert rl.kind == "linear"
    assert rl.gradient_params is not None and abs(rl.gradient_params["y1"] - 0.9) < 1e-4
    print("  OK   linear & radial gradient generators & XMP persistence")


def test_five_lightroom_overlay_modes_and_linear_alpha():
    from raw_mask_layers import MaskLayer
    from rawviewer_ui.gpu_image_view import MASK_OVERLAY_MODES

    h, w = 80, 120
    v = _make_view_with_photo(h, w)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[:, :60] = 1.0      # left half fully masked
    alpha[:, 60:90] = 0.25   # 25% feathered strip
    # right quarter 0.0 (erased)
    layer = MaskLayer(alpha, name="Test")

    # 1. Color overlay: truthful linear alpha (no +45 jump, no 0.45 item double-attenuation)
    v.set_mask_overlay_mode("color")
    v.set_mask_overlay_color("ember")
    v.update_mask_layer_overlay([layer], 0)
    assert abs(v._mask_item.opacity() - 1.0) < 1e-3, "mask layer item opacity must be 1.0 (no double attenuation)"
    rgba = _pixmap_rgba(v._mask_item.pixmap())
    a_full = int(rgba[40, 30, 3])
    a_quarter = int(rgba[40, 75, 3])
    a_erased = int(rgba[40, 110, 3])
    assert a_erased == 0, f"erased region must have alpha=0, got {a_erased}"
    assert a_full > 140, f"full mask should be clearly visible (~158), got {a_full}"
    # Linear proportion check: 25% mask should be ~25% of full overlay alpha (not inflated by +45 floor)
    ratio = a_quarter / max(1, a_full)
    assert 0.18 < ratio < 0.34, f"expected linear ~0.25 alpha ratio, got {ratio:.2f} ({a_quarter}/{a_full})"

    # 2. Color on B&W: unmasked region is monochrome opaque, masked is tinted
    v.set_mask_overlay_mode("color_bw")
    v.set_mask_overlay_color("red")
    v.update_mask_layer_overlay([layer], 0)
    rgba_bw = _pixmap_rgba(v._mask_item.pixmap())
    r_u, g_u, b_u, a_u = [int(c) for c in rgba_bw[40, 110]]
    assert a_u == 255 and abs(r_u - g_u) <= 2 and abs(g_u - b_u) <= 2, f"unmasked must be opaque B&W, got {(r_u,g_u,b_u,a_u)}"
    r_m, g_m, b_m, _ = [int(c) for c in rgba_bw[40, 30]]
    assert r_m > g_m + 30, f"masked region must show red tint on B&W, got {(r_m,g_m,b_m)}"

    # 3. White on Black: pure alpha matte
    v.set_mask_overlay_mode("white_on_black")
    v.update_mask_layer_overlay([layer], 0)
    rgba_wob = _pixmap_rgba(v._mask_item.pixmap())
    assert int(rgba_wob[40, 30, 0]) > 250 and int(rgba_wob[40, 30, 3]) == 255
    assert int(rgba_wob[40, 110, 0]) == 0 and int(rgba_wob[40, 110, 3]) == 255
    assert 55 <= int(rgba_wob[40, 75, 0]) <= 72, f"25% alpha should map to ~64 grey, got {rgba_wob[40, 75, 0]}"

    # 4. Image on Black: overlay is transparent (alpha=0) over masked area so photo shines through, opaque black over unmasked
    v.set_mask_overlay_mode("image_on_black")
    v.update_mask_layer_overlay([layer], 0)
    rgba_iob = _pixmap_rgba(v._mask_item.pixmap())
    assert int(rgba_iob[40, 30, 3]) == 0, "masked pixel overlay must be transparent (photo shows through)"
    assert int(rgba_iob[40, 110, 0]) == 0 and int(rgba_iob[40, 110, 3]) == 255, "unmasked pixel must be opaque black"

    # 5. Image on White: overlay is transparent over masked area, opaque white over unmasked
    v.set_mask_overlay_mode("image_on_white")
    v.update_mask_layer_overlay([layer], 0)
    rgba_iow = _pixmap_rgba(v._mask_item.pixmap())
    assert int(rgba_iow[40, 30, 3]) == 0, "masked pixel overlay must be transparent (photo shows through)"
    assert int(rgba_iow[40, 110, 0]) == 255 and int(rgba_iow[40, 110, 3]) == 255, "unmasked pixel must be opaque white"

    # Mode cycling visits all 5 modes
    mode_ids = tuple(m[0] for m in MASK_OVERLAY_MODES)
    v.set_mask_overlay_mode(mode_ids[0])
    seen = [v.mask_overlay_mode()]
    for _ in range(len(mode_ids) - 1):
        seen.append(v.cycle_mask_overlay_mode())
    assert tuple(seen) == mode_ids
    print("  OK   all 5 Lightroom overlay modes, colors & linear alpha")


def test_dual_ring_brush_cursor_and_gradient_signal():
    v = _make_view_with_photo(80, 120)
    v.set_dodge_burn_brush_radius(30.0)
    v.set_dodge_burn_brush_feather(0.5)
    v.set_brush_cursor_mode("add")
    v._ensure_brush_cursor_pixmap()
    pm_add = v._brush_cursor_item.pixmap()
    assert pm_add is not None and not pm_add.isNull()

    v.set_brush_cursor_mode("erase")
    v._ensure_brush_cursor_pixmap()
    pm_erase = v._brush_cursor_item.pixmap()
    assert pm_erase is not None and not pm_erase.isNull()
    # Add (+) vs Erase (−) cursor pixmaps must actually differ at center!
    a_add = _pixmap_rgba(pm_add)
    a_erase = _pixmap_rgba(pm_erase)
    assert not np.array_equal(a_add, a_erase), "Add (+) and Erase (−) brush cursors must differ"

    # Gradient tool mode
    v.set_gradient_tool_mode("linear")
    assert v._gradient_tool_mode == "linear"
    v.set_gradient_tool_mode(None)
    assert v._gradient_tool_mode is None
    print("  OK   dual-ring brush cursor (+/−) & gradient tool mode")


def test_adjust_panel_lightroom_controls_and_global_erase_visibility():
    from raw_mask_layers import MaskLayer, MaskLayerStack
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    p.show()
    # Global Erase must ALWAYS turn on the mask overlay even if user hid it!
    p._mask_user_hidden = True
    p._db_show_mask_btn.setChecked(False)
    p.set_dodge_burn_mode("erase", toggle=False)
    assert p.dodge_burn_show_mask(), "Arming Global Erase must force mask overlay visible"

    # Switch to Masks tab and verify Lightroom controls
    p._panel_tabs.set_current(1)
    h, w = 40, 60
    c1 = MaskLayer(np.ones((h, w), np.float32), name="A", blend="add")
    c2 = MaskLayer(np.ones((h, w), np.float32), name="B", blend="intersect")
    grp = MaskLayer(np.zeros((h, w), np.float32), name="Group 1", components=[c1, c2], amount=1.5)
    p.set_mask_layer_stack(MaskLayerStack(layers=[grp]))

    # Component label uses ∩ for intersect
    parent_item = p._mask_list.topLevelItem(0)
    assert parent_item.child(0).text(0) == "+ A"
    assert parent_item.child(1).text(0) == "∩ B"

    # Overlay bar + compose bar visible when mask exists
    assert p._mask_compose_wrap.isVisible()
    # One overlay style: the mode / colour combos are hidden state holders;
    # Overlay sits on the mask-state row and right-click picks the colour.
    assert not p._mask_overlay_bar.isVisible()
    assert p._mask_show_overlay_btn.isVisible()
    assert (
        p._mask_show_overlay_btn.contextMenuPolicy()
        == Qt.ContextMenuPolicy.CustomContextMenu
    )
    colours = []
    p.mask_overlay_color_changed.connect(colours.append)
    p._set_mask_overlay_color("green")
    assert colours == ["green"], colours

    # Amount is no longer shown, but a saved one is still honoured and the
    # mask's Reset still returns it to 100%.
    assert not p._mask_amount_wrap.isVisible()
    assert p._mask_amount_slider.value() == 150
    p._reset_mask_amount()
    assert abs(grp.amount - 1.0) < 1e-4 and p._mask_amount_slider.value() == 100

    # Overlay toggle two-way sync between Masks tab and Global tab
    p._mask_show_overlay_btn.setChecked(True)
    assert p.dodge_burn_show_mask() is True
    p._db_show_mask_btn.setChecked(False)
    assert p._mask_show_overlay_btn.isChecked() is False

    # Overlay mode combo signal & UI sync
    modes_seen = []
    p.mask_overlay_mode_changed.connect(modes_seen.append)
    p.set_mask_overlay_mode_ui("color")
    assert p._mask_overlay_color_combo.isEnabled()
    assert modes_seen == [], "UI sync must not re-emit"

    # Gradient create buttons arm linear/radial
    p._on_mask_create("linear")
    assert p.mask_layer_mode() == "linear"
    p._on_mask_create("radial")
    assert p.mask_layer_mode() == "radial"
    p.disarm_mask_layer_tools()
    assert p.mask_layer_mode() is None
    print("  OK   Adjust panel Lightroom controls, Amount, Overlay bar & Global Erase auto-show")


def test_host_wiring_duplicate_invert_reset_copy_paste_compose_and_decollision():
    """Verify host methods on ImageViewer directly (using lightweight stub host)."""
    import main as main_mod
    from raw_mask_layers import MaskLayer, MaskLayerStack
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    h, w = 40, 60

    class _StubHost:
        pass

    host = _StubHost()
    host.single_image_adjust_panel = ImageAdjustPanelWidget()
    host.gpu_view = _make_view_with_photo(h, w)
    host._mask_layer_stack = MaskLayerStack(
        layers=[
            MaskLayer(
                np.ones((h, w), dtype=np.float32),
                adjustments={"Exposure2012": 1.25},
                name="Subject",
                amount=1.4,
            )
        ]
    )
    host._dodge_burn_mask = None
    host._spot_heal_mask = None
    host._MASK_OVERLAY_STROKE_MAX_DIM = 1280
    host._dodge_burn_mask_shape = lambda: (h, w)
    host._show_status = lambda msg, ms=0: None
    host._on_adjust_panel_editing_finished = lambda adj: None
    host._sync_dodge_burn_mask_overlay = lambda: setattr(host, "_db_overlay_synced", True)
    host._masks_tab_is_forward = lambda: True

    # Bind real RAWImageViewer methods onto the stub
    for name in (
        "_on_mask_layer_duplicate_invert",
        "_on_mask_layer_reset",
        "_on_mask_copy_requested",
        "_on_mask_paste_requested",
        "_on_mask_component_blend_set",
        "_on_mask_component_add_requested",
        "_add_mask_layer_from_alpha",
        "_on_mask_gradient_dragged",
        "_on_mask_overlay_mode_changed",
        "_on_mask_overlay_color_changed",
        "_on_mask_row_hovered",
        "_sync_mask_layer_overlay",
        "_on_dodge_burn_mask_toggled",
    ):
        setattr(host, name, getattr(main_mod.RAWImageViewer, name).__get__(host, _StubHost))

    host.single_image_adjust_panel.set_mask_layer_stack(host._mask_layer_stack)

    # 1. Duplicate & Invert
    host._on_mask_layer_duplicate_invert(0)
    assert len(host._mask_layer_stack.layers) == 2
    inv_layer = host._mask_layer_stack.layers[1]
    assert inv_layer.invert is True
    assert "inverted copy" in inv_layer.name
    assert abs(inv_layer.amount - 1.4) < 1e-4

    # 2. Reset Mask Sliders
    host._on_mask_layer_reset(1)
    assert inv_layer.adjustments == {} and abs(inv_layer.amount - 1.0) < 1e-4

    # 3. Copy & Paste Masks
    host._on_mask_copy_requested()
    assert getattr(host, "_copied_mask_stack_serial", None)
    host._on_mask_paste_requested()
    assert len(host._mask_layer_stack.layers) == 4

    # 4. + Add / − Subtract / ∩ Intersect component add (Linear Gradient via intersect)
    host._on_mask_component_add_requested(0, "intersect", "linear")
    assert host._pending_mask_component_target == (0, "intersect")
    host._on_mask_gradient_dragged("linear", {"x0": 0.5, "y0": 0.0, "x1": 0.5, "y1": 1.0}, False)
    host._on_mask_gradient_dragged("linear", {"x0": 0.5, "y0": 0.1, "x1": 0.5, "y1": 0.9}, True)
    grp0 = host._mask_layer_stack.layers[0]
    assert grp0.is_group and len(grp0.components) == 2
    assert grp0.components[1].blend == "intersect"
    assert grp0.components[1].kind == "linear"

    # 5. Hover-to-Peek does not mutate persistent overlay_hidden
    host._mask_layer_stack.layers[1].overlay_hidden = True
    host._on_mask_row_hovered(1)
    assert host._mask_layer_stack.layers[1].overlay_hidden is True
    host._on_mask_row_hovered(-1)

    # 6. Global Dodge/Burn Mask (M) de-collision when Mask Layers also exist
    host._db_overlay_synced = False
    host._masks_tab_is_forward = lambda: False
    host._dodge_burn_mask = object()
    host._on_dodge_burn_mask_toggled(True)
    assert host._db_overlay_synced is True, "Global tab with Dodge/Burn must sync Dodge/Burn overlay, not Mask Layers"
    # ... and with NOTHING painted yet: Global's Mask (M) still shows its own
    # (empty) mask, never a Masks-tab layer.
    host._db_overlay_synced = False
    host._dodge_burn_mask = None
    host._spot_heal_mask = None
    host._on_dodge_burn_mask_toggled(True)
    assert host._db_overlay_synced is True, "Global Mask (M) showed a mask layer"
    print("  OK   host Duplicate&Invert, Reset, Copy/Paste, Intersect Gradient, Hover-to-Peek & Global de-collision")


if __name__ == "__main__":
    print("Running Lightroom-grade Masking test suite...")
    test_intersect_blend_and_xmp()
    test_master_amount_scaling_and_xmp()
    test_linear_and_radial_gradient_generators_and_xmp()
    test_five_lightroom_overlay_modes_and_linear_alpha()
    test_dual_ring_brush_cursor_and_gradient_signal()
    test_adjust_panel_lightroom_controls_and_global_erase_visibility()
    test_host_wiring_duplicate_invert_reset_copy_paste_compose_and_decollision()
    print("ALL LIGHTROOM MASKING TESTS PASSED")
