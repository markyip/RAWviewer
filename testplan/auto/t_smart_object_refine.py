"""Regression tests for the unified multi-cue Smart Object & Smart Refine system.

Verifies:
  1. ``raw_smart_object.compose_smart_object_alpha`` fuses AI prior + Edge Snap
     (default ON) with opt-in Depth, Color, and Luminance matching.
  2. Separate ``Subject`` (1-click) and ``Smart Object`` (click-to-pick) buttons
     exist in the Masks panel.
  3. The Smart Refine strip hides for regular brush masks and appears
     automatically for Subject / Smart Object masks, emitting
     ``mask_smart_refine_changed(index, params)`` with seed values preserved.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtWidgets import QApplication

from raw_mask_layers import MaskLayer, MaskLayerStack
from raw_smart_object import (
    compose_smart_object_alpha,
    default_smart_refine_params,
    sample_smart_seed,
)
from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget


def test_multi_cue_fusion_math():
    h, w = 80, 120
    # Synthetic scene:
    # - Left half (x < 60): bright yellow object (R=0.95, G=0.85, B=0.10)
    # - Right half (x >= 60): dark blue object (R=0.10, G=0.20, B=0.70)
    # - Top half (y < 40): near depth = 0.90; Bottom half (y >= 40): far depth = 0.15
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :60] = (0.95, 0.85, 0.10)
    rgb[:, 60:] = (0.10, 0.20, 0.70)

    depth = np.zeros((h, w), dtype=np.float32)
    depth[:40, :] = 0.90
    depth[40:, :] = 0.15

    # Broad AI prior covering the whole frame
    base_alpha = np.ones((h, w), dtype=np.float32)

    # Seed clicked on top-left (bright yellow, near depth)
    params = default_smart_refine_params()
    assert params["edge_snap"] is True
    assert params["depth_enabled"] is False
    assert params["color_enabled"] is False
    assert params["luma_enabled"] is False

    seed = sample_smart_seed(rgb, base_alpha, click_xy=(20, 15), depth_map=depth)
    params.update(seed)
    assert abs(params["seed_depth"] - 0.90) < 0.05

    # Default (AI + Edge Snap only): keeps full AI prior
    m_default = compose_smart_object_alpha(base_alpha, rgb, params, depth_map=depth)
    assert float(m_default.mean()) > 0.95, f"default dropped coverage: {m_default.mean()}"

    # Enable Color Match -> isolates yellow left half, drops blue right half
    p_color = dict(params, color_enabled=True, color_tolerance=25)
    m_color = compose_smart_object_alpha(base_alpha, rgb, p_color, depth_map=depth)
    assert float(m_color[:, :55].mean()) > 0.90, "Color Match lost yellow target"
    assert float(m_color[:, 65:].mean()) < 0.05, "Color Match failed to drop blue region"

    # Enable Depth Match -> isolates near top half, drops far bottom half
    p_depth = dict(params, depth_enabled=True, depth_tolerance=25)
    m_depth = compose_smart_object_alpha(base_alpha, rgb, p_depth, depth_map=depth)
    assert float(m_depth[:35, :].mean()) > 0.90, "Depth Match lost near target"
    assert float(m_depth[45:, :].mean()) < 0.05, "Depth Match failed to drop far region"

    # Enable Luminance Match -> isolates bright yellow left half vs dark blue right half
    p_luma = dict(params, luma_enabled=True, luma_tolerance=25)
    m_luma = compose_smart_object_alpha(base_alpha, rgb, p_luma, depth_map=depth)
    assert float(m_luma[:, :55].mean()) > 0.90, "Luminance Match lost bright target"
    assert float(m_luma[:, 65:].mean()) < 0.05, "Luminance Match failed to drop dark region"

    # Combine Depth + Color -> isolates ONLY top-left quadrant!
    p_combo = dict(
        params,
        depth_enabled=True,
        depth_tolerance=25,
        color_enabled=True,
        color_tolerance=25,
    )
    m_combo = compose_smart_object_alpha(base_alpha, rgb, p_combo, depth_map=depth)
    assert float(m_combo[:35, :55].mean()) > 0.90, "Combined cue lost top-left quadrant"
    assert float(m_combo[:35, 65:].mean()) < 0.05, "Combined cue kept top-right"
    assert float(m_combo[45:, :55].mean()) < 0.05, "Combined cue kept bottom-left"
    assert float(m_combo[45:, 65:].mean()) < 0.05, "Combined cue kept bottom-right"
    print("  OK   multi-cue fusion isolates Depth, Color, Luminance, and combined intersections")


def test_smart_refine_panel_ui():
    app = QApplication.instance() or QApplication([])
    p = ImageAdjustPanelWidget()
    p.show()
    p._panel_tabs.set_current(1)

    # Separate Subject (1-click) and Smart Object (click-to-pick) labels
    assert p._mask_ai_subject_btn.text() == "Subject"
    assert p._mask_ai_click_btn.text() == "Smart Object"

    # Plain brush mask -> Smart Refine hidden
    brush_layer = MaskLayer(np.ones((32, 32), dtype=np.float32), name="Mask 1")
    smart_layer = MaskLayer(
        np.ones((32, 32), dtype=np.float32),
        name="Smart Object",
        source="sam",
        smart_refine=default_smart_refine_params(),
    )
    smart_layer.smart_refine["seed_luma"] = 0.72
    p.set_mask_layer_stack(MaskLayerStack([brush_layer, smart_layer]))

    p.select_mask_index(0)
    assert not p._mask_smart_refine_wrap.isVisible(), "Smart Refine shown for plain brush mask"

    p.select_mask_index(1)
    assert p._mask_smart_refine_wrap.isVisible(), "Smart Refine hidden for Smart Object mask"
    assert p._mask_sr_checks["edge_snap"].isChecked() is True
    assert p._mask_sr_checks["depth_enabled"].isChecked() is False
    assert p._mask_sr_checks["color_enabled"].isChecked() is False
    assert p._mask_sr_checks["luma_enabled"].isChecked() is False

    emitted = []
    p.mask_smart_refine_changed.connect(lambda idx, params: emitted.append((idx, params)))
    p._mask_sr_checks["color_enabled"].setChecked(True)
    p._mask_sr_sliders["color_tolerance"].setValue(45)

    assert len(emitted) >= 2, f"Expected live signal emissions, got {len(emitted)}"
    last_idx, last_params = emitted[-1]
    assert last_idx == 1
    assert last_params["color_enabled"] is True
    assert last_params["color_tolerance"] == 45
    assert last_params["seed_luma"] == 0.72, "UI update clobbered seed_luma"
    print("  OK   Smart Refine UI visibility, defaults, and live signal verified")


def test_smart_refine_roundtrip():
    from mask_layers_xmp import deserialize_stack, serialize_stack

    alpha = np.zeros((80, 120), dtype=np.float32)
    alpha[20:60, 30:90] = 1.0
    base = alpha.copy()
    base[10:70, 20:100] = 0.8
    recipe = default_smart_refine_params()
    recipe.update(
        {
            "color_enabled": True,
            "color_tolerance": 40,
            "seed_lab": [55.0, 12.0, -4.0],
            "seed_luma": 0.61,
            "seed_xy": [0.4, 0.5],
        }
    )
    layer = MaskLayer(alpha, name="Smart Object", source="sam", smart_refine=recipe)
    layer._smart_base_alpha = base
    back = deserialize_stack(serialize_stack(MaskLayerStack([layer])))
    assert back is not None and len(back.layers) == 1
    got = back.layers[0]
    assert isinstance(got.smart_refine, dict), "Smart Refine recipe was not saved"
    assert got.smart_refine["color_enabled"] is True
    assert got.smart_refine["color_tolerance"] == 40
    assert got.smart_refine["seed_lab"] == [55.0, 12.0, -4.0]
    assert got._smart_base_alpha is not None, "Smart Refine base matte was not saved"
    assert got._smart_base_alpha.shape == got.alpha.shape
    print("  OK   Smart Refine recipe and base matte survive XMP round-trip")


def test_stale_refine_does_not_land_on_the_next_photo():
    """A finished refine from photo A must not rewrite photo B's mask."""
    import main as mainmod
    from raw_mask_layers import MaskLayer, MaskLayerStack

    class _Panel:
        def get_adjustments(self):
            return {}

    viewer = mainmod.RAWImageViewer.__new__(mainmod.RAWImageViewer)
    viewer.current_file_path = "/tmp/photo-b.cr3"
    viewer._smart_refine_token = 4
    viewer._smart_refine_timer = None
    viewer.single_image_adjust_panel = _Panel()
    viewer._sync_mask_layer_overlay = lambda: None
    viewer._on_adjust_panel_preview_changed = lambda _adj: None
    viewer._apply_smart_refine_alpha = (
        mainmod.RAWImageViewer._apply_smart_refine_alpha.__get__(viewer)
    )
    viewer._on_smart_refine_finished = (
        mainmod.RAWImageViewer._on_smart_refine_finished.__get__(viewer)
    )
    viewer._invalidate_smart_refine = (
        mainmod.RAWImageViewer._invalidate_smart_refine.__get__(viewer)
    )

    kept = np.zeros((8, 8), dtype=np.float32)
    kept[2:6, 2:6] = 0.25
    layer = MaskLayer(kept.copy(), name="Smart Object", source="sam")
    viewer._mask_layer_stack = MaskLayerStack([layer])

    stale = np.ones((8, 8), dtype=np.float32)
    viewer._on_smart_refine_finished(4, 0, stale, "/tmp/photo-a.cr3")
    assert np.allclose(viewer._mask_layer_stack.layers[0].alpha, kept), (
        "refine from the previous photo replaced this photo's mask"
    )

    viewer._on_smart_refine_finished(3, 0, stale, "/tmp/photo-b.cr3")
    assert np.allclose(viewer._mask_layer_stack.layers[0].alpha, kept), (
        "an older refine token replaced the current mask"
    )

    viewer._on_smart_refine_finished(4, 0, stale, "/tmp/photo-b.cr3")
    assert np.allclose(viewer._mask_layer_stack.layers[0].alpha, stale), (
        "the current photo's refine result was ignored"
    )

    viewer._invalidate_smart_refine()
    assert viewer._smart_refine_token == 5
    viewer._mask_layer_stack.layers[0].alpha = kept.copy()
    viewer._on_smart_refine_finished(4, 0, stale, "/tmp/photo-b.cr3")
    assert np.allclose(viewer._mask_layer_stack.layers[0].alpha, kept), (
        "a refine invalidated by a photo change still applied"
    )
    print("  OK   stale Smart Refine results stay off the next photo")


def test_first_smart_object_click_selects_after_encode():
    """The click that starts SAM encode must also be the selection click."""
    import main as mainmod

    class _Panel:
        def disarm_mask_layer_tools(self):
            return None

    class _Predictor:
        def __init__(self):
            self.calls = []

        def predict(self, points, labels, shape):
            self.calls.append((list(points), list(labels), tuple(shape)))
            alpha = np.zeros(shape, dtype=np.float32)
            alpha[2:6, 2:6] = 1.0
            return alpha

    class _Pool:
        def start(self, _worker):
            return None

    viewer = mainmod.RAWImageViewer.__new__(mainmod.RAWImageViewer)
    viewer.current_file_path = "/tmp/smart-object.cr3"
    viewer.single_image_adjust_panel = _Panel()
    viewer._sam_predictor = None
    viewer._sam_predictor_path = None
    viewer._sam_pending_click = None
    viewer._sam_points = []
    viewer._sam_labels = []
    viewer._sam_layer = None
    viewer._ai_mask_busy = False
    viewer._ai_mask_token = 7
    viewer._mask_layer_stack = None
    statuses = []
    viewer._dodge_burn_mask_shape = lambda: (8, 8)
    viewer._ai_mask_source_rgb = lambda: np.zeros((8, 8, 3), dtype=np.uint8)
    viewer._map_adjust_display_point_to_buffer = lambda pt, mw, mh: (pt.x(), pt.y())
    viewer._set_ai_mask_buttons_enabled = lambda _enabled: None
    viewer._begin_ai_mask_busy = lambda *_a, **_k: None
    viewer._end_ai_mask_busy = lambda: None
    viewer._show_status = lambda text, _ms=0: statuses.append(text)
    viewer._add_mask_layer_from_alpha = (
        lambda alpha, name=None, source=None: setattr(viewer, "_added", alpha) or object()
    )
    viewer._attach_smart_refine_to_layer = lambda *_a, **_k: None
    viewer._on_mask_ai_click = mainmod.RAWImageViewer._on_mask_ai_click.__get__(viewer)
    viewer._on_ai_mask_finished = (
        mainmod.RAWImageViewer._on_ai_mask_finished.__get__(viewer)
    )

    import main as main_for_pool

    original_pool = main_for_pool._get_bg_thread_pool
    main_for_pool._get_bg_thread_pool = lambda: _Pool()
    try:
        from PyQt6.QtCore import QPointF

        click = QPointF(4.0, 4.0)
        assert viewer._on_mask_ai_click(click) is True
        assert viewer._sam_pending_click is not None, "first click was not kept"
        assert viewer._sam_predictor is None

        predictor = _Predictor()
        viewer._on_ai_mask_finished(7, "/tmp/smart-object.cr3", "sam_encode", predictor)
        assert predictor.calls, "encode finish did not apply the pending click"
        assert viewer._sam_pending_click is None
        assert getattr(viewer, "_added", None) is not None, "pending click did not select"
        assert not any("Click the photo to select" in text for text in statuses)
    finally:
        main_for_pool._get_bg_thread_pool = original_pool
    print("  OK   first Smart Object click selects once encode finishes")


def main() -> int:
    test_multi_cue_fusion_math()
    test_smart_refine_panel_ui()
    test_smart_refine_roundtrip()
    test_stale_refine_does_not_land_on_the_next_photo()
    test_first_smart_object_click_selects_after_encode()
    print("ALL SMART OBJECT REFINE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
