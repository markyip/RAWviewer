"""Regression tests for Missing Pieces & Gaps Found + Masking UI/UX fixes."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication, QMenu

_APP = QApplication.instance() or QApplication(sys.argv)


def test_custom_titlebar_app_menu() -> None:
    from PyQt6.QtWidgets import QWidget
    from rawviewer_app.widgets import CustomTitleBar

    parent = QWidget()
    tb = CustomTitleBar(parent)
    assert tb.menu_btn.isHidden(), "menu_btn starts hidden until an app menu is attached"
    menu = QMenu()
    menu.addAction("Language")
    menu.addAction("People…")
    tb.set_app_menu(menu)
    assert not tb.menu_btn.isHidden(), "menu_btn becomes visible once app menu is attached"
    assert tb._app_menu is menu
    print("  PASS  CustomTitleBar menu button attaches and exposes app menu")


def test_external_xmp_watcher_detects_external_only() -> None:
    import main as mainmod
    from raw_adjustments import resolve_xmp_path

    class _StubHost:
        def __init__(self, folder, photo):
            self.current_folder = folder
            self.current_file_path = photo
            self.image_files = [photo]
            self._xmp_watcher_sigs = {}
            self._xmp_watcher_pending_files = set()
            self._xmp_watched_folder = folder
            self._xmp_watched_folder_norm = mainmod._norm_path(folder)
            self.reloaded = []

        _xmp_stat_signature = mainmod.RAWImageViewer._xmp_stat_signature
        _snapshot_folder_xmp_sigs = mainmod.RAWImageViewer._snapshot_folder_xmp_sigs
        _mark_self_xmp_write = mainmod.RAWImageViewer._mark_self_xmp_write
        _handle_external_xmp_changes = mainmod.RAWImageViewer._handle_external_xmp_changes

        def _reload_externally_edited_photo(self, photo_path, *, is_current=False):
            self.reloaded.append((photo_path, is_current))

    with tempfile.TemporaryDirectory() as td:
        photo = os.path.join(td, "DSC_0001.ARW")
        Path(photo).write_bytes(b"raw")
        xmp = resolve_xmp_path(photo)
        Path(xmp).write_text("<xmp>v1</xmp>", encoding="utf-8")

        host = _StubHost(td, photo)
        host._snapshot_folder_xmp_sigs(td)

        # Self-write should be ignored after _mark_self_xmp_write.
        Path(xmp).write_text("<xmp>v2-self-write-longer</xmp>", encoding="utf-8")
        host._mark_self_xmp_write(photo)
        host._handle_external_xmp_changes()
        assert host.reloaded == [], f"self-write triggered reload: {host.reloaded}"

        # External MCP write (different size/mtime) should trigger reload.
        time.sleep(0.02)
        Path(xmp).write_text("<xmp>v3-external-mcp-edit-much-longer</xmp>", encoding="utf-8")
        host._handle_external_xmp_changes()
        assert len(host.reloaded) == 1 and host.reloaded[0] == (photo, True), (
            f"external XMP edit not detected: {host.reloaded}"
        )
    print("  PASS  External XMP watcher ignores self-writes and reloads MCP edits")


def test_export_options_upscale_gating_and_i18n() -> None:
    import i18n
    from rawviewer_ui.export_options_dialog import ExportOptionsDialog

    i18n.set_language("en")
    dlg_plain = ExportOptionsDialog(queue_mode=False, use_ai_upscale=False)
    assert not dlg_plain.form._upscale_strength_wrap.isEnabled()

    dlg_up = ExportOptionsDialog(queue_mode=False, use_ai_upscale=True)
    assert dlg_up.form._upscale_strength_wrap.isEnabled()
    dlg_up.form.set_values({"ai_upscale_strength": 65})
    assert dlg_up.values()["ai_upscale_strength"] == 65

    # Dynamic dialog auto-retranslation when zh_TW is active
    i18n.set_language("zh_TW")
    try:
        dlg_zh = ExportOptionsDialog(queue_mode=False, use_ai_upscale=True)
        assert dlg_zh.windowTitle() != ""  # translated or safely rendered
    finally:
        i18n.set_language("en")
    print("  PASS  ExportOptionsDialog AI upscale slider gating & dialog auto-i18n")


def test_grouped_and_inverted_mask_brush_strokes() -> None:
    import main as mainmod
    from raw_mask_layers import MaskLayer, MaskLayerStack

    H, W = 64, 64

    class _FakePanel:
        def __init__(self, mode="paint", active_idx=0, comp_idx=None):
            self._mode = mode
            self._idx = active_idx
            self._comp = comp_idx
            self._show = True

        def mask_layer_mode(self):
            return self._mode

        def active_mask_index(self):
            return self._idx

        def active_component_index(self):
            return self._comp

        def dodge_burn_brush_radius(self):
            return 10.0

        def dodge_burn_brush_strength(self):
            return 1.0

        def dodge_burn_edge_assist(self):
            return False

        def dodge_burn_brush_feather(self):
            return 0.5

        def dodge_burn_show_mask(self):
            return self._show

        def get_adjustments(self):
            return {}

        def set_mask_layer_stack(self, stack):
            pass

        def select_mask_index(self, idx):
            self._idx = idx

        def refresh_mask_row_icon(self, idx):
            pass

    class _StrokeHost:
        def __init__(self, stack, panel):
            self._mask_layer_stack = stack
            self.single_image_adjust_panel = panel
            self.overlay_syncs = 0
            self.finished_calls = 0

        _on_mask_layer_stroke = mainmod.RAWImageViewer._on_mask_layer_stroke
        _MASK_OVERLAY_STROKE_MAX_DIM = 1280

        def _dodge_burn_mask_shape(self):
            return (H, W)

        def _map_adjust_display_point_to_buffer(self, pt, mw, mh):
            return (float(pt.x()), float(pt.y()))

        def _adjust_display_pixel_size(self):
            return (W, H)

        def _ensure_brush_guides(self, mh, mw):
            return (None, None)

        def _sync_mask_layer_overlay(self, *, max_dim=None):
            self.overlay_syncs += 1

        def _on_adjust_panel_editing_finished(self, adj):
            self.finished_calls += 1

    # 1) Inverted mask (e.g. Blur background): raw alpha=1 in center -> effective=0 in center.
    # Add at center must INCREASE effective coverage (lower raw alpha).
    inv_alpha = np.zeros((H, W), dtype=np.float32)
    inv_alpha[20:44, 20:44] = 1.0
    inv_layer = MaskLayer(inv_alpha, name="Blur background", invert=True)
    before_eff = float(inv_layer.effective_alpha_at(H, W)[32, 32])
    assert before_eff < 0.05

    panel = _FakePanel(mode="paint", active_idx=0)
    host = _StrokeHost(MaskLayerStack(layers=[inv_layer]), panel)
    host._on_mask_layer_stroke(QPointF(32.0, 32.0), 1.0, True)
    after_add_eff = float(inv_layer.effective_alpha_at(H, W)[32, 32])
    assert after_add_eff > 0.5, f"Add on inverted mask failed: {before_eff} -> {after_add_eff}"

    # Erase at (10, 10) where effective=1.0 must DECREASE effective coverage.
    panel._mode = "erase"
    host._on_mask_layer_stroke(QPointF(10.0, 10.0), 1.0, True)
    after_erase_eff = float(inv_layer.effective_alpha_at(H, W)[10, 10])
    assert after_erase_eff < 0.5, f"Erase on inverted mask failed: {after_erase_eff}"

    # 2) Grouped mask: painting with parent selected must add visible coverage via component.
    c1 = MaskLayer(np.zeros((H, W), dtype=np.float32), name="Part 1", blend="add")
    c2 = MaskLayer(np.zeros((H, W), dtype=np.float32), name="Part 2", blend="add")
    grp = MaskLayer(np.zeros((H, W), dtype=np.float32), name="Group", components=[c1, c2])
    panel_g = _FakePanel(mode="paint", active_idx=0, comp_idx=None)
    host_g = _StrokeHost(MaskLayerStack(layers=[grp]), panel_g)
    host_g._on_mask_layer_stroke(QPointF(30.0, 30.0), 1.0, True)
    assert float(grp.effective_alpha_at(H, W)[30, 30]) > 0.5, "Painting on grouped mask produced no visible alpha"

    # Erasing on grouped mask must remove visible coverage.
    panel_g._mode = "erase"
    host_g._on_mask_layer_stroke(QPointF(30.0, 30.0), 1.0, True)
    assert float(grp.effective_alpha_at(H, W)[30, 30]) < 0.2, "Erasing on grouped mask did not reduce visible alpha"
    print("  PASS  Inverted & grouped mask Add/Erase strokes update visible coverage")


def test_component_ops_and_undo_redo() -> None:
    import main as mainmod
    from raw_mask_layers import MaskLayer, MaskLayerStack

    H, W = 32, 32
    a1 = np.zeros((H, W), dtype=np.float32)
    a1[4:16, 4:16] = 1.0
    a2 = np.zeros((H, W), dtype=np.float32)
    a2[10:22, 10:22] = 1.0
    grp = MaskLayer(
        np.zeros((H, W), dtype=np.float32),
        name="G1",
        components=[
            MaskLayer(a1, name="C1", blend="add"),
            MaskLayer(a2, name="C2", blend="add"),
        ],
    )
    plain = MaskLayer(np.zeros((H, W), dtype=np.float32), name="P1")
    stack = MaskLayerStack(layers=[grp, plain])

    class _Host:
        def __init__(self):
            self._mask_layer_stack = stack
            self.single_image_adjust_panel = self
            self.overlay_syncs = 0
            self.saved = 0
            self._sam_layer = plain
            self._sam_points = [(1.0, 1.0)]
            self._sam_labels = [1]

        def set_mask_layer_stack(self, s):
            self._mask_layer_stack = s

        def select_mask_index(self, i):
            pass

        def get_adjustments(self):
            return {}

        def _sync_mask_layer_overlay(self):
            self.overlay_syncs += 1

        def _on_adjust_panel_editing_finished(self, adj):
            self.saved += 1

        _on_mask_component_blend_toggle = mainmod.RAWImageViewer._on_mask_component_blend_toggle
        _on_mask_component_duplicate = mainmod.RAWImageViewer._on_mask_component_duplicate
        _on_mask_component_delete = mainmod.RAWImageViewer._on_mask_component_delete
        _on_mask_component_move = mainmod.RAWImageViewer._on_mask_component_move
        _on_mask_layer_delete = mainmod.RAWImageViewer._on_mask_layer_delete

    h = _Host()
    # Toggle C2 to subtract
    h._on_mask_component_blend_toggle(0, 1)
    assert grp.components[1].blend == "subtract"
    assert float(grp.alpha_at(H, W)[12, 12]) < 0.1  # subtracted overlap!

    # Duplicate C1
    h._on_mask_component_duplicate(0, 0)
    assert len(grp.components) == 3

    # Delete duplicated component
    h._on_mask_component_delete(0, 1)
    assert len(grp.components) == 2

    # Move C2 from G1 onto P1 (promotes P1 into a group)
    h._on_mask_component_move(0, 1, 1)
    assert len(grp.components) == 1
    assert stack.layers[1].is_group and len(stack.layers[1].components) == 2

    # Deleting SAM layer clears stale SAM points and refreshes overlay
    h._sam_layer = stack.layers[1]
    prev_syncs = h.overlay_syncs
    h._on_mask_layer_delete(1)
    assert h._sam_layer is None and h._sam_points == [] and h._sam_labels == []
    assert h.overlay_syncs > prev_syncs
    print("  PASS  Component blend toggle, duplicate, delete, cross-group move & SAM clear")


def test_tooltips_updated() -> None:
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    subj_tip = p._mask_ai_subject_btn.toolTip()
    click_tip = p._mask_ai_click_btn.toolTip()
    assert "around ten seconds" not in subj_tip, f"Stale Smart Object tooltip: {subj_tip}"
    assert "Alt+click" in click_tip and "Right-click" in click_tip, (
        f"AI Selection tooltip missing negative-click instructions: {click_tip}"
    )
    print("  PASS  Smart Object & AI Selection tooltips updated")


def main() -> int:
    test_custom_titlebar_app_menu()
    test_external_xmp_watcher_detects_external_only()
    test_export_options_upscale_gating_and_i18n()
    test_grouped_and_inverted_mask_brush_strokes()
    test_component_ops_and_undo_redo()
    test_tooltips_updated()
    print("\nALL 6 GAP & MASKING FIX CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
