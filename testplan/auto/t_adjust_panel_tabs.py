#!/usr/bin/env python3
"""Adjust panel top-level tabs (Global / Masks) -- headless.

The Masks section moved out of the Global scroll column onto its own tab.
The risk in that move is not the tab bar; it is that a section which changed
parent quietly loses its wiring, or that a page ends up visible when it
should not be. These check the move itself, not the styling.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])

from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget, PanelTabBar  # noqa: E402

GLOBAL, MASKS = 0, 1


def _panel():
    p = ImageAdjustPanelWidget()
    p.show()  # visibility assertions are meaningless on an unshown widget
    return p


def _page_of(panel, widget):
    node = widget
    while node is not None:
        if node is panel._tab_page_masks:
            return "masks"
        if node is panel._tab_page_global:
            return "global"
        if node is getattr(panel, "_tab_page_looks", None):
            return "looks"
        if node is getattr(panel, "_tab_page_local", None):
            return "local"
        node = node.parentWidget()
    return "neither"


def test_two_tabs_global_first():
    p = _panel()
    # Indices stay fixed (callers test current() == 1 for Masks) ...
    assert [b.text() for b in p._panel_tabs._buttons] == ["GLOBAL", "MASKS", "LOOKS", "LOCAL"]
    # ... while the bar shows Local second.
    lay = p._panel_tabs.layout()
    shown = [
        lay.itemAt(i).widget().text()
        for i in range(lay.count())
        if lay.itemAt(i).widget() is not None
    ]
    assert shown == ["GLOBAL", "LOCAL", "MASKS", "LOOKS"], shown
    assert p._panel_tabs.current() == GLOBAL
    assert p._tab_page_global.isVisible()
    assert not p._tab_page_masks.isVisible()
    print("  OK   two tabs, Global selected on open")


def test_masks_section_is_on_the_masks_page():
    p = _panel()
    assert _page_of(p, p.sect_masks) == "masks", "Masks section is not on the Masks page"
    # Everything else must have stayed put -- a move that dragged siblings
    # along would still pass a naive "masks tab exists" check.
    for name in ("sect_light", "sect_color", "sect_detail"):
        sect = getattr(p, name)
        assert _page_of(p, sect) == "global", f"{name} unexpectedly moved off Global"
    print("  OK   only the Masks section moved")


def test_local_has_its_own_tab():
    p = _panel()
    assert _page_of(p, p.sect_local) == "local", "Local is not on the Local page"
    assert "local" not in p._global_sections
    p._panel_tabs.set_current(3)
    assert p._tab_page_local.isVisible() and p.sect_local._expanded
    assert not p._tab_page_global.isVisible()
    if p.histogram_widget is not None:
        assert not p.sect_histogram.isVisible(), "histogram shown beside the brushes"
        p._panel_tabs.set_current(2)
        assert p.sect_histogram.isVisible(), "histogram missing on Looks"
        p._panel_tabs.set_current(GLOBAL)
        assert p.sect_histogram.isVisible(), "histogram missing on Global"
    # D from Global brings the brush's controls forward ...
    p._panel_tabs.set_current(GLOBAL)
    p.set_dodge_burn_mode("dodge")
    assert p._panel_tabs.current() == 3, "arming Dodge did not show the Local tab"
    # ... and going back to Global puts the brush down.
    p._panel_tabs.set_current(GLOBAL)
    assert p.dodge_burn_mode() is None, "brush stayed armed on Global"
    # Masks keeps its own rules: arming there does not jump tabs.
    p._panel_tabs.set_current(MASKS)
    p.set_dodge_burn_mode("burn")
    assert p._panel_tabs.current() == MASKS
    p.set_dodge_burn_mode(None)
    print("  OK   Local on its own tab; D/B/X/H bring it forward")


def test_looks_have_their_own_tab():
    p = _panel()
    assert _page_of(p, p.sect_lut) == "looks", "Looks (LUT) is not on the Looks page"
    assert "lut" not in p._global_sections, "Looks still listed among Global sections"
    p._panel_tabs.set_current(2)
    assert p._tab_page_looks.isVisible()
    assert not p._tab_page_global.isVisible() and not p._tab_page_masks.isVisible()
    assert p.sect_lut._expanded, "Looks page opened collapsed"
    # The library is a grid of previews, not a list of names.
    assert p._looks_list.viewMode() == p._looks_list.ViewMode.IconMode
    p._panel_tabs.set_current(GLOBAL)
    assert not p._tab_page_looks.isVisible()
    print("  OK   Looks on its own tab, shown as a preview grid")


def test_clicked_look_highlights_while_pointer_stays_on_preview():
    """Hover must not cover the selected look until the mouse leaves."""
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest
    import raw_lut

    orig = raw_lut.list_managed_luts
    raw_lut.list_managed_luts = lambda: ["HighlightCheck.cube"]
    try:
        p = _panel()
        p.resize(460, 980)
        p._panel_tabs.set_current(2)
        p._refresh_looks_list(select_lut=None)
        _app.processEvents()
        looks = p._looks_list
        assert looks.count() >= 2, "Looks grid did not include the test LUT"
        item = looks.item(1)
        rect = looks.visualItemRect(item)
        pos = rect.center()
        QTest.mouseMove(looks.viewport(), pos)
        QTest.mouseClick(
            looks.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            pos,
        )
        _app.processEvents()
        assert looks.currentItem() is item
        hover_img = looks.grab().toImage()
        hover_px = hover_img.pixelColor(rect.left() + 4, rect.bottom() - 4)
        QTest.mouseMove(looks.viewport(), QPoint(2, 2))
        _app.processEvents()
        leave_img = looks.grab().toImage()
        leave_px = leave_img.pixelColor(rect.left() + 4, rect.bottom() - 4)
        # Selected caption is ember; hover-only fill is the dark RAISED tone.
        assert hover_px.red() > 140, (
            f"clicked look stayed unhighlighted under the pointer: {hover_px.name()}"
        )
        assert abs(hover_px.red() - leave_px.red()) < 40, (
            f"highlight changed after mouse leave: {hover_px.name()} vs {leave_px.name()}"
        )
        print("  OK   clicked look stays highlighted while the pointer is on the preview")
    finally:
        raw_lut.list_managed_luts = orig


def test_switching_toggles_exactly_one_page():
    p = _panel()
    p._panel_tabs.set_current(MASKS)
    assert p._tab_page_masks.isVisible() and not p._tab_page_global.isVisible()
    p._panel_tabs.set_current(GLOBAL)
    assert p._tab_page_global.isVisible() and not p._tab_page_masks.isVisible()
    print("  OK   exactly one page visible either way")


def test_reclicking_active_tab_does_not_deselect():
    """Checkable buttons untoggle on re-click unless the bar re-asserts state."""
    p = _panel()
    p._panel_tabs._buttons[GLOBAL].click()
    assert p._panel_tabs._buttons[GLOBAL].isChecked()
    assert p._panel_tabs.current() == GLOBAL
    assert p._tab_page_global.isVisible()
    print("  OK   re-clicking the active tab is a no-op")


def test_masks_page_opens_its_section():
    """A section collapsed on Global would leave the Masks page looking empty."""
    p = _panel()
    p.sect_masks.set_expanded(False)
    p._panel_tabs.set_current(MASKS)
    assert p.sect_masks._expanded, "Masks section stayed collapsed on its own page"
    print("  OK   arriving on Masks expands the section")


def test_mask_controls_survived_the_move():
    p = _panel()
    for attr in (
        "_mask_list",
        "_mask_create_buttons",
        "_mask_del_btn",
        "_mask_dup_btn",
        "_mask_paint_btn",
        "_mask_erase_btn",
        "_mask_invert_btn",
    ):
        assert getattr(p, attr, None) is not None, f"{attr} lost in the reparent"
    print("  OK   mask control references intact")


def test_show_masks_tab_helper():
    p = _panel()
    p.show_masks_tab()
    assert p._panel_tabs.current() == MASKS
    assert p._tab_page_masks.isVisible()
    print("  OK   show_masks_tab() brings the page forward")


def test_adjustments_round_trip():
    """Reparenting must not disturb the adjustment dictionary."""
    p = _panel()
    before = p.get_adjustments()
    p.set_adjustments(dict(before))
    after = p.get_adjustments()
    assert set(before) == set(after), "adjustment keys changed across the move"
    assert len(after) > 20, f"suspiciously few adjustment keys: {len(after)}"
    print(f"  OK   get/set_adjustments round-trips ({len(after)} keys)")


def test_tab_bar_clamps_out_of_range():
    bar = PanelTabBar(("A", "B"))
    bar.set_current(99)
    assert bar.current() == 1
    bar.set_current(-5)
    assert bar.current() == 0
    print("  OK   tab index clamps to range")


def test_leaving_masks_disarms_brush_tools():
    """Paint left armed used to keep the brush cursor on Global."""
    from raw_mask_layers import MaskLayer, MaskLayerStack
    import numpy as np

    p = _panel()
    p._panel_tabs.set_current(MASKS)
    alpha = np.zeros((32, 32), dtype=np.float32)
    alpha[8:24, 8:24] = 1.0
    p.set_mask_layer_stack(MaskLayerStack([MaskLayer(name="Brush 1", alpha=alpha)]))
    p.set_mask_layer_mode("paint")
    assert p.mask_layer_mode() == "paint"
    p._panel_tabs.set_current(GLOBAL)
    assert p.mask_layer_mode() is None, "mask brush stayed armed on Global"
    print("  OK   leaving Masks disarms mask brush tools")


def test_entering_masks_disarms_dodge_burn():
    p = _panel()
    p.set_dodge_burn_mode("dodge")
    assert p.dodge_burn_mode() == "dodge"
    p._panel_tabs.set_current(MASKS)
    assert p.dodge_burn_mode() is None, "dodge/burn stayed armed on Masks"
    print("  OK   entering Masks disarms dodge/burn")


def main() -> int:
    test_two_tabs_global_first()
    test_masks_section_is_on_the_masks_page()
    test_looks_have_their_own_tab()
    test_clicked_look_highlights_while_pointer_stays_on_preview()
    test_local_has_its_own_tab()
    test_switching_toggles_exactly_one_page()
    test_reclicking_active_tab_does_not_deselect()
    test_masks_page_opens_its_section()
    test_mask_controls_survived_the_move()
    test_show_masks_tab_helper()
    test_adjustments_round_trip()
    test_tab_bar_clamps_out_of_range()
    test_leaving_masks_disarms_brush_tools()
    test_entering_masks_disarms_dodge_burn()
    print("\nPASS t_adjust_panel_tabs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
