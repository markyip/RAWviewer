"""Masks tab: create tools always at the top; mask menu copies settings.

* No masks: the labelled Create grid. One or more: the same buttons with
  short labels, still above the mask list (no "+ New Mask" menu).
* The row menu offers Copy / Paste Mask Settings (the sliders, not the
  coverage) and no longer Reset Mask Sliders or Copy / Paste Masks.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMenu  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])

from raw_mask_layers import MaskLayer, MaskLayerStack  # noqa: E402
from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget  # noqa: E402

H, W = 40, 60


def _panel():
    p = ImageAdjustPanelWidget()
    p.resize(380, 900)
    p.show()
    p._panel_tabs.set_current(1)
    app.processEvents()
    return p


def _layer(name, adj):
    lyr = MaskLayer.empty(H, W, adjustments=dict(adj), name=name)
    lyr.alpha[5:20, 5:20] = 1.0
    return lyr


def test_create_row_always_on_top():
    p = _panel()
    wrap = p._mask_create_wrap
    btns = p._mask_create_buttons
    assert wrap.isVisibleTo(p) and p._mask_create_compact is False
    assert all(b.text() for b in btns.values()), "grid lost its labels"
    p.set_mask_layer_stack(MaskLayerStack([_layer("A", {"Exposure2012": 1.0})]))
    app.processEvents()
    assert wrap.isVisibleTo(p), "create tools hidden once a mask exists"
    assert p._mask_create_compact is True
    assert all(b.text() and b.toolTip() for b in btns.values()), "create tools lost their labels"
    assert p._mask_create_head.isVisibleTo(p), "Create heading hidden once a mask exists"
    assert btns["brush"].text() == "New brush", btns["brush"].text()
    assert not p._mask_new_menu_btn.isVisibleTo(p), "+ New Mask still shown"
    col = wrap.parentWidget().layout()
    assert col.indexOf(wrap) < col.indexOf(p._mask_stack_head), "create row not above the list"
    # Fits the panel's minimum width.
    p.resize(p.minimumSizeHint().width(), 900)
    app.processEvents()
    right = max(b.geometry().right() for b in btns.values())
    assert right <= wrap.width(), (right, wrap.width())
    p.set_mask_layer_stack(MaskLayerStack([]))
    app.processEvents()
    assert p._mask_create_compact is False and all(b.text() for b in btns.values())
    print("  OK   create tools: labelled grid with no masks, short labels on top with masks")


def test_menu_copies_settings_not_masks():
    p = _panel()
    a = _layer("A", {"Exposure2012": 1.25, "Contrast2012": 20})
    a.amount = 0.6
    b = _layer("B", {"Saturation": -30})
    p.set_mask_layer_stack(MaskLayerStack([a, b]))
    app.processEvents()
    seen = []
    orig_exec = QMenu.exec
    QMenu.exec = lambda self, *a_, **k: seen.append([x.text() for x in self.actions() if x.text()])
    try:
        ev = type("E", (), {"pos": lambda s: p._mask_list.visualItemRect(p._mask_list.topLevelItem(0)).center(),
                            "globalPos": lambda s: p._mask_list.mapToGlobal(p._mask_list.visualItemRect(p._mask_list.topLevelItem(0)).center())})()
        p._mask_list.contextMenuEvent(ev)
    finally:
        QMenu.exec = orig_exec
    items = seen[-1]
    assert "Copy Mask Settings" in items and "Paste Mask Settings" in items, items
    for gone in ("Reset Mask Sliders", "Copy Masks", "Paste Masks"):
        assert gone not in items, f"{gone!r} still in the menu"
    got = []
    p.mask_settings_paste_requested.connect(lambda i, s: got.append((i, s)))
    p._paste_mask_settings(1)
    assert not got, "pasted with nothing copied"
    p._copy_mask_settings(0)
    a.adjustments["Exposure2012"] = 3.0  # later edits to A don't leak into the clipboard
    p._paste_mask_settings(1)
    assert got and got[-1][0] == 1
    s = got[-1][1]
    assert s["adjustments"] == {"Exposure2012": 1.25, "Contrast2012": 20} and abs(s["amount"] - 0.6) < 1e-9

    # Host applies it to B's sliders only; B's coverage stays B's.
    import main as M

    cov = b.alpha.copy()

    class _Host:
        _on_mask_settings_paste_requested = M.RAWImageViewer._on_mask_settings_paste_requested

        def __init__(self):
            self.single_image_adjust_panel = p
            self._mask_layer_stack = p._mask_stack
            self.saved = 0

        def _on_adjust_panel_editing_finished(self, _adj):
            self.saved += 1

        def _show_status(self, *_a, **_k):
            pass

    h = _Host()
    h._on_mask_settings_paste_requested(1, s)
    assert b.adjustments == s["adjustments"] and abs(b.amount - 0.6) < 1e-9
    assert np.array_equal(b.alpha, cov) and h.saved == 1
    print("  OK   mask menu: Copy / Paste Mask Settings; no Reset Sliders, no Copy / Paste Masks")


if __name__ == "__main__":
    test_create_row_always_on_top()
    test_menu_copies_settings_not_masks()
    print("ALL MASK CREATE ROW / SETTINGS TESTS PASSED")
