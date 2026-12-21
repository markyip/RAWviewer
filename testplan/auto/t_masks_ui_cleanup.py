#!/usr/bin/env python3
"""Masks tab: invert scope + UI contract -- headless.

The bug: an inverted layer covers everything OUTSIDE its painted region, but
the compositor limited work to the painted alpha's bbox -- the one place
effective alpha is near zero. Invert therefore did almost nothing beyond a
small patch while the mask overlay showed it correctly.

The UI items are asserted because each one is a deliberate removal, and a
removal is exactly what a later "tidy-up" re-adds by accident.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))

import numpy as np  # noqa: E402
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])

from raw_mask_layers import MaskLayer, MaskLayerStack, apply_mask_layers  # noqa: E402
from rawviewer_ui.adjust_panel import (  # noqa: E402
    ImageAdjustPanelWidget,
    reset_section_expanded_session,
)

H = W = 200


def _painted_layer(**kw):
    layer = MaskLayer.empty(H, W, adjustments={"Exposure2012": 1.5}, **kw)
    layer.alpha[90:110, 90:110] = 1.0  # small central square
    layer.touch()
    return layer


def test_invert_applies_outside_the_painted_region():
    img = np.full((H, W, 3), 0.30, np.float32)
    layer = _painted_layer()

    layer.invert = False
    layer.touch()
    normal = apply_mask_layers(img.copy(), MaskLayerStack([layer]))
    assert normal[100, 100, 0] > 0.6, "un-inverted mask did not lift the painted square"
    assert abs(float(normal[10, 10, 0]) - 0.30) < 1e-3, "un-inverted mask leaked outside"

    layer.invert = True
    layer.touch()
    inverted = apply_mask_layers(img.copy(), MaskLayerStack([layer]))
    assert inverted[10, 10, 0] > 0.6, (
        f"inverted mask did not apply at the far corner (got {inverted[10, 10, 0]:.3f})"
    )
    assert abs(float(inverted[100, 100, 0]) - 0.30) < 1e-3, (
        "inverted mask still applied inside the painted region"
    )
    print("  OK   invert applies outside the painted region, across the frame")


def test_effective_bbox_is_full_frame_when_inverted():
    layer = _painted_layer()
    layer.invert = False
    layer.touch()
    assert layer.effective_bbox() == layer.bbox(), "un-inverted should use the tight bbox"

    layer.invert = True
    layer.touch()
    assert layer.effective_bbox() == (0, H, 0, W), (
        f"inverted effective_bbox should be the whole frame, got {layer.effective_bbox()}"
    )
    # bbox() itself stays the editable region -- the overlay and UI want that.
    assert layer.bbox() != (0, H, 0, W), "bbox() should still report the painted extent"
    print("  OK   effective_bbox spans the frame when inverted; bbox stays tight")


def test_disabled_inverted_layer_applies_nothing():
    """Invert must not resurrect a layer the user switched off."""
    layer = _painted_layer()
    layer.invert = True
    layer.enabled = False
    layer.touch()
    assert layer.effective_bbox() is None
    img = np.full((H, W, 3), 0.30, np.float32)
    out = apply_mask_layers(img.copy(), MaskLayerStack([layer]))
    assert np.allclose(out, img), "a disabled inverted layer still applied"
    print("  OK   a disabled inverted layer applies nothing")


# ------------------------------------------------------------------ panel UI


def _panel():
    reset_section_expanded_session()
    p = ImageAdjustPanelWidget()
    p.show()
    p._panel_tabs.set_current(1)  # Masks
    return p


def test_parameters_hidden_until_a_mask_exists():
    p = _panel()
    assert not p._mask_params_wrap.isVisible(), "parameter sliders shown with no mask"
    assert not p._mask_list.isVisible(), "empty mask list box shown"
    assert p._mask_empty_hint.isVisible(), "no guidance shown in the empty state"

    stack = MaskLayerStack([_painted_layer(name="Mask 1")])
    p.reset_mask_pick(1)  # what the host does when a photo opens
    p.set_mask_layer_stack(stack)
    assert p._mask_list.isVisible()
    assert not p._mask_empty_hint.isVisible()
    # Opening a photo with masks lists them, but the sliders wait for a pick:
    # no row highlighted, a one-line prompt instead.
    assert not p._mask_params_wrap.isVisible(), "sliders shown before a mask was picked"
    assert p._mask_pick_hint.isVisible(), "no prompt to pick a mask"
    assert not p._mask_list.selectedItems(), "a row looked picked that the user never chose"
    # Clicking the mask's name picks it.
    p._on_mask_row_pressed(p._mask_list.topLevelItem(0), 0)
    assert p._mask_params_wrap.isVisible(), "sliders stayed hidden after picking a mask"
    assert not p._mask_pick_hint.isVisible()
    assert p._mask_list.selectedItems(), "picked row not highlighted"
    # Undo / redo hand over a new stack object: the pick must survive it.
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="Mask 1")]))
    assert p._mask_params_wrap.isVisible(), "undo/redo hid the sliders"
    # The eye column only shows / hides the overlay; it is not a pick.
    p.reset_mask_pick(1)
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="Mask 1")]))
    p._on_mask_row_pressed(p._mask_list.topLevelItem(0), 1)
    assert not p._mask_params_wrap.isVisible(), "the eye click revealed the sliders"
    # A newly made mask is the user's pick.
    p.set_mask_layer_stack(
        MaskLayerStack([_painted_layer(name="Mask 1"), _painted_layer(name="Mask 2")])
    )
    assert p._mask_params_wrap.isVisible(), "a new mask did not show its sliders"
    # So is the first mask on a photo that had none.
    p.reset_mask_pick(0)
    p.set_mask_layer_stack(None)
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="Mask 1")]))
    assert p._mask_params_wrap.isVisible(), "the first mask did not show its sliders"
    print("  OK   sliders appear only once the user picks (or makes) a mask")


def test_export_button_is_not_on_the_masks_tab():
    p = _panel()
    assert not p._export_btn.isVisible(), "Export is visible while masking"
    p._panel_tabs.set_current(0)
    assert p._export_btn.isVisible(), "Export vanished from the Global tab"
    print("  OK   Export lives on Global only")


def test_duplicate_sits_with_the_other_per_mask_actions():
    """Duplicate is back: re-aiming a copy beats painting a second from scratch.

    It was removed on the grounds that copying coverage AND adjustments
    together is rarely wanted -- true of the copy, but not of the reason to
    make one, since both useful cases start from it either way.
    """
    p = _panel()
    assert getattr(p, "_mask_dup_btn", None) is not None, "Duplicate button missing"
    assert getattr(p, "_mask_del_btn", None) is not None, "Delete button missing"
    assert not p._mask_dup_btn.isEnabled(), "Duplicate live with no mask selected"
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="M1")]))
    assert p._mask_dup_btn.isEnabled(), "Duplicate dead with a mask selected"
    fired = []
    p.mask_duplicate_requested.connect(fired.append)
    p._mask_dup_btn.click()
    assert fired == [0], f"Duplicate did not ask the host: {fired}"
    print("  OK   Duplicate acts on the selected mask")


def test_rows_are_selectable_not_checkable():
    p = _panel()
    p.set_mask_layer_stack(MaskLayerStack([
        _painted_layer(name="Mask 1"), _painted_layer(name="Mask 2"),
    ]))
    for row in range(p._mask_list.topLevelItemCount()):
        item = p._mask_list.topLevelItem(row)
        assert not (item.flags() & Qt.ItemFlag.ItemIsUserCheckable), (
            f"row {row} is still checkable"
        )
        assert item.flags() & Qt.ItemFlag.ItemIsSelectable, f"row {row} is not selectable"
    p._mask_list.setCurrentItem(p._mask_list.topLevelItem(1))
    assert p.active_mask_index() == 1, "clicking a row did not select it"
    print("  OK   rows select on click, with no check box")


def test_select_button_is_named_for_what_it_does():
    p = _panel()
    label = p._mask_ai_click_btn.text()
    # "Click" named the input rather than the action, so it meant nothing.
    assert label == "Smart Object", f"point-prompt button is labelled {label!r}"
    subject = p._mask_ai_subject_btn.text()
    assert subject == "Subject", f"one-press button is labelled {subject!r}"

    # Every mask tool needs a tooltip: the names alone cannot carry the
    # difference between "the app chooses" and "you choose".
    for btn in (
        p._mask_ai_subject_btn, p._mask_ai_sky_btn, p._mask_ai_depth_btn,
        p._mask_ai_bokeh_btn, p._mask_ai_click_btn,
        p._mask_paint_btn, p._mask_erase_btn, p._mask_invert_btn,
    ):
        tip = btn.toolTip()
        assert len(tip) > 40, f"{btn.text()!r} has no real tooltip: {tip!r}"
        assert tip.startswith(btn.text().split(" (")[0]), (
            f"{btn.text()!r} tooltip does not lead with the tool name: {tip[:40]!r}"
        )

    # Smart Object returns ONE mask even when it finds several objects --
    # measured, not assumed: on the DPReview studio scene it comes back with
    # 11 separate regions in a single mask. The tooltip has to say so, or the
    # user reaches for it expecting to isolate one thing.
    assert "ONE mask" in p._mask_ai_subject_btn.toolTip(), (
        "Smart Object tooltip does not say it returns a single mask"
    )
    assert "Smart Object" in p._mask_ai_subject_btn.toolTip(), (
        "Subject tooltip does not point at the tool that isolates one thing"
    )
    print("  OK   tools are named and explained, Smart Object states its limit")


def test_empty_ai_mask_is_rejected():
    """A skyless photo yields a near-empty alpha, not a failure."""
    src = (
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py")
    )
    text = open(src, encoding="utf-8").read()
    assert "_AI_MASK_MIN_COVERAGE" in text, "no coverage floor for one-shot AI masks"
    assert "no mask added" in text, "empty AI result is still added as a layer"
    print("  OK   an empty AI result is refused with a message")


def test_paint_creates_its_own_mask_like_every_other_tool():
    """Paint used to be the one coverage tool that needed Add Mask first."""
    p = _panel()
    assert p.active_mask_index() is None

    created = []
    p.mask_add_requested.connect(lambda: created.append(True))
    p._mask_paint_btn.setChecked(True)
    assert created, "arming Paint with no mask did not ask for one"

    # With no host connected nothing is actually created, so Paint must not
    # leave itself armed over a mask that does not exist.
    assert not p._mask_paint_btn.isChecked(), (
        "Paint stayed armed with no mask to paint into"
    )
    print("  OK   Paint asks for a mask instead of silently doing nothing")


def test_create_section_shows_every_way_to_start_a_mask():
    """Create buttons, one press each, all visible.

    This was briefly a "Create new mask" menu. The idea was right -- one
    place that starts a mask, naming the tool up front -- but it charged two
    clicks and hid the choices behind a word.

    What it must not go back to is a "New empty mask" button above these.
    The AI tools each create their own mask while the brush
    paints into the selected one, so that button was load-bearing for the
    brush alone and inert beside everything else.
    """
    p = _panel()
    btns = p._mask_create_buttons
    # Gradients & Luminance / Color sit with Brush (no model download). AI Selection
    # leads the AI group: it is ~10x cheaper than Smart Object.
    assert [b.text() for b in btns.values()] == [
        "New brush mask", "Linear Gradient", "Radial Gradient", "Face / Portrait", "Luminance", "Color",
        "Smart Object", "Subject", "Sky", "Depth",
    ], [b.text() for b in btns.values()]
    assert getattr(p, "_mask_add_btn", None) is None, "New empty mask came back"

    # Only the tools that wait for something on the photo stay lit.
    assert {k for k, b in btns.items() if b.isCheckable()} == {
        "linear", "radial", "ai_click", "luma", "color"
    }

    # Brush is the only entry that needs a layer made for it up front.
    fired = []
    p.mask_add_requested.connect(lambda: fired.append(1))
    p._on_mask_create("brush")
    assert fired == [1], "Brush did not ask the host for a mask"

    for kind in ("linear", "radial", "ai_click", "luma", "color"):
        fired.clear()
        p._on_mask_create(kind)
        assert fired == [], (
            f"{kind} pre-created a mask -- it makes its own, so arming and "
            "then changing your mind would leave an empty one behind"
        )
    print("  OK   create buttons, one press each")


def test_create_button_lights_while_its_tool_is_armed():
    p = _panel()
    btns = p._mask_create_buttons

    p._on_mask_create_clicked("ai_click")
    assert p._mask_ai_click_btn.isChecked(), "AI Selection did not arm"
    assert btns["ai_click"].isChecked(), "the armed tool's button is not lit"

    p._on_mask_create_clicked("ai_click")
    assert not p._mask_ai_click_btn.isChecked(), "clicking a lit tool did not disarm"
    assert not btns["ai_click"].isChecked()

    # Driven from the arming buttons, so a hotkey/navigation disarm shows too.
    p._on_mask_create_clicked("ai_click")
    p.disarm_mask_layer_tools()
    p._sync_mask_create_buttons()
    assert not btns["ai_click"].isChecked(), "button stayed lit after disarm"
    print("  OK   the armed tool's button stays lit")


def test_ai_selection_is_not_a_brush():
    """It takes a point, so it must not present a brush.

    Stroke routing has to stay on -- the click reaches the host the same way
    a stamp does -- but a brush circle sized by Brush Size is a lie for a
    tool that has no radius and cannot act on one.
    """
    from rawviewer_ui.gpu_image_view import GpuImageView

    from PyQt6.QtGui import QImage, QPixmap

    v = GpuImageView()
    v.resize(400, 300)
    img = QImage(200, 100, QImage.Format.Format_RGB888)
    img.fill(0x808080)
    v.set_pixmap(QPixmap.fromImage(img))
    # The ring is only drawn with the pointer over the photo; put it there.
    v._pointer_view_pos = lambda: v.mapFromScene(100.0, 50.0)
    v.set_dodge_burn_mode(True)
    assert v._brush_cursor_item.isVisible(), "no brush circle for a brush"

    v.set_click_tool_mode(True)
    assert not v._brush_cursor_item.isVisible(), "AI Selection drew a brush circle"
    assert v.viewport().cursor().shape() == Qt.CursorShape.CrossCursor
    assert v._dodge_burn_mode, "the click must still reach the host"

    v.set_click_tool_mode(False)
    assert v._brush_cursor_item.isVisible(), "the brush circle did not come back"
    v.set_dodge_burn_mode(False)
    assert not v._brush_cursor_item.isVisible()

    # And the Brush sliders are not offered for it either.
    p = _panel()
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="M1")]))
    p._mask_ai_click_btn.setChecked(True)
    assert p.mask_layer_mode() == "ai_click"
    assert not p._mask_brush_wrap.isVisible(), "Brush sliders shown for a click tool"
    print("  OK   AI Selection is a click tool, not a brush")


def test_ai_selection_survives_a_click_that_finds_nothing():
    """A miss is the case where you most want to click again.

    With no mask yet, the empty-state disarm put the tool away whenever a
    click added no layer -- so every retry needed re-arming first.
    """
    p = _panel()
    p.set_mask_layer_stack(None)
    p._mask_ai_click_btn.setChecked(True)
    assert p.mask_layer_mode() == "ai_click", "AI Selection did not arm"

    # What a click finding nothing leaves behind: still no masks.
    p._sync_mask_controls_enabled()
    assert p.mask_layer_mode() == "ai_click", (
        "AI Selection disarmed itself after a click that found nothing"
    )

    # A paint brush with no mask genuinely has nothing to act on, so that
    # one must still be put away.
    p._mask_ai_click_btn.setChecked(False)
    p._mask_paint_btn.setChecked(True)
    p._sync_mask_controls_enabled()
    assert p.mask_layer_mode() is None, "Paint stayed armed with no mask"
    print("  OK   a miss leaves AI Selection armed to try again")


def test_armed_creation_tool_says_what_it_wants():
    """A menu item cannot stay lit the way an armed button did."""
    p = _panel()
    assert not p._mask_armed_hint.isVisible(), "hint shown with nothing armed"

    p._on_mask_create("ai_click")
    assert p._mask_armed_hint.isVisible(), "no hint after arming AI Selection"
    assert "Click" in p._mask_armed_hint.text(), p._mask_armed_hint.text()

    p.disarm_mask_layer_tools()
    p._sync_mask_armed_hint()
    assert not p._mask_armed_hint.isVisible(), "hint outlived the armed tool"
    print("  OK   the armed tool says what it is waiting for")


# --------------------------------------------------------------- mask overlay


def _view():
    from rawviewer_ui.gpu_image_view import GpuImageView

    v = GpuImageView()
    v._mask_overlay_wanted = True
    v._img_w = v._img_h = W
    return v


def _near(got, want, tol=2):
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(got, want))


def _overlay_rgba(view):
    pm = view._mask_item.pixmap()
    assert not pm.isNull(), "no overlay pixmap was produced"
    img = pm.toImage()
    img = img.convertToFormat(img.Format.Format_RGBA8888)
    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape(
        img.height(), img.bytesPerLine() // 4, 4
    )[:, : img.width()]
    return arr


def test_overlay_covers_every_kind_of_mask():
    """Brush and model-produced alpha buffers alike."""

    def brush():
        layer = MaskLayer.empty(W, W, name="brush")
        layer.alpha[60:140, 60:140] = 1.0
        layer.touch()
        return layer

    cases = {
        "brush": brush(),
        # Subject / Sky / Point-select all arrive as a plain alpha buffer.
        "ai": brush(),
    }
    for name, layer in cases.items():
        v = _view()
        v.update_mask_layer_overlay([layer], 0)
        rgba = _overlay_rgba(v)
        assert int(rgba[..., 3].max()) > 0, f"{name} mask produced no visible overlay"
    print("  OK   every mask kind produces a visible overlay")


def test_selected_mask_is_ember_others_recede():
    from rawviewer_ui.gpu_image_view import _MASK_TINT_ACTIVE, _MASK_TINT_OTHER

    left = MaskLayer.empty(W, W, name="left")
    left.alpha[:, : W // 2 - 10] = 1.0
    left.touch()
    right = MaskLayer.empty(W, W, name="right")
    right.alpha[:, W // 2 + 10 :] = 1.0
    right.touch()

    v = _view()
    v.update_mask_layer_overlay([left, right], 1)  # right selected
    rgba = _overlay_rgba(v)
    got_right = tuple(int(c) for c in rgba[W // 2, W - 5, :3])
    got_left = tuple(int(c) for c in rgba[W // 2, 5, :3])
    # +/-2 per channel: QPixmap round-trips through premultiplied alpha, which
    # costs a least-significant bit. The point is which colour, not the bit.
    assert _near(got_right, _MASK_TINT_ACTIVE), f"selected mask is {got_right}, not EMBER"
    assert _near(got_left, _MASK_TINT_OTHER), f"unselected mask is {got_left}, not BURN"
    print("  OK   selected mask reads EMBER, the rest recede in BURN")


def test_selected_mask_wins_where_masks_overlap():
    a = MaskLayer.empty(W, W, name="a")
    a.alpha[:, :] = 1.0
    a.touch()
    b = MaskLayer.empty(W, W, name="b")
    b.alpha[50:150, 50:150] = 1.0
    b.touch()
    from rawviewer_ui.gpu_image_view import _MASK_TINT_ACTIVE

    v = _view()
    v.update_mask_layer_overlay([a, b], 1)  # b selected, drawn inside a
    rgba = _overlay_rgba(v)
    assert _near(tuple(int(c) for c in rgba[100, 100, :3]), _MASK_TINT_ACTIVE), (
        "an unselected mask painted over the selected one"
    )
    print("  OK   the selected mask wins where masks overlap")


def test_disabled_masks_are_not_shown():
    layer = MaskLayer.empty(W, W, name="off")
    layer.alpha[:, :] = 1.0
    layer.enabled = False
    layer.touch()
    v = _view()
    v.update_mask_layer_overlay([layer], 0)
    pm = v._mask_item.pixmap()
    assert pm.isNull() or not v._mask_item.isVisible(), "a disabled mask was drawn"
    print("  OK   a disabled mask is not drawn")


def test_overlay_is_not_gated_on_an_armed_brush():
    """The bug: a subject/sky mask was invisible unless Paint was armed."""
    src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py"
    )
    text = open(src, encoding="utf-8").read()
    start = text.index("def _sync_mask_layer_overlay")
    end = text.index("\n    def ", start + 1)
    body = text[start:end]
    assert "mask_layer_mode" not in body, (
        "the mask overlay is gated on a brush tool being armed again"
    )
    assert "update_mask_layer_overlay" in body
    print("  OK   the overlay does not require an armed brush")


def test_masks_tab_shows_how_many_masks():
    p = _panel()
    tabs = p._panel_tabs
    assert tabs.badge_text(1) == "", "empty state should carry no count"
    # The label itself must stay intact -- the chip is a separate widget, and
    # an earlier version reserved its space with trailing spaces, which Qt
    # trims, so the chip printed over the last letters ("MAS 3").
    assert tabs._buttons[1].text() == "MASKS", tabs._buttons[1].text()

    p.set_mask_layer_stack(MaskLayerStack([
        _painted_layer(name="a"), _painted_layer(name="b"),
    ]))
    assert tabs.badge_text(1) == "2", f"count chip reads {tabs.badge_text(1)!r}"
    assert tabs._buttons[1].text() == "MASKS", (
        f"the chip corrupted the tab label: {tabs._buttons[1].text()!r}"
    )
    # And the button must be wide enough to hold both.
    metrics = tabs._buttons[1].fontMetrics()
    assert tabs._buttons[1].minimumWidth() > metrics.horizontalAdvance("MASKS"), (
        "no room reserved for the count chip"
    )
    print("  OK   the Masks tab shows how many masks, without eating its label")

    import i18n
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget as _Panel

    i18n.set_language("zh_TW")
    try:
        zh = _Panel()
        i18n.retranslate_widget_tree(zh)
        zh._panel_tabs.set_badge(1, "2")
        assert zh._panel_tabs._buttons[1].text() == "遮罩", zh._panel_tabs._buttons[1].text()
        print("  OK   the Masks tab badge keeps the translated label")
    finally:
        i18n.set_language("en")


def test_repeating_smart_object_does_not_stack_a_duplicate():
    """It repeats itself, so a second press must not add a second layer.

    Smart Object is a saliency segmenter: no instances, no memory, so the
    same photo returns a byte-identical matte every time (verified: three
    presses, max abs difference 0.0). Pressing it again therefore cannot
    find "the next" object -- and silently stacking the identical mask would
    compound its adjustments on the same pixels.
    """
    src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py"
    )
    text = open(src, encoding="utf-8").read()
    assert "_find_equivalent_mask_layer" in text, "no duplicate guard for AI masks"
    start = text.index("def _on_ai_mask_finished")
    end = text.index("\n    def ", start + 1)
    body = text[start:end]
    assert "_find_equivalent_mask_layer" in body, (
        "the duplicate guard is not consulted before adding an AI mask"
    )
    assert "already masked" in body, "no message explaining why nothing was added"
    assert "Smart Object" in body, (
        "the message does not point at the tool that CAN pick another object"
    )
    print("  OK   a repeated AI mask selects the existing layer instead of stacking")


def test_a_brushed_mask_is_not_treated_as_the_same_mask():
    """Tolerance must not swallow a real edit."""
    src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py"
    )
    text = open(src, encoding="utf-8").read()
    i = text.index("_AI_MASK_SAME_TOLERANCE = ")
    value = float(text[i:].split("=")[1].split("\n")[0].strip())
    # Above the 8-bit sidecar round trip (1/255) so a reloaded mask still
    # matches, well below what any deliberate brush stroke would move it.
    assert 1.0 / 255.0 < value < 0.05, f"tolerance {value} is not in a sane band"
    print(f"  OK   same-mask tolerance {value} clears the 8-bit round trip only")


def test_one_shot_ai_tools_disable_once_used():
    """Better than letting the press fail and explaining afterwards.

    The Create-section button is what the user presses; the arming button is
    the state machine behind it. Both have to disable, or the explanation
    only lands on a widget nobody can see.
    """
    p = _panel()
    create = p._mask_create_buttons
    assert p._mask_ai_subject_btn.isEnabled()
    assert create["subject"].isEnabled()
    base_tip = p._mask_ai_subject_btn.toolTip()
    base_create_tip = create["subject"].toolTip()

    p.set_ai_tool_used("subject", True)
    assert not p._mask_ai_subject_btn.isEnabled(), "Smart Object stayed live"
    assert not create["subject"].isEnabled(), "Create Smart Object stayed live"
    assert p._mask_ai_sky_btn.isEnabled(), "Sky was disabled by a subject mask"
    assert create["sky"].isEnabled(), "Create Sky was disabled by a subject mask"
    tip = p._mask_ai_subject_btn.toolTip()
    assert "already masked" in tip, f"disabled button does not say why: {tip!r}"
    assert "Smart Object" in tip, "disabled button offers no alternative"
    assert "already masked" in create["subject"].toolTip()

    p.set_ai_tool_used("depth", True)
    assert not create["depth"].isEnabled(), "Create Depth stayed live"
    assert create["subject"].isEnabled() is False  # still used
    assert "already masked" in create["depth"].toolTip()

    # Blur background now lives in Global -> Effects rather than Create New Mask.
    p.set_ai_tool_used("bokeh", True)
    assert not p._mask_ai_bokeh_btn.isEnabled(), "Global Blur background stayed live"
    assert create["sky"].isEnabled(), "Sky was disabled by a bokeh mask"

    # Deleting the mask has to give the tool back, tooltip included.
    p.set_ai_tool_used("subject", False)
    assert p._mask_ai_subject_btn.isEnabled()
    assert create["subject"].isEnabled()
    assert p._mask_ai_subject_btn.toolTip() == base_tip, "original tooltip not restored"
    assert create["subject"].toolTip() == base_create_tip, (
        "Create-button tooltip not restored"
    )
    p.set_ai_tool_used("depth", False)
    assert create["depth"].isEnabled()
    p.set_ai_tool_used("bokeh", False)
    assert p._mask_ai_bokeh_btn.isEnabled()
    print("  OK   a used one-shot tool disables, explains, and comes back")


def test_ai_tool_used_ignores_kinds_that_are_not_one_shot():
    """A non-one-shot kind must return harmlessly, not raise.

    The guard used to key off "is there a button for this kind", which is
    true for brush and ai_click as well -- both are in _mask_create_buttons
    -- and then indexed a three-key label dict, so any such kind reaching
    here raised KeyError inside a Qt slot. The label table is the thing
    that defines "one-shot AI tool", so it has to be what decides.

    Kinds with no button at all (a stale or misspelled name) must also
    return quietly rather than raise, which is why the loop below mixes
    both cases.
    """
    p = _panel()
    for kind in ("brush", "linear", "radial", "ai_click", "sam", "", "nonsense"):
        before = p._mask_create_buttons.get(kind)
        was_enabled = None if before is None else before.isEnabled()
        try:
            p.set_ai_tool_used(kind, True)
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"set_ai_tool_used({kind!r}) raised {exc!r}") from exc
        if before is not None:
            assert before.isEnabled() == was_enabled, (
                f"set_ai_tool_used({kind!r}) changed a button it does not own"
            )
    print("  OK   non-one-shot kinds are ignored rather than raising")


def test_ai_selection_is_never_disabled():
    """Every click adds something, so it is never 'already done'."""
    p = _panel()
    for kind in ("subject", "sky", "depth", "bokeh"):
        p.set_ai_tool_used(kind, True)
    assert p._mask_ai_click_btn.isEnabled(), "AI Selection was disabled"
    assert p._mask_create_buttons["ai_click"].isEnabled(), (
        "Create AI Selection was disabled"
    )
    print("  OK   AI Selection stays available")


def test_busy_disables_visible_create_buttons_too():
    """A wait that only greys the hidden arming row leaves Create clickable."""
    p = _panel()
    p.set_ai_mask_tools_enabled(False)
    for kind in ("subject", "sky", "depth", "ai_click"):
        assert not p._mask_create_buttons[kind].isEnabled(), f"{kind} Create stayed live"
        arming = {
            "subject": p._mask_ai_subject_btn,
            "sky": p._mask_ai_sky_btn,
            "depth": p._mask_ai_depth_btn,
            "ai_click": p._mask_ai_click_btn,
        }[kind]
        assert not arming.isEnabled(), f"{kind} arming stayed live"
    assert not p._mask_ai_bokeh_btn.isEnabled(), "bokeh button stayed live"
    p.set_ai_mask_tools_enabled(True)
    for kind in ("subject", "sky", "depth", "ai_click"):
        assert p._mask_create_buttons[kind].isEnabled()
    assert p._mask_ai_bokeh_btn.isEnabled()
    print("  OK   busy wait greys Create buttons and arming buttons together")


def test_layer_remembers_what_made_it():
    """Availability keys off source, not the row name, which users rename."""
    from mask_layers_xmp import deserialize_stack, serialize_stack

    layer = MaskLayer.empty(32, 32, name="Smart Object", source="subject",
                            adjustments={"Exposure2012": 1.0})
    layer.alpha[5:20, 5:20] = 1.0
    layer.touch()
    assert layer.source == "subject"

    back = deserialize_stack(serialize_stack(MaskLayerStack([layer])))
    assert back.layers[0].source == "subject", "source lost through the sidecar"

    # Renaming must not lose the association.
    back.layers[0].name = "my sky thing"
    assert back.layers[0].source == "subject"

    # A hand-painted layer carries no source and blocks nothing.
    assert MaskLayer.empty(8, 8).source == ""
    print("  OK   layers remember their source across rename and reload")


def test_overlay_draws_without_any_dodge_burn_mask():
    """The bug behind "the overlay is still missing".

    update_mask_layer_overlay used to early-return unless
    _mask_overlay_wanted was set -- a flag owned by the dodge/burn overlay
    path and only ever set when THAT path ran. So a subject or sky
    mask on a photo with no dodge/burn strokes could never draw.
    """
    v = _view()
    v._mask_overlay_wanted = False  # exactly the state that used to block it
    layer = _painted_layer(name="Smart Object")
    v.update_mask_layer_overlay([layer], 0)
    assert not v._mask_item.pixmap().isNull(), "overlay refused to draw"
    assert v._mask_item.isVisible()
    print("  OK   the overlay draws with no dodge/burn mask in play")


def test_hiding_the_overlay_clears_it():
    v = _view()
    v.update_mask_layer_overlay([_painted_layer()], 0)
    v.hide_mask_overlay()
    assert v._mask_item.pixmap().isNull(), "overlay survived being hidden"
    assert v._mask_overlay_wanted is False
    print("  OK   hiding the overlay clears it")


def test_overlay_refits_after_anamorphic_display_size_change():
    """Anamorphic stretch changes pixmap width; mask tint must follow."""
    from PyQt6.QtGui import QImage, QPixmap, QTransform

    v = _view()
    layer = _painted_layer()
    v.update_mask_layer_overlay([layer], 0)
    assert v._mask_item.isVisible()
    before = QTransform(v._mask_item.transform())

    # Simulate the post-anamorphic preview: same height, wider frame.
    wide = QImage(W * 2, H, QImage.Format.Format_RGB32)
    wide.fill(0)
    v.set_pixmap(QPixmap.fromImage(wide), preserve_view=False)
    assert (v._img_w, v._img_h) == (W * 2, H)
    after = v._mask_item.transform()
    assert abs(after.m11() - (W * 2) / W) < 1e-6, (
        f"overlay X scale did not follow anamorphic width: {after.m11()}"
    )
    assert abs(after.m22() - 1.0) < 1e-6, (
        f"overlay Y scale should stay 1 when height is unchanged: {after.m22()}"
    )
    assert after.m11() != before.m11() or before.m11() == 1.0
    print("  OK   overlay refits after anamorphic-sized pixmap change")


def test_mask_toggle_routes_to_the_layer_overlay():
    src = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "main.py"
    )
    text = open(src, encoding="utf-8").read()
    start = text.index("def _on_dodge_burn_mask_toggled")
    end = text.index("\n    def ", start + 1)
    body = text[start:end]
    assert "_sync_mask_layer_overlay" in body, (
        "the Mask toggle still routes only to the dodge/burn overlay"
    )
    assert "hide_mask_overlay" in body, "turning the toggle off does not hide it"
    print("  OK   the Mask toggle reaches the mask-layer overlay")


def test_mask_row_icon_updates_after_paint():
    """Add starts empty (black icon); after a stamp the thumbnail must show it."""
    from raw_mask_layers import stamp_mask_layer_brush

    p = _panel()
    layer = MaskLayer.empty(H, W)
    p.set_mask_layer_stack(MaskLayerStack([layer]))
    item = p._mask_list.topLevelItem(0)
    assert item is not None
    before = item.icon(0)
    assert not before.isNull(), "empty mask should still have a (black) icon"

    stamp_mask_layer_brush(layer, W // 2, H // 2, radius=40, strength=1.0, edge_assist=False)
    p.refresh_mask_row_icon(0)
    after = item.icon(0)
    assert not after.isNull()

    # Compare rendered pixels: painted icon must be brighter overall.
    def _icon_mean(icon):
        pm = icon.pixmap(p._MASK_ICON_BOX, p._MASK_ICON_BOX)
        img = pm.toImage().convertToFormat(img.Format.Format_RGBA8888) if False else pm.toImage()
        img = img.convertToFormat(img.Format.Format_RGBA8888)
        ptr = img.bits()
        ptr.setsize(img.sizeInBytes())
        arr = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)[
            :, : img.width(), 0
        ]
        return float(arr.mean())

    assert _icon_mean(after) > _icon_mean(before) + 5, (
        f"thumbnail stayed dark after paint: before={_icon_mean(before):.1f} "
        f"after={_icon_mean(after):.1f}"
    )
    print("  OK   mask row thumbnail updates after paint")


def test_brush_controls_are_reachable_while_masking():
    """Local lives on the Global tab; masking needed its own copy."""
    p = _panel()
    assert set(p._mask_brush_sliders) == {"Brush Size", "Brush Flow", "Brush Feather"}, (
        f"missing brush controls on the Masks tab: {sorted(p._mask_brush_sliders)}"
    )
    assert getattr(p, "_mask_edge_btn", None) is not None, "Edge Assist missing on Masks Brush"
    assert p._mask_edge_btn.isCheckable()

    mirror = p._mask_brush_sliders["Brush Size"]
    local = p._db_size_slider
    mirror.setValue(mirror.value() + 17)
    assert local.value() == mirror.value(), "Masks-tab slider did not drive the brush"
    local.setValue(local.value() - 9)
    assert mirror.value() == local.value(), "Local slider did not update the mirror"

    # And the mirrored value must reach the code that actually stamps.
    p._mask_brush_sliders["Brush Feather"].setValue(15)
    assert abs(p.dodge_burn_brush_feather() - 0.15) < 1e-6, (
        "feather set while masking never reached the brush"
    )

    # Edge Assist is the same shared flag the stamp path already reads.
    p._mask_edge_btn.setChecked(False)
    assert not p.dodge_burn_edge_assist(), "Masks Edge Assist did not reach the brush"
    p._db_edge_btn.setChecked(True)
    assert p._mask_edge_btn.isChecked(), "Local Edge Assist did not update the Masks mirror"
    print("  OK   brush controls mirror both ways and reach the brush")


def test_mask_rows_show_the_mask_shape():
    """A row called "Mask 3" says nothing about what it covers."""

    p = _panel()
    brush = _painted_layer(name="Brush 1")
    brush2 = _painted_layer(name="Brush 2")
    p.set_mask_layer_stack(MaskLayerStack([brush, brush2]))

    for row in range(p._mask_list.topLevelItemCount()):
        icon = p._mask_list.topLevelItem(row).icon(0)
        assert not icon.isNull(), f"row {row} has no thumbnail"
        sizes = icon.availableSizes()
        assert sizes and max(sizes[0].width(), sizes[0].height()) > 8, (
            f"row {row} thumbnail is too small to read: {sizes}"
        )

    print("  OK   every row shows the mask's own shape")


def test_masks_tab_is_grouped_by_what_a_control_acts_on():
    """Four sections in working order, not one flat grid of buttons.

    A control's meaning should come from where it sits: the stack, a new
    mask, the selected mask, the brush, the effect. Asserted because the
    grouping is the whole point of the layout and a later tidy-up that
    flattens it back would look like simplification.
    """
    p = _panel()
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="M1")]))

    for attr in ("_mask_stack_head", "_mask_this_head", "_mask_brush_wrap",
                 "_mask_params_wrap"):
        assert getattr(p, attr, None) is not None, f"{attr} missing"

    # The five creation tools keep their names: they are now menu entries
    # driven by these buttons rather than buttons of their own.
    labels = {b.text() for b in (
        p._mask_paint_btn, p._mask_ai_subject_btn, p._mask_ai_sky_btn,
        p._mask_ai_depth_btn, p._mask_ai_bokeh_btn, p._mask_ai_click_btn,
    )}
    assert labels == {
        "Paint this mask (P)", "Subject", "Sky", "Depth",
        "Blur background", "Smart Object"
    }, labels
    print("  OK   the tab is grouped by what each control acts on")


def test_brush_section_appears_only_with_a_brush_in_hand():
    p = _panel()
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="M1")]))
    assert not p._mask_brush_wrap.isVisible(), "Brush shown with no tool armed"

    p._mask_paint_btn.setChecked(True)
    assert p._mask_brush_wrap.isVisible(), "Brush hidden while painting"
    p._mask_erase_btn.setChecked(True)
    assert p._mask_brush_wrap.isVisible(), "Brush hidden while erasing"
    p._mask_erase_btn.setChecked(False)
    assert not p._mask_brush_wrap.isVisible(), "Brush stayed after disarming"
    print("  OK   Brush is tool state: it comes and goes with the tool")


def test_delete_does_not_look_like_its_neighbours():
    """Weight follows consequence -- Erase and Invert undo, Delete does not."""
    p = _panel()
    p.set_mask_layer_stack(MaskLayerStack([_painted_layer(name="M1")]))
    # Icon-only compact control (qtawesome times), not a full-width text label.
    assert p._mask_del_btn.text() == "", (
        f"Delete is back to a full-width label: {p._mask_del_btn.text()!r}"
    )
    assert not p._mask_del_btn.icon().isNull(), "Delete lost its icon"
    assert p._mask_del_btn.width() <= 40, "Delete is as wide as a normal button"
    sheet = p._mask_del_btn.styleSheet()
    assert "e5484d" in sheet.lower(), "Delete has no destructive colour on hover"
    # ...and only on hover: resting state must not shout.
    resting = sheet.split(":hover")[0]
    assert "e5484d" not in resting.lower(), "Delete is red before you reach for it"
    print("  OK   Delete is quiet until reached for, then the one red")


def test_tool_buttons_carry_quiet_leading_icons():
    """Icons sit beside labels so rows scan faster; text stays authoritative."""
    p = _panel()
    for kind, btn in p._mask_create_buttons.items():
        assert not btn.icon().isNull(), f"{kind} create button has no icon"
        assert btn.text(), f"{kind} create button lost its label"
    for btn, label in (
        (p._mask_paint_btn, "Paint"),
        (p._mask_erase_btn, "Erase"),
        (p._mask_invert_btn, "Invert"),
        (p._dodge_btn, "Dodge"),
        (p._burn_btn, "Burn"),
        (p._erase_btn, "Erase Strokes"),
        (p._heal_btn, "Heal"),
    ):
        assert not btn.icon().isNull(), f"{label} has no icon"
        assert label.split()[0] in btn.text(), f"{label} label drifted: {btn.text()!r}"
    print("  OK   tool buttons keep labels and gain leading icons")


def main() -> int:
    test_invert_applies_outside_the_painted_region()
    test_effective_bbox_is_full_frame_when_inverted()
    test_disabled_inverted_layer_applies_nothing()
    test_parameters_hidden_until_a_mask_exists()
    test_export_button_is_not_on_the_masks_tab()
    test_duplicate_sits_with_the_other_per_mask_actions()
    test_rows_are_selectable_not_checkable()
    test_select_button_is_named_for_what_it_does()
    test_empty_ai_mask_is_rejected()
    test_paint_creates_its_own_mask_like_every_other_tool()
    test_create_section_shows_every_way_to_start_a_mask()
    test_create_button_lights_while_its_tool_is_armed()
    test_ai_selection_is_not_a_brush()
    test_ai_selection_survives_a_click_that_finds_nothing()
    test_armed_creation_tool_says_what_it_wants()
    test_masks_tab_is_grouped_by_what_a_control_acts_on()
    test_brush_section_appears_only_with_a_brush_in_hand()
    test_delete_does_not_look_like_its_neighbours()
    test_tool_buttons_carry_quiet_leading_icons()
    test_overlay_covers_every_kind_of_mask()
    test_selected_mask_is_ember_others_recede()
    test_selected_mask_wins_where_masks_overlap()
    test_disabled_masks_are_not_shown()
    test_overlay_is_not_gated_on_an_armed_brush()
    test_masks_tab_shows_how_many_masks()
    test_repeating_smart_object_does_not_stack_a_duplicate()
    test_a_brushed_mask_is_not_treated_as_the_same_mask()
    test_one_shot_ai_tools_disable_once_used()
    test_ai_tool_used_ignores_kinds_that_are_not_one_shot()
    test_ai_selection_is_never_disabled()
    test_busy_disables_visible_create_buttons_too()
    test_layer_remembers_what_made_it()
    test_overlay_draws_without_any_dodge_burn_mask()
    test_hiding_the_overlay_clears_it()
    test_overlay_refits_after_anamorphic_display_size_change()
    test_mask_toggle_routes_to_the_layer_overlay()
    test_mask_row_icon_updates_after_paint()
    test_brush_controls_are_reachable_while_masking()
    test_mask_rows_show_the_mask_shape()
    print("\nPASS t_masks_ui_cleanup")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
