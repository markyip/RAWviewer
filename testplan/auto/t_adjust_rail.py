#!/usr/bin/env python3
"""Adjust panel, icon layout: one tool at a time, mask previews, floating card."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail != '' and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import types

    import numpy as np
    from PyQt6.QtCore import QPoint, QRect, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication([])
    import i18n
    import main as mainmod
    from app_settings import (
        ADJUST_LAYOUTS, ADJUST_TOOL_ORDER, load_app_settings, normalize_adjust_layout,
        normalize_adjust_tool_order, save_app_settings,
    )
    from raw_mask_layers import MaskLayer, MaskLayerStack
    from rawviewer_ui.adjust_panel import AdjustSlider, ImageAdjustPanelWidget
    from rawviewer_ui.adjust_rail import TOOLS, SliderRow
    from rawviewer_ui.minimal_icons import minimal_icon
    from rawviewer_ui.settings_dialog import SettingsDialog, ToolOrderDialog

    def settle():
        for _ in range(4):
            app.processEvents()

    # -- the setting -------------------------------------------------------------
    class Store(dict):
        def value(self, k, d=None, **_k):
            return self.get(k, d)

    check("new layout unless told otherwise", load_app_settings(Store())["adjust_layout"] == "floating")
    check("nonsense falls back", normalize_adjust_layout("sideways") == "floating")
    check("three layouts offered", [k for k, _ in ADJUST_LAYOUTS] == ["floating", "rail", "classic"])

    # -- one tool at a time --------------------------------------------------------
    room = QWidget()
    room.resize(1200, 820)
    p = ImageAdjustPanelWidget(room)
    room.show()
    p.show()
    p.resize(p._PANEL_W, 700)
    settle()

    def look():
        """What the classic panel shows: sections, texts, sizes."""
        return (
            [(k, s.isHidden(), s.content.isHidden(), s.header.isHidden())
             for k, s in p._global_sections.items()],
            [b.text() for b in (p._copy_btn, p._paste_btn, p._reset_btn, p._mask_paint_btn,
                                p._mask_show_overlay_btn, p._mask_invert_btn)],
            p.minimumWidth(), p.maximumWidth(), p._card.styleSheet(), p._title_lbl.text(),
            p._scroll_area.viewport().styleSheet(), p._tabs_wrap.isHidden(),
            [p._mask_page_layout.itemAt(i).widget() for i in range(p._mask_page_layout.count())],
        )

    before = look()
    p.apply_layout("rail")
    settle()
    check("panel is narrower", p.minimumWidth() < 400, p.minimumWidth())
    for key, _n, page, sections in TOOLS:
        p.set_rail_tool(key)
        settle()
        lit = [k for k, b in p._rail.buttons.items() if b.isChecked()]
        shown = [k for k in p._global_sections if not p._global_sections[k].isHidden()]
        ok = lit == [key] and p.panel_tab() == page
        if page == 0 and key != "favorites":
            ok = ok and shown == [k for k in shown if k in sections] and shown
        check(f"{key} shows only itself", ok, (lit, p.panel_tab(), shown))
    blank = minimal_icon("no such icon", size=32, color="#fff").pixmap(32, 32).toImage()
    same = [t[0] for t in TOOLS if minimal_icon(f"tool_{t[0]}", size=32, color="#fff").pixmap(32, 32).toImage() == blank]
    check("every tool has its own icon", not same, same)

    rowed = {id(r.itemAt(i).widget()) for r in p.findChildren(SliderRow) for i in range(r.count())}
    loose = [s for s in p.findChildren(AdjustSlider)
             if id(s) not in rowed and s is not p._mask_amount_slider]
    check("every slider sits under its name", not loose, len(loose))

    # Horizontal scrolling is off, so anything too wide would be cut.
    for lang in ("en", "zh_TW", "ja"):
        i18n.set_language(lang)
        q = ImageAdjustPanelWidget(room)
        q.apply_layout("floating")
        q.setGeometry(0, 0, q._PANEL_W, 480)  # short enough for the scroll bar
        q.show()
        wide = []
        for key, *_ in TOOLS:
            q.set_rail_tool(key)
            settle()
            need = q._scroll_area.widget().minimumSizeHint().width()
            head = q._pinned_header.minimumSizeHint().width()
            if need > q._scroll_area.viewport().width() or head > q._pinned_header.width():
                wide.append((key, need, head))
        last = q._rail.buttons["favorites"].geometry()
        check(f"every tool fits in {lang}", not wide, wide)
        check(f"icons fit a short window in {lang}",
              last.bottom() < q._rail.undo_btn.geometry().top() and q._rail.fold_btn.geometry().bottom() <= 480)
        q.deleteLater()
    i18n.set_language("en")

    # -- leaving a tool finishes it --------------------------------------------------
    applied = []
    p.crop_apply_requested.connect(lambda: (applied.append(1), p.set_crop_mode_ui(False)))

    p.set_rail_tool("light")
    p._crop_btn.click()
    check("starting a crop opens its tool", p.rail_tool() == "crop", p.rail_tool())
    p.set_rail_tool("light")
    check("leaving applies the crop", applied == [1], applied)

    # -- masks -------------------------------------------------------------------------
    def mask(cx, name):
        a = np.zeros((60, 90), np.float32)
        a[20:40, cx:cx + 20] = 1.0
        return MaskLayer(alpha=a, name=name)

    p.set_rail_tool("masks")
    check("no masks: the named buttons", not p._mask_create_wrap.isHidden() and p._mask_card.isHidden())
    stack = MaskLayerStack(layers=[mask(0, "One"), mask(30, "Two"), mask(60, "Three")])
    stack.layers[1].components = [mask(30, "Brush"), mask(45, "Sky")]
    p.set_mask_layer_stack(stack)
    settle()
    strip = p._mask_strip
    check("one preview per mask", len(strip.tiles) == 3 and not p._mask_card.isHidden())
    check("plain mask lists no parts", p._mask_list.isHidden())

    def tap(slot):
        QTest.mouseClick(strip, Qt.MouseButton.LeftButton, pos=strip.tile_rect(slot).center())
        settle()

    tap(2)  # slot 0 is the + tile
    check("a tap picks that mask", p.active_mask_index() == 1, p.active_mask_index())
    check("its name is shown", p._mask_name_lbl.text().startswith("Two"), p._mask_name_lbl.text())
    check("a combined mask lists its parts",
          not p._mask_list.isHidden()
          and [p._mask_list.topLevelItem(i).isHidden() for i in range(3)] == [True, False, True])
    check("a tap turns the overlay on", p._mask_show_overlay_btn.isChecked())
    tap(3)
    check("a plain one hides the list again", p._mask_list.isHidden() and p.active_mask_index() == 2)
    p._mask_del_btn.click()
    settle()
    check("deleting drops the preview", len(strip.tiles) == len(stack.layers), len(strip.tiles))

    # -- back to the classic list ---------------------------------------------------------
    p.set_mask_layer_stack(MaskLayerStack())
    p.set_rail_tool("light")
    for _ in range(2):
        for mode in ("floating", "rail", "classic"):
            p.apply_layout(mode)
            settle()
    after = look()
    check("classic comes back as it was", after == before,
          [i for i, (a, b) in enumerate(zip(before, after)) if a != b])

    # -- floating over the photo -------------------------------------------------------------
    p.apply_layout("floating")
    check("size leaves the photo room", p.floating_size(1200, 2000).height() <= 700
          and p.floating_size(300, 300).width() <= 300 and p.floating_size(1200, 300).height() <= 300)
    moved = []
    p.floating_moved.connect(lambda: moved.append(p.pos()))
    p.setGeometry(800, 40, p._PANEL_W, 600)
    settle()
    head = p._pinned_header
    QTest.mousePress(head, Qt.MouseButton.LeftButton, pos=QPoint(60, 4))
    QTest.mouseMove(head, QPoint(20, 20))
    QTest.mouseMove(head, QPoint(-140, 24))
    QTest.mouseRelease(head, Qt.MouseButton.LeftButton, pos=QPoint(-140, 24))
    check("dragging the header moves it", bool(moved) and p.x() < 800, p.pos())
    check("and it stays inside", QRect(QPoint(0, 0), room.size()).contains(p.geometry()), p.geometry())

    # -- folding ---------------------------------------------------------------------------------
    p.setGeometry(700, 40, p._PANEL_W, 600)
    p.set_rail_tool("light")
    edge = p.geometry().right()
    icon = p._rail.buttons["light"]
    QTest.mouseClick(icon, Qt.MouseButton.LeftButton)
    settle()
    check("the lit icon folds the panel", p.is_rail_folded() and p.width() < 50, p.width())
    check("the icons stay where they were", p.geometry().right() == edge, (p.geometry().right(), edge))
    p.set_rail_tool("crop")  # what a shortcut does
    check("a shortcut leaves it folded", p.is_rail_folded() and p.width() < 50)
    QTest.mouseClick(p._rail.buttons["color"], Qt.MouseButton.LeftButton)
    settle()
    check("any icon opens it on that tool",
          not p.is_rail_folded() and p.rail_tool() == "color" and p.width() > 300
          and p.geometry().right() == edge, p.geometry())
    fold = p._rail.fold_btn
    for side in ("right", "left"):
        p.set_dock_side(side)
        p.setGeometry(700 if side == "right" else 20, 40, p._PANEL_W, 600)
        settle()
        box = p.geometry()
        open_tip = fold.toolTip()
        QTest.mouseClick(fold, Qt.MouseButton.LeftButton)
        settle()
        check(f"the arrows fold it, {side}", p.is_rail_folded() and p.width() < 50 and fold.isVisible()
              and fold.toolTip() != open_tip, (p.geometry(), fold.toolTip()))
        QTest.mouseClick(fold, Qt.MouseButton.LeftButton)
        settle()
        check(f"and open it as it was, {side}", not p.is_rail_folded() and p.geometry() == box
              and p.rail_tool() == "color" and fold.toolTip() == open_tip, (p.geometry(), box))
    p.set_dock_side("right")

    # Dropped in a half of the window, the panel belongs to that side.
    kept = {}
    drag_host = types.SimpleNamespace(
        single_image_adjust_panel=p, get_settings=lambda: types.SimpleNamespace(setValue=kept.__setitem__),
        single_view_container=types.SimpleNamespace(width=room.width, mark_adjust_user_moved=lambda: None),
    )
    for x, side in ((30, "left"), (100, "left"), (800, "right")):
        p.move(x, 40)
        mainmod.RAWImageViewer._on_adjust_panel_dragged(drag_host)
        settle()
        at_left = p._rail.x() == 0
        check(f"dropped at {x}, its icons are on the {side}",
              p.dock_side() == side == kept.get("adjust/dock") and at_left == (side == "left") and p.x() == x,
              (p.dock_side(), kept, p._rail.x()))
    check("no button to change sides", not hasattr(p._rail, "side_btn"))

    # -- your own order ------------------------------------------------------------------------------
    check("the setting knows every tool", ADJUST_TOOL_ORDER == tuple(t[0] for t in TOOLS))
    norm = normalize_adjust_tool_order
    check("nothing saved is the usual order", norm("") == norm(None) == ADJUST_TOOL_ORDER)
    some = norm("detail,nonsense,light,detail")
    check("junk goes, missing tools join in", some[0] == "detail" and sorted(some) == sorted(ADJUST_TOOL_ORDER), some)
    want = norm("detail," + ",".join(k for k in ADJUST_TOOL_ORDER if k not in ("detail", "color")) + ",color")
    store = Store()
    store.setValue = store.__setitem__
    store.remove = lambda k: store.pop(k, None)
    save_app_settings(store, {"adjust_tool_order": want})
    check("saved and read back", load_app_settings(store)["adjust_tool_order"] == want, store)

    def icons():
        return sorted(p._rail.buttons, key=lambda k: p._rail.buttons[k].y())

    p._rail.buttons["masks"].set_badge("2", False)
    p.set_tool_order(want)
    check("the icons follow it", icons() == [k for k in want if k in p._rail.buttons], icons())
    check("the open tool stays lit", p._rail.buttons["color"].isChecked() and p.rail_tool() == "color")
    q = ImageAdjustPanelWidget(room)
    q.set_tool_order(want)
    q.apply_layout("rail")
    check("also when set before the panel is built", list(q._rail.buttons) == list(p._rail.buttons))
    q.deleteLater()

    dlg = ToolOrderDialog(ADJUST_TOOL_ORDER, room)
    check("the first tool cannot go up", not dlg.up_btn.isEnabled() and dlg.down_btn.isEnabled())
    dlg.list.setCurrentRow(5)
    dlg.up_btn.click()
    check("Move up", dlg.order()[4:6] == ("detail", "grade") and dlg.list.currentRow() == 4, dlg.order())
    dlg.list.model().moveRow(dlg.list.rootIndex(), 1, dlg.list.rootIndex(), 12)
    check("a drag to the end", dlg.order()[-1] == "color" and len(set(dlg.order())) == 12, dlg.order())
    dlg.reset_btn.click()
    check("Reset", dlg.order() == ADJUST_TOOL_ORDER)

    prefs = SettingsDialog(room, prefs={"adjust_tool_order": want})
    check("Settings keeps the order", prefs.values()["adjust_tool_order"] == want and not prefs._is_dirty())
    prefs._tool_order = ADJUST_TOOL_ORDER
    prefs._sync_action_buttons()
    check("a new order can be applied", prefs.apply_btn.isEnabled())
    prefs._set_combo_data(prefs.adjust_layout_combo, "classic")
    check("not offered for the classic list", not prefs.tool_order_btn.isEnabled())
    p.set_tool_order(ADJUST_TOOL_ORDER)

    QTest.mouseClick(p._rail.buttons["color"], Qt.MouseButton.LeftButton)
    p.apply_layout("classic")
    settle()
    check("classic never stays folded", look()[:2] == before[:2] and not p._scroll_area.isHidden()
          and p.minimumWidth() == before[2])

    # -- previous / next edit ----------------------------------------------------------------------
    p.apply_layout("rail")
    rail = p._rail
    went = []
    p.undo_requested.connect(lambda: went.append("undo"))
    p.redo_requested.connect(lambda: went.append("redo"))
    shell = types.SimpleNamespace(
        single_image_adjust_panel=p, current_file_path="/a", _undo_stack={}, _redo_stack={"/b": [{}]},
        _adjustments_match=lambda a, b: a == b,
    )
    R = mainmod.RAWImageViewer
    R._sync_undo_buttons(shell)
    check("nothing to go back to", not rail.undo_btn.isEnabled() and not rail.redo_btn.isEnabled())
    R._record_undo_step(shell, "/a", {"Exposure2012": 0})
    check("an edit lights undo", rail.undo_btn.isEnabled() and not rail.redo_btn.isEnabled())
    shell.current_file_path = "/b"
    R._sync_undo_buttons(shell)
    check("each photo has its own", not rail.undo_btn.isEnabled() and rail.redo_btn.isEnabled())
    p.set_undo_state(True, True)
    rail.undo_btn.click()
    rail.redo_btn.click()
    check("the buttons ask for it", went == ["undo", "redo"], went)

    match = R._adjustments_match
    check("a kelvin that lost its last digits is the same edit",
          match({"Temperature": 5935.0}, {"Temperature": 5934.998308532764}))
    check("a real change of temperature is not", not match({"Temperature": 5935.0}, {"Temperature": 5934.0}))

    # -- an edited preview never swaps itself for the unedited photo ----------------------------
    asked = []
    host = types.SimpleNamespace(
        _placing_rgb_buffer=False, _adjust_preview_painting=True, view_mode="single",
        _raw_recovery_preview_active=lambda: False,
        _needs_full_resolution_upgrade=lambda: asked.append(1) or False,
    )
    up = mainmod.RAWImageViewer._upgrade_display_quality_on_fit_if_needed
    up(host)
    check("no swap while a preview is placed", asked == [])
    host._adjust_preview_painting = False
    up(host)
    check("still upgrades otherwise", asked == [1])

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
