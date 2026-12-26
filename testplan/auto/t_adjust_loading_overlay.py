#!/usr/bin/env python3
"""Regression guard: opening the editor (Adjust panel) must not leave the
generic single-view "Loading Image..." overlay stuck forever.

Root cause: _toggle_adjust_panel() -> toggle_raw_jpeg_workflow() shows the
overlay and dispatches an async reload; immediately after,
_set_adjust_panel_visible(True) -> _begin_adjust_editing_session() cancels
that same image_manager task -- the only thing that would have hidden the
overlay -- before it can complete.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    import numpy as np
    import main as mainmod

    class FakeImageManager:
        def __init__(self):
            self.cancel_calls = []

        def cancel_task(self, path):
            self.cancel_calls.append(path)

    class FakeLoadingOverlay:
        def __init__(self):
            self.hide_calls = 0
            self.visible = False

        def show_loading(self, msg=None):
            self.visible = True

        def hide_loading(self):
            self.hide_calls += 1
            self.visible = False

    def make_mock():
        m = type("M", (), {})()
        m.image_manager = FakeImageManager()
        m.loading_overlay = FakeLoadingOverlay()
        m._reset_adjust_compare_state = lambda: None
        m._drop_adjust_preview_bases = lambda: None
        m._request_adjust_edit_base = lambda path: None
        m._begin_adjust_editing_session = mainmod.RAWImageViewer._begin_adjust_editing_session.__get__(m)
        return m

    # Simulate the exact race: the reload path already showed the overlay
    # before the editor-opening path cancels the in-flight task.
    m = make_mock()
    m.loading_overlay.show_loading("Loading Image...")
    check("overlay visible before opening editor (simulated race)", m.loading_overlay.visible is True)

    m._begin_adjust_editing_session("/tmp/a.CR3")

    check("competing task was cancelled", m.image_manager.cancel_calls == ["/tmp/a.CR3"])
    check("overlay is hidden once the editing session begins", m.loading_overlay.visible is False)
    check("hide_loading was actually called", m.loading_overlay.hide_calls >= 1)

    # No-op path: empty file_path must not touch the overlay or crash.
    m2 = make_mock()
    m2.loading_overlay.show_loading("Loading Image...")
    m2._begin_adjust_editing_session("")
    check("empty file_path leaves overlay untouched (early return)", m2.loading_overlay.hide_calls == 0)

    # Moving to a photo syncs the panel, which starts its load, and then begins the
    # session. Starting the load again decoded and drew every photo twice.
    for rebuild, starts in ((False, 1), (True, 2)):
        m = make_mock()
        m._adjust_edit_base_loading_norm = None
        begun = []

        def request(path, m=m, begun=begun):
            if m._adjust_edit_base_loading_norm != mainmod._norm_path(path):
                m._adjust_edit_base_loading_norm = mainmod._norm_path(path)
                begun.append(path)

        m._request_adjust_edit_base = request
        m._sync_adjust_panel_for_current_file = lambda force=False: request("/tmp/a.CR3")
        if rebuild:  # lens correction switched: the load must start again
            request("/tmp/a.CR3")
            m._begin_adjust_editing_session("/tmp/a.CR3")
        else:
            m._adjust_panel_active = lambda: True
            mainmod.RAWImageViewer._refresh_adjust_panel_for_navigation(m, "/tmp/a.CR3")
        check(f"loads started, rebuild={rebuild}: {starts}", len(begun) == starts)

    mainmod.np = np  # Imported late by the app itself.
    # A finished 16-bit picture is painted as it is; copying it to a pixmap first
    # only to read its size held the window up. An outdated one is not touched.
    for dirty, paints, again, wants in ((False, True, [], (1, 0)), (False, False, [], (1, 1)), (True, True, [True], (0, 0))):
        m = make_mock()
        m._adjust_preview_gen, m.current_file_path = 1, "/tmp/a.CR3"
        m._adjust_preview_dirty = m._adjust_preview_dirty_full_quality = dirty
        m._adapt_fast_preview_edge = lambda gen: None
        m._upright_active = lambda: False
        m._should_defer_adjust_preview_paint = lambda w, h: False
        painted, converted, redone = [], [], []
        m._try_display_adjust_highbit = lambda a, p=painted, ok=paints: p.append(a) or ok
        pix = type("P", (), {"isNull": lambda self: False})()
        m._numpy_to_qpixmap = lambda a, c=converted, p=pix: c.append(a) or p
        m._display_adjust_preview_pixmap = lambda p: None
        m._apply_adjust_panel_preview = lambda full_quality=False, r=redone: r.append(full_quality)
        mainmod.RAWImageViewer._on_adjust_preview_ready(m, 1, "/tmp/a.CR3", np.zeros((4, 6, 3), np.uint16))
        check(f"painted/converted {wants} when outdated={dirty}, 16-bit paint={paints}",
              (len(painted), len(converted)) == wants and redone == again)

    # Another folder with Adjust open: nothing is on screen until the first photo
    # is decoded, so say that it is loading. Over a visible photo, stay quiet.
    def blank_case(size, **over):
        m = make_mock()
        m.view_mode, m.current_file_path = "single", "/tmp/a.CR3"
        m._uses_gpu_single_view = lambda: True
        m.gpu_view = type("G", (), {"image_size": lambda self: size})()
        for key, value in over.items():
            setattr(m, key, value)
        m._single_view_waits_for_photo = mainmod.RAWImageViewer._single_view_waits_for_photo.__get__(m)
        mainmod.RAWImageViewer._show_loading_if_blank(m)
        return m.loading_overlay.visible

    check("empty view: message shown", blank_case((0, 0)))
    check("photo on screen: no message", not blank_case((6000, 4000)))
    check("gallery: no message", not blank_case((0, 0), view_mode="gallery"))
    check("no photo open: no message", not blank_case((0, 0), current_file_path=None))

    # Until that photo is painted, results that never reach the screen must not
    # take the message away: the view would be blank with nothing said.
    def message_after(size, event, **over):
        m = make_mock()
        m.view_mode, m.current_file_path = "single", "/tmp/a.CR3"
        m._uses_gpu_single_view = lambda: True
        m.gpu_view = type("G", (), {"image_size": lambda self: size})()
        m._adjust_panel_blocks_display_refresh = lambda: False
        for name in ("_single_view_waits_for_photo", "_hide_loading_unless_blank",
                     "on_manager_image_ready", "on_manager_error"):
            setattr(m, name, getattr(mainmod.RAWImageViewer, name).__get__(m))
        for key, value in over.items():
            setattr(m, key, value)
        m.loading_overlay.show_loading("Loading Image...")
        try:
            event(m)
        except AttributeError as exc:  # The stand-in stops where the real loading goes on.
            print(f"      (stopped at: {exc})")
        return m.loading_overlay.visible

    other_photo = lambda m: m.on_manager_image_ready("/tmp/b.CR3", object())  # noqa: E731
    check("another photo's result keeps the message", message_after((0, 0), other_photo))
    check("another photo's error keeps the message",
          message_after((0, 0), lambda m: m.on_manager_error("/tmp/b.CR3", "bad file")))
    check("over a visible photo it still goes", not message_after((6000, 4000), other_photo))
    check("this photo's error dismisses it",
          not message_after((0, 0), lambda m: m.on_manager_error("/tmp/a.CR3", "bad file")))
    check("an empty result dismisses it",
          not message_after((0, 0), lambda m: m.on_manager_image_ready("/tmp/a.CR3", None)))

    # A photo with saved edits can have both overlays up at once. They share a
    # place and are translucent, so only one of them may draw.
    from PyQt6.QtWidgets import QWidget

    from rawviewer_app.widgets import LoadingOverlay

    host = QWidget()
    host.resize(500, 300)
    photo = LoadingOverlay(host)
    edit = LoadingOverlay(host, yields_to=photo)
    for overlay in (photo, edit):
        overlay.setGeometry(host.rect())
    host.show()
    empty = host.grab().toImage()

    photo.show_loading("Loading image...")
    photo_alone = host.grab().toImage()
    edit.show_loading("Loading previous edit…")  # raised above the other
    check("two loading messages never overlap", host.grab().toImage() == photo_alone)
    photo.hide_loading()
    after = host.grab().toImage()
    check("the edit message shows once the photo has loaded", after != empty)
    edit.hide_loading()
    edit.show_loading()
    check("and looks the same as on its own", host.grab().toImage() == after)
    host.close()

    # Opening another photo with Adjust open: the panel is hidden while nothing
    # is on screen, and the edit render has to happen all the same.
    from unittest.mock import MagicMock

    import numpy as np

    mainmod.np = np  # Imported late by the app itself.
    viewer_class = mainmod.RAWImageViewer
    viewer = MagicMock()
    viewer.view_mode = "single"
    viewer.current_file_path = "/tmp/b.CR3"
    viewer._adjust_overlay_visible = True
    viewer._adjust_mask_load_pending = False
    panel = viewer.single_image_adjust_panel
    panel.isVisible.return_value = False
    panel.setVisible.side_effect = lambda on: setattr(panel.isVisible, "return_value", on)
    panel.get_adjustments.return_value = {}
    base = np.zeros((8, 8, 3), np.float32)
    viewer_class._on_adjust_edit_base_ready(viewer, "/tmp/b.CR3", base, False, "")
    check("a panel hidden during loading comes back", panel.isVisible())
    check("and the saved edit is rendered", viewer._apply_adjust_panel_preview.called)

    # That render is what shows the photo: the normal load was cancelled.
    viewer._adjust_preview_gen = 1
    viewer._adjust_preview_dirty = False
    viewer._look_hover_gens = {}
    viewer._upright_active.return_value = False
    viewer.loading_overlay.reset_mock()
    viewer_class._on_adjust_preview_ready(
        viewer, 1, "/tmp/b.CR3", np.zeros((8, 8, 3), np.uint8)
    )
    check("the edit render dismisses the loading message", viewer.loading_overlay.hide_loading.called)

    # Leaving for the gallery in that state must still close the editor.
    panel.isVisible.return_value = False
    viewer.view_mode = "gallery"
    viewer.image_files = []
    try:
        viewer_class._show_gallery_view(viewer)
    except Exception as exc:  # The stand-in does not carry the rest of the gallery.
        print(f"      (gallery stopped at: {exc})")
    check("the gallery closes an editor whose panel is hidden", viewer._close_adjust_panel_from_ui.called)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
