#!/usr/bin/env python3
"""Pointing at a look previews it without saving; saving your own presets."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def raises(kind, fn):
    try:
        fn()
    except kind:
        return True
    return False


def main() -> int:
    import numpy as np
    from PyQt6.QtCore import QObject
    from PyQt6.QtGui import QPixmap
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import raw_adjustments as ra
    import raw_lut
    import raw_xmp_presets as rxp
    from edit_settings import ALL_GROUPS, GEOMETRY_GROUP
    from rawviewer_ui import adjust_panel as ap

    tmp = tempfile.mkdtemp()
    pdir, ldir = os.path.join(tmp, "p"), os.path.join(tmp, "l")
    os.makedirs(pdir), os.makedirs(ldir)
    rxp.presets_dir = lambda: pdir
    raw_lut.luts_dir = lambda: ldir
    AS = ra.AS_SHOT_TEMP_KEY

    # -- saving --------------------------------------------------------------
    src = {**ra.DEFAULT_ADJUSTMENTS, AS: 5000.0, "Temperature": 5000.0, "Exposure2012": 0.7,
           "Shadows2012": 25.0, "Vibrance": 30.0, "CropLeft": 0.2}
    check("saved under its name", rxp.save_preset("My look", src, ["light"]) == "My look.xmp")
    check("its groups are stored", rxp.preset_groups("My look.xmp") == ("light",))
    before = open(rxp.managed_preset_path("My look.xmp")).read()
    check("a taken name is refused, in any case",
          raises(FileExistsError, lambda: rxp.save_preset("MY LOOK.xmp", src, ["color"])))
    check("and the first preset is untouched",
          open(rxp.managed_preset_path("My look.xmp")).read() == before)
    check("an empty name is refused", raises(ValueError, lambda: rxp.save_preset(" / ", src, ["light"])))
    check("nothing but defaults is refused", raises(ValueError, lambda: rxp.save_preset("x", src, ["hsl"])))
    check("a refused preset leaves no file", os.listdir(pdir) == ["My look.xmp"])

    # -- applying ------------------------------------------------------------
    cur = {**ra.DEFAULT_ADJUSTMENTS, AS: 3000.0, "Temperature": 3600.0, "Vibrance": -10.0,
           "Contrast2012": 15.0, "CropRight": 0.1, "CropAngle": 2.0, "_mask_layers": "KEEP"}
    got, keep = rxp.merge_preset(cur, "My look.xmp")
    check("its group is applied", (got["Exposure2012"], got["Shadows2012"]) == (0.7, 25.0))
    check("a default in its group is applied too", got["Contrast2012"] == 0.0)
    check("other groups stay", (got["Vibrance"], got["Temperature"]) == (-10.0, 3600.0))
    check("so do crop and masks", (got["CropRight"], got["CropAngle"], keep) == (0.1, 2.0, True))
    rxp.save_preset("wb", {**src, "Tint": 8.0}, ["white_balance"])
    got, _ = rxp.merge_preset(cur, "wb.xmp")
    check("an as-shot preset means the target's as-shot", (got["Temperature"], got["Tint"]) == (3000.0, 8.0))

    with open(os.path.join(pdir, "lr.xmp"), "w") as f:
        f.write('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Vibrance="12"/></rdf:RDF></x:xmpmeta>')
    got, keep = rxp.merge_preset(cur, "lr.xmp")
    check("another program's preset replaces the global edit", (got["Vibrance"], got["Contrast2012"]) == (12.0, 0.0))
    check("but not this photo's framing", (got["CropRight"], got["CropAngle"]) == (0.1, 2.0))
    check("nor a 5500 K white balance it never named", got["Temperature"] == 3000.0, got["Temperature"])

    # -- the panel -----------------------------------------------------------
    panel = ap.ImageAdjustPanelWidget()
    panel.set_adjustments(cur)
    panel._refresh_looks_list()
    hovers, saved, wiped = [], [], []
    panel.look_hovered.connect(lambda a, k: hovers.append(a))
    panel.editing_finished.connect(saved.append)
    panel.xmp_preset_applied.connect(lambda: wiped.append(1))

    def row(name):
        lw = panel._looks_list
        for i in range(lw.count()):
            if panel._looks_item_name(lw.item(i)) == name:
                return lw.item(i), lw.itemWidget(lw.item(i))

    def spin(ms):
        t = time.time()
        while time.time() - t < ms / 1000:
            app.processEvents()
            time.sleep(0.002)

    def until_previewed(n, limit=5.0):
        """Until ``n`` previews were asked for: later than usual on a busy machine."""
        t = time.time()
        while len(hovers) < n and time.time() - t < limit:
            spin(10)

    row("My look.xmp")[1].hover_changed.emit(True)
    row("My look.xmp")[1].hover_changed.emit(False)
    spin(220)
    check("passing over a look renders nothing", not hovers)
    row("My look.xmp")[1].hover_changed.emit(True)
    until_previewed(1)
    check("resting on it previews it", len(hovers) == 1 and hovers[0]["Exposure2012"] == 0.7)
    check("the sliders do not move", panel.get_adjustments()["Exposure2012"] == 0.0)
    row("My look.xmp")[1].hover_changed.emit(False)
    check("leaving ends it", hovers[-1] is None and not saved)
    row("My look.xmp")[1].hover_changed.emit(True)
    until_previewed(len(hovers) + 1)
    panel._on_looks_item_clicked(row("My look.xmp")[0])
    check("a click applies and saves", saved and abs(saved[-1]["Exposure2012"] - 0.7) < 1e-6, [s["Exposure2012"] for s in saved])
    check("a preset of one group keeps the masks", not wiped)
    n = len(hovers)
    row("My look.xmp")[1].hover_changed.emit(True)
    spin(220)
    check("the look just clicked is not previewed again", len(hovers) == n)
    check("a taken name is reported", panel.save_preset_named("wb", src, ["light"]) is False
          and "already exists" in panel._preset_note.text())
    check("saving adds it to the library", panel.save_preset_named("new one", src, ["light"])
          and row("new one.xmp") is not None)
    # -- clicking the highlighted preset again --------------------------------
    with open(os.path.join(pdir, "odd.xmp"), "w") as f:
        f.write('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.333"'
                ' crs:Temperature="4837" crs:Vibrance="12"/></rdf:RDF></x:xmpmeta>')
    odd = {**ra.DEFAULT_ADJUSTMENTS, AS: 4837.0, "Temperature": 4837.0, "Tint": 7.0}
    rxp.save_preset("oddwb", odd, ["white_balance"])
    panel.set_adjustments({**odd, "Tint": 0.0})
    for name in ("odd.xmp", "oddwb.xmp"):
        panel._refresh_looks_list()
        panel._on_looks_item_clicked(row(name)[0])
        check(f"{name} is highlighted", panel._xmp_highlight_name == name)
        n, m = len(saved), len(wiped)
        panel._on_looks_item_clicked(row(name)[0])
        check(f"{name}: a second click only deselects",
              panel._xmp_highlight_name == "" and (len(saved), len(wiped)) == (n, m))
    panel._on_looks_item_clicked(row("odd.xmp")[0])
    panel._sliders["Contrast2012"].setValue(20)
    m = len(wiped)
    panel._on_looks_item_clicked(row("odd.xmp")[0])
    check("a moved whole look is not re-applied: that would clear the masks",
          len(wiped) == m and panel.get_adjustments()["Contrast2012"] == 20.0)

    from rawviewer_ui.copy_settings_dialog import CopySettingsDialog
    dlg = CopySettingsDialog(groups=("light",), ask_name=True)
    check("a preset needs a name", not dlg.ok_button.isEnabled())
    dlg.name_edit.setText("a")
    check("then it can be saved", dlg.ok_button.isEnabled())

    # -- the host: painted, never cached or saved ----------------------------
    import main as mainmod
    R = mainmod.RAWImageViewer

    class Host(QObject):
        pass

    h = Host()
    for m in ("_on_look_hovered", "_end_look_hover_preview", "_on_look_hover_rendered",
              "_sharpen_look_hover", "_apply_adjust_panel_preview", "_on_adjust_preview_ready"):
        setattr(h, m, types.MethodType(getattr(R, m), h))
    painted, jobs = [], []
    own = QPixmap(8, 8)
    h.current_file_path = "/x/a.CR3"
    h._adjust_edit_base_path = mainmod._norm_path("/x/a.CR3")
    h._adjust_preview_base_rgb = np.zeros((4, 4, 3), np.uint8)
    h._base_display_pixmap = own
    h._pending_browse_bake_path = "/x/a.CR3"
    h._adjust_last_render = "own render"
    h.gpu_view = None
    h.single_image_adjust_panel = panel
    h._adjust_preview_signals = None
    h._single_view_is_fit_mode = lambda: True
    h._adjust_panel_active = lambda: True
    h._upright_active = lambda: False
    h._dodge_burn_overlay_adj = lambda a: {**a, "MASKS": 1}
    h._sync_geometry_overlay_with_adj = lambda a: None
    h._adapt_fast_preview_edge = lambda g: None
    h._display_adjust_preview_pixmap = painted.append
    h._numpy_to_qpixmap = lambda a: QPixmap(4, 4)
    h._persist_editor_aligned_browse_caches = lambda p: painted.append("BAKED")
    mainmod._AdjustPreviewWorker = lambda gen, path, base, adj, *a, **k: jobs.append((gen, adj))
    mainmod._get_bg_thread_pool = lambda: types.SimpleNamespace(start=lambda w: None)
    big = np.zeros((1300, 1300, 3), np.uint8)

    look = {**panel.get_adjustments(), "Exposure2012": 3.0}
    h._on_look_hovered(look, True)
    check("the look is what gets rendered", jobs[-1][1]["Exposure2012"] == 3.0 and "MASKS" in jobs[-1][1])
    h._on_adjust_preview_ready(jobs[-1][0], "/x/a.CR3", big)
    check("the result is painted", len(painted) == 1)
    check("not kept as the photo's render", h._adjust_last_render == "own render")
    check("and not baked into the gallery tile", "BAKED" not in painted and h._pending_browse_bake_path)
    n = len(jobs)
    h._on_look_hovered(None, True)
    check("leaving repaints the photo at once, no render", painted[-1] is own and len(jobs) == n)

    h._on_look_hovered(look, False)
    check("a whole-look preset previews without masks", "MASKS" not in jobs[-1][1])
    late = jobs[-1][0]
    h._on_look_hovered(None, True)
    n = len(painted)
    h._on_adjust_preview_ready(late, "/x/a.CR3", big)
    check("a render that lands after leaving is dropped", len(painted) == n)

    h._on_look_hovered(look, True)
    h.current_file_path = "/x/b.CR3"
    h._adjust_edit_base_path = mainmod._norm_path("/x/b.CR3")
    n = len(painted)
    stale = jobs[-1][0]
    h._apply_adjust_panel_preview()  # queued: the look's render still runs
    h._on_adjust_preview_ready(stale, "/x/a.CR3", big)
    check("the next photo is rendered with its own edit",
          jobs[-1][1]["Exposure2012"] == panel.get_adjustments()["Exposure2012"] and h._look_hover_state is None, (jobs[-1][1]["Exposure2012"], panel.get_adjustments()["Exposure2012"], h._look_hover_state, h.__dict__.get("_adjust_preview_busy")))
    check("the old photo is not painted over it", len(painted) == n)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
