#!/usr/bin/env python3
"""Pasting edit settings onto several photos, against real sidecars.

What must not happen: a paste wiping the target's masks, rating, crop or
somebody else's fields; an as-shot source stamping its own Kelvin on photos
shot under other light; a second photo's paste being reported but not saved.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF
 xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""
 xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
 crs:LensBlurAmount="33"/></rdf:RDF></x:xmpmeta>"""


def main() -> int:
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication([])
    import raw_adjustments as ra
    import edit_settings as es
    import image_cache
    import main as mainmod
    import rawviewer_ui.adjust_panel as ap
    from raw_dodge_burn import MASK_KEY
    from raw_mask_layers import MASK_LAYERS_KEY
    from raw_tone_curve import TONE_CURVE_SERIAL_KEY
    from rawviewer_ui.copy_settings_dialog import CopySettingsDialog

    # Every photo has its own as-shot temperature.
    temps = {"src.CR3": 5000.0, "a.CR3": 3200.0, "b.CR3": 7000.0, "c.jpg": 5500.0, "same.CR3": 6100.0}
    ra.read_as_shot_temperature = lambda p: temps.get(os.path.basename(p), 5500.0)

    # -- groups cover the panel's dict -----------------------------------
    panel = ap.ImageAdjustPanelWidget()
    known = {k for _g, _l, keys in es.SETTING_GROUPS for k in keys} | es.NEVER_COPIED
    missing = sorted(set(panel.get_adjustments()) - known)
    check("every setting the panel reports belongs to a group", not missing, missing)
    missing = sorted(set(ra.DEFAULT_ADJUSTMENTS) - known)
    check("every stored setting belongs to a group", not missing, missing)
    counts = [k for _g, _l, keys in es.SETTING_GROUPS for k in keys]
    check("no setting is in two groups", len(counts) == len(set(counts)))

    with tempfile.TemporaryDirectory() as d:
        P = {n: os.path.join(d, n) for n in temps}
        for p in P.values():
            open(p, "wb").write(b"x")

        src = {**ra.DEFAULT_ADJUSTMENTS, ra.AS_SHOT_TEMP_KEY: 5000.0, "Temperature": 5000.0,
               "Exposure2012": 1.25, "Vibrance": 20.0, "CropLeft": 0.2}
        ra.write_xmp_adjustments_for_file(P["src.CR3"], src)

        ax = ra.resolve_xmp_path(P["a.CR3"])
        open(ax, "w").write(XMP)
        ra.write_xmp_rating(ax, 4)
        a0 = {**ra.load_adjustments_for_file(P["a.CR3"]), "Temperature": 9000.0,
              "Contrast2012": 30.0, "CropRight": 0.1, TONE_CURVE_SERIAL_KEY: "0,0;100,140;255,255",
              MASK_LAYERS_KEY: "SERIAL-ABC", MASK_KEY: "PAINT"}
        ra.write_xmp_adjustments_for_file(P["a.CR3"], a0)

        # -- a stand-in window with the real methods ----------------------
        class Cache:
            dropped = []
            def invalidate_file(self, p): self.dropped.append(p)
        image_cache.get_image_cache = lambda: Cache()

        v = QWidget()
        v.__class__ = type("V", (QWidget,), {})
        R = mainmod.RAWImageViewer
        for n in ("_copy_edit_settings_from", "_gallery_copy_edit_settings",
                  "_paste_edit_settings_to_paths", "_write_edits_for_background_photo",
                  "_on_batch_paste_loaded", "_on_batch_paste_failed", "_on_batch_paste_finished",
                  "_undo_gallery_paste", "_record_undo_step", "_show_status"):
            setattr(v, n, types.MethodType(getattr(R, n), v))
        v._adjustments_match = R._adjustments_match
        msgs, marked, synced, tiles = [], [], [], []
        v.status_bar = types.SimpleNamespace(showMessage=lambda m, *a: msgs.append(m))
        v._mark_self_xmp_write = marked.append
        v._invalidate_gallery_edited_memo = lambda p: None
        v._editing_supported_for_file = lambda p: True
        v._refresh_edited_tiles = tiles.append
        v._sync_adjust_panel_for_current_file = lambda force=False: synced.append(force)
        v.view_mode = "gallery"
        v.single_image_adjust_panel = None
        v.current_file_path = P["b.CR3"]
        v._adjust_last_render = ("old", {})
        v._pending_browse_bake_path = P["b.CR3"]

        def run(paths):
            ok = v._paste_edit_settings_to_paths(paths)
            t = time.time()
            while v._batch_paste is not None and time.time() - t < 20:
                app.processEvents()
                time.sleep(0.005)
            return ok

        v._selected = [P["src.CR3"], P["a.CR3"]]
        v._gallery_selected_canonical_paths = lambda: v._selected
        v._gallery_copy_edit_settings()
        check("copying from two selected photos is refused", ap._edit_settings_clipboard() is None)
        v._selected = [P["src.CR3"]]
        v._gallery_copy_edit_settings()
        clip = ap._edit_settings_clipboard()
        check("one photo's edits are copied", clip and clip["Exposure2012"] == 1.25)
        check("crop is not copied by default", "CropLeft" not in clip)

        before_a = ra.load_adjustments_for_file(P["a.CR3"])
        run([P["a.CR3"], P["b.CR3"], P["c.jpg"]])
        a = ra.load_adjustments_for_file(P["a.CR3"])
        check("exposure and vibrance arrive", (a["Exposure2012"], a["Vibrance"]) == (1.25, 20.0))
        check("an untouched slider in the source resets the target", a["Contrast2012"] == 0.0)
        check("a straight source curve straightens the target", not a.get(TONE_CURVE_SERIAL_KEY))
        check("masks survive byte for byte",
              (a.get(MASK_LAYERS_KEY), a.get(MASK_KEY)) == ("SERIAL-ABC", "PAINT"))
        check("crop survives", abs(a["CropRight"] - 0.1) < 1e-6 and a["CropLeft"] == 0)
        check("rating survives", ra.parse_xmp_rating(ax) == 4)
        check("another program's field survives", 'LensBlurAmount="33"' in open(ax).read())
        check("as-shot source leaves the target at its own as-shot",
              "Temperature" not in ra.parse_xmp_adjustments(ax) and a["Temperature"] == 3200.0)
        for n in ("b.CR3", "c.jpg"):
            check(f"{n} was written", ra.load_adjustments_for_file(P[n])["Exposure2012"] == 1.25)
        check("every write is marked as ours", len(marked) == 3, marked)
        check("tiles refresh once, for all three", [len(t) for t in tiles] == [3])
        check("the editor's photo is re-read, its old render dropped",
              synced == [True] and v._adjust_last_render is None and v._pending_browse_bake_path is None)
        check("the result is reported", "3 photo(s)" in msgs[-1], msgs[-1])
        check("each photo has an undo step", set(v._undo_stack) == {P["a.CR3"], P["b.CR3"], P["c.jpg"]})

        # -- pasting again changes nothing --------------------------------
        marked.clear()
        first_paste = v._last_gallery_paste
        run([P["a.CR3"], P["b.CR3"]])
        check("a repeat paste writes nothing", not marked and "already matched" in msgs[-1], msgs[-1])
        check("and does not replace what undo refers to", v._last_gallery_paste is first_paste)

        # -- undo, sparing newer work -------------------------------------
        cx = ra.load_adjustments_for_file(P["c.jpg"]); cx["Exposure2012"] = -2.0
        time.sleep(0.01)
        ra.write_xmp_adjustments_for_file(P["c.jpg"], cx)
        check("undo handles the paste", v._undo_gallery_paste())
        check("undo restores the first photo exactly",
              R._adjustments_match(ra.load_adjustments_for_file(P["a.CR3"]), before_a))
        check("undo removes a sidecar the paste created",
              not os.path.exists(ra.resolve_xmp_path(P["b.CR3"])))
        check("undo leaves a photo edited since",
              ra.load_adjustments_for_file(P["c.jpg"])["Exposure2012"] == -2.0)
        check("undo is offered once", v._undo_gallery_paste() is False)

        # -- custom WB does travel, and only chosen groups do --------------
        custom = {**src, "Temperature": 4300.0}
        ap.set_edit_settings_clipboard(custom, ("white_balance", es.GEOMETRY_GROUP))
        run([P["b.CR3"]])
        b = ra.load_adjustments_for_file(P["b.CR3"])
        check("a custom white balance is copied", b["Temperature"] == 4300.0)
        check("chosen crop is copied", abs(b["CropLeft"] - 0.2) < 1e-6)
        check("unchosen exposure is not", b["Exposure2012"] == 0.0)

        # -- edited while the batch was reading ----------------------------
        from rawviewer_ui.batch_paste import load_and_merge
        ap.set_edit_settings_clipboard(src, ("light",))
        clip = ap._edit_settings_clipboard()
        old, new, sig = load_and_merge(P["same.CR3"], clip)
        ra.write_xmp_adjustments_for_file(P["same.CR3"], {**old, "Vibrance": 55.0})
        v._batch_paste = {"gen": 99, "clip": clip, "total": 1, "seen": 0, "skipped": 0,
                          "failed": 0, "written": []}
        v._on_batch_paste_loaded(99, P["same.CR3"], old, new, sig)
        s = ra.load_adjustments_for_file(P["same.CR3"])
        check("an edit made meanwhile is kept", (s["Vibrance"], s["Exposure2012"]) == (55.0, 1.25))
        v._batch_paste = None

        # -- panel paste uses the same rules -------------------------------
        ap.set_edit_settings_clipboard(src, es.DEFAULT_GROUPS)
        panel.set_adjustments({ra.AS_SHOT_TEMP_KEY: 3200.0, "Temperature": 9000.0, "CropRight": 0.1})
        panel._on_paste_settings_clicked()
        got = panel.get_adjustments()
        check("editor paste: as-shot stays relative to this photo",
              abs(got["Temperature"] - 3200.0) < 60, got["Temperature"])
        check("editor paste: this photo's crop stays", abs(got["CropRight"] - 0.1) < 1e-6)

    # -- one entry per photo ----------------------------------------------
    is_raw = lambda p: p.lower().endswith((".cr3", ".dng"))
    side = lambda p: os.path.splitext(p)[0] + ".xmp" if is_raw(p) else p + ".xmp"
    got = es.drop_companion_duplicates(["/x/1.CR3", "/x/1.JPG", "/x/1.dng", "/x/2.JPG"], is_raw, side)
    check("RAW+JPEG pairs and shared sidecars count once", got == ["/x/1.CR3", "/x/2.JPG"], got)

    # -- dialog -------------------------------------------------------------
    dlg = CopySettingsDialog(modified=("light",))
    check("dialog starts without crop", es.GEOMETRY_GROUP not in dlg.selected_groups())
    dlg.quick_buttons["Modified"].click()
    check("Modified ticks only changed groups", dlg.selected_groups() == ("light",))
    dlg.quick_buttons["None"].click()
    check("nothing chosen cannot be copied", not dlg.ok_button.isEnabled())
    dlg.quick_buttons["All"].click()
    check("All ticks everything", dlg.selected_groups() == es.ALL_GROUPS)
    check("modified groups are found",
          es.modified_groups({**ra.DEFAULT_ADJUSTMENTS, ra.AS_SHOT_TEMP_KEY: 5500.0, "Dehaze": 5.0}) == ("effects",))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
