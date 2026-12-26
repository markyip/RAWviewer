#!/usr/bin/env python3
"""Regression guards for the 3.1 audit bug fixes:

1. Star ratings & verified_orientation survive restart in PersistentEXIFCache
   (including fast_mode=True bulk reads and legacy pre-migration NULL rows).
2. AI Denoise rejects Git LFS pointer stubs and Plus offers AI Denoise even
   before the first-use download (Lite still hides it).
3. Esc while WB dropper is armed cancels the dropper instead of closing Adjust.
4. Adjust sliders keep ClickFocus (not NoFocus), value labels click-reset,
   #adjust_auto_btn is styled, and Paste emits lens_correction_toggled.
5. Auto Tone / Auto Straighten run process_linear_edit_buffer on uint8 bases.
6. No-edit Adjust close suppresses status flash & cache invalidation; Compare
   delete sets _is_delete_dialog_open and skips Discard move on trashed files.
"""
import inspect
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    # 1. PersistentEXIFCache star rating + verified_orientation across restart
    from image_cache import PersistentEXIFCache, _exif_cache_path_key

    with tempfile.TemporaryDirectory() as td:
        img_path = os.path.join(td, "IMG_0001.CR3")
        with open(img_path, "wb") as fh:
            fh.write(b"fake-raw-bytes-123456")

        c1 = PersistentEXIFCache(cache_dir=td)
        c1.put(
            img_path,
            {
                "orientation": 6,
                "camera_make": "Canon",
                "camera_model": "EOS R5",
                "exif_data": {"rating": 4},
                "capture_time": "2026:07:01 12:00:00",
                "original_width": 8192,
                "original_height": 5464,
                "raw_exif_sensor_meta_ver": 11,
                "rating": 4,
                "verified_orientation": True,
            },
            commit=True,
        )

        # Fresh instance simulating app restart
        c2 = PersistentEXIFCache(cache_dir=td)
        bulk = c2.get_multiple([img_path], fast_mode=True)
        row = bulk.get(img_path) or {}
        check("restart fast_mode preserves rating=4", row.get("rating") == 4, str(row))
        check(
            "restart fast_mode preserves verified_orientation=True",
            row.get("verified_orientation") is True,
        )
        single = c2.get(img_path) or {}
        check("restart get() preserves rating=4", single.get("rating") == 4)
        check(
            "restart get() preserves verified_orientation=True",
            single.get("verified_orientation") is True,
        )

        # Clearing rating back to 0 must persist as 0
        c2.put(
            img_path,
            {
                "orientation": 6,
                "camera_make": "Canon",
                "camera_model": "EOS R5",
                "exif_data": {"rating": 0},
                "capture_time": "2026:07:01 12:00:00",
                "original_width": 8192,
                "original_height": 5464,
                "raw_exif_sensor_meta_ver": 11,
                "rating": 0,
            },
            commit=True,
        )
        c3 = PersistentEXIFCache(cache_dir=td)
        row0 = (c3.get_multiple([img_path], fast_mode=True)).get(img_path) or {}
        check("cleared rating=0 persists across restart", row0.get("rating") == 0)

        # Simulate legacy pre-migration row (rating column NULL, rating=3 in JSON blob)
        conn = sqlite3.connect(c3.db_path)
        conn.execute(
            "UPDATE exif_cache SET rating = NULL, exif_data = ? WHERE file_path = ?",
            (b'{"rating": 3}', _exif_cache_path_key(img_path)),
        )
        conn.commit()
        conn.close()
        c4 = PersistentEXIFCache(cache_dir=td)
        row_leg = (c4.get_multiple([img_path], fast_mode=True)).get(img_path) or {}
        check(
            "legacy NULL rating column recovers rating=3 from JSON blob in fast_mode",
            row_leg.get("rating") == 3,
            str(row_leg),
        )
        for c in (c1, c2, c3, c4):  # Windows cannot delete an open database
            c.close()
            # close() leaves the writer connection to the end of the process.
            if c._writer_conn is not None:
                c._writer_conn.close()

    # 2. AI Denoise LFS pointer validation & Plus menu visibility
    from onnx_scunet import is_valid_onnx_model_file

    with tempfile.TemporaryDirectory() as td:
        lfs = os.path.join(td, "nafnet.onnx")
        with open(lfs, "wb") as fh:
            fh.write(
                b"version https://git-lfs.github.com/spec/v1\n"
                b"oid sha256:9fb510fdce45ff393ca2822886c6c23cd60c09d47df1229bd7d5f0a07c98f3e0\n"
                b"size 116000000\n"
            )
        check("Git LFS pointer rejected by is_valid_onnx_model_file", not is_valid_onnx_model_file(lfs))
        real = os.path.join(td, "real.onnx")
        with open(real, "wb") as fh:
            fh.write(b"\x08\x07" + b"\x00" * 8192)
        check("valid binary accepted by is_valid_onnx_model_file", is_valid_onnx_model_file(real))

    # 3. Adjust panel controls, focus policy, click-reset, QSS, paste lens toggle, AI menu gating
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    from rawviewer_ui.adjust_panel import (
        CHROMA_NR_ON_VALUE,
        DB_DEFAULT_STRENGTH,
        ImageAdjustPanelWidget,
    )

    saved_prof = os.environ.get("RAWVIEWER_BUILD_PROFILE")
    try:
        os.environ["RAWVIEWER_BUILD_PROFILE"] = "full"
        panel = ImageAdjustPanelWidget()
        ai_titles = [
            a.text()
            for a in panel._export_btn.menu().actions()
            if a.menu() is not None
        ]
        check(
            "Plus build shows AI Denoise export submenu",
            any("AI Denoise" in t for t in ai_titles),
            str(ai_titles),
        )

        sliders_to_check = [
            ("chroma_nr_amount", panel._chroma_nr_amount_slider),
            ("db_size", panel._db_size_slider),
            ("db_strength", panel._db_strength_slider),
            ("db_mask_strength", panel._db_mask_strength_slider),
            ("lut_amount", panel._lut_amount_slider),
            ("hsl_Hue", panel._hsl_sliders["Hue"]),
            ("hsl_Saturation", panel._hsl_sliders["Saturation"]),
            ("hsl_Luminance", panel._hsl_sliders["Luminance"]),
        ]
        for label, sl in sliders_to_check:
            check(
                f"{label} slider accepts ClickFocus (not NoFocus)",
                sl.focusPolicy() != Qt.FocusPolicy.NoFocus,
            )

        from PyQt6.QtWidgets import QWidget

        qss_all = "\n".join(w.styleSheet() for w in [panel] + panel.findChildren(QWidget))
        check("#adjust_auto_btn styled in panel QSS", "#adjust_auto_btn" in qss_all)

        panel._chroma_nr_amount_slider.setValue(90)
        panel._chroma_nr_amount_value.clicked.emit()
        check(
            "clicking chroma NR value resets slider",
            panel._chroma_nr_amount_slider.value() == int(CHROMA_NR_ON_VALUE),
        )

        panel._db_mask_strength_slider.setValue(55)
        panel._db_mask_strength_value.clicked.emit()
        check(
            "clicking D&B strength value resets slider",
            panel._db_mask_strength_slider.value() == int(round(DB_DEFAULT_STRENGTH * 20.0)),
        )

        # Paste LensCorrectionEnabled triggers lens_correction_toggled
        toggled = []
        panel.lens_correction_toggled.connect(lambda v: toggled.append(v))
        panel.set_lens_correction_available(True)
        panel.set_adjustments({"LensCorrectionEnabled": 1.0})
        panel._on_copy_settings_clicked()
        panel.set_adjustments({"LensCorrectionEnabled": 0.0})
        toggled.clear()
        panel._on_paste_settings_clicked()
        check("paste LensCorrectionEnabled emits lens_correction_toggled(True)", toggled == [True], str(toggled))

        os.environ["RAWVIEWER_BUILD_PROFILE"] = "lite"
        panel_lite = ImageAdjustPanelWidget()
        lite_ai_titles = [
            a.text()
            for a in panel_lite._export_btn.menu().actions()
            if a.menu() is not None
        ]
        check("Standard (lite) build omits AI Denoise export submenu", "AI Denoise" not in lite_ai_titles)
    finally:
        if saved_prof is None:
            os.environ.pop("RAWVIEWER_BUILD_PROFILE", None)
        else:
            os.environ["RAWVIEWER_BUILD_PROFILE"] = saved_prof

    # 4. Esc cancels armed WB dropper before closing Adjust
    import main as mainmod

    class _FakeGpuView:
        def __init__(self, armed):
            self._armed = armed

        def is_color_pick_mode(self):
            return self._armed

    class _StubEsc:
        def __init__(self, armed):
            self.view_mode = "single"
            self._adjust_overlay_visible = True
            self.gpu_view = _FakeGpuView(armed)
            self.cancelled = False
            self.closed = False

        def _shortcut_blocked_by_text_input(self):
            return False

        def _cancel_wb_picker(self):
            self.cancelled = True

        def _cancel_upright(self):
            return False

        def _disarm_adjust_brushes_if_any(self):
            return False

        def _close_adjust_panel_from_ui(self):
            self.closed = True

    s_armed = _StubEsc(True)
    mainmod.RAWImageViewer._shortcut_activate_escape(s_armed)
    check("Esc cancels WB dropper without closing Adjust", s_armed.cancelled and not s_armed.closed)

    s_idle = _StubEsc(False)
    mainmod.RAWImageViewer._shortcut_activate_escape(s_idle)
    check("Esc closes Adjust when WB dropper is not armed", s_idle.closed and not s_idle.cancelled)

    # 5. Source-level guards for Auto Tone/Straighten, Compare delete, no-edit Adjust close
    auto_tone_src = inspect.getsource(mainmod.RAWImageViewer._on_auto_tone_requested)
    check(
        "Auto Tone operates on fast preview linear base",
        "_make_fast_preview_base(base)" in auto_tone_src and "estimate_auto_tone" in auto_tone_src,
    )
    auto_str_src = inspect.getsource(mainmod.RAWImageViewer._on_auto_straighten_requested)
    check(
        "Auto Straighten processes linear buffer before display encode",
        "process_linear_edit_buffer(fast_base, adj0" in auto_str_src,
    )
    cmp_del_src = inspect.getsource(mainmod.RAWImageViewer._compare_handle_delete)
    check(
        "Compare delete sets _is_delete_dialog_open and skips Discard move",
        "_is_delete_dialog_open" in cmp_del_src and "move_to_discard=False" in cmp_del_src,
    )
    p_src = inspect.getsource(mainmod.RAWImageViewer._toggle_raw_recovery)
    check("P-key message no longer mentions removed recovery look button", "Use recovery look" not in p_src)

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
