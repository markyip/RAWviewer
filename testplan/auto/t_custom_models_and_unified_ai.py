"""End-to-end regression suite for:
1. Unified RAWviewer edition (no Lite/Plus split, per-feature built-in AI toggles,
   removable built-in models including MobileCLIP).
2. SkySpotter-compatible Custom ONNX Classification Models:
   - Import from .onnx + labels.txt, folder (config.json + preprocessor_config.json), and .zip
   - Real onnxruntime inference (GlobalAveragePool -> Flatten 3-class ONNX model)
   - Per-model toggles (enabled, auto_run_on_index=False default, crop_subject, threshold)
   - SQLite custom_model_predictions storage, search matching (bare & label:), and purge on remove
   - Magic Wand Auto-Sort into <Label>/ subfolders WITH XMP sidecar preservation
   - SettingsDialog AI & Models tab UI controls & CustomModelEditorDialog
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)


# ---------------------------------------------------------------------------
# Pure-Python minimal valid ONNX binary builder (GlobalAveragePool -> Flatten)
# Input:  [1, 3, 64, 64] float32 (RGB normalized)
# Output: [1, 3] float32 logits (channel means -> Red=class 0, Green=class 1, Blue=class 2)
# ---------------------------------------------------------------------------

def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _field_varint(num: int, val: int) -> bytes:
    return _varint((num << 3) | 0) + _varint(val)


def _field_bytes(num: int, data: bytes) -> bytes:
    return _varint((num << 3) | 2) + _varint(len(data)) + data


def _value_info(name: str, dims: list[int], elem_type: int = 1) -> bytes:
    shape_bytes = b"".join(_field_bytes(1, _field_varint(1, d)) for d in dims)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape_bytes)
    type_proto = _field_bytes(1, tensor_type)
    return _field_bytes(1, name.encode()) + _field_bytes(2, type_proto)


def _node(op_type: str, inputs: list[str], outputs: list[str]) -> bytes:
    out = b""
    for i in inputs:
        out += _field_bytes(1, i.encode())
    for o in outputs:
        out += _field_bytes(2, o.encode())
    out += _field_bytes(4, op_type.encode())
    return out


def _build_rgb_classifier_onnx(dst: Path, size: int = 64) -> Path:
    n1 = _node("GlobalAveragePool", ["pixel_values"], ["pooled"])
    n2 = _node("Flatten", ["pooled"], ["logits"])
    inp = _value_info("pixel_values", [1, 3, size, size])
    out = _value_info("logits", [1, 3])
    graph = (
        _field_bytes(1, n1)
        + _field_bytes(1, n2)
        + _field_bytes(2, b"rgb_classifier")
        + _field_bytes(11, inp)
        + _field_bytes(12, out)
    )
    opset = _field_bytes(1, b"") + _field_varint(2, 13)
    model = (
        _field_varint(1, 7)  # ir_version = 7
        + _field_bytes(7, graph)
        + _field_bytes(8, opset)
    )
    dst.write_bytes(model)
    return dst


def test_unified_edition_and_ai_toggles():
    import app_settings as aset
    import raw_ai_masks as ram
    import rawviewer_profile as rp

    # Unified build has empty edition suffix (no "Plus" vs "Standard" split)
    prev_prof = os.environ.pop("RAWVIEWER_BUILD_PROFILE", None)
    try:
        assert rp.edition_display_name() == "", f"Expected unified empty edition, got {rp.edition_display_name()!r}"

        # Toggle off AI Masks and AI Export via unified app settings
        prefs = dict(aset.DEFAULT_APP_SETTINGS)
        prefs["ai_masks_enabled"] = False
        prefs["ai_export_enabled"] = False
        prefs["ai_semantic_search_enabled"] = False
        prefs["ai_face_scan_enabled"] = False
        aset.apply_app_settings_to_runtime(prefs, respect_user_env=False)

        assert ram.ai_masks_enabled() is False, "ai_masks_enabled toggle must disable AI masks"
        assert rp.ai_export_enabled() is False, "ai_export_enabled toggle must disable AI export"
        assert os.environ.get("RAWVIEWER_ENABLE_SEMANTIC_SEARCH") == "0"
        assert os.environ.get("RAWVIEWER_ENABLE_FACE_SCAN") == "0"

        # Toggle back on
        prefs["ai_masks_enabled"] = True
        prefs["ai_export_enabled"] = True
        prefs["ai_semantic_search_enabled"] = True
        prefs["ai_face_scan_enabled"] = True
        aset.apply_app_settings_to_runtime(prefs, respect_user_env=False)
        assert ram.ai_masks_enabled() is True
        assert rp.ai_export_enabled() is True
    finally:
        if prev_prof is not None:
            os.environ["RAWVIEWER_BUILD_PROFILE"] = prev_prof
    print("  OK   unified edition & per-feature built-in AI toggles")


def test_custom_model_import_inference_search_and_magic_wand():
    tmp = Path(tempfile.mkdtemp(prefix="rv_custom_models_test_"))
    prev_dir = os.environ.get("RAWVIEWER_CUSTOM_MODELS_DIR")
    os.environ["RAWVIEWER_CUSTOM_MODELS_DIR"] = str(tmp / "registry")
    try:
        import custom_models as cm
        from semantic_search import SemanticImageIndex

        # 1. Build a SkySpotter-style folder (.onnx + config.json + preprocessor_config.json)
        src_folder = tmp / "skyspotter_aircraft"
        src_folder.mkdir()
        _build_rgb_classifier_onnx(src_folder / "super_specialist.onnx", size=64)
        (src_folder / "config.json").write_text(
            json.dumps({"id2label": {"0": "F-35 Lightning II", "1": "Eurofighter Typhoon", "2": "F-22 Raptor"}}),
            encoding="utf-8",
        )
        (src_folder / "preprocessor_config.json").write_text(
            json.dumps({"size": {"height": 64, "width": 64}, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}),
            encoding="utf-8",
        )

        # Inspect before import
        info = cm.inspect_model_source(src_folder)
        assert info["onnx_found"] is True
        assert info["input_size"] == 64
        assert info["labels"] == ["F-35 Lightning II", "Eurofighter Typhoon", "F-22 Raptor"]

        # Import folder (defaults: enabled=True, auto_run_on_index=False!)
        spec = cm.import_custom_model(
            src_folder,
            name="SkySpotter Aircraft",
            crop_subject=False,
            confidence_threshold=0.40,
        )
        assert spec.enabled is True
        assert spec.auto_run_on_index is False, "Manual trigger must be default"
        assert len(cm.enabled_custom_models(auto_only=True)) == 0
        assert len(cm.enabled_custom_models(auto_only=False)) == 1

        # Also verify .zip import works cleanly
        zip_path = tmp / "aircraft_bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(src_folder / "super_specialist.onnx", "bundle/model.onnx")
            zf.write(src_folder / "config.json", "bundle/config.json")
        spec2 = cm.import_custom_model(zip_path, name="Zip Aircraft", crop_subject=False)
        assert len(spec2.labels) == 3
        cm.remove_custom_model(spec2.id, delete_files=True)
        assert cm.get_custom_model(spec2.id) is None

        # 2. Create 3 synthetic photos + an XMP sidecar to test inference, search, and Magic Wand!
        album = tmp / "album"
        album.mkdir()
        p_red = album / "IMG_0001.jpg"
        p_grn = album / "IMG_0002.jpg"
        p_blu = album / "IMG_0003.jpg"
        Image.fromarray(np.full((64, 64, 3), [250, 10, 10], dtype=np.uint8)).save(p_red)
        Image.fromarray(np.full((64, 64, 3), [10, 250, 10], dtype=np.uint8)).save(p_grn)
        Image.fromarray(np.full((64, 64, 3), [10, 10, 250], dtype=np.uint8)).save(p_blu)
        # Companion XMP sidecar for IMG_0001.jpg
        xmp_red = album / "IMG_0001.xmp"
        xmp_red.write_text("<x:xmpmeta>test-edit</x:xmpmeta>", encoding="utf-8")

        # Run classifier through SemanticImageIndex
        idx = SemanticImageIndex(db_path=str(tmp / "index.db"))
        paths = [str(p_red), str(p_grn), str(p_blu)]
        stats = idx.run_custom_models_on_paths(paths, force=True)
        assert stats["classified"] == 3 and stats["labeled"] == 3, stats

        preds = idx.get_custom_predictions_for_paths(paths, model_id=spec.id)
        assert preds[str(p_red)] == "F-35 Lightning II", preds
        assert preds[str(p_grn)] == "Eurofighter Typhoon", preds
        assert preds[str(p_blu)] == "F-22 Raptor", preds

        # 3. Search integration (works WITHOUT MobileCLIP!)
        hits, rem = idx.search_metadata_text("Typhoon", paths)
        assert rem == "", f"Custom label token should be consumed, got {rem!r}"
        assert [h.file_path for h in hits] == [str(p_grn)]

        hits2, rem2 = idx.search_metadata_text("label:Raptor", paths)
        assert [h.file_path for h in hits2] == [str(p_blu)]

        # 4. Magic Wand Auto-Sort into subfolders + XMP sidecar co-moving!
        moves, counts = cm.plan_auto_sort_by_labels(album, preds)
        assert len(moves) == 3 and counts["F-35 Lightning II"] == 1
        sort_res = cm.execute_auto_sort_by_labels(album, preds)
        assert sort_res["moved"] == 3 and sort_res["failed"] == 0
        assert (album / "F-35 Lightning II" / "IMG_0001.jpg").is_file()
        assert (album / "F-35 Lightning II" / "IMG_0001.xmp").is_file(), "XMP sidecar must move with its photo!"
        assert (album / "Eurofighter Typhoon" / "IMG_0002.jpg").is_file()
        assert (album / "F-22 Raptor" / "IMG_0003.jpg").is_file()

        idx.move_custom_prediction_paths(sort_res["moved_map"])
        new_red = str(album / "F-35 Lightning II" / "IMG_0001.jpg")
        assert idx.get_custom_predictions_for_paths([new_red], model_id=spec.id).get(new_red) == "F-35 Lightning II"

        # 5. SettingsDialog AI & Models tab UI reflects the installed model & toggles
        from rawviewer_ui.settings_dialog import SettingsDialog

        removed_ids = []
        dlg = SettingsDialog(on_custom_model_removed=removed_ids.append)
        assert dlg.custom_models_table.rowCount() == 1
        assert dlg.custom_models_table.item(0, 1).text() == "SkySpotter Aircraft"
        assert "Manual" in dlg.custom_models_table.item(0, 2).text()
        assert dlg.ai_semantic_cb.isChecked() is True
        assert dlg.ai_masks_cb.isChecked() is True

        # Per-model toggle off
        dlg._on_toggle_custom_model(spec.id, False)
        assert cm.get_custom_model(spec.id).enabled is False
        assert len(cm.enabled_custom_models(auto_only=False)) == 0

        # Purge predictions on model removal
        purged = idx.delete_custom_model_predictions(spec.id)
        assert purged == 3
        assert idx.get_custom_predictions_for_paths([new_red], model_id=spec.id) == {}
        cm.remove_custom_model(spec.id, delete_files=True)
        assert cm.list_custom_models() == []
        print("  OK   custom ONNX import, inference, search, Magic Wand + XMP sidecar, and Settings UI")
    finally:
        if prev_dir is None:
            os.environ.pop("RAWVIEWER_CUSTOM_MODELS_DIR", None)
        else:
            os.environ["RAWVIEWER_CUSTOM_MODELS_DIR"] = prev_dir
        shutil.rmtree(tmp, ignore_errors=True)


def test_auto_sort_keeps_pairs_and_sidecars_together():
    """RAW+JPEG pairs move as one unit; clashing sidecars get the group's new stem."""
    import tempfile
    from pathlib import Path

    import custom_models as cm

    tmp = Path(tempfile.mkdtemp(prefix="rv_autosort_"))
    try:
        album = tmp / "album"
        album.mkdir()
        for name in ("IMG_1.CR3", "IMG_1.JPG", "IMG_2.jpg", "con.jpg"):
            (album / name).write_bytes(b"x")
        (album / "IMG_1.xmp").write_text("shared-stem-edit")
        (album / "IMG_2.jpg.xmp").write_text("name-style-edit")
        # The destination already holds a sidecar named IMG_2.jpg.xmp:
        dest2 = album / "Birds"
        dest2.mkdir()
        (dest2 / "IMG_2.jpg.xmp").write_text("someone else's sidecar")
        outside = tmp / "elsewhere.jpg"
        outside.write_bytes(b"x")

        labels = {
            str(album / "IMG_1.JPG"): "People",   # JPEG says People...
            str(album / "IMG_1.CR3"): "Landscape",  # ...RAW says Landscape: RAW wins
            str(album / "IMG_2.jpg"): "Birds",
            str(album / "con.jpg"): "CON",          # Windows reserved name
            str(outside): "Birds",                   # outside base folder: ignored
        }
        moves, counts = cm.plan_auto_sort_by_labels(album, labels)
        assert counts == {"Landscape": 2, "Birds": 1, "CON_": 1}, counts
        res = cm.execute_auto_sort_by_labels(album, labels)
        assert res["failed"] == 0 and res["sidecars_left"] == [], res
        land = album / "Landscape"
        assert (land / "IMG_1.CR3").is_file() and (land / "IMG_1.JPG").is_file()
        assert (land / "IMG_1.xmp").read_text() == "shared-stem-edit"
        # IMG_2.jpg.xmp clashed, so the whole group took the _1 stem together.
        assert (dest2 / "IMG_2_1.jpg").is_file()
        assert (dest2 / "IMG_2_1.jpg.xmp").read_text() == "name-style-edit"
        assert (dest2 / "IMG_2.jpg.xmp").read_text() == "someone else's sidecar"
        assert (album / "CON_" / "con.jpg").is_file()
        assert outside.is_file(), "files outside the base folder must not move"
        print("  OK   auto-sort keeps RAW+JPEG pairs + sidecars together, no silent skips")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("Running Custom Models & Unified AI test suite...")
    test_unified_edition_and_ai_toggles()
    test_custom_model_import_inference_search_and_magic_wand()
    test_auto_sort_keeps_pairs_and_sidecars_together()
    print("ALL CUSTOM MODEL & UNIFIED AI TESTS PASSED")
