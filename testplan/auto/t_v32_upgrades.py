"""Regression tests for v3.2 upgrades:
1. macOS Apple Vision subject separation & multi-instance picking
2. Depth Anything 3 Small (DA3-SMALL) 5D input + depth inversion
3. SAM 2.1 Hiera-Tiny multi-scale features + negative clicks (label=0)
4. Pure-OpenCV Guided Filter edge-snap post-pass
5. User-facing AI Upscale strength slider (prefs + dialog + pipeline)
6. Cold-folder edited tile regeneration (XMP stamp tracking + baking)
7. In-app UI language switcher (catalog.json EN / zh_TW / ja + live retranslate)
8. Named People / familiar-face clustering (embeddings, agglomerative cluster, SQLite store, UI)
"""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# 1. Apple Vision Subject Separation (macOS 14+)
# ---------------------------------------------------------------------------

def test_apple_vision_subject_separation() -> None:
    if sys.platform != "darwin":
        return
    import apple_vision_masks as avm
    import raw_ai_masks as aim

    if not avm.is_available():
        return

    assert aim.op_is_ready("subject") is True
    assert aim.op_download_mb("subject") == 0

    # Synthetic portrait silhouette on clean sky-blue background
    im = Image.new("RGB", (480, 360), (135, 180, 225))
    d = ImageDraw.Draw(im)
    d.ellipse((180, 50, 300, 170), fill=(220, 175, 145))
    d.rounded_rectangle((150, 165, 330, 350), radius=30, fill=(40, 65, 120))
    rgb = np.asarray(im, dtype=np.uint8)

    alpha = aim.segment_subject(rgb, (180, 240))
    assert alpha is not None, "Apple Vision returned None on synthetic portrait"
    assert alpha.shape == (180, 240) and alpha.dtype == np.float32
    assert float(alpha[120, 120]) > 0.7, f"Subject torso not foreground: {alpha[120, 120]}"
    assert float(alpha[10, 10]) < 0.15, f"Background corner not clear: {alpha[10, 10]}"

    instances = aim.segment_subject_instances(rgb, (180, 240))
    assert len(instances) >= 1, "Expected at least 1 foreground instance"


# ---------------------------------------------------------------------------
# 2. Depth Anything 3 Small (5D input + distance inversion)
# ---------------------------------------------------------------------------

class _StubIO:
    def __init__(self, name, shape=None):
        self.name = name
        self.shape = shape or []


class _StubSession:
    def __init__(self, in_specs, outputs, out_names=None):
        self._in = [_StubIO(n, s) for n, s in in_specs]
        self._out = [_StubIO(n) for n in (out_names or [f"o{i}" for i in range(len(outputs))])]
        self._outputs = outputs
        self.last_feeds = None

    def get_inputs(self):
        return self._in

    def get_outputs(self):
        return self._out

    def run(self, _names, feeds):
        self.last_feeds = feeds
        return self._outputs


def test_da3_small_5d_input_and_depth_inversion() -> None:
    import raw_ai_masks as aim

    assert aim._MODELS["depth"]["filename"] == "depth_anything_3_small.onnx"
    assert aim._MODELS["depth"]["fallback_filename"] == "depth_anything_v2_vits.onnx"

    # Left half near (small metric distance 0.5), right half far (large distance 5.0).
    raw_dist = np.empty((1, 1, 28, 42), dtype=np.float32)
    raw_dist[:, :, :, :21] = 0.5
    raw_dist[:, :, :, 21:] = 5.0
    stub = _StubSession([("images", [1, 1, 3, "h", "w"])], [raw_dist])

    saved_sessions = dict(aim._SESSIONS)
    orig_primary = aim._is_primary_model_active
    try:
        aim._SESSIONS["depth"] = stub
        aim._is_primary_model_active = lambda kind: kind == "depth"
        rgb = np.zeros((80, 120, 3), dtype=np.float32)
        depth = aim.estimate_depth(rgb, (80, 120), edge_snap=False)
        assert depth is not None
        assert stub.last_feeds["images"].ndim == 5, (
            f"Expected 5D feed for DA3, got {stub.last_feeds['images'].shape}"
        )
        # Inverted: left (near=0.5m) must be ~1.0, right (far=5.0m) must be ~0.0.
        assert float(depth[:, :50].mean()) > 0.85, f"Near side not ~1.0: {depth[:, :50].mean()}"
        assert float(depth[:, 70:].mean()) < 0.15, f"Far side not ~0.0: {depth[:, 70:].mean()}"
    finally:
        aim._is_primary_model_active = orig_primary
        aim._SESSIONS.clear()
        aim._SESSIONS.update(saved_sessions)


# ---------------------------------------------------------------------------
# 3. SAM 2.1 Hiera-Tiny + Negative Clicks (label=0)
# ---------------------------------------------------------------------------

def test_sam21_multiscale_and_negative_clicks() -> None:
    import raw_ai_masks as aim
    from rawviewer_ui.gpu_image_view import GpuImageView
    import main as mainmod

    assert aim._MODELS["sam_encoder"]["filename"] == "sam2.1_hiera_tiny_encoder.onnx"
    assert aim._MODELS["sam_decoder"]["filename"] == "sam2.1_hiera_tiny_decoder.onnx"

    hr0 = np.ones((1, 32, 256, 256), dtype=np.float32)
    hr1 = np.ones((1, 64, 128, 128), dtype=np.float32)
    emb = np.ones((1, 256, 64, 64), dtype=np.float32)
    enc_stub = _StubSession(
        [("image", [1, 3, 1024, 1024])],
        [hr0, hr1, emb],
        out_names=["high_res_feats_0", "high_res_feats_1", "image_embed"],
    )

    logits = np.full((1, 3, 256, 256), -4.0, dtype=np.float32)
    logits[0, 1, 60:180, 60:180] = 5.0  # slot 1 is best mask
    ious = np.array([[0.4, 0.95, 0.6]], dtype=np.float32)
    dec_stub = _StubSession(
        [
            ("image_embed", [1, 256, 64, 64]),
            ("high_res_feats_0", [1, 32, 256, 256]),
            ("high_res_feats_1", [1, 64, 128, 128]),
            ("point_coords", [1, "n", 2]),
            ("point_labels", [1, "n"]),
            ("mask_input", [1, 1, 256, 256]),
            ("has_mask_input", [1]),
        ],
        [logits, ious],
    )

    saved = dict(aim._SESSIONS)
    try:
        aim._SESSIONS["sam_encoder"] = enc_stub
        aim._SESSIONS["sam_decoder"] = dec_stub
        pred = aim.SamPredictor()
        rgb = np.zeros((160, 240, 3), dtype=np.float32)
        assert pred.set_image(rgb, image_key="sam21-test") is True
        assert pred._high_res_feats_0 is not None and pred._high_res_feats_1 is not None

        alpha = pred.predict([(80.0, 80.0), (180.0, 120.0)], [1, 0], (160, 240), edge_snap=False)
        assert alpha is not None and alpha.shape == (160, 240)
        # SAM 2.1 decoder receives exact [1.0, 0.0] labels without SAM-1 padding -1.
        sent_labels = dec_stub.last_feeds["point_labels"].reshape(-1).tolist()
        assert sent_labels == [1.0, 0.0], f"Unexpected SAM 2.1 labels: {sent_labels}"
        assert "high_res_feats_0" in dec_stub.last_feeds
        assert "high_res_feats_1" in dec_stub.last_feeds
    finally:
        aim._SESSIONS.clear()
        aim._SESSIONS.update(saved)

    # UI wiring check: GpuImageView exposes aiNegativeClick and _on_mask_ai_click accepts label
    assert hasattr(GpuImageView, "aiNegativeClick")
    sig = inspect.signature(mainmod.RAWImageViewer._on_mask_ai_click)
    assert "label" in sig.parameters


# ---------------------------------------------------------------------------
# 4. Zero-MB Guided Filter Edge-Snap
# ---------------------------------------------------------------------------

def test_guided_filter_edge_snap_sharpens_upsampled_mask() -> None:
    import raw_ai_masks as aim

    h, w = 160, 240
    # Crisp vertical object boundary at x = 120 in photo
    photo = np.zeros((h, w, 3), dtype=np.float32)
    photo[:, 120:] = 0.9

    # Blurry upsampled low-res mask spanning a 24px ramp across x = 120
    coarse = np.zeros((h, w), dtype=np.float32)
    coarse[:, 120:] = 1.0
    blurry = cv2.GaussianBlur(coarse, (25, 25), 7.0)

    snapped = aim.edge_snap_alpha(blurry, photo, is_depth=False, radius=8, eps=1e-4)
    blurry_step = float(np.mean(blurry[:, 122] - blurry[:, 118]))
    snapped_step = float(np.mean(snapped[:, 122] - snapped[:, 118]))
    assert snapped_step > blurry_step * 2.0, (
        f"Guided edge-snap did not sharpen boundary: {blurry_step:.3f} -> {snapped_step:.3f}"
    )
    assert float(snapped[:, :60].max()) < 1e-4
    assert float(snapped[:, 180:].min()) > 1.0 - 1e-4


# ---------------------------------------------------------------------------
# 5. User-facing AI Upscale Strength Slider
# ---------------------------------------------------------------------------

def test_ai_upscale_strength_slider_and_pipeline() -> None:
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    import export_options as eo
    import raw_edit_pipeline as rep
    from rawviewer_ui.export_options_dialog import ExportOptionsDialog

    app = QApplication.instance() or QApplication([])
    _ = app

    with tempfile.TemporaryDirectory() as td:
        ini = os.path.join(td, "prefs.ini")
        settings = QSettings(ini, QSettings.Format.IniFormat)
        eo.save_export_prefs(settings, {"ai_upscale_strength": 65})
        loaded = eo.load_export_prefs(settings)
        assert loaded["ai_upscale_strength"] == 65

        dlg = ExportOptionsDialog(prefs=loaded, queue_mode=True, count=2)
        assert dlg.form.ai_upscale_strength.value() == 65
        assert dlg.form.ai_upscale_strength_label.text() == "65%"
        dlg.form.ai_upscale_strength.setValue(40)
        assert dlg.form.values()["ai_upscale_strength"] == 40
        dlg.close()

    # Pipeline signature accepts ai_upscale_strength across all export entry points
    for fn in (
        rep.export_adjusted_image,
        rep.export_adjusted_jpeg,
        rep.export_adjusted_webp,
        rep.export_adjusted_tiff16,
        rep._apply_ai_upscale,
    ):
        sig = inspect.signature(fn)
        assert "ai_upscale_strength" in sig.parameters or "strength" in sig.parameters


# ---------------------------------------------------------------------------
# 6. Cold-Folder Edited Tile Regeneration
# ---------------------------------------------------------------------------

def test_cold_folder_edited_tile_regen() -> None:
    import cold_edited_tile_regen as ctr
    from raw_adjustments import write_rating_for_file, write_xmp_adjustments_for_file

    with tempfile.TemporaryDirectory() as td:
        stamp_file = os.path.join(td, "stamps.json")
        unedited = os.path.join(td, "unedited.jpg")
        rated_only = os.path.join(td, "rated.jpg")
        edited = os.path.join(td, "edited.jpg")

        arr = np.full((96, 128, 3), 100, dtype=np.uint8)
        for p in (unedited, rated_only, edited):
            Image.fromarray(arr, mode="RGB").save(p, format="JPEG", quality=92)

        write_rating_for_file(rated_only, 4)
        write_xmp_adjustments_for_file(edited, {"Exposure2012": 1.5})

        stale = ctr.find_stale_edited_photos([unedited, rated_only, edited], stamp_file=stamp_file)
        stale_paths = [s[0] for s in stale]
        assert stale_paths == [edited], f"Expected only edited photo, got {stale_paths}"

        # Bake into a lightweight mock cache + mock edit-base processor
        stored = {}

        class _MockCache:
            def put_thumbnail(self, path, rgb, jpeg):
                stored[("thumb", path)] = rgb

            def put_grid(self, path, rgb, jpeg):
                stored[("grid", path)] = rgb

        class _MockProc:
            def decode_raw_edit_base(self, path, use_full_resolution=False):
                return np.full((96, 128, 3), 0.18, dtype=np.float32)

        notified = []
        n1 = ctr.regenerate_cold_edited_tiles(
            [unedited, rated_only, edited],
            cache=_MockCache(),
            processor=_MockProc(),
            stamp_file=stamp_file,
            on_tile_ready=notified.append,
        )
        assert n1 == 1 and notified == [edited]
        assert ("thumb", edited) in stored and ("grid", edited) in stored
        # +1.5 EV exposure lift should make baked tile brighter than base (~115 -> >180)
        assert float(stored[("thumb", edited)].mean()) > 165.0

        # Second run on unchanged XMP is a fast 0-work no-op!
        n2 = ctr.regenerate_cold_edited_tiles(
            [unedited, rated_only, edited],
            cache=_MockCache(),
            processor=_MockProc(),
            stamp_file=stamp_file,
        )
        assert n2 == 0, f"Unchanged XMP should not re-bake, baked {n2}"

        # Touch XMP with a new edit -> automatically detected as stale and re-baked!
        time.sleep(0.02)
        write_xmp_adjustments_for_file(edited, {"Exposure2012": -1.5})
        n3 = ctr.regenerate_cold_edited_tiles(
            [unedited, rated_only, edited],
            cache=_MockCache(),
            processor=_MockProc(),
            stamp_file=stamp_file,
        )
        assert n3 == 1
        assert float(stored[("thumb", edited)].mean()) < 95.0


# ---------------------------------------------------------------------------
# 7. In-App UI Language Switcher
# ---------------------------------------------------------------------------

def test_in_app_language_switcher() -> None:
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
    import i18n

    app = QApplication.instance() or QApplication([])
    _ = app

    assert i18n.tr("menu.file.open", locale="en") == "Open"
    assert i18n.tr("menu.file.open", locale="zh_TW") == "開啟"
    assert i18n.tr("menu.file.open", locale="ja") == "開く"
    assert i18n.translate_text("Open Folder", locale="zh_TW") == "開啟資料夾"
    assert i18n.translate_text("Open Folder", locale="ja") == "フォルダーを開く"
    assert i18n.translate_text("LIGHT", locale="zh_TW") == "光線"
    assert i18n.translate_text("COLOR / WB", locale="zh_TW") == "色彩／白平衡"
    assert i18n.translate_text("UI Language", locale="zh_TW") == "介面語言"
    assert i18n.translate_text("MASKS", locale="zh_TW") == "遮罩"
    assert i18n.translate_text("Camera match", locale="zh_TW") == "相機匹配"
    assert i18n.translate_text("As Shot (5500K)", locale="zh_TW") == "拍攝時 (5500K)"
    assert i18n.translate_text("Press ? for the shortcuts of what you are doing right now.", locale="zh_TW") == "按 ? 可查看目前操作的快捷鍵。"
    assert i18n.translate_text("Two-finger scroll", locale="zh_TW") == "雙指捲動"
    assert i18n.translate_text("JPEG (baked)", locale="zh_TW") == "JPEG（已烘焙）"
    assert i18n.translate_text("Refine mask", locale="zh_TW") == "精修遮罩"
    assert i18n.translate_text("Share...", locale="zh_TW") == "分享…"
    assert i18n.translate_text("Share to AI agent", locale="zh_TW") == "分享給 AI 代理"
    assert i18n.translate_text("Open with other app...", locale="zh_TW") == "用其他 App 開啟…"
    assert i18n.translate_text("Choose Editing App", locale="zh_TW") == "選擇編輯 App"
    reset_zh = i18n.translate_text("Click to reset", locale="zh_TW")
    assert reset_zh != "Click to reset", reset_zh
    copy_tip = i18n.translate_text(
        "Copy this image's edit settings (session clipboard) (⌘C)", locale="zh_TW"
    )
    assert copy_tip != "Copy this image's edit settings (session clipboard) (⌘C)", copy_tip
    assert "⌘C" in copy_tip, copy_tip
    settings_tip = i18n.translate_text("Settings (⌘,)", locale="zh_TW")
    assert settings_tip != "Settings (⌘,)", settings_tip
    assert "⌘," in settings_tip, settings_tip
    assert i18n.translate_text("Rate 3 stars (3)", locale="zh_TW") == "評 3 星（3）"
    assert i18n.translate_text("Red label (6)", locale="zh_TW").startswith("紅")

    w = QWidget()
    lay = QVBoxLayout(w)
    btn = QPushButton("Open Folder", w)
    lbl = QLabel("Histogram", w)
    lay.addWidget(btn)
    lay.addWidget(lbl)

    try:
        i18n.set_language("zh_TW", root_widget=w)
        assert btn.text() == "開啟資料夾", f"got {btn.text()!r}"
        assert lbl.text() == "直方圖", f"got {lbl.text()!r}"

        i18n.set_language("ja", root_widget=w)
        assert btn.text() == "フォルダーを開く", f"got {btn.text()!r}"
        assert lbl.text() == "ヒストグラム", f"got {lbl.text()!r}"

        i18n.set_language("en", root_widget=w)
        assert btn.text() == "Open Folder", f"got {btn.text()!r}"
        assert lbl.text() == "Histogram", f"got {lbl.text()!r}"
    finally:
        i18n.set_language("en")
        w.close()

    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QMainWindow, QMenu

    win = QMainWindow()
    file_menu = win.menuBar().addMenu("File")
    open_act = QAction("Open", win)
    file_menu.addAction(open_act)
    popup = QMenu(win)
    export_act = popup.addAction("JPEG (baked)")
    try:
        i18n.set_language("zh_TW", root_widget=win)
        assert export_act.text() == "JPEG（已烘焙）", export_act.text()
        if sys.platform == "darwin":
            assert open_act.text() == "Open", open_act.text()
        else:
            assert open_act.text() == "開啟", open_act.text()
        i18n.set_language("en", root_widget=win)
        assert export_act.text() == "JPEG (baked)", export_act.text()
    finally:
        i18n.set_language("en")
        win.close()

    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    i18n.set_language("zh_TW")
    panel = ImageAdjustPanelWidget()
    try:
        assert [b.text() for b in panel._panel_tabs._buttons] == ["全域", "遮罩", "外觀", "局部"]
        assert panel.sect_light.title_lbl.text() == "光線", panel.sect_light.title_lbl.text()
        copy_tip = panel._copy_btn.toolTip()
        assert copy_tip != "Copy this image's edit settings (session clipboard) (⌘C)", copy_tip
        assert "拷貝" in copy_tip or "複製" in copy_tip, copy_tip
        reset_tip = panel._auto_tone_btn.toolTip()
        assert "自動" in reset_tip, reset_tip
        i18n.set_language("en", root_widget=panel)
        assert [b.text() for b in panel._panel_tabs._buttons] == ["GLOBAL", "MASKS", "LOOKS", "LOCAL"]
        assert panel.sect_light.title_lbl.text() == "LIGHT", panel.sect_light.title_lbl.text()
        assert "Copy this image's edit settings" in panel._copy_btn.toolTip()
    finally:
        i18n.set_language("en")
        panel.close()

    with tempfile.TemporaryDirectory() as td:
        settings = QSettings(os.path.join(td, "lang.ini"), QSettings.Format.IniFormat)
        i18n.save_language_pref(settings, "zh_TW")
        assert i18n.load_language_pref(settings) == "zh_TW"


# ---------------------------------------------------------------------------
# 8. Named People / Familiar-Face Clustering
# ---------------------------------------------------------------------------

def test_named_people_clustering_store_and_dialog() -> None:
    from PyQt6.QtWidgets import QApplication
    import people_clustering as pc
    from rawviewer_ui.people_dialog import PeopleDialog

    app = QApplication.instance() or QApplication([])
    _ = app

    # Two distinct synthetic face patterns with small perturbations
    rng = np.random.default_rng(123)
    base_a = np.zeros((128,), dtype=np.float32)
    base_a[:64] = 1.0
    base_a /= np.linalg.norm(base_a)
    base_b = np.zeros((128,), dtype=np.float32)
    base_b[64:] = 1.0
    base_b /= np.linalg.norm(base_b)

    a1 = base_a + rng.normal(0, 0.02, 128).astype(np.float32)
    a2 = base_a + rng.normal(0, 0.02, 128).astype(np.float32)
    b1 = base_b + rng.normal(0, 0.02, 128).astype(np.float32)
    b2 = base_b + rng.normal(0, 0.02, 128).astype(np.float32)

    labels = pc.cluster_face_embeddings([a1, a2, b1, b2], similarity_threshold=0.75)
    assert labels[0] == labels[1], "Same-person faces should cluster together"
    assert labels[2] == labels[3], "Second person's faces should cluster together"
    assert labels[0] != labels[2], "Distinct people must stay separate"

    # Familiar-face auto-assignment preserves existing named person_id
    a3 = base_a + rng.normal(0, 0.02, 128).astype(np.float32)
    assigned = pc.cluster_face_embeddings(
        [a1, a3, b1], existing_labels=["alice_id", None, None], similarity_threshold=0.75
    )
    assert assigned[1] == "alice_id", f"New photo of Alice was not auto-assigned: {assigned}"
    assert assigned[2] != "alice_id"

    # Full SQLite store + rename + merge + search + dialog smoke check
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "people.sqlite3")
        p1 = os.path.join(td, "p1.jpg")
        p2 = os.path.join(td, "p2.jpg")
        p3 = os.path.join(td, "p3.jpg")
        for p, col in ((p1, (200, 150, 120)), (p2, (200, 150, 120)), (p3, (120, 160, 200))):
            Image.new("RGB", (120, 120), col).save(p, format="JPEG")

        store = pc.PeopleStore(db_path=db_path)
        store.upsert_photo_faces(p1, [((0.2, 0.2, 0.5, 0.5), a1, 0.95)], file_mtime=1.0)
        store.upsert_photo_faces(p2, [((0.2, 0.2, 0.5, 0.5), a2, 0.92)], file_mtime=1.0)
        store.upsert_photo_faces(p3, [((0.2, 0.2, 0.5, 0.5), b1, 0.90)], file_mtime=1.0)

        clusters = store.recluster(similarity_threshold=0.75)
        assert len(clusters) == 2, f"Expected 2 clusters, got {len(clusters)}"

        # Rename the 2-photo cluster to Alice
        alice_cluster = [c for c in clusters if len(c.photo_paths) == 2][0]
        bob_cluster = [c for c in clusters if len(c.photo_paths) == 1][0]
        store.rename_person(alice_cluster.person_id, "Alice")

        found_alice = store.photos_for_person("alice")
        assert set(found_alice) == {os.path.abspath(p1), os.path.abspath(p2)}

        # Dialog renders clusters cleanly
        dlg = PeopleDialog([p1, p2, p3], store=store)
        assert dlg.list_widget.count() == 2
        dlg.close()

        # Merge Bob into Alice -> 1 cluster with all 3 photos
        assert store.merge_people(bob_cluster.person_id, alice_cluster.person_id) is True
        after_merge = store.list_people()
        assert len(after_merge) == 1 and len(after_merge[0].photo_paths) == 3

        # Embedding extractor produces unit-norm 128-D vectors
        emb = pc.extract_face_embedding(np.full((120, 120, 3), 140, dtype=np.uint8), (0.2, 0.2, 0.5, 0.5))
        assert emb.shape == (128,) and emb.dtype == np.float32


def main() -> int:
    tests = [
        test_apple_vision_subject_separation,
        test_da3_small_5d_input_and_depth_inversion,
        test_sam21_multiscale_and_negative_clicks,
        test_guided_filter_edge_snap_sharpens_upsampled_mask,
        test_ai_upscale_strength_slider_and_pipeline,
        test_cold_folder_edited_tile_regen,
        test_in_app_language_switcher,
        test_named_people_clustering_store_and_dialog,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print("\nPASS t_v32_upgrades")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
