"""End-to-end regression suite for Face-Specific Portrait Masks & Blink Detection:
- Rotation-invariant Eye Aspect Ratio (EAR) & blink classification
- All 6 Lightroom-style portrait sub-masks (face_skin, eyes, eyebrows, lips, teeth, full_face)
  including eye/lip cutout integrity on face_skin and multi-face person selection
- Burst sharpness ranking prioritizing open eyes over blinked frames
- SQLite face_blink_status storage + has:blink / no:blink search filters
- FaceMaskPickerDialog UI and AdjustPanel Face / Portrait button signal
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

app = QApplication.instance() or QApplication(sys.argv)


def _rot_poly(pts, cx, cy, angle_deg):
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    out = []
    for x, y in pts:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * c - dy * s, cy + dx * s + dy * c))
    return out


def _make_synthetic_face(index=1, cx=0.5, cy=0.5, bw=0.36, bh=0.44, blinking=False):
    from face_analysis import FaceAnalysis, _ellipse_points

    bx = cx - bw * 0.5
    by = cy - bh * 0.5
    le_c = (cx + bw * 0.20, cy - bh * 0.08)
    re_c = (cx - bw * 0.20, cy - bh * 0.08)
    eye_rx = bw * 0.11
    eye_ry = eye_rx * (0.10 if blinking else 0.34)
    # Jawline U-contour (left temple -> chin -> right temple)
    contour = [
        (cx - bw * 0.44, cy - bh * 0.12),
        (cx - bw * 0.42, cy + bh * 0.12),
        (cx - bw * 0.28, cy + bh * 0.36),
        (cx, cy + bh * 0.46),
        (cx + bw * 0.28, cy + bh * 0.36),
        (cx + bw * 0.42, cy + bh * 0.12),
        (cx + bw * 0.44, cy - bh * 0.12),
    ]
    regions = {
        "face_contour": contour,
        "left_eye": _ellipse_points(le_c[0], le_c[1], eye_rx, eye_ry, 12),
        "right_eye": _ellipse_points(re_c[0], re_c[1], eye_rx, eye_ry, 12),
        "left_eyebrow": _ellipse_points(le_c[0], le_c[1] - bh * 0.11, eye_rx * 1.2, bh * 0.03, 10),
        "right_eyebrow": _ellipse_points(re_c[0], re_c[1] - bh * 0.11, eye_rx * 1.2, bh * 0.03, 10),
        "outer_lips": _ellipse_points(cx, cy + bh * 0.22, bw * 0.18, bh * 0.07, 14),
        "inner_lips": _ellipse_points(cx, cy + bh * 0.22, bw * 0.12, bh * 0.03, 10),
    }
    return FaceAnalysis(
        index=index,
        bbox=(bx, by, bw, bh),
        confidence=0.98,
        left_eye_ear=0.10 if blinking else 0.34,
        right_eye_ear=0.10 if blinking else 0.34,
        min_ear=0.10 if blinking else 0.34,
        is_blinking=blinking,
        eyes_sharpness=120.0,
        regions=regions,
        backend="synthetic",
    )


def test_ear_and_blink_classification():
    from face_analysis import _classify_blink, _ellipse_points, compute_eye_aspect_ratio

    open_eye = _ellipse_points(0.5, 0.5, 0.05, 0.017, 16)   # height/width = 0.34
    closed_eye = _ellipse_points(0.5, 0.5, 0.05, 0.005, 16)  # height/width = 0.10

    ear_open = compute_eye_aspect_ratio(open_eye, 1000.0, 1000.0)
    ear_closed = compute_eye_aspect_ratio(closed_eye, 1000.0, 1000.0)
    assert ear_open is not None and ear_open > 0.26, f"open EAR too low: {ear_open}"
    assert ear_closed is not None and ear_closed < 0.13, f"closed EAR too high: {ear_closed}"

    # Rotation invariance: tilting head 35 degrees must keep open/closed EAR intact
    tilted_open = _rot_poly(open_eye, 0.5, 0.5, 35.0)
    ear_tilted = compute_eye_aspect_ratio(tilted_open, 1000.0, 1000.0)
    assert abs(ear_tilted - ear_open) < 0.02, f"EAR not rotation invariant: {ear_open} vs {ear_tilted}"

    _, is_b_open = _classify_blink(ear_open, ear_open)
    _, is_b_one = _classify_blink(ear_open, ear_closed)
    _, is_b_both = _classify_blink(ear_closed, ear_closed)
    assert is_b_open is False
    assert is_b_one is True
    assert is_b_both is True
    print("  OK   rotation-invariant EAR & blink classification")


def test_all_six_portrait_masks_and_multi_face_selection():
    from face_analysis import generate_face_part_mask

    h, w = 240, 320
    rgb = np.full((h, w, 3), 160, dtype=np.uint8)
    # Bright teeth area on face 1's mouth
    rgb[int(0.59 * h) : int(0.63 * h), int(0.24 * w) : int(0.32 * w)] = [245, 242, 238]

    f1 = _make_synthetic_face(index=1, cx=0.28, cy=0.50, bw=0.28, bh=0.46, blinking=False)
    f2 = _make_synthetic_face(index=2, cx=0.72, cy=0.50, bw=0.28, bh=0.46, blinking=True)

    # Face Skin for Face 1 only: cheek covered, eye center cut out, Face 2 untouched!
    skin = generate_face_part_mask(rgb, [f1, f2], "face_skin", face_indices=[1], edge_snap=False)
    assert skin is not None and skin.shape == (h, w)
    # Cheek point on Face 1
    assert skin[int(0.55 * h), int(0.22 * w)] > 0.70, "Face 1 cheek must be covered by face_skin"
    # Left eye center on Face 1 must be cut out!
    le_x, le_y = int((0.28 + 0.28 * 0.20) * w), int((0.50 - 0.46 * 0.08) * h)
    assert skin[le_y, le_x] < 0.25, f"Eye must be cut out of face_skin, got {skin[le_y, le_x]}"
    # Face 2 center must remain unmasked when face_indices=[1]
    assert skin[int(0.50 * h), int(0.72 * w)] < 0.02, "Unselected Face 2 must remain 0"

    # Eyes mask covers eye center and leaves cheek/background empty
    eyes = generate_face_part_mask(rgb, [f1, f2], "eyes", face_indices=[1], edge_snap=False)
    assert eyes is not None and eyes[le_y, le_x] > 0.65
    assert eyes[10, 10] < 0.01

    # Eyebrows, Lips, Teeth, Full Face all generate valid non-empty masks
    for part in ("eyebrows", "lips", "teeth", "full_face"):
        m = generate_face_part_mask(rgb, [f1, f2], part, face_indices=[1, 2], edge_snap=False)
        assert m is not None and float(m.max()) > 0.3, f"{part} mask unexpectedly empty"
    print("  OK   all 6 portrait sub-masks (face_skin/eyes/eyebrows/lips/teeth/full_face) & multi-face selection")


def test_burst_ranking_penalizes_blinks():
    import burst_sharpness as bs
    import face_analysis as fa

    # Mock face_analysis.analyze_faces_and_blinks so we test ranking deterministically
    orig_fn = fa.analyze_faces_and_blinks
    try:
        def _fake_analyze(rgb, **kw):
            # Bright green frame = open eyes (slightly softer); bright red frame = blinked (sharper!)
            is_red = float(rgb[:, :, 0].mean()) > float(rgb[:, :, 1].mean())
            if is_red:
                f = _make_synthetic_face(1, blinking=True)
                f.eyes_sharpness = 500.0
                return fa.PhotoFaceSummary(1, 1, 0, 0.10, 500.0, [f])
            f = _make_synthetic_face(1, blinking=False)
            f.eyes_sharpness = 350.0
            return fa.PhotoFaceSummary(1, 0, 1, 0.34, 350.0, [f])

        fa.analyze_faces_and_blinks = _fake_analyze
        img_blink = np.zeros((100, 100, 3), dtype=np.uint8)
        img_blink[:, :, 0] = 220
        img_open = np.zeros((100, 100, 3), dtype=np.uint8)
        img_open[:, :, 1] = 220

        imgs = {"blinked.jpg": img_blink, "open.jpg": img_open}
        ranked = bs.rank_burst_by_sharpness(
            ["blinked.jpg", "open.jpg"], lambda p: imgs[p], detect_blinks=True
        )
        assert ranked[0].path == "open.jpg", f"Open-eye frame must beat blinked frame! Got {ranked}"
        assert ranked[0].has_blink is False
        assert ranked[1].has_blink is True
    finally:
        fa.analyze_faces_and_blinks = orig_fn
    print("  OK   burst ranking prioritizes open-eye frames over blinked frames")


def test_sqlite_blink_storage_and_search_filters():
    tmp = Path(tempfile.mkdtemp(prefix="rv_blink_search_"))
    try:
        from semantic_search import SemanticImageIndex

        p1 = tmp / "open.jpg"
        p2 = tmp / "blink.jpg"
        p3 = tmp / "landscape.jpg"
        for p in (p1, p2, p3):
            Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(p)

        idx = SemanticImageIndex(db_path=str(tmp / "idx.db"))
        idx.set_blink_status(str(p1), face_count=1, blink_count=0, min_ear=0.33)
        idx.set_blink_status(str(p2), face_count=2, blink_count=1, min_ear=0.11)
        idx.set_blink_status(str(p3), face_count=0, blink_count=0, min_ear=None)

        paths = [str(p1), str(p2), str(p3)]
        hits_blink, rem = idx.search_metadata_text("has:blink", paths)
        assert rem == "" and [h.file_path for h in hits_blink] == [str(p2)], hits_blink

        hits_open, rem2 = idx.search_metadata_text("no:blink", paths)
        assert rem2 == "" and [h.file_path for h in hits_open] == [str(p1)], hits_open
        print("  OK   SQLite blink storage & has:blink / no:blink search filters")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_suspected_blinks_need_confirming():
    """Narrowed eyes outline like shut ones: only the second check tells them apart."""
    from face_analysis import _confirm_blink

    assert _confirm_blink(0.16, True, False) is False, "narrowed eyes are open"
    assert _confirm_blink(0.16, True, True) is True
    assert _confirm_blink(0.16, True, None) is False, "borderline and unconfirmed"
    assert _confirm_blink(0.05, True, None) is True, "clearly shut"
    assert _confirm_blink(0.30, False, True) is False
    print("  OK   suspected blinks need confirming")


def test_old_blinks_are_checked_again():
    """A scan rechecks blinks stored by an older detector, and nothing else."""
    import sqlite3

    import face_analysis as fa
    from semantic_search import SemanticImageIndex

    tmp = Path(tempfile.mkdtemp(prefix="rv_blink_old_"))
    orig = fa.analyze_file_faces
    try:
        paths = [str(tmp / n) for n in ("false_alarm.jpg", "open.jpg", "blink.jpg")]
        for p in paths:
            Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(p)
        db = str(tmp / "idx.db")
        # A database from before results carried a detector version.
        con = sqlite3.connect(db)
        con.execute(
            "CREATE TABLE face_blink_status (file_path TEXT PRIMARY KEY, face_count INTEGER NOT NULL DEFAULT 0,"
            " blink_count INTEGER NOT NULL DEFAULT 0, min_ear REAL, updated_at REAL NOT NULL)"
        )
        con.commit()
        con.close()
        idx = SemanticImageIndex(db_path=db)
        idx._init_db_if_needed()
        for p, n in zip(paths, (1, 0, 1)):
            idx.set_blink_status(p, 1, n, 0.16)
        idx._conn.execute("UPDATE face_blink_status SET detector = 1")
        idx._conn.commit()

        seen = []

        def _fake(fp, **_k):
            seen.append(fp)
            n = int(fp.endswith("blink.jpg"))
            return fa.PhotoFaceSummary(face_count=1, blink_count=n, min_ear=0.1)

        fa.analyze_file_faces = _fake
        res = idx.scan_folder_blinks(paths)
        assert seen == [paths[0], paths[2]], seen
        assert res["blinked_paths"] == [paths[2]], res
        seen.clear()
        idx.scan_folder_blinks(paths)
        assert seen == [], "current results are kept"
        assert idx.facet_counts_for_paths(paths)["blinked_paths"] == [paths[2]]
    finally:
        fa.analyze_file_faces = orig
        shutil.rmtree(tmp, ignore_errors=True)
    print("  OK   blinks from an older detector are checked again")


def test_blink_filter_from_a_single_photo_enters_the_gallery():
    """It used to show the gallery without switching mode, which left it empty."""
    from types import SimpleNamespace

    import main

    for start in ("single", "compare", "gallery"):
        v = SimpleNamespace(
            view_mode=start, image_files=["/a.jpg", "/b.jpg"], _semantic_search_backup_files=None,
            shown=[], _show_status=lambda *_a: None,
        )
        v._show_gallery_view = lambda v=v: v.shown.append(v.view_mode)
        v._update_gallery_view = lambda v=v: v.shown.append(v.view_mode)

        def _toggle(v=v):
            v.view_mode = "gallery"
            v._show_gallery_view()

        v.toggle_view_mode = _toggle
        main.RAWImageViewer._apply_blink_gallery_filter(v, ["/b.jpg"])
        assert v.shown == ["gallery"], (start, v.shown)
        assert v.image_files == ["/b.jpg"]
    print("  OK   the blink filter opens a working gallery")


def test_closed_eyes_badge():
    from PyQt6.QtGui import QPixmap

    from rawviewer_ui.widgets import ThumbnailLabel

    host = ThumbnailLabel()
    host.resize(200, 140)
    host.show()
    host.set_gallery_blinking(True)
    assert getattr(host, "_blink_badge", None) is None, "no badge on an empty tile"
    pm = QPixmap(200, 140)
    pm.fill()
    host.setPixmap(pm)
    badge = host._blink_badge
    assert badge.isVisible() and badge.geometry().right() < 200
    # The search bar floats over the top edge of the first row.
    assert badge.y() > 140 // 2 and badge.geometry().bottom() < 140, "bottom corner"
    host.set_gallery_edited(True)
    assert not badge.geometry().intersects(host._edited_badge.geometry())
    host.resize(160, 110)
    assert badge.geometry().right() < 160 and badge.geometry().bottom() < 110, "follows a resize"
    for w in (60, 80, 100, 160):
        for order in ((5, "Red"), (0, "Red"), (5, "")):
            host.resize(w, 110)
            host.set_gallery_rating(order[0])
            host.set_gallery_color_label(order[1])
            for name in ("_rating_badge", "_color_label_badge"):
                other = getattr(host, name, None)
                if other is not None and other.isVisible():
                    assert not badge.geometry().intersects(other.geometry()), (w, order, name)
    host.set_gallery_rating(0)
    host.set_gallery_color_label("")
    assert badge.geometry().bottom() > 110 - 8, "back in the corner once there is room"
    host.set_gallery_blinking(False)
    assert not badge.isVisible(), "a recycled tile drops it"
    host.close()
    print("  OK   closed-eyes badge")


def test_face_picker_dialog_and_adjust_panel_button():
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget
    from rawviewer_ui.face_mask_dialog import FaceMaskPickerDialog

    rgb = np.full((120, 160, 3), 140, dtype=np.uint8)
    f1 = _make_synthetic_face(1, cx=0.3, cy=0.5, blinking=False)
    f2 = _make_synthetic_face(2, cx=0.7, cy=0.5, blinking=True)
    dlg = FaceMaskPickerDialog(rgb, [f1, f2])
    dlg._part_checks["eyes"].setChecked(True)
    dlg.starter_cb.setChecked(True)
    dlg._on_accept()
    faces_sel, parts_sel, starter = dlg.selection()
    assert faces_sel == [1, 2]
    assert "face_skin" in parts_sel and "eyes" in parts_sel
    assert starter is True

    panel = ImageAdjustPanelWidget()
    fired = []
    panel.mask_face_requested.connect(lambda: fired.append(1))
    assert "face" in panel._mask_create_buttons
    assert panel._mask_create_buttons["face"].text() == "Face / Portrait"
    panel._on_mask_create("face")
    assert fired == [1], "Face / Portrait create button must emit mask_face_requested"
    print("  OK   FaceMaskPickerDialog UI & AdjustPanel Face / Portrait button")


def test_starter_adjustment_keys_are_mask_keys():
    """Starter presets must use keys the mask pipeline renders (was "Clarity")."""
    from face_analysis import FACE_PART_STARTER_ADJUSTMENTS
    from raw_mask_layers import _all_fingerprint_keys

    allowed = set(_all_fingerprint_keys())
    for part, adj in FACE_PART_STARTER_ADJUSTMENTS.items():
        bad = sorted(k for k in adj if k not in allowed)
        assert not bad, f"{part}: unknown mask keys {bad}"
    print("  OK   face starter adjustments use mask pipeline keys")


def test_burst_ranking_compares_like_with_like():
    """Eye and background sharpness are normalised per burst before blending.

    They are measured at different resolutions, so raw values are on different
    scales: a frame with a sharp background used to beat the frame with the
    sharpest eyes just because the background number was bigger.
    """
    import burst_sharpness as bs
    import face_analysis as fa

    roi = {"A.jpg": 1000.0, "B.jpg": 2000.0}
    eyes = {"A.jpg": 400.0, "B.jpg": 200.0}
    imgs = {k: np.full((64, 64, 3), i, dtype=np.uint8) for i, k in enumerate(roi)}
    by_val = {int(v[0, 0, 0]): k for k, v in imgs.items()}
    orig_score, orig_fa = bs.score_image_sharpness, fa.analyze_faces_and_blinks
    try:
        bs.score_image_sharpness = lambda rgb, af_boxes=None: (roi[by_val[int(rgb[0, 0, 0])]], "center")

        def _fake(rgb, **_k):
            f = _make_synthetic_face(1, blinking=False)
            v = eyes[by_val[int(rgb[0, 0, 0])]]
            f.eyes_sharpness = v
            return fa.PhotoFaceSummary(1, 0, 1, 0.34, v, [f])

        fa.analyze_faces_and_blinks = _fake
        ranked = bs.rank_burst_by_sharpness(["A.jpg", "B.jpg"], lambda p: imgs[p])
        assert ranked[0].path == "A.jpg", ranked  # sharpest eyes wins
        assert abs(ranked[0].score - 85.0) < 1e-6 and abs(ranked[1].score - 65.0) < 1e-6, ranked
    finally:
        bs.score_image_sharpness, fa.analyze_faces_and_blinks = orig_score, orig_fa
    print("  OK   burst ranking normalises eye vs background sharpness per burst")


if __name__ == "__main__":
    print("Running Face Masks & Blink Detection test suite...")
    test_ear_and_blink_classification()
    test_all_six_portrait_masks_and_multi_face_selection()
    test_burst_ranking_penalizes_blinks()
    test_sqlite_blink_storage_and_search_filters()
    test_suspected_blinks_need_confirming()
    test_old_blinks_are_checked_again()
    test_blink_filter_from_a_single_photo_enters_the_gallery()
    test_closed_eyes_badge()
    test_face_picker_dialog_and_adjust_panel_button()
    test_starter_adjustment_keys_are_mask_keys()
    test_burst_ranking_compares_like_with_like()
    print("ALL FACE MASKS & BLINK DETECTION TESTS PASSED")
