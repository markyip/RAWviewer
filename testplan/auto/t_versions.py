#!/usr/bin/env python3
"""Named versions: whole edit in and out, kept through every other sidecar write."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok and str(detail) else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import raw_adjustments as ra
    import raw_versions as rv
    from edit_settings import capture_settings
    from raw_dodge_burn import MASK_KEY
    from raw_mask_layers import MASK_LAYERS_KEY
    from raw_tone_curve import TONE_CURVE_SERIAL_KEY

    tmp = tempfile.mkdtemp(prefix="rv_versions_")
    photo = os.path.join(tmp, "a.jpg")
    open(photo, "wb").close()
    xmp = ra.resolve_xmp_path(photo)

    edit = ra.load_adjustments_for_file(photo)
    edit.update({
        "Exposure2012": 0.7, "Temperature": edit[ra.AS_SHOT_TEMP_KEY] + 900.0,
        "CropAngle": -2.5, "Texture": 30.0, "PointColor1Hue": 0.25, "DenoiseDetail": 70.0,
        TONE_CURVE_SERIAL_KEY: "0,0;100,140;255,255",
        MASK_KEY: "A" * 4000, MASK_LAYERS_KEY: "B" * 4000,
    })
    ra.write_xmp_adjustments_for_file(photo, edit)
    saved = ra.load_adjustments_for_file(photo)
    first = rv.make_version("Warm & <bright> 夏", saved)
    second = {**rv.make_version("Same masks", saved)}
    second["adj"] = {**second["adj"], "Exposure2012": -1.0}
    rv.save_versions(photo, [first, second])
    back = rv.load_versions(photo)
    check("versions come back as saved", back == [first, second], back)
    check("the edit itself is untouched", ra.load_adjustments_for_file(photo) == saved)
    whole = rv.version_adjustments(back[0], ra.load_adjustments_for_file(photo))
    diff = {k: (saved.get(k), whole.get(k)) for k in {*saved, *whole} if (saved.get(k) or 0) != (whole.get(k) or 0)}
    check("a version is the whole edit", not diff, diff)
    check("shared masks are stored once", os.path.getsize(xmp) < 8000 * 2 + 6000, os.path.getsize(xmp))

    # Every other writer
    ra.write_xmp_adjustments_for_file(photo, {**saved, "Exposure2012": 0.1})
    check("kept through an edit", rv.load_versions(photo) == back)
    ra.write_xmp_rating(xmp, 4)
    ra.write_xmp_rating(xmp, 0)
    check("kept through a rating", rv.load_versions(photo) == back)
    ra.write_xmp_adjustments_for_file(photo, dict(ra.DEFAULT_ADJUSTMENTS))
    check("kept through Reset", rv.load_versions(photo) == back)
    check("a photo with only versions counts as unedited",
          ra.is_default_adjustments(ra.load_adjustments_for_file(photo)))
    check("versions are never part of the settings",
          not any("ersion" in k for k in capture_settings(ra.load_adjustments_for_file(photo))))
    rv.save_versions(photo, [])
    check("deleting the last one removes an empty sidecar", not os.path.exists(xmp))

    # A rating or a version is not an old edit: Camera Match stays on
    real = ra.read_as_shot_temperature
    ra.read_as_shot_temperature = lambda _p: 4350.0
    ra.write_xmp_rating(xmp, 3)
    check("a rating alone leaves Camera Match on", ra.load_adjustments_for_file(photo)["CameraMatch"] == 1.0)
    rv.save_versions(photo, [first])
    check("so do versions", ra.load_adjustments_for_file(photo)["CameraMatch"] == 1.0)
    os.remove(xmp)
    ra.read_as_shot_temperature = real

    # A Lightroom sidecar keeps its meaning
    lightroom = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" '
        'xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Temperature="7000" '
        'crs:WhiteBalance="Custom" crs:Exposure2012="+0.50" crs:LensBlur="keep"/></rdf:RDF></x:xmpmeta>'
    )
    with open(xmp, "w") as f:
        f.write(lightroom)
    was = ra.load_adjustments_for_file(photo)
    rv.save_versions(photo, [first])
    check("Lightroom's settings read the same with versions beside them",
          ra.load_adjustments_for_file(photo) == was)
    check("and its other fields stay", "LensBlur" in open(xmp).read())
    rv.save_versions(photo, [])
    check("removing versions leaves Lightroom's file", ra.load_adjustments_for_file(photo) == was)

    # Unreadable versions are never replaced by an empty list
    rv.save_versions(photo, [first])
    text = open(xmp, encoding="utf-8").read().replace('{"blobs"', '{"blobz"')
    open(xmp, "w", encoding="utf-8").write(text)
    try:
        rv.load_versions(photo)
        check("unreadable versions are reported", False)
    except rv.VersionsUnreadable:
        check("unreadable versions are reported", True)
    ra.write_xmp_adjustments_for_file(photo, {**was, "Exposure2012": 1.0})
    check("and survive an edit as they are", "blobz" in open(xmp, encoding="utf-8").read())

    # Panel
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    p.set_adjustments(ra.DEFAULT_ADJUSTMENTS)
    p.set_versions([first, second])
    rows = p._versions.rows()
    check("one row each, by name", [r.name_lbl.text() for r in rows] == [first["name"], "Same masks"])
    shown, applied, saves = [], [], []
    p.look_hovered.connect(lambda adj, masks: shown.append((adj, masks)))
    p.version_apply_requested.connect(applied.append)
    p.version_save_requested.connect(saves.append)
    p._on_look_hover("version", second["id"], True)
    p._start_look_hover()
    adj, masks = shown[-1]
    check("pointing at one previews its settings and masks",
          adj["Exposure2012"] == -1.0 and adj[MASK_LAYERS_KEY] == "B" * 4000 and masks is False)
    p._on_version_clicked(second["id"])
    check("clicking ends the preview and applies", shown[-1][0] is None and applied == [second["id"]])
    p._versions.save_btn.click()
    p._versions.name_edit.setText("  Mine ")
    p._versions.save_btn.click()
    check("saving uses the name, or the next free number", saves == ["Version 1", "Mine"], saves)
    p.set_versions([])
    check("another photo's list replaces it", p._versions.rows() == [])
    app.processEvents()

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
