"""Camera Match: Adjust starts from the camera JPEG's tone.

- the fitted curve recovers a known tone transform (gamma + contrast) from
  a flat render and its "camera" version, monotone, endpoints pinned;
- spatially invariant: a rotated / resized camera image fits the same curve;
- it is applied (same LUT on R, G, B) only when CameraMatch is on;
- new files default ON; sidecars with edits made before Camera Match load
  OFF (their look must not change); OFF round-trips as crs:CameraMatch="0";
- a real RAW (when present): Adjust's mean L* lands within 4 of the embed.
"""

import os
import shutil
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

import camera_match as CM  # noqa: E402
from raw_tone_curve import apply_channel_curves_encoded  # noqa: E402

rng = np.random.default_rng(3)
flat = (rng.beta(2.0, 5.0, size=(300, 400, 3)) * 255).astype(np.uint8)
x = flat.astype(np.float32) / 255.0
target = lambda v: np.clip(v ** 0.6 * 1.05, 0, 1)  # noqa: E731  brighter, lifted mids
cam = (target(x) * 255).astype(np.uint8)
pts = CM.fit_camera_match_points(flat, cam)
assert pts and pts[0] == (0.0, 0.0) and pts[-1][1] == 1.0
ys = [p[1] for p in pts]
assert all(b >= a for a, b in zip(ys, ys[1:])), "monotone"
for px, py in pts[2:8]:
    assert abs(py - float(target(np.float32(px)))) < 0.04, (px, py, float(target(np.float32(px))))
pts_rot = CM.fit_camera_match_points(flat, np.rot90(cam)[::2, ::2])
assert max(abs(a[1] - b[1]) for a, b in zip(pts, pts_rot)) < 0.03, "orientation / size invariant"
print("  OK   fit recovers the tone transform; monotone; orientation-invariant")

serial = CM.serialize_points(pts)
on = apply_channel_curves_encoded(flat, {"CameraMatch": 1.0, CM.CURVE_KEY: serial}, 255.0)
off = apply_channel_curves_encoded(flat, {"CameraMatch": 0.0, CM.CURVE_KEY: serial}, 255.0)
assert np.array_equal(off, flat)
assert abs(float(on.mean()) - float(cam.mean())) < 4.0, (on.mean(), cam.mean())
print("  OK   applied only when on; matches the target brightness")

import raw_adjustments as RA  # noqa: E402

d = tempfile.mkdtemp()
try:
    img = os.path.join(d, "a.CR3")
    open(img, "wb").write(b"\0" * 64)
    RA.read_as_shot_temperature = lambda p: 5000.0
    assert RA.load_adjustments_for_file(img)["CameraMatch"] == 1.0, "new file defaults on"
    xmp = os.path.splitext(img)[0] + ".xmp"
    open(xmp, "w").write(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:crs="http://adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.50"/>'
        "</rdf:RDF></x:xmpmeta>"
    )
    RA._XMP_ROOT_CACHE.clear()
    legacy = RA.load_adjustments_for_file(img)
    assert legacy["CameraMatch"] == 0.0 and abs(legacy["Exposure2012"] - 0.5) < 1e-6, legacy["CameraMatch"]
    RA.write_xmp_adjustments_for_file(img, legacy)
    RA._XMP_ROOT_CACHE.clear()
    assert 'CameraMatch="0' in open(xmp).read()
    assert RA.load_adjustments_for_file(img)["CameraMatch"] == 0.0
    print("  OK   legacy sidecars stay OFF; OFF round-trips in XMP")

    # A NEW edit saved with Camera Match ON must reload ON (it is the
    # default, so the writer must not skip it).
    img2 = os.path.join(d, "b.CR3")
    open(img2, "wb").write(b"\0" * 64)
    new_edit = RA.load_adjustments_for_file(img2)
    new_edit["Exposure2012"] = 0.5
    RA.write_xmp_adjustments_for_file(img2, new_edit)
    RA._XMP_ROOT_CACHE.clear()
    assert RA.load_adjustments_for_file(img2)["CameraMatch"] == 1.0, open(RA.resolve_xmp_path(img2)).read()
    print("  OK   new edit with Camera Match ON round-trips ON")
finally:
    shutil.rmtree(d, ignore_errors=True)

sample = "/Volumes/Development/Development/Canon_Sample/1G9A0419.CR3"
if os.path.isfile(sample):
    import importlib

    importlib.reload(RA)
    from enhanced_raw_processor import extract_embedded_jpeg_by_scan
    from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint8
    from unified_image_processor import UnifiedImageProcessor
    import cv2

    base = UnifiedImageProcessor().decode_raw_edit_base(sample)
    assert CM.ensure_curve(sample, base)
    adj = dict(RA.DEFAULT_ADJUSTMENTS)
    t = RA.read_as_shot_temperature(sample)
    adj[RA.AS_SHOT_TEMP_KEY] = t
    adj["Temperature"] = t
    out = render_adjust_preview_uint8(base, CM.with_camera_match(adj, sample), PreviewStageCache())
    emb = np.asarray(extract_embedded_jpeg_by_scan(sample, 1024))[..., :3]
    L = lambda a: float(cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0].mean())  # noqa: E731
    assert abs(L(out) - L(emb)) < 4.0, (L(out), L(emb))
    print(f"  OK   real CR3: Adjust L* {L(out):.1f} vs camera {L(emb):.1f}")
print("ALL CAMERA MATCH TESTS PASSED")
