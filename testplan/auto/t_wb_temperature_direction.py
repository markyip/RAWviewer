#!/usr/bin/env python3
"""Temperature follows Lightroom's direction; old RAWviewer sidecars still look the same.

RAWviewer used to multiply by the colour of a light at the slider's Kelvin,
so a LOWER Temperature WARMED the image -- the reverse of Lightroom/ACR, which
read the same crs:Temperature. Since the flip, Temperature names the light to
correct for (lower = cooler), sidecars carry rv:RVTemperatureFormat="2", and
older RAWviewer sidecars are converted on read (reflection about the as-shot
reference within 2000-12000 K, its own inverse, so exact).

Checks:
  1. Below the as-shot reference cools (B gain > R gain); above warms.
  2. At the reference the gains are 1 (no change).
  3. legacy_temperature_to_current renders identically to the old formula.
  4. Relative (<= 1000) values and Tint keep their direction.
  5. Legacy detection: rv: keys without the marker = legacy; marker = current;
     a Lightroom sidecar (crs:HasCrop, no rv:) = current.
  6. Load converts a legacy sidecar's global and mask Temperatures; a
     write adds the marker so it is never converted twice.
  7. The dropper neutralises a sample under the new direction.
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  OK   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


import raw_adjustments as ra  # noqa: E402
from raw_edit_pipeline import _apply_wb_tint  # noqa: E402


def old_gains(t, ref):
    rt, gt, bt = ra._kelvin_to_rgb(t)
    rr, gr, br = ra._kelvin_to_rgb(ref)
    return (rt / rr) / (gt / gr), (bt / br) / (gt / gr)


REF = 5935.0

# 1-2. direction
r_lo, b_lo = ra.wb_temperature_rb_gains(3500.0, REF)
r_hi, b_hi = ra.wb_temperature_rb_gains(9000.0, REF)
r_eq, b_eq = ra.wb_temperature_rb_gains(REF, REF)
check("lower Temperature cools (B gain > R gain)", b_lo > 1.0 > r_lo, f"r={r_lo:.3f} b={b_lo:.3f}")
check("higher Temperature warms (R gain > B gain)", r_hi > 1.0 > b_hi, f"r={r_hi:.3f} b={b_hi:.3f}")
check("reference Temperature is neutral", abs(r_eq - 1) < 1e-6 and abs(b_eq - 1) < 1e-6)

img = np.full((2, 2, 3), 0.5, np.float32)
cool = _apply_wb_tint(img.copy(), {"Temperature": 3500.0, ra.AS_SHOT_TEMP_KEY: REF})
check("pipeline: 3500 K on a 5935 K reference renders bluer", cool[0, 0, 2] > cool[0, 0, 0])

# 3. exact legacy conversion, for tungsten / daylight / shade references
worst = 0.0
for ref in (2800.0, 3000.0, REF, 8000.0, 9500.0):
    for t_old in (2000.0, 2600.0, 3500.0, 5000.0, 7000.0, 9500.0, 12000.0):
        t_new = ra.legacy_temperature_to_current(t_old, ref)
        o = old_gains(t_old, ref)
        n = ra.wb_temperature_rb_gains(t_new, ref)
        worst = max(worst, abs(o[0] - n[0]) / o[0], abs(o[1] - n[1]) / o[1])
        if not 2000.0 <= t_new <= 12000.0:
            check(f"converted {t_old:.0f}@{ref:.0f} stays in 2000-12000 K", False, str(t_new))
check("legacy conversion renders like the old formula (< 0.1%)", worst < 1e-3, f"worst={worst:.5f}")

# 3b. low / high references: finite, monotonic, never collapses a channel
import warnings  # noqa: E402

for ref in (2800.0, 3000.0, 8000.0):
    prev = None
    ok = True
    for t in np.linspace(2000.0, 12000.0, 41):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rg, bg = ra.wb_temperature_rb_gains(float(t), ref)
        ratio = rg / bg
        ok &= np.isfinite(ratio) and bg > 0.05 and rg > 0.05
        if prev is not None:
            ok &= ratio >= prev - 1e-9
        prev = ratio
    check(f"ref {ref:.0f} K: gains finite, non-zero and warming with Temperature", bool(ok))
with warnings.catch_warnings():
    warnings.simplefilter("error")
    t_lo, _ = ra.solve_white_balance_from_sample(0.30, 0.40, 0.55, 3000.0)
check("dropper on a tungsten-referenced photo works (no divide by zero)", 2000.0 <= t_lo <= 12000.0, str(t_lo))

# 4. unchanged branches
check("relative values pass through", ra.legacy_temperature_to_current(25.0, REF) == 25.0)
warm_rel = _apply_wb_tint(img.copy(), {"Temperature": 30.0})
check("relative +30 still warms", warm_rel[0, 0, 0] > warm_rel[0, 0, 2])
mag = _apply_wb_tint(img.copy(), {"Temperature": REF, "Tint": 40.0, ra.AS_SHOT_TEMP_KEY: REF})
check("Tint + still goes magenta (less green)", mag[0, 0, 1] < mag[0, 0, 0])

# 5-6. detection, load conversion, marker on write
tmp = tempfile.mkdtemp()
try:
    legacy = os.path.join(tmp, "legacy.xmp")
    masks = [{"name": "m", "alpha": "", "adjustments": {"Temperature": 4000.0, "Exposure2012": 0.5}}]
    with open(legacy, "w") as f:
        f.write(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:crs="http://adobe.com/camera-raw-settings/1.0/" '
            'xmlns:rv="https://rawviewer.app/ns/1.0/" crs:Temperature="4000" crs:WhiteBalance="Custom" '
            'rv:CameraMatch="1">'
            f"<rv:RVMaskLayers>{json.dumps(masks)}</rv:RVMaskLayers>"
            "</rdf:Description></rdf:RDF></x:xmpmeta>"
        )
    adobe = os.path.join(tmp, "adobe.xmp")
    with open(adobe, "w") as f:
        f.write(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" '
            'crs:Temperature="4000" crs:WhiteBalance="Custom" crs:HasCrop="False"/>'
            "</rdf:RDF></x:xmpmeta>"
        )
    check("RAWviewer sidecar without marker is legacy", ra.xmp_temperature_is_legacy(legacy))
    check("Lightroom sidecar is not legacy", not ra.xmp_temperature_is_legacy(adobe))

    from raw_mask_layers import MASK_LAYERS_KEY

    loaded = ra.load_adjustments_from_xmp(legacy)
    m = json.loads(loaded[MASK_LAYERS_KEY])[0]["adjustments"]
    check(
        "legacy mask Temperature converted about 5500 K",
        abs(m["Temperature"] - ra.legacy_temperature_to_current(4000.0, 5500.0)) < 0.05 and m["Exposure2012"] == 0.5,
        str(m),
    )
    # Global: load_adjustments_for_file needs a photo; exercise its conversion rule directly.
    check("legacy global 4000 K on 5935 K -> 7662 K (warmer side now)", abs(ra.legacy_temperature_to_current(4000.0, REF) - 7661.9) < 0.1)

    out = os.path.join(tmp, "written.xmp")
    shutil.copy(legacy, out)
    ra.write_xmp_adjustments(out, {**loaded, "Temperature": 7661.9})
    check("write adds RVTemperatureFormat", not ra.xmp_temperature_is_legacy(out))
    again = ra.load_adjustments_from_xmp(out)
    m2 = json.loads(again[MASK_LAYERS_KEY])[0]["adjustments"]
    check("written sidecar is not converted twice", abs(m2["Temperature"] - m["Temperature"]) < 0.05, str(m2))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# 6b. presets: legacy RAWviewer preset converted against the TARGET photo;
# a Lightroom preset (no rv: keys, usually no crop flags) is left alone.
import raw_xmp_presets as rxp  # noqa: E402

pdir = tempfile.mkdtemp()
_orig_presets_dir = rxp.presets_dir
rxp.presets_dir = lambda: pdir
try:
    def _preset(name, attrs):
        with open(os.path.join(pdir, name), "w") as f:
            f.write(
                '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                '<rdf:Description xmlns:crs="http://adobe.com/camera-raw-settings/1.0/" '
                f'xmlns:rv="https://rawviewer.app/ns/1.0/" crs:Temperature="4000" crs:WhiteBalance="Custom" {attrs}/>'
                "</rdf:RDF></x:xmpmeta>"
            )

    _preset("rv_old.xmp", 'rv:CameraMatch="1"')
    _preset("lr.xmp", 'crs:Exposure2012="0.5"')
    _preset("rv_new.xmp", 'rv:CameraMatch="1" rv:RVTemperatureFormat="2"')
    got = rxp.load_preset_adjustments("rv_old.xmp", as_shot=REF)["Temperature"]
    check("legacy RAWviewer preset converted against the target's as-shot", abs(got - ra.legacy_temperature_to_current(4000.0, REF)) < 0.05, str(got))
    check("Lightroom preset without crop flags is not converted", rxp.load_preset_adjustments("lr.xmp", as_shot=REF)["Temperature"] == 4000.0)
    check("marked preset is not converted", rxp.load_preset_adjustments("rv_new.xmp", as_shot=REF)["Temperature"] == 4000.0)
finally:
    rxp.presets_dir = _orig_presets_dir
    shutil.rmtree(pdir, ignore_errors=True)

# 6c. camera calibration: a too-red grey patch yields a negative temperature_shift,
# which load_adjustments_for_file ADDS to Temperature. In Lightroom's direction
# that lowers Temperature and cools: the patch gets more neutral (the old
# direction made it redder).
r_ratio = 1.2
shift = round((1.0 - r_ratio) * 2000.0, 1)  # color_calibration's formula
rg, bg = ra.wb_temperature_rb_gains(REF + shift, REF)
check("calibration shift neutralises a red cast", shift < 0 and rg < 1.0 and bg > 1.0 and abs(r_ratio * rg - 1.0) < abs(r_ratio - 1.0), f"shift={shift} rg={rg:.3f}")

# 7. dropper
sample = np.array([0.30, 0.40, 0.55])  # bluish grey
t, tint = ra.solve_white_balance_from_sample(*sample, REF)
r_g, b_g = ra.wb_temperature_rb_gains(t, REF)
check("dropper on a bluish sample picks a warmer (higher) Temperature", t > REF, f"t={t:.0f}")
check("dropper result is neutral in R/B", abs(sample[0] * r_g - sample[2] * b_g) < 1e-3, f"{sample[0]*r_g:.4f} vs {sample[2]*b_g:.4f}")

if FAILURES:
    print(f"FAILED: {len(FAILURES)}")
    sys.exit(1)
print("All WB direction checks passed.")
