"""XMP interop with Lightroom / Adobe Camera Raw sidecars.

* A Lightroom sidecar (HasCrop="False", CropRight="1", CropBottom="1",
  WhiteBalance="As Shot", LuminanceSmoothing, LensProfileEnable) must open
  uncropped, without a WB shift, with NR / lens profile mapped.
* A Lightroom crop (HasCrop="True") converts coordinates -> insets.
* RAWviewer writes Adobe-semantics crop + HasCrop + WhiteBalance="Custom" +
  HasSettings + aliases, and round-trips its own values.
* Legacy RAWviewer sidecars (inset semantics, no HasCrop) still load as before.
* RAWviewer-only keys are written under the private rv: namespace (never
  crs:), sidecars from before 3.2 that kept them in crs: still load, and a
  rewrite moves them to rv: without leaving a stale crs: copy.
* A reject (xmp:Rating="-1") survives an edit reset.
"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "1"

import raw_adjustments as RA  # noqa: E402

RA.read_as_shot_temperature = lambda p: 5000.0

HDR = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       '<rdf:Description rdf:about="" xmlns:crs="http://adobe.com/camera-raw-settings/1.0/" '
       'xmlns:xmp="http://ns.adobe.com/xap/1.0/" ')
END = "/></rdf:RDF></x:xmpmeta>"

d = tempfile.mkdtemp(prefix="xmp_t_")
try:
    def fresh(name, attrs, uri="http://ns.adobe.com/"):
        img = os.path.join(d, name + ".CR3")
        open(img, "wb").write(b"\0" * 64)
        xmp = os.path.join(d, name + ".xmp")
        open(xmp, "w").write(HDR.replace("http://adobe.com/", uri) + attrs + END)
        RA._XMP_ROOT_CACHE.clear()
        return img, xmp

    lr = ('crs:Version="16.0" crs:ProcessVersion="15.4" crs:WhiteBalance="As Shot" crs:Temperature="5350" '
          'crs:Tint="+4" crs:Exposure2012="+0.70" crs:HasCrop="False" crs:CropTop="0" crs:CropLeft="0" '
          'crs:CropBottom="1" crs:CropRight="1" crs:CropAngle="0" crs:LuminanceSmoothing="20" '
          'crs:LensProfileEnable="1" crs:HasSettings="True" xmp:Rating="3"')
    img, xmp = fresh("lr", lr)
    a = RA.load_adjustments_for_file(img)
    assert a["CropRight"] == 0.0 and a["CropBottom"] == 0.0, (a["CropRight"], a["CropBottom"])
    assert abs(a["Temperature"] - 5000.0) < 1, a["Temperature"]
    assert abs(a["Exposure2012"] - 0.7) < 1e-6
    assert a["LuminanceNoiseReduction"] == 20 and a["LensCorrectionEnabled"] == 1
    print("  OK   Lightroom sidecar: no phantom crop, no WB shift, NR + lens profile mapped")

    img, xmp = fresh("lrcrop", 'crs:HasCrop="True" crs:CropTop="0.1" crs:CropLeft="0.05" crs:CropBottom="0.8" crs:CropRight="0.9" crs:Exposure2012="0.3"')
    a = RA.load_adjustments_for_file(img)
    got = tuple(round(a[k], 4) for k in ("CropLeft", "CropTop", "CropRight", "CropBottom"))
    assert got == (0.05, 0.1, 0.1, 0.2), got
    print("  OK   Lightroom crop coordinates -> RAWviewer insets")

    # RAWviewer write -> Adobe semantics, round-trip
    img2 = os.path.join(d, "rv.CR3")
    open(img2, "wb").write(b"\0" * 64)
    e = RA.load_adjustments_for_file(img2)
    e.update(CropRight=0.1, CropBottom=0.05, CropLeft=0.02, Temperature=6200.0, LuminanceNoiseReduction=30.0, Exposure2012=0.4)
    RA.write_xmp_adjustments_for_file(img2, e)
    RA._XMP_ROOT_CACHE.clear()
    txt = open(RA.resolve_xmp_path(img2)).read()
    for frag in ('crs:CropRight="0.9"', 'crs:CropBottom="0.95"', 'crs:HasCrop="True"', 'crs:WhiteBalance="Custom"',
                 'crs:HasSettings="True"', 'crs:LuminanceSmoothing="30"', 'rv:RVCropFormat="2"',
                 'rv:CameraMatch="1"', 'rv:LuminanceNoiseReduction="30"', 'xmlns:rv="https://rawviewer.app/ns/1.0/"'):
        assert frag in txt, (frag, txt)
    for bad in ('crs:RVCropFormat', 'crs:CameraMatch', 'crs:LuminanceNoiseReduction'):
        assert bad not in txt, (bad, txt)
    b = RA.load_adjustments_for_file(img2)
    for k in ("CropRight", "CropBottom", "CropLeft", "Temperature", "LuminanceNoiseReduction"):
        assert abs(b[k] - e[k]) < 1e-4, (k, b[k], e[k])
    print("  OK   RAWviewer writes Adobe-semantics crop / WB / NR flags and round-trips")

    # Legacy RAWviewer sidecar: inset semantics, no HasCrop / marker
    img, xmp = fresh("legacy", 'crs:CropRight="0.1" crs:CropBottom="0.2" crs:Exposure2012="0.3"', uri="http://adobe.com/")
    a = RA.load_adjustments_for_file(img)
    assert abs(a["CropRight"] - 0.1) < 1e-6 and abs(a["CropBottom"] - 0.2) < 1e-6
    print("  OK   legacy RAWviewer inset sidecars load unchanged")

    # Pre-3.2 sidecar: RAWviewer-only keys in crs: (incl. a mask child)
    # still load; the next write moves them to rv: with no crs: copy left.
    old_attrs = ('crs:Exposure2012="0.2" crs:CameraMatch="0" crs:DodgeBurnStrength="40" '
                 'crs:RVCropFormat="2" crs:CropRight="0.9" crs:HasCrop="True" ')
    img, xmp = fresh("pre32", old_attrs)
    open(xmp, "w").write(HDR + old_attrs + '><crs:SpotHealMask>abc123</crs:SpotHealMask></rdf:Description></rdf:RDF></x:xmpmeta>')
    RA._XMP_ROOT_CACHE.clear()
    a = RA.load_adjustments_for_file(img)
    assert a["CameraMatch"] == 0.0 and abs(a["DodgeBurnStrength"] - 40) < 1e-6, (a["CameraMatch"], a["DodgeBurnStrength"])
    assert abs(a["CropRight"] - 0.1) < 1e-6, a["CropRight"]
    from raw_spot_heal import MASK_KEY as HEAL_KEY
    assert a.get(HEAL_KEY) == "abc123", a.get(HEAL_KEY)
    a["Exposure2012"] = 0.25
    RA.write_xmp_adjustments_for_file(img, a)
    RA._XMP_ROOT_CACHE.clear()
    txt = open(xmp).read()
    for frag in ('rv:CameraMatch="0"', 'rv:DodgeBurnStrength="40"', '<rv:SpotHealMask>abc123</rv:SpotHealMask>'):
        assert frag in txt, (frag, txt)
    for bad in ('crs:CameraMatch', 'crs:DodgeBurnStrength', 'crs:SpotHealMask', 'crs:RVCropFormat'):
        assert bad not in txt, (bad, txt)
    b = RA.load_adjustments_for_file(img)
    assert b["CameraMatch"] == 0.0 and abs(b["CropRight"] - 0.1) < 1e-6 and b.get(HEAL_KEY) == "abc123"
    print("  OK   pre-3.2 crs: RAWviewer keys load, and move to rv: on rewrite")

    # Reject survives an edit reset
    img, xmp = fresh("rej", 'xmp:Rating="-1" crs:Exposure2012="0.5"')
    a = RA.load_adjustments_for_file(img)
    a["Exposure2012"] = 0.0
    RA.write_xmp_adjustments_for_file(img, a)
    RA._XMP_ROOT_CACHE.clear()
    assert os.path.isfile(xmp) and 'Rating="-1"' in open(xmp).read(), open(xmp).read() if os.path.isfile(xmp) else "deleted"
    print("  OK   reject rating (-1) survives an edit reset")

    # ...also when the reset returns every setting to its default (the
    # sidecar-delete branch): rv:CameraMatch present, so nothing else differs.
    img, xmp = fresh("rej2", 'xmp:Rating="-1" crs:Exposure2012="0.5" xmlns:rv="https://rawviewer.app/ns/1.0/" rv:CameraMatch="1"')
    a = RA.load_adjustments_for_file(img)
    a["Exposure2012"] = 0.0
    assert RA.is_default_adjustments_for_sidecar(a)
    RA.write_xmp_adjustments_for_file(img, a)
    RA._XMP_ROOT_CACHE.clear()
    assert os.path.isfile(xmp) and 'Rating="-1"' in open(xmp).read(), open(xmp).read() if os.path.isfile(xmp) else "deleted"
    print("  OK   reject rating (-1) survives a reset to all defaults")
finally:
    shutil.rmtree(d, ignore_errors=True)
print("ALL XMP ADOBE INTEROP TESTS PASSED")
