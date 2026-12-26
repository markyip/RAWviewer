"""Sidecars use Adobe's real crs address (http://ns.adobe.com/...).

RAWviewer wrote it without the "ns." until 2026-12-21, so Lightroom and
RAWviewer ignored each other's edits. Addresses are literal here on purpose: a
round trip through our own constant cannot notice a wrong one. The same three
files are in Android's XmpSidecarTest.
"""

import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "1"

import raw_adjustments as RA  # noqa: E402

RA.read_as_shot_temperature = lambda p: 5000.0

ADOBE = '"http://ns.adobe.com/camera-raw-settings/1.0/"'
OLD = '"http://adobe.com/camera-raw-settings/1.0/"'
LR_XML = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4" crs:WhiteBalance="Custom" crs:Temperature="4000" crs:Tint="+4" crs:Exposure2012="+0.70" crs:HasCrop="False" crs:CropRight="1" crs:CropBottom="1" crs:GrainAmount="25"><crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 140</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012><crs:Look><rdf:Description crs:Name="Adobe Color"><crs:Parameters><rdf:Description crs:Exposure2012="+3.00" crs:Contrast2012="+50"><crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>64, 20</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012></rdf:Description></crs:Parameters></rdf:Description></crs:Look></rdf:Description></rdf:RDF></x:xmpmeta>'
OLD_XML = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://adobe.com/camera-raw-settings/1.0/" xmlns:rv="https://rawviewer.app/ns/1.0/" crs:Exposure2012="0.5" crs:HueAdjustmentRed="12" crs:Temperature="6200" crs:WhiteBalance="Custom" rv:CameraMatch="1" rv:RVTemperatureFormat="2"><crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 150</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012></rdf:Description></rdf:RDF></x:xmpmeta>'
MIX_XML = '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" xmlns:old="http://adobe.com/camera-raw-settings/1.0/" xmlns:rv="https://rawviewer.app/ns/1.0/" crs:ProcessVersion="15.4" crs:Exposure2012="+1.00" crs:Contrast2012="+20" crs:GrainAmount="25" crs:WhiteBalance="As Shot" crs:Temperature="5350" crs:HasCrop="False" crs:CropRight="1" crs:CropBottom="1" old:ProcessVersion="11.0" old:Exposure2012="0.4" old:CropLeft="0.1" old:CropTop="0" old:CropRight="0.9" old:CropBottom="1" rv:RVCropFormat="2" rv:RVTemperatureFormat="2"/></rdf:RDF></x:xmpmeta>'
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        FAILURES.append(name)


def exiv2_value(path, key):
    """What an independent reader sees, or None without a metadata library."""
    try:
        from metadata_backend import exiv2_image, has_metadata_engine
    except ImportError:
        return None
    if not has_metadata_engine():
        return None
    with exiv2_image(path) as im:
        return im.read_xmp().get(key, "")


d = tempfile.mkdtemp()
try:
    def fresh(name, xml):
        img = os.path.join(d, name + ".CR3")
        open(img, "wb").write(b"\0" * 64)
        xmp = img + ".xmp"
        open(xmp, "w").write(xml)
        return img, xmp

    img, xmp = fresh("lr", LR_XML)
    a = RA.load_adjustments_for_file(img)
    check("Lightroom exposure is read, not its Look's", a["Exposure2012"] == 0.7, a["Exposure2012"])
    check("Look contrast is not the photo's", a["Contrast2012"] == 0.0, a["Contrast2012"])
    check("Lightroom Temperature is not flipped", a["Temperature"] == 4000.0, a["Temperature"])
    check("HasCrop=False is no crop", a["CropRight"] == 0.0 and a["CropBottom"] == 0.0)
    check("only the photo's own tone curve", RA.parse_tone_curve_pv2012_from_xmp(xmp).count(";") == 2,
          RA.parse_tone_curve_pv2012_from_xmp(xmp))
    RA.write_xmp_adjustments_for_file(img, {**a, "Exposure2012": 0.9})
    txt = open(xmp).read()
    check("saved with Adobe's address only", ADOBE in txt and OLD not in txt)
    for kept in ('ProcessVersion="15.4"', 'GrainAmount="25"', 'Exposure2012="+3.00"', "Adobe Color"):
        check(f"Lightroom's {kept} survives a save", kept in txt)
    check("edit reloads", RA.load_adjustments_for_file(img)["Exposure2012"] == 0.9)
    seen = exiv2_value(xmp, "Xmp.crs.Exposure2012")
    print("  exiv2 reads", seen)
    check("exiv2 sees the edit", seen in (None, "0.9"), seen)

    img, xmp = fresh("old", OLD_XML)
    a = RA.load_adjustments_for_file(img)
    check("old-address edits still load", (a["Exposure2012"], a["HueAdjustmentRed"], a["Temperature"]) == (0.5, 12.0, 6200.0))
    RA.write_rating_for_file(img, 3)
    b = RA.load_adjustments_for_file(img)
    check("a star rating leaves old edits readable", RA.adjustments_equal(a, b) and RA.load_rating_for_file(img) == 3)
    RA.write_xmp_adjustments_for_file(img, {**b, "Exposure2012": 0.6})
    txt = open(xmp).read()
    check("the next save moves them to Adobe's address", ADOBE in txt and OLD not in txt)
    check("nothing is written twice", len(re.findall("Exposure2012=", txt)) == 1 and txt.count("<crs:ToneCurvePV2012>") == 1)
    check("all edits survive the move", RA.adjustments_equal({**a, "Exposure2012": 0.6}, RA.load_adjustments_for_file(img)))

    # Before rv: keys existed: old address, no HasCrop -> reversed Temperature, even after a rating.
    img, xmp = fresh("pre32", OLD_XML.replace(' rv:CameraMatch="1" rv:RVTemperatureFormat="2"', ""))
    t0 = RA.load_adjustments_for_file(img)["Temperature"]
    RA.write_rating_for_file(img, 2)
    t1 = RA.load_adjustments_for_file(img)["Temperature"]
    check("oldest sidecars still convert Temperature, also after a rating", t0 == t1 and t0 < 5000.0, (t0, t1))

    img, xmp = fresh("mix", MIX_XML)
    a = RA.load_adjustments_for_file(img)
    got = [round(a[k], 4) for k in ("Exposure2012", "Contrast2012", "CropLeft", "CropRight", "CropBottom", "Temperature")]
    check("a file with both addresses keeps what RAWviewer showed", got == [0.4, 20.0, 0.1, 0.1, 0.0, 5000.0], got)
    RA.write_xmp_adjustments_for_file(img, a)
    txt = open(xmp).read()
    check("and is saved with one", OLD not in txt and 'ProcessVersion="15.4"' in txt and 'GrainAmount="25"' in txt)

    # Sliders as elements (exiftool and others).
    img, xmp = fresh("el", LR_XML.replace(' crs:Exposure2012="+0.70" crs:HasCrop="False"', "").replace(
        "<crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128",
        "<crs:Exposure2012>+0.70</crs:Exposure2012><crs:HasCrop>False</crs:HasCrop>"
        "<crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128", 1))
    a = RA.load_adjustments_for_file(img)
    check("element-style sliders read, crop flag honoured", (a["Exposure2012"], a["CropRight"]) == (0.7, 0.0))
    RA.write_xmp_adjustments_for_file(img, {**a, "Exposure2012": 0.2})
    check("element-style sliders are replaced on save", RA.load_adjustments_for_file(img)["Exposure2012"] == 0.2)
finally:
    shutil.rmtree(d, ignore_errors=True)

print(f"\n{len(FAILURES)} failure(s)")
sys.exit(1 if FAILURES else 0)
