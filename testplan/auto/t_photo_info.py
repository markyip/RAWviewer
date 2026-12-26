"""Title, caption, creator, copyright and capture time: written to the sidecar,
kept by every later save, never to the photo, and carried into exports."""

import hashlib
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
os.environ["RAWVIEWER_SIDECAR_ADJUSTMENTS"] = "1"

import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image  # noqa: E402

import photo_info as PI  # noqa: E402
import raw_adjustments as RA  # noqa: E402
from metadata_backend import exiv2_image, has_pyexiv2  # noqa: E402

RA.read_as_shot_temperature = lambda p: 5000.0
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def save(paths, **changes):
    plan = PI.plan_changes(PI.load_photo_infos(paths), PI.InfoChanges(**changes))
    return PI.write_plan(plan)


TAGS = {
    "Exif.Image.Make": "NIKON CORPORATION",
    "Exif.Image.Model": "NIKON Z 8",
    "Exif.Image.DateTime": "2024:05:01 23:30:10",
    "Exif.Photo.DateTimeOriginal": "2024:05:01 23:30:10",
    "Exif.Photo.DateTimeDigitized": "2024:05:01 23:30:10",
    "Exif.Photo.SubSecTimeOriginal": "25",
    "Exif.Photo.OffsetTimeOriginal": "+08:00",
}
tmp = tempfile.mkdtemp(prefix="pinfo_")


def make_jpeg(name, extra=None, iptc=None):
    path = os.path.join(tmp, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pixels = np.random.default_rng(1).integers(0, 255, (48, 64, 3), np.uint8)
    Image.fromarray(pixels).save(path, quality=90)
    with exiv2_image(path, write=True) as img:
        img.modify_exif({**TAGS, **(extra or {})})
        if iptc:
            img.modify_iptc(iptc)
    return path


def make_raw(name):
    path = os.path.join(tmp, name)
    tifffile.imwrite(path, np.zeros((16, 24, 3), np.uint8), photometric="rgb", metadata=None)
    with exiv2_image(path, write=True) as img:
        img.modify_exif(TAGS)
    with tifffile.TiffFile(path, mode="r+b") as tif:
        tif.pages[0].tags["Compression"].overwrite(34713)
    return path


def sidecar_and_info():
    raw = make_raw("a.NEF")
    before = digest(raw)
    info = PI.load_photo_info(raw)
    check("the camera's time is read with its fraction and zone",
          info.capture_time.xmp() == "2024-05-01T23:30:10.25+08:00", info)
    words = dict(title="許功蓋 & <旅行>", caption="Line 1\nсловá 🙂", creator="許; Lee, Ann", copyright="© 2024")
    done = save([raw], texts=words, shift=timedelta(hours=1, minutes=5))
    check("saved", len(done.written) == 1 and not done.failed, done)
    check("the photo file is untouched", digest(raw) == before)
    got = PI.load_photo_info(raw)
    check("all texts come back", {n: got.text(n) for n in words} == words, got)
    check("the time moved over midnight and kept fraction and zone",
          got.capture_time.xmp() == "2024-05-02T00:35:10.25+08:00", got.capture_time)
    xmp = RA.resolve_xmp_path(raw)
    root = ET.parse(xmp).getroot()
    creators = [li.text for li in root.iter("{%s}li" % RA.RDF_NS) if li.text in ("許", "Lee, Ann")]
    check("two creators are two entries", creators == ["許", "Lee, Ann"], creators)
    for frag in ('exif:DateTimeOriginal="2024-05-02T00:35:10.25+08:00"', "photoshop:DateCreated=",
                 "xmp:CreateDate=", "<dc:title><rdf:Alt>", 'xml:lang="x-default"', "<dc:creator><rdf:Seq>"):
        check(f"Lightroom's form: {frag[:30]}", frag in text(xmp), text(xmp))
    with open(xmp, "rb") as fh:
        wrapped = os.path.join(tmp, "check.jpg")
        Image.new("RGB", (8, 8)).save(wrapped, xmp=fh.read())
    with exiv2_image(wrapped) as img:
        seen = img.read_xmp()
    check("another reader sees them", seen["Xmp.dc.title"] == {'lang="x-default"': words["title"]}
          and seen["Xmp.exif.DateTimeOriginal"].startswith("2024-05-02T00:35"), seen)

    # Later saves of anything else.
    def still(step):
        now = PI.load_photo_info(raw)
        check(f"kept after {step}", {n: now.text(n) for n in words} == words
              and now.capture_time.xmp() == "2024-05-02T00:35:10.25+08:00", now)

    RA.write_xmp_adjustments_for_file(raw, {**RA.DEFAULT_ADJUSTMENTS, "Exposure2012": 0.5})
    still("a slider edit")
    RA.write_rating_for_file(raw, 4)
    RA.write_label_for_file(raw, "Red")
    RA.write_keywords_for_file(raw, ["海", "b"])
    still("stars, label and keywords")
    save([raw], texts={"title": "New"})
    words["title"] = "New"
    still("another title")
    adj = RA.load_adjustments_for_file(raw)
    check("the others are kept by an information save",
          adj["Exposure2012"] == 0.5 and RA.load_catalog_for_file(raw) == (4, "Red", ["海", "b"]))
    RA.write_xmp_adjustments_for_file(raw, dict(RA.DEFAULT_ADJUSTMENTS))
    RA.write_rating_for_file(raw, 0)
    RA.write_label_for_file(raw, "")
    RA.write_keywords_for_file(raw, [])
    still("clearing edits, stars, label and keywords")
    check("the edit itself is gone", not RA.sidecar_has_edits(xmp))

    save([raw], use_file_time=True)
    check("back to the camera's time", PI.load_photo_info(raw).capture_time.xmp() == "2024-05-01T23:30:10.25+08:00")
    check("no override then", PI.capture_time_override(raw) is None)
    save([raw], texts={n: "" for n in words})
    check("nothing left: no sidecar", not os.path.exists(xmp), os.path.exists(xmp) and text(xmp))


LIGHTROOM = '''<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
 xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:acme="http://acme.example/1/" acme:Job="J-7"
 xmlns:exif="http://ns.adobe.com/exif/1.0/" exif:DateTimeOriginal="2024-05-01T10:00:00.5"
 crs:Exposure2012="+0.70" crs:GrainAmount="12" xmp:Rating="-1">
 <dc:title xmlns:dc="http://purl.org/dc/elements/1.1/"><rdf:Alt><rdf:li xml:lang="x-default">Old</rdf:li>
 <rdf:li xml:lang="en-US">Old</rdf:li><rdf:li xml:lang="fr">Vieux</rdf:li></rdf:Alt></dc:title>
 <crs:Look><rdf:Description crs:Name="Adobe Color"/></crs:Look></rdf:Description>
<rdf:Description rdf:about="" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:City="Oslo">
 <photoshop:DateCreated>2024-05-01T10:00:00.5</photoshop:DateCreated></rdf:Description>
</rdf:RDF></x:xmpmeta>'''


def foreign_and_damaged():
    raw = make_raw("lr.NEF")
    xmp = os.path.join(tmp, "lr.xmp")
    with open(xmp, "w", encoding="utf-8") as fh:
        fh.write(LIGHTROOM)
    save([raw], texts={"title": "Neu"}, shift=timedelta(days=-1))
    now = text(xmp)
    check("the Lightroom sidecar is used, not a second one", not os.path.exists(raw + ".xmp"))
    check("unknown fields are kept", all(f in now for f in
          ('Job="J-7"', 'GrainAmount="12"', "Adobe Color", 'City="Oslo"', 'Rating="-1"', "Vieux")), now)
    check("the default title and its copy change, the French one does not",
          now.count(">Neu<") == 2 and ">Old<" not in now, now)
    check("one time only, in every place", now.count("2024-04-30T10:00:00.5") == 3 and "2024-05-01" not in now, now)

    hurt = make_raw("hurt.NEF")
    save([hurt], texts={"title": "T"})
    path = RA.resolve_xmp_path(hurt)
    cut = text(path)[:-40].encode()
    with open(path, "wb") as fh:
        fh.write(cut)
    check("a damaged sidecar reads as the photo's own data", PI.load_photo_info(hurt).text("title") == "")
    result = save([hurt], texts={"caption": "C"})
    with open(path + ".damaged", "rb") as fh:
        check("the damaged one is kept beside the new one", fh.read() == cut and len(result.written) == 1)
    odd = make_raw("odd.NEF")
    save([odd], texts={"title": "a\x0bb\x00c\ud800", "caption": "x\x1fy"})
    check("characters XML cannot hold do not break the sidecar",
          PI.load_photo_info(odd).text("title") == "abc" and RA.load_rating_for_file(odd) == 0
          and not RA.sidecar_unreadable(odd))


def several():
    a = make_raw("m1.NEF")
    b = make_jpeg("m1.JPG", {"Exif.Image.Copyright": "© Me"}, {"Iptc.Application2.Caption": "from file"})
    c = make_jpeg("m2.JPG", {"Exif.Photo.DateTimeOriginal": "2024:01:01 00:00:00"})
    save([c], texts={"title": "Two"})
    infos = PI.load_photo_infos([a, b, c])
    check("differing fields are known", PI.common_text(infos, "title") is None
          and PI.common_text(infos, "caption") is None and PI.common_text(infos, "creator") == "")
    plan = PI.plan_changes(infos, PI.InfoChanges(texts={"creator": "Kim", "copyright": "© Me"}))
    check("a photo that has the text already is not written for it",
          [sorted(v) for _p, v in plan.writes] == [["copyright", "creator"], ["creator"], ["copyright", "creator"]], plan)
    PI.write_plan(plan)
    after = PI.load_photo_infos([a, b, c])
    check("untouched fields stay different", [i.text("title") for i in after] == ["", "", "Two"]
          and after[1].text("caption") == "from file", after)
    save([b], texts={"caption": ""})
    check("a text in the photo itself can be emptied", PI.load_photo_info(b).text("caption") == "")
    check("and the photo still has it", PI.read_file_info(b)[0]["caption"] == "from file")

    # One sidecar locked half way: a retry must not shift the others twice.
    if os.name == "nt":
        plan = PI.plan_changes(PI.load_photo_infos([a, b, c]), PI.InfoChanges(shift=timedelta(hours=2)))
        with open(RA.resolve_xmp_path(b), "rb"):
            result = PI.write_plan(plan)
        check("the locked one is reported, the rest are saved",
              [p for p, _r in result.failed] == [b] and len(result.written) == 2, result)
        check("its old sidecar is whole", PI.load_photo_info(b).capture_time.shown() == "2024-05-01 23:30:10")
        PI.write_plan(result.again)
        times = [i.capture_time.shown() for i in PI.load_photo_infos([a, b, c])]
        check("the retry finishes it, and nobody moved twice",
              times == ["2024-05-02 01:30:10", "2024-05-02 01:30:10", "2024-01-01 02:00:00"], times)

    save([a, b], set_to=datetime(2020, 2, 29, 12, 0, 1))
    check("an exact time for a RAW and its JPEG", {i.capture_time.shown() for i in PI.load_photo_infos([a, b])} == {"2020-02-29 12:00:01"})
    check("for sorting: one", PI.capture_time_override(a) == "2020:02:29 12:00:01")
    from common_image_loader import parse_capture_time_to_timestamp
    check("the app can parse it", parse_capture_time_to_timestamp(PI.capture_time_override(a))
          == datetime(2020, 2, 29, 12, 0, 1).timestamp())
    many = PI.capture_time_overrides([a, b, c, os.path.join(tmp, "none.JPG"), os.path.join(tmp, "lr.NEF")])
    # The +2 h shift above runs only on Windows, where a sidecar can be locked open.
    c_time = "2024:01:01 02:00:00" if os.name == "nt" else None
    expect = {
        a: "2020:02:29 12:00:01", b: "2020:02:29 12:00:01",
        os.path.join(tmp, "lr.NEF"): "2024:04:30 10:00:00",
    }
    if c_time:
        expect[c] = c_time
    check("for sorting: a folder", many == expect, many)
    save([c], shift=timedelta(minutes=1))
    shifted = "2024:01:01 02:01:00" if os.name == "nt" else "2024:01:01 00:01:00"
    check("the answer follows a new time", PI.capture_time_overrides([c]) == {c: shifted})

    bare = os.path.join(tmp, "bare.png")
    Image.new("RGB", (9, 9)).save(bare)
    plan = PI.plan_changes([PI.load_photo_info(bare)], PI.InfoChanges(shift=timedelta(days=1)))
    check("no time, nothing to shift", plan.no_time == [bare] and not plan.writes)
    save([bare], set_to=datetime(2021, 1, 2, 3, 4, 5))
    check("but one can be set", PI.capture_time_override(bare) == "2021:01:02 03:04:05")
    check("a shift past the last year is refused", PI.CaptureTime(datetime(9999, 12, 31)).moved(timedelta(days=2)) is None)
    stop = []
    result = PI.write_plan(PI.plan_changes(PI.load_photo_infos([a, b, c]), PI.InfoChanges(texts={"title": "Z"})),
                           progress=lambda d, _t: stop.append(d), cancel=lambda: len(stop) == 1)
    check("cancel stops between photos", result.cancelled and len(result.written) == 1 and len(result.again.writes) == 2)


def exports():
    src = make_jpeg("許功蓋/src.JPG", {"Exif.Image.Copyright": "Old owner"})
    check("nothing of its own: the export keeps the copied time", "capture_time" not in PI.info_for_export(src))
    long_name = "許" * 40
    save([src], texts={"title": "T, é " + "題" * 40, "caption": "two\nlines", "creator": "Lee, Ann; " + long_name,
                       "copyright": ""}, shift=timedelta(hours=1))
    values = PI.info_for_export(src)
    check("the values", values["capture_time"] == "2024-05-02T00:30:10.25+08:00" and values["copyright"] == "", values)
    pixels = np.random.default_rng(2).integers(0, 255, (48, 64, 3), np.uint8)
    for ext in ("jpg", "webp", "tif"):
        out = os.path.join(tmp, "許功蓋", "out." + ext)
        if ext == "tif":
            tifffile.imwrite(out, pixels.astype(np.uint16) * 257, photometric="rgb")
        else:
            Image.fromarray(pixels).save(out, quality=90)
        with exiv2_image(out, write=True) as img:
            img.modify_exif({**TAGS, "Exif.Image.Copyright": "Old owner"})
        load = tifffile.imread if ext == "tif" else (lambda p: np.asarray(Image.open(p)))
        before = load(out)
        check(f"{ext}: written", PI.write_info_to_export(out, values))
        check(f"{ext}: the picture is the same", np.array_equal(before, load(out)))
        with exiv2_image(out) as img:
            exif, xmp, iptc = img.read_exif(), img.read_xmp(), img.read_iptc()
        check(f"{ext}: EXIF", exif["Exif.Photo.DateTimeOriginal"] == "2024:05:02 00:30:10"
              and exif["Exif.Image.DateTime"] == "2024:05:02 00:30:10"
              and exif["Exif.Photo.OffsetTimeOriginal"] == "+08:00" and exif["Exif.Photo.SubSecTimeOriginal"] == "25"
              and exif["Exif.Image.ImageDescription"] == "two\nlines"
              and exif["Exif.Image.Artist"].startswith("Lee, Ann; 許") and "Exif.Image.Copyright" not in exif, exif)
        check(f"{ext}: XMP", xmp["Xmp.dc.title"]['lang="x-default"'] == values["title"]
              and xmp["Xmp.photoshop.DateCreated"] == values["capture_time"] and "Xmp.dc.rights" not in xmp, xmp)
        again, when = PI.read_file_info(out)
        check(f"{ext}: read back whole", again == {k: v for k, v in values.items() if v and k != "capture_time"}
              and when.xmp() == values["capture_time"], again)
        if ext == "jpg":
            check("jpg: IPTC, cut between characters", iptc["Iptc.Application2.Byline"] == ["Lee, Ann", "許" * 10]
                  and iptc["Iptc.Application2.TimeCreated"] == "00:30:10+08:00", iptc)
    broken = os.path.join(tmp, "broken.jpg")
    with open(broken, "wb") as fh:
        fh.write(b"not a picture")
    check("a file that cannot take it is reported", PI.write_info_to_export(broken, values) is False)


def dialog():
    from PyQt6.QtCore import QDate, QDateTime, Qt, QTime, QTimeZone
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import i18n
    from rawviewer_ui.photo_info_dialog import PhotoInfoDialog

    T = PI.CaptureTime.parse
    one = PI.PhotoInfo("x/a.NEF", {"title": "A", "creator": "Kim"}, {}, T("2024:05:01 23:30:10", "5"))
    two = PI.PhotoInfo("x/b.NEF", {"title": "B", "creator": "Kim"}, {}, T("2024:05:02 10:00:00"))
    dlg = PhotoInfoDialog(infos=[one, two])
    dlg.show()
    check("different values are said so", dlg.fields["title"].placeholderText() == "(different values)"
          and dlg.fields["title"].text() == "" and dlg.fields["creator"].text() == "Kim")
    check("nothing touched, nothing to save", not dlg.changes())
    check("no exact time for several", not dlg.moment.isVisible() and dlg.shift.isVisible())
    QTest.keyClicks(dlg.fields["title"], "x")
    QTest.keyClick(dlg.fields["title"], Qt.Key.Key_Backspace)
    check("typed and emptied: says that it removes", "removed" in dlg.fields["title"].placeholderText()
          and dlg.changes().texts == {"title": ""})
    dlg.fields["title"].undo(), dlg.fields["title"].undo()
    check("undone: different again", dlg.changes().texts == {}
          and dlg.fields["title"].placeholderText() == "(different values)", dlg.changes())
    QTest.keyClicks(dlg.fields["caption"], "Hi")
    dlg.amounts["hours"].setValue(1)
    check("an amount picks Shift by", dlg.shift.isChecked()
          and dlg.example.text() == "a.NEF: 2024-05-01 23:30:10 → 2024-05-02 00:30:10", dlg.example.text())
    dlg.direction.setCurrentIndex(1)
    dlg._refresh_time()
    got = dlg.changes()
    check("what is saved", got.texts == {"caption": "Hi"} and got.shift == timedelta(hours=-1), got)
    names = [w.accessibleName() for w in (*dlg.fields.values(), dlg.moment, dlg.direction, *dlg.amounts.values())]
    check("every field has a name", all(names), names)
    dlg.close()

    late = PI.PhotoInfo("x/c.NEF", {}, {}, T("9999:12:31 10:00:00"))
    dlg = PhotoInfoDialog(infos=[late])
    dlg.amounts["days"].setValue(3)
    check("an impossible date cannot be saved", not dlg.save_button.isEnabled())
    fixed = PI.PhotoInfo("x/c.NEF", {}, {"capture_time": "2024-03-10T02:00:00"}, T("2024:03:10 01:00:00"))
    dlg = PhotoInfoDialog(infos=[fixed])
    dlg.show()
    check("one photo: exact time and the way back", dlg.moment.isVisible() and dlg.original.isVisible())
    # 02:30 does not exist in New York or (31 March) in Berlin on that night.
    for d in (QDate(2024, 3, 10), QDate(2024, 3, 31)):
        dlg.moment.setDateTime(QDateTime(d, QTime(2, 30, 0), QTimeZone.utc()))
        check(f"02:30 stays 02:30 on {d.toString('yyyy-MM-dd')}", dlg.changes().set_to == datetime(d.year(), d.month(), d.day(), 2, 30))
    dlg.original.click()
    check("the way back", dlg.changes().use_file_time and dlg.example.text().endswith("→ 2024-03-10 01:00:00"), dlg.example.text())
    dlg.close()
    i18n.set_language("zh_TW")
    try:
        dlg = PhotoInfoDialog(infos=[PI.PhotoInfo("x/a.NEF", {"title": "Save"}, {}, None)])
        dlg.show()
        check("the user's words are never translated", dlg.fields["title"].text() == "Save" and not dlg.changes())
        dlg.close()
    finally:
        i18n.set_language("en")
    app.processEvents()


if not has_pyexiv2():
    print("SKIP  metadata library is not available")
    sys.exit(0)
for part in (sidecar_and_info, foreign_and_damaged, several, exports, dialog):
    print(f"-- {part.__name__}")
    part()
left = [f for r, _d, fs in os.walk(tmp) for f in fs if f.endswith(".tmp")]
check("no temporary files left", not left, left)
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "ok")
sys.exit(1 if FAILURES else 0)
