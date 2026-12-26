"""Batch rename: a RAW, its partner and all sidecars together, the whole batch or
nothing, nothing ever replaced, and Undo."""

import os
import sys
import tempfile
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"

import photo_rename as R  # noqa: E402
import raw_adjustments as RA  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def folder(*names):
    """Files that contain their own first name, to see where each one went."""
    d = tempfile.mkdtemp(prefix="ren_")
    for n in names:
        with open(os.path.join(d, n), "w", encoding="utf-8") as fh:
            fh.write(n)
    return d


def state(d):
    out = {}
    for n in os.listdir(d):
        with open(os.path.join(d, n), encoding="utf-8") as fh:
            out[n] = fh.read()
    return out


INFO = {"capture_time": "19:25:02 2020-07-18", "camera_model": "Canon EOS R5"}


def plan_for(d, names, template, **kw):
    sources = R.load_rename_sources([os.path.join(d, n) for n in names], info_for=lambda p: INFO)
    return sources, R.plan_batch(sources, template, **kw)


def attempt(sources, plan, **kw):
    try:
        return R.rename_photos(sources, plan, **kw), None
    except R.RenameError as exc:
        return None, exc


def names_and_pairs():
    d = folder("IMG_1.CR3", "img_1.jpg", "IMG_1.HEIC", "IMG_1.xmp", "img_1.jpg.xmp", "IMG_1.CR3.dop",
               "IMG_2.JPG", "IMG_2.JPG.xmp", "IMG_10.CR3", "note.txt")
    before = state(d)
    sources, plan = plan_for(d, ["IMG_2.JPG", "img_1.jpg", "IMG_1.CR3"], "{yyyy}-{mm}-{dd}_{hh}{min}{ss} 旅行 {camera} {seq}",
                             start=9, digits=4)
    check("two shots, in the order given", plan.ok and [n for n in plan.names] == [
        ("IMG_2.JPG", "2020-07-18_192502 旅行 Canon EOS R5 0009.JPG"),
        ("IMG_1.CR3", "2020-07-18_192502 旅行 Canon EOS R5 0010.CR3")], (plan.names, plan.problems))
    check("planning renames nothing", state(d) == before)
    steps = []
    record, error = attempt(sources, plan, progress=lambda n, t: steps.append((n, t)))
    a, b = "2020-07-18_192502 旅行 Canon EOS R5 0010", "2020-07-18_192502 旅行 Canon EOS R5 0009"
    want = {a + ".CR3": "IMG_1.CR3", a + ".jpg": "img_1.jpg", a + ".HEIC": "IMG_1.HEIC", a + ".xmp": "IMG_1.xmp",
            a + ".jpg.xmp": "img_1.jpg.xmp", a + ".CR3.dop": "IMG_1.CR3.dop", b + ".JPG": "IMG_2.JPG",
            b + ".JPG.xmp": "IMG_2.JPG.xmp", "IMG_10.CR3": "IMG_10.CR3", "note.txt": "note.txt"}
    check("RAW, partners and all sidecars share the new name", state(d) == want, (error, state(d)))
    check("progress to the end", steps[-1] == (8, 8), steps)
    check("the record can be split", len(record) == 8 and len(R.photo_moves(record)) == 4)
    R.undo_rename(record)
    check("undo gives every name back", state(d) == before, state(d))

    d = folder("a.jpg", "a.png", "a.xmp")
    sources, plan = plan_for(d, ["a.jpg"], "b")
    attempt(sources, plan)
    check("another photo of that name and the sidecar they share stay",
          state(d) == {"b.jpg": "a.jpg", "a.png": "a.png", "a.xmp": "a.xmp"}, state(d))


def several_folders():
    top = folder("a.CR3", "a.JPG", "b.jpg")
    sub = os.path.join(top, "日 1")
    os.makedirs(sub)
    for n in ("a.JPG", "a.JPG.xmp", "x_1.jpg"):
        with open(os.path.join(sub, n), "w") as fh:
            fh.write("sub " + n)

    def both():
        return {os.path.relpath(os.path.join(r, f), top): open(os.path.join(r, f)).read()
                for r, _d, fs in os.walk(top) for f in fs}

    before = both()
    paths = [os.path.join(top, "a.CR3"), os.path.join(sub, "a.JPG"), os.path.join(top, "b.jpg")]
    s = R.load_rename_sources(paths, info_for=lambda p: INFO)
    check("the same name in two folders is two shots", [g.photos for g in s.groups] == [["a.CR3", "a.JPG"], ["a.JPG"], ["b.jpg"]])
    check("a name taken in one folder only", R.plan_batch(s, "x_{seq}", digits=1, start=0).problems == ["x_1.JPG already exists"],
          R.plan_batch(s, "x_{seq}", digits=1, start=0).problems)
    plan = R.plan_batch(s, "y_{seq}", digits=1)
    record, error = attempt(s, plan)
    j = os.path.join
    check("each stays in its folder", both() == {
        "y_1.CR3": "a.CR3", "y_1.JPG": "a.JPG", "y_3.jpg": "b.jpg", j("日 1", "y_2.JPG"): "sub a.JPG",
        j("日 1", "y_2.JPG.xmp"): "sub a.JPG.xmp", j("日 1", "x_1.jpg"): "sub x_1.jpg"}, (error, both()))
    R.undo_rename(record)
    check("undo in every folder", both() == before)
    s = R.load_rename_sources(paths[:2], info_for=lambda p: INFO)
    check("the same new name in two folders is allowed", R.plan_batch(s, "same").ok)
    with open(os.path.join(sub, "a.JPG.xmp")) if os.name == "nt" else open(os.devnull):
        _r, error = attempt(s, R.plan_batch(s, "same"))
    if os.name == "nt":
        check("a lock in one folder undoes the other too", error is not None and both() == before, error)


def templates():
    d = folder("x {seq}.jpg", "y.jpg")
    both = ["x {seq}.jpg", "y.jpg"]
    s, plan = plan_for(d, both, "{name}_{seq}.{ext}", digits=1)
    check("the old name is text, not a template", [n for _o, n in plan.names] == ["x {seq}_1.jpg", "y_2.jpg"], plan)
    for template, digits, word in (
        ("", 3, "Type a name first"), ("   ", 3, "Type a name first"), ("...", 3, "empty"),
        ("Trip", 3, "More than one"), ("{foo}_{seq}", 3, "Unknown placeholder: {foo}"),
        ("{seq:4}_{seq}", 3, "Unknown placeholder: {seq:4}"), ("x" * 260 + "{seq}", 3, "too long"),
    ):
        plan = R.plan_batch(s, template, digits=digits)
        check(f"refused: {template[:20]!r}", not plan.ok and word in plan.problems[0], plan.problems)
    one = R.RenameSources(s.groups[1:], s.taken, s.staying)
    for word in ("CON", "com1", "LPT\u00b9", "nul.x"):
        check(f"{word} is a device on Windows", not R.plan_batch(one, word).ok)
    plan = R.plan_batch(s, 'a/b\\c:d*?"<>|\x07{seq}. ')
    check("characters a name cannot have are replaced", plan.ok and not set(plan.names[0][1]) & set('/\\:*?"<>|\x07'), plan.names)
    check("nothing to do is not a problem, and not a rename",
          not R.plan_batch(s, "{name}").ok and not R.plan_batch(s, "{name}").problems)
    os.utime(os.path.join(d, "y.jpg"), (datetime(2011, 2, 3, 4, 5).timestamp(),) * 2)
    s = R.load_rename_sources([os.path.join(d, "y.jpg")])
    check("no capture time: the file's own date; no camera: a plain word",
          R.plan_batch(s, "{yyyy}{mm}{dd}{hh}{min} {camera}").names[0][1] == "201102030405 camera.jpg", R.plan_batch(s, "{yyyy}{mm}{dd}{hh}{min} {camera}"))
    import photo_info
    photo_info.write_plan(photo_info.InfoPlan([(os.path.join(d, "y.jpg"), {"capture_time": "1999-12-31T23:59:58"})]))
    s = R.load_rename_sources([os.path.join(d, "y.jpg")], info_for=lambda p: INFO)
    check("a corrected time wins over the cached one", R.plan_batch(s, "{yyyy}{ss}").names[0][1] == "199958.jpg")


def swaps():
    d = folder("p_1.CR3", "p_1.CR3.xmp", "p_2.CR3", "p_2.xmp", "p_3.CR3")
    before = state(d)
    s, plan = plan_for(d, ["p_2.CR3", "p_3.CR3", "p_1.CR3"], "p_{seq}", digits=1)
    record, error = attempt(s, plan)
    check("names that move round", state(d) == {"p_1.CR3": "p_2.CR3", "p_1.xmp": "p_2.xmp", "p_2.CR3": "p_3.CR3",
          "p_3.CR3": "p_1.CR3", "p_3.CR3.xmp": "p_1.CR3.xmp"}, (error, state(d)))
    R.undo_rename(record)
    check("and back", state(d) == before, state(d))
    d = folder("img_1.jpg", "img_1.jpg.xmp")
    s, plan = plan_for(d, ["img_1.jpg"], "IMG_1")
    record, error = attempt(s, plan)
    check("only the case changes", sorted(os.listdir(d)) == ["IMG_1.jpg", "IMG_1.jpg.xmp"], (error, os.listdir(d)))
    R.undo_rename(record)
    check("the case changes back", sorted(os.listdir(d)) == ["img_1.jpg", "img_1.jpg.xmp"], os.listdir(d))


def taken():
    for other in ("b_2.jpg", "B_2.JPG", "b_2.jpg.xmp", "b_2.xmp", "b_2.CR3", "b_2.JPG.dop"):
        d = folder("a1.jpg", "a2.jpg", other)
        before = state(d)
        s, plan = plan_for(d, ["a1.jpg", "a2.jpg"], "b_{seq}", digits=1)
        check(f"{other} in the way: seen before starting", [p.lower() for p in plan.problems] == [f"{other.lower()} already exists"], plan.problems)
        _r, error = attempt(s, plan)
        check(f"{other}: nothing renamed", error is not None and state(d) == before)
    d = folder("a1.jpg", "a2.jpg", "b_2.txt")
    s, plan = plan_for(d, ["a1.jpg", "a2.jpg"], "b_{seq}", digits=1)
    check("an unrelated text file is not in the way", plan.ok, plan.problems)
    with open(os.path.join(d, "b_2.jpg.xmp"), "w") as fh:
        fh.write("late")
    before = state(d)
    _r, error = attempt(s, plan)
    check("a file that came while the dialog was open", "b_2.jpg.xmp already exists" in str(error) and state(d) == before, error)
    os.remove(os.path.join(d, "b_2.jpg.xmp"))
    with open(os.path.join(d, "a2.jpg.xmp"), "w") as fh:
        fh.write("late edit")
    attempt(s, plan)
    check("a sidecar saved while the dialog was open goes along", state(d).get("b_2.jpg.xmp") == "late edit", state(d))
    d = folder("a.CR3", "b.JPG")
    s, plan = plan_for(d, ["a.CR3", "b.JPG"], "same")
    check("two shots never become a false pair", not plan.ok and "More than one" in plan.problems[0], plan)


def failures_half_way():
    names = [f"n{i}.jpg" for i in range(6)] + ["n4.jpg.xmp"]
    d = folder(*names)
    before = state(d)
    s, plan = plan_for(d, names[:6], "z{seq}")
    if os.name == "nt":
        with open(os.path.join(d, "n4.jpg.xmp")):
            _r, error = attempt(s, plan)
        check("a locked sidecar stops it and all go back", state(d) == before
              and str(error) == "n4.jpg.xmp is in use, or its folder is read-only" and not error.stranded, (error, state(d)))
        s, plan = plan_for(d, names[:6], "n{seq}", start=1, digits=1)
        with open(os.path.join(d, "n4.jpg")):
            _r, error = attempt(s, plan)
        check("also in the middle of a swap", state(d) == before and str(error).startswith("n4.jpg is in use"), (error, state(d)))
    s, plan = plan_for(d, names[:6], "z{seq}")
    os.remove(os.path.join(d, "n5.jpg"))
    _r, error = attempt(s, plan)
    del before["n5.jpg"]
    check("a photo that is gone", state(d) == before and "n5.jpg is no longer there" == str(error), error)
    s, plan = plan_for(d, names[:5], "z{seq}")
    seen = []
    _r, error = attempt(s, plan, progress=lambda n, t: seen.append(n), cancel=lambda: len(seen) == 3)
    check("cancel puts everything back", isinstance(error, R.RenameCancelled) and state(d) == before, state(d))

    real = R._rename_one

    def stuck(src, dst):
        if os.path.basename(src) == "n3.jpg" or (os.path.basename(src) == "z001.jpg" and len(seen) > 3):
            raise PermissionError(13, "stuck")
        real(src, dst)

    seen.append(0)
    R._rename_one = stuck
    try:
        _r, error = attempt(s, plan)
    finally:
        R._rename_one = real
    check("a file that cannot go back is named", [tuple(map(os.path.basename, x)) for x in error.stranded] == [("z001.jpg", "n0.jpg")]
          and "z001.jpg" in str(error), error)


def undo_cases():
    d = folder("a.CR3", "a.JPG", "a.CR3.xmp", "c.JPG")
    s, plan = plan_for(d, ["a.CR3", "c.JPG"], "t{seq}")
    record, _e = attempt(s, plan)
    os.remove(os.path.join(d, "t001.CR3.xmp"))
    RA.write_rating_for_file(os.path.join(d, "t002.JPG"), 5)
    R.undo_rename(record)
    check("undo after a rating was set and a sidecar deleted", sorted(os.listdir(d)) == ["a.CR3", "a.JPG", "c.JPG", "c.JPG.xmp"], os.listdir(d))
    check("the rating came along", RA.load_rating_for_file(os.path.join(d, "c.JPG")) == 5)
    d = folder("a.JPG", "c.JPG")
    s, plan = plan_for(d, ["a.JPG", "c.JPG"], "t{seq}")
    record, _e = attempt(s, plan)
    with open(os.path.join(d, "c.JPG"), "w") as fh:
        fh.write("someone else")
    before = state(d)
    try:
        R.undo_rename(record)
        error = None
    except R.RenameError as exc:
        error = exc
    check("undo replaces nothing either", "c.JPG already exists" == str(error) and state(d) == before, error)


def edits_follow():
    d = folder("e1.CR3", "e2.CR3")
    RA.read_as_shot_temperature = lambda p: 5000.0
    e1, e2 = (os.path.join(d, n) for n in ("e1.CR3", "e2.CR3"))
    RA.write_xmp_adjustments_for_file(e1, {**RA.DEFAULT_ADJUSTMENTS, "Exposure2012": 0.5})
    RA.write_xmp_adjustments_for_file(e2, {**RA.DEFAULT_ADJUSTMENTS, "Exposure2012": 0.6})
    RA.load_adjustments_for_file(e1), RA.load_adjustments_for_file(e2)
    s, plan = plan_for(d, ["e2.CR3", "e1.CR3"], "e{seq}", digits=1)
    attempt(s, plan)
    check("the edits follow swapped photos, also in memory",
          (RA.load_adjustments_for_file(e1)["Exposure2012"], RA.load_adjustments_for_file(e2)["Exposure2012"]) == (0.6, 0.5))


def dialog():
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.rename_dialog import RenameDialog

    d = folder(*[f"k{i}.jpg" for i in range(7)], "Trip_001.xmp")
    s, _plan = plan_for(d, [f"k{i}.jpg" for i in range(7)], "x")
    dlg = RenameDialog(sources=s, prefs={"template": "{seq}", "start": 5, "digits": 2})
    dlg.show()
    lines = dlg.preview.text().split("\n")
    check("the first names are shown", lines[0] == "k0.jpg  →  05.jpg" and len(lines) == 6 and lines[-1] == "… +2", lines)
    check("remembered settings", dlg.values() == {"template": "{seq}", "start": 5, "digits": 2} and dlg.rename_button.isEnabled())
    dlg.template.clear()
    check("no name, no rename", not dlg.rename_button.isEnabled() and dlg.problem.text() == "Type a name first")
    QTest.keyClicks(dlg.template, "Trip_")
    check("the reason is shown", "More than one photo" in dlg.problem.text() and not dlg.rename_button.isEnabled())
    dlg.piece_buttons[-1].click()
    dlg.digits.setValue(3)
    dlg.start.setValue(1)
    check("a stray sidecar is in the way", dlg.problem.text() == "Trip_001.xmp already exists", dlg.problem.text())
    dlg.start.setValue(2)
    check("live again", dlg.rename_button.isEnabled() and dlg.plan().names[0][1] == "Trip_002.jpg" and not dlg.problem.text())
    check("fields have names", all(w.accessibleName() for w in (dlg.template, dlg.start, dlg.digits, *dlg.piece_buttons)))
    dlg.close()
    app.processEvents()


for part in (names_and_pairs, several_folders, templates, swaps, taken, failures_half_way, undo_cases, edits_follow, dialog):
    print(f"-- {part.__name__}")
    part()
print("FAILED: " + ", ".join(FAILURES) if FAILURES else "ok")
sys.exit(1 if FAILURES else 0)
