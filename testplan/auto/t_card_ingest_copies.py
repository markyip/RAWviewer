"""Card import: a second verified copy, renaming, and what happens when a drive fails."""

import builtins
import errno
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

import card_ingest as ci

FAILURES = []


def check(name, ok, detail=""):
    print(("  OK   " if ok else "  FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        FAILURES.append(name)


def put(path, data, when=1.7e9):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    os.utime(path, (when, when))
    return path


def get(path):
    with open(path, "rb") as f:
        return f.read()


def tree(root):
    """{relative path: content} of everything below ``root``."""
    out = {}
    for folder, _dirs, names in os.walk(root):
        for n in names:
            p = os.path.join(folder, n)
            out[os.path.relpath(p, root).replace("\\", "/")] = get(p)
    return out


def go(card, first, second="", **kw):
    if second:
        os.makedirs(second, exist_ok=True)
    kw.setdefault("subfolder_template", "")
    return ci.ingest_card_folder(card, first, second_dst_root=second, **kw)


class FaultyDrive:
    """While active, opening files goes through ``hook(path, mode, file)``."""

    def __init__(self, hook):
        self.hook = hook

    def __enter__(self):
        def fake(path, mode="r", *a, **k):
            fh = builtins.open(path, mode, *a, **k)
            return self.hook(str(path).replace("\\", "/"), mode, fh) or fh

        ci.open = fake
        return self

    def __exit__(self, *_):
        del ci.open


class Writer:
    """A file whose writes go through ``change(data)``."""

    def __init__(self, fh, change):
        self.fh, self.change = fh, change

    def write(self, data):
        return self.fh.write(self.change(data))

    def __getattr__(self, name):
        return getattr(self.fh, name)


def test_two_copies(d):
    card = f"{d}/card"
    put(f"{card}/A.CR3", os.urandom(2_500_000))  # more than one read
    put(f"{card}/A.JPG", b"jpg a" * 99)
    put(f"{card}/A.xmp", b"edits a")
    put(f"{card}/B.CR3", b"raw b" * 99)
    put(f"{card}/B.CR3.xmp", b"stars b")
    reads = []

    def hook(path, mode, fh):
        if path.startswith(card) and "r" in mode:
            reads.append(os.path.basename(path))

    with FaultyDrive(hook):
        s = go(card, f"{d}/1", f"{d}/2")
    check("both copies are complete", tree(f"{d}/1") == tree(card) == tree(f"{d}/2"))
    check("both are counted", (s.copied, s.second.copied, s.verified_twice, s.failed, s.second.failed)
          == (3, 3, 3, 0, 0), s)
    check("each photo was read from the card once",
          sorted(reads) == sorted(os.listdir(card)), reads)
    check("file dates are kept", os.path.getmtime(f"{d}/2/B.CR3") == 1.7e9)
    s = go(card, f"{d}/1", f"{d}/2")
    check("the second run skips both",
          (s.copied, s.skipped_existing, s.second.copied, s.second.skipped_existing, s.verified_twice)
          == (0, 3, 0, 3, 3), s)
    reads.clear()
    with FaultyDrive(hook):
        s = go(card, f"{d}/1", f"{d}/later")
    check("a second copy can be added later", tree(f"{d}/later") == tree(card), s)
    check("and counts apart", (s.copied, s.skipped_existing, s.second.copied, s.verified_twice)
          == (0, 3, 3, 3), s)
    s = go(card, f"{d}/x1", f"{d}/x2", verify_sha256=False)
    check("unverified copies are never called verified", (s.second.copied, s.verified_twice) == (3, 0), s)
    s = go(card, f"{d}/dated", f"{d}/dated2", subfolder_template="{date}")
    check("date folders are the same in both", sorted(tree(f"{d}/dated")) == sorted(tree(f"{d}/dated2"))
          and "/" in next(iter(tree(f"{d}/dated"))))
    s = ci.ingest_card_folder(card, f"{d}/one", subfolder_template="")
    check("without a second folder there is no second result", s.second is None and s.copied == 3)


def test_failing_drive(d):
    card = f"{d}/card"
    for i in range(6):
        put(f"{card}/P{i}.JPG", b"photo %d" % i * 500)
    second = f"{d}/2"

    def full(path, mode, fh):
        if path.startswith(second) and "x" in mode and "P0" not in path:
            def change(data):
                fh.write(data[:10])
                raise OSError(errno.ENOSPC, "No space left on device")
            return Writer(fh, change)

    with FaultyDrive(full):
        s = go(card, f"{d}/1", second)
    check("the first copy completes when the second drive fills up",
          tree(f"{d}/1") == tree(card) and s.copied == 6 and not s.failed, s)
    check("the files without a second copy are named",
          [os.path.basename(p) for p in s.second.missing] == [f"P{i}.JPG" for i in range(1, 6)]
          and s.verified_twice == 1, s)
    check("nothing half written stays on the second drive", list(tree(second)) == ["P0.JPG"], tree(second).keys())
    check("the reason is given", "No space" in s.second.errors[0], s.second.errors)

    # Pulled out after the second photo.
    second = f"{d}/3"

    def unplug(i, _n, _name):
        if i == 2:
            shutil.rmtree(second)

    s = go(card, f"{d}/1b", second, progress_cb=unplug)
    check("the first copy completes when the second drive is pulled out", tree(f"{d}/1b") == tree(card))
    check("all later files are listed", len(s.second.missing) == 4 and s.verified_twice == 2, s)
    check("the lost folder is not made again", not os.path.exists(second))

    s = ci.ingest_card_folder(card, f"{d}/1c", subfolder_template="", second_dst_root=f"{d}/absent")
    check("a missing second drive", s.copied == 6 and len(s.second.missing) == 6
          and s.verified_twice == 0 and not os.path.exists(f"{d}/absent"), s)

    # The first drive fails: the second copy still counts, and it says so.
    first = f"{d}/1d"

    def first_bad(path, mode, fh):
        if path.startswith(first) and "x" in mode and "P1" in path:
            def change(data):
                raise OSError(errno.EIO, "Input/output error")
            return Writer(fh, change)

    with FaultyDrive(first_bad):
        s = go(card, first, f"{d}/4")
    check("a failed first copy is reported", [os.path.basename(p) for p in s.missing] == ["P1.JPG"]
          and s.failed == 1 and s.second.copied == 6 and s.verified_twice == 5, s)

    # Damaged while written: found by reading back.
    second = f"{d}/5"

    def flip(path, mode, fh):
        if path.startswith(second) and "x" in mode and "P2" in path:
            return Writer(fh, lambda data: b"X" + data[1:])

    with FaultyDrive(flip):
        s = go(card, f"{d}/1e", second)
    check("a damaged second copy is found", [os.path.basename(p) for p in s.second.missing] == ["P2.JPG"]
          and "SHA-256" in s.second.errors[0] and s.verified_twice == 5 and s.copied == 6, s)
    check("and removed", not any("P2" in n for n in tree(second)), tree(second).keys())

    # A photo that cannot be read has no copy at all.
    def unreadable(path, mode, fh):
        if path.startswith(card) and "P3" in path:
            fh.close()
            raise OSError(errno.EIO, "Card error")

    with FaultyDrive(unreadable):
        s = go(card, f"{d}/1f", f"{d}/6")
    check("an unreadable photo is missing in both", (s.failed, s.second.failed, s.copied) == (1, 1, 5), s)

    # Damaged later on the first drive, start and end intact.
    big = put(f"{d}/cardb/BIG.CR3", os.urandom(1_200_000))
    go(f"{d}/cardb", f"{d}/1g", f"{d}/7")
    raw = bytearray(get(big))
    raw[600_000] ^= 1
    put(f"{d}/7/BIG.CR3", bytes(raw))
    s = go(f"{d}/cardb", f"{d}/1g", f"{d}/7")
    check("an old damaged copy does not count as imported", s.second.copied == 1
          and get(f"{d}/7/BIG_1.CR3") == get(big) and get(f"{d}/7/BIG.CR3") == bytes(raw), s)


def test_space(d):
    card = f"{d}/card"
    for i in range(3):
        put(f"{card}/P{i}.JPG", b"%d" % i * 1000)
    first, second = f"{d}/1", f"{d}/2"
    os.makedirs(first)
    os.makedirs(second)
    usage = shutil.disk_usage
    room = {first: 10**12, second: 10**12}

    def fake_usage(path):
        p = str(path).replace("\\", "/")
        return type(usage(d))(10**12, 0, next((v for k, v in room.items() if p.startswith(k)), 10**12))

    ci.shutil.disk_usage = fake_usage
    try:
        files = ci.discover_ingest_files(card)
        check("enough room", ci.check_free_space(files, first, second, subfolder_template="") == [])
        room[second] = 500
        short = ci.check_free_space(files, first, second, subfolder_template="")
        check("a full second drive is found before the start",
              len(short) == 1 and short[0].second and short[0].folder == second, short)
        s = go(card, first, second)
        check("the first copy still completes", s.copied == 3 and len(s.second.missing) == 3
              and tree(second) == {}, s)
        # One drive for both, with room for one copy: the first one gets it.
        room[second] = room[first] = 5 * 128 * 1024
        short = ci.check_free_space(files, f"{first}/c", second, subfolder_template="")
        check("two copies on one drive are added up", len(short) == 1 and short[0].both and short[0].second, short)
        s = go(card, f"{first}/c", second)
        check("and the first copy goes first", s.copied == 3 and len(s.second.missing) == 3, s)
        room[first] = 500
        s = go(card, f"{first}/new", second)
        check("no room for the first copy: nothing is started",
              s.not_started and s.copied == 0 and tree(f"{first}/new") == {}, s)
        check("photos already there need no room",
              ci.check_free_space(files, first, subfolder_template="") == [])
    finally:
        ci.shutil.disk_usage = usage


def test_rename(d):
    card = f"{d}/card"
    put(f"{card}/100/IMG_1.CR3", b"raw 1" * 99)
    put(f"{card}/100/IMG_1.JPG", b"jpg 1" * 99)
    put(f"{card}/100/IMG_1.xmp", b"edits 1")
    put(f"{card}/100/IMG_1.JPG.xmp", b"stars 1")
    put(f"{card}/100/IMG_2.CR3", b"raw 2" * 99)
    put(f"{card}/101/IMG_1.CR3", b"RAW 3" * 99)
    tpl = "Trip_{seq}"
    a, b = f"{d}/1", f"{d}/2"
    s = go(card, a, b, name_template=tpl)
    want = {
        "Trip_001.CR3": b"raw 1" * 99,
        "Trip_001.JPG": b"jpg 1" * 99,
        "Trip_001.xmp": b"edits 1",
        "Trip_001.JPG.xmp": b"stars 1",
        "Trip_002.CR3": b"raw 2" * 99,
        "Trip_003.CR3": b"RAW 3" * 99,
    }
    check("RAW, JPEG and sidecars share the new name", tree(a) == want, sorted(tree(a)))
    check("both copies have the same names", tree(b) == want, sorted(tree(b)))
    check("a new name alone is not a clash", s.renamed == 0 and s.verified_twice == 4, s)
    s = go(card, a, b, name_template=tpl)
    check("the same card again is recognised",
          (s.copied, s.skipped_existing, s.second.skipped_existing) == (0, 4, 4) and tree(a) == want, s)
    s = go(card, a, name_template="{name}-{camera}-{yyyy}")
    check("also with another template", (s.copied, s.skipped_existing) == (0, 4) and tree(a) == want, s)
    s = go(card, a, match_content=True)
    check("also without one", (s.copied, s.skipped_existing) == (0, 4) and tree(a) == want, s)
    put(f"{card}/101/IMG_9.CR3", b"new 9" * 99)
    s = go(card, a, b, name_template=tpl)
    check("new photos go on counting", s.copied == 1 and s.skipped_existing == 4
          and get(f"{a}/Trip_004.CR3") == get(f"{b}/Trip_004.CR3") == b"new 9" * 99, sorted(tree(a)))

    # Another photo has the name in one of the folders only.
    c, e = f"{d}/3", f"{d}/4"
    put(f"{e}/X.CR3", b"someone else's")
    s = go(f"{card}/101", c, e, name_template="X", files=[f"{card}/101/IMG_1.CR3".replace("/", os.sep)])
    check("a clash in one folder renames in both", s.copied == 1 and s.renamed == 1
          and sorted(tree(c)) == ["X_1.CR3"] and sorted(tree(e)) == ["X.CR3", "X_1.CR3"]
          and get(f"{e}/X.CR3") == b"someone else's", (sorted(tree(c)), sorted(tree(e))))
    # A name in use by another photo's RAW is no name for a JPEG.
    put(f"{d}/5/X.CR3", b"other raw")
    put(f"{d}/6/X.xmp", b"old edits")
    put(f"{d}/cardj/J.JPG", b"jpeg only")
    go(f"{d}/cardj", f"{d}/5", name_template="X")
    go(f"{d}/cardj", f"{d}/6", name_template="X")
    check("no false pairs", sorted(tree(f"{d}/5")) == ["X.CR3", "X_1.JPG"]
          and sorted(tree(f"{d}/6")) == ["X.xmp", "X_1.JPG"], (tree(f"{d}/5"), tree(f"{d}/6")))
    # RAW first, JPEG in a later import: still a pair.
    raws = [p for p in ci.discover_ingest_files(card) if p.endswith(".CR3")]
    go(card, f"{d}/7", name_template="{seq}-x", counter_start=20, files=raws)
    go(card, f"{d}/7", name_template="{seq}-x", counter_start=20)
    names = sorted(tree(f"{d}/7"))
    check("a JPEG imported later joins its RAW", "020-x.CR3" in names and "020-x.JPG" in names, names)
    # One name for all: many clashes.
    for i in range(30):
        put(f"{d}/cardm/M{i:02d}.JPG", b"%02d" % i)
    s = go(f"{d}/cardm", f"{d}/8", name_template="Same")
    check("one name for many photos", s.copied == 30 and sorted(tree(f"{d}/8").values())
          == [b"%02d" % i for i in range(30)] and "Same_29.JPG" in tree(f"{d}/8"), s)
    s = go(f"{d}/cardm", f"{d}/8", name_template="Same")
    check("and again", (s.copied, s.skipped_existing) == (0, 30), s)
    # The names both folders gave earlier differ: nothing is copied twice.
    put(f"{d}/9/M00.JPG", b"different")
    os.makedirs(f"{d}/10")
    one = [f"{d}/cardm/M00.JPG"]
    go(f"{d}/cardm", f"{d}/10", files=one)
    s = go(f"{d}/cardm", f"{d}/10", f"{d}/9", files=one)
    check("the first copy is not doubled for a clash on the second drive",
          list(tree(f"{d}/10")) == ["M00.JPG"] and tree(f"{d}/9") == {"M00.JPG": b"different", "M00_1.JPG": b"00"}, s)


def test_names(d):
    p = put(f"{d}/IMG_7.NEF", b"x")
    meta = ci.ShotMeta(1.7e9, "NIKON Z 8 {x}/II")
    import datetime

    day = datetime.datetime.fromtimestamp(1.7e9)
    stem = ci.import_stem("{yyyy}{mm}{dd}-{hh}{min}{ss}_{name}_{camera}_{seq}", p, seq=7, meta=meta)
    check("all placeholders", stem == day.strftime("%Y%m%d-%H%M%S") + "_IMG_7_NIKON Z 8 x_II_007", stem)
    for tpl, want in (("a/b:c?", "a_b_c_"), ("CON", "_CON"), (" .x. ", "x"), ("{name}.{ext}", "IMG_7"),
                      ("", "IMG_7"), ("v1.2 {name}", "v1.2 IMG_7")):
        got = ci.import_stem(tpl, p, meta=meta)
        check(f"name from {tpl!r}", got == want, got)
    check("very long names are cut", len(ci.import_stem("照" * 300, p).encode()) <= 180)
    check("unknown placeholders", ci.unknown_placeholders("{name} {foo} {Seq}") == ["{foo}", "{Seq}"])


def test_cancel(d):
    card = f"{d}/card"
    put(f"{card}/A.CR3", b"a" * 3_000_000)
    put(f"{card}/B.CR3", b"b" * 3_000_000)
    for polls in range(1, 24):
        left = [polls]

        def cancel():
            left[0] -= 1
            return left[0] < 0

        a, b = f"{d}/1_{polls}", f"{d}/2_{polls}"
        s = go(card, a, b, name_template="N_{seq}", cancel_check=cancel)
        ta, tb = tree(a), tree(b)
        ok = (ta == tb and all(len(v) == 3_000_000 for v in ta.values())
              and s.copied == len(ta) == s.verified_twice == s.processed)
        if not ok or (not s.cancelled and len(ta) != 2):
            check(f"cancel at poll {polls} leaves whole files only", False, (s, list(ta), list(tb)))
            return
    check("a cancel at any moment leaves whole files only", True)


def test_destinations(d):
    card = f"{d}/card"
    put(f"{card}/DCIM/A.JPG", b"a")
    first = f"{d}/lib"
    os.makedirs(f"{first}/sub")
    os.makedirs(f"{d}/library2")

    def refused(second, src=card, dst=first):
        try:
            go(src, dst, second)
        except ci.IngestDestinationError:
            return True
        return False

    check("the same folder is refused", refused(first) and refused(first + "/") and refused(f"{first}/sub/.."))
    check("inside the first folder is refused", refused(f"{first}/sub"))
    check("the card is refused", refused(card) and refused(f"{card}/DCIM") and refused(card, src=f"{card}/DCIM"))
    if sys.platform in ("win32", "darwin"):
        check("letter case makes no difference", refused(first.replace("lib", "LIB")))
    link = f"{d}/link"
    try:
        if sys.platform == "win32":
            subprocess.run(["cmd", "/c", "mklink", "/J", link.replace("/", "\\"), first.replace("/", "\\")],
                           check=True, capture_output=True)
        else:
            os.symlink(first, link)
        check("a link to the first folder is refused", refused(link) and refused(f"{link}/sub"))
    except (OSError, subprocess.CalledProcessError) as exc:
        check("a link could be made", False, exc)
    check("nothing was copied", tree(first) == {})
    check("a name that only starts alike is fine", not refused(f"{d}/library2"))


def main():
    tests = (test_two_copies, test_failing_drive, test_space, test_rename, test_names, test_cancel,
             test_destinations)
    with tempfile.TemporaryDirectory(prefix="rv_card_") as root:
        for test in tests:
            print(test.__name__)
            d = os.path.join(root, test.__name__).replace("\\", "/")
            os.makedirs(d)
            test(d)
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
