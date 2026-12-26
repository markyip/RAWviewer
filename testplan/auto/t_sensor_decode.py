"""Our own ARW, NEF, DNG and CR3 reader: the same samples as LibRaw, and no damaged picture let through."""

import ctypes
import glob
import logging
import os
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "testplan" / "auto")]

import numpy as np  # noqa: E402

import nikon_check as nc  # noqa: E402
import sensor_decode as sd  # noqa: E402
from t_nikon_check import code, nef  # noqa: E402

FAILED = False


def check(name, ok, detail=""):
    global FAILED
    FAILED |= not ok
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


if getattr(sd.get_rust_core(), "rv_lossless_jpeg_tiles", None) is None:
    print("SKIP  Rust core not built")
    sys.exit(0)

logging.disable(logging.WARNING)  # one line per damaged file otherwise
rng = np.random.default_rng(3)
tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "a.nef")


def read(raw, shape):
    Path(path).write_bytes(raw)
    return sd.read_mosaic(path, *shape)


# ---- Nikon
pictures = {}
for bps, order, shape in ((14, "<", (900, 1502)), (12, ">", (64, 66)), (14, ">", (5, 7)), (12, "<", (2, 2)), (14, "<", (3, 2))):
    top = (1 << bps) - 1
    px = np.clip(rng.normal(top / 2, top / 5, shape), 0, top).astype(np.uint16)
    px[: shape[0] // 2] = 700 + rng.integers(0, 9, (shape[0] // 2, shape[1]))
    pictures[f"noise {bps} bit {shape}"] = (px, bps, order)
pictures["flat"] = (np.full((900, 1500), 1008, np.uint16), 14, "<")
pictures["narrow"] = (rng.integers(0, 16384, (40000, 2)).astype(np.uint16), 14, "<")
stripes = np.zeros((700, 1501), np.uint16)
stripes[:, ::3] = 16383
pictures["black and white stripes"] = (stripes, 14, "<")
for name, (px, bps, order) in pictures.items():
    raw = nef(px, bps, order)
    got = read(raw, px.shape)
    check(f"NEF {name}: every sample right ({len(raw)} bytes)", got is not None and np.array_equal(got, px))

threads = sd._effective_threads
for name in ("noise 14 bit (900, 1502)", "flat", "black and white stripes"):
    px, bps, order = pictures[name]
    raw = nef(px, bps, order)
    for n in (1, 3, 16):
        sd._effective_threads = lambda _: n
        got = read(raw, px.shape)
        check(f"NEF {name}: the same on {n} threads", got is not None and np.array_equal(got, px))
    sd._effective_threads = threads

# Whatever passes must be a picture that codes back to exactly this file.
for name in ("noise 14 bit (900, 1502)", "noise 12 bit (64, 66)", "flat"):
    px, bps, order = pictures[name]
    raw = nef(px, bps, order)
    wrong = passed = 0
    for i in range(150):
        bad = bytearray(raw)
        for _ in range(1 + i % 3):
            bad[int(rng.integers(200, len(raw)))] ^= 1 << int(rng.integers(8))
        got = read(bytes(bad), px.shape)
        if got is not None:
            passed += 1
            if not nc.LosslessNef.read(path, *px.shape).matches(got):
                tail = np.array_equal(got, px)  # only the unused last bits differ
                wrong += not tail
    check(f"NEF {name}: 150 damaged files, none decoded wrongly", wrong == 0, f"{wrong} of {passed} passed")
px, bps, order = pictures["noise 14 bit (900, 1502)"]
raw = nef(px, bps, order)
check("NEF cut short is refused", read(raw[:-5000], px.shape) is None)
check("NEF of another size is refused", read(raw, (px.shape[0], px.shape[1] + 2)) is None)
for part in (0, 1, 7, 8, 40, 150, 199):
    if read(raw[:part], px.shape) is not None:
        check(f"NEF of {part} bytes is refused", False)
empty = bytearray(raw)
empty[200 + 60000 : 200 + 400000] = bytes(340000)
check("NEF with a gap of zeros is refused", read(bytes(empty), px.shape) is None)



def nef_as(data, w, h, bps, tags, table=b""):
    """A NEF of ``data`` whose maker notes hold ``tags``; ``table`` follows them at 0x1000 of the notes."""
    raw = bytearray(nef(np.zeros((2, 2), np.uint16), bps))[:200]
    struct.pack_into("<I", raw, 40 + 8, w)  # width, height, strip offset and size
    struct.pack_into("<I", raw, 40 + 12 + 8, h)
    struct.pack_into("<I", raw, 40 + 48 + 8, 8192)
    struct.pack_into("<I", raw, 40 + 60 + 8, len(data))
    note = b"Nikon\0\2\0\0\0II" + struct.pack("<HI", 42, 8)
    note += struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) + bytes(4)
    raw = raw[:134] + note.ljust(10 + 0x1000, b"\0") + table
    return bytes(raw.ljust(8192, b"\0")) + data


# ---- Nikon, lossy: fewer steps, and a curve that gives the real values
start = (100, 101, 102, 103)
for bps, version, steps in ((14, b"D@", 4096), (14, b"D ", 16384)):
    size = 257
    at = np.arange(size) / (size - 1)
    knots = (at * at * 15000).astype(np.uint16)
    by_hand_curve = np.zeros(steps, np.uint16)
    step = steps // (size - 1)
    for i in range(steps):
        k, part = divmod(i, step)
        by_hand_curve[i] = (int(knots[k]) * (step - part) + int(knots[k + 1]) * part) // step
    table = version + struct.pack("<4H", *start) + struct.pack("<H", size) + knots.astype("<u2").tobytes()
    table = table.ljust(562, b"\0") + bytes(2)
    px = np.clip(rng.normal(900, 40, (420, 902)), 0, steps - 1).astype(np.uint16)
    px[7, 7] = steps - 2
    data = code(px, start, bps, nc._LOSSY_CODES)
    raw = nef_as(data, 902, 420, bps, [(0x96, 7, len(table), 0x1000)], table)
    got = read(raw, px.shape)
    check(f"NEF lossy, {steps} steps: every sample right", got is not None and np.array_equal(got, by_hand_curve[px]),
          "refused" if got is None else f"{(got != by_hand_curve[px]).sum()} wrong")
    check(f"NEF lossy, {steps} steps, is not taken for a lossless one", nc.LosslessNef.read(path, *px.shape) is None)
    split = bytearray(raw)
    struct.pack_into("<H", split, 134 + 10 + 0x1000 + 562, 200)
    check(f"NEF lossy, {steps} steps, that changes code part-way is left to LibRaw", read(bytes(split), px.shape) is None)
    check(f"NEF lossy, {steps} steps, cut short, is refused", read(raw[:-50], px.shape) is None)

# ---- Nikon, not compressed: 14-bit samples side by side, rows padded
px = rng.integers(0, 16384, (60, 128)).astype(np.uint16)
lines = [sum(v << 14 * i for i, v in enumerate(row)).to_bytes(224, "little") + bytes(8) for row in px.tolist()]
raw = nef_as(b"".join(lines), 128, 60, 14, [(0x93, 3, 1, 10)])
got = read(raw, px.shape)
check("NEF uncompressed: every sample right", got is not None and np.array_equal(got, px))
check("NEF uncompressed, cut short, is refused", read(raw[:-1], px.shape) is None)

# ---- DNG: lossless JPEG tiles
path = os.path.join(tmp.name, "a.dng")


def jpeg(px, parts, predictor, bits):
    """One lossless JPEG, by the standard, as a string of 0s and 1s."""
    h, w = px.shape
    counts = [0, 1, 5, 1, 1, 1, 1, 1, 1, 1, 0, 3, 1, 0, 0, 0]  # 17 lengths, up to 13 bits
    sizes = [5, 4, 3, 6, 2, 7, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    table, value, k = {}, 0, 0
    for i, n in enumerate(counts):
        value <<= 1
        for size in sizes[k : k + n]:
            table[size] = format(value, f"0{i + 1}b")
            value += 1
        k += n
    v, out = px.astype(int).tolist(), []
    for y in range(h):
        for x in range(w):
            if x < parts:
                guess = v[y - 1][x] if y else 1 << (bits - 1)
            else:
                a = v[y][x - parts]
                b, c = (v[y - 1][x], v[y - 1][x - parts]) if y else (0, 0)
                guess = [0, a, b, c, a + b - c, a + ((b - c) >> 1), b + ((a - c) >> 1), (a + b) >> 1][predictor if y else 1]
            d = (v[y][x] - guess + 32767 & 0xFFFF) - 32767
            n = abs(d).bit_length()
            out.append(table[n])
            if 0 < n < 16:
                out.append(format(d if d > 0 else d + (1 << n) - 1, f"0{n}b"))
    bitsy = "".join(out)
    bitsy += "1" * (-len(bitsy) % 8)
    body = int(bitsy, 2).to_bytes(len(bitsy) // 8, "big").replace(b"\xff", b"\xff\0")
    head = b"\xff\xd8\xff\xc3" + struct.pack(">HBHHB", 8 + 3 * parts, bits, h, w // parts, parts)
    head += b"".join(bytes([c, 0x11, 0]) for c in range(parts))
    head += b"\xff\xc4" + struct.pack(">HB", 19 + 17, 0) + bytes(counts) + bytes(sizes)
    head += b"\xff\xda" + struct.pack(">HB", 6 + 2 * parts, parts) + b"".join(bytes([c, 0]) for c in range(parts))
    return head + bytes([predictor, 0, 0]) + body + b"\xff\xd9"


def dng(px, tw, th, order="<", parts=2, predictor=1, bits=16, extra=()):
    h, w = px.shape
    down, across = -(-h // th), -(-w // tw)
    full = np.pad(px, ((0, down * th - h), (0, across * tw - w)), "edge")
    tiles = [jpeg(full[y : y + th, x : x + tw], parts, predictor, bits)
             for y in range(0, down * th, th) for x in range(0, across * tw, tw)]
    n, at = len(tiles), 1000 + 8 * len(tiles)
    starts = [at + sum(map(len, tiles[:i])) for i in range(n)]
    lists = struct.pack(f"{order}{n}I", *starts) + struct.pack(f"{order}{n}I", *map(len, tiles))
    first = (starts[0], len(tiles[0])) if n == 1 else (1000, 1000 + 4 * n)
    short = 1 if order == "<" else 1 << 16
    tags = [(0x100, 4, 1, w), (0x101, 4, 1, h), (0x102, 3, 1, 16 * short), (0x103, 3, 1, 7 * short),
            (0x106, 3, 1, 32803 * short), (0x115, 3, 1, short), (0x142, 4, 1, tw), (0x143, 4, 1, th),
            (0x144, 4, n, first[0]), (0x145, 4, n, first[1]), *extra]
    head = (b"II" if order == "<" else b"MM") + struct.pack(order + "HI", 42, 8)
    head += struct.pack(order + "HHHII", 1, 0x14A, 4, 1, 26) + bytes(4)
    head += struct.pack(order + "H", len(tags)) + b"".join(struct.pack(order + "HHII", *t) for t in tags) + bytes(4)
    return head.ljust(1000, b"\0") + lists + b"".join(tiles)


px = np.clip(rng.normal(9000, 300, (70, 100)), 0, 65535).astype(np.uint16)
px[::9, ::7] = 65535  # long runs of ones, and the largest differences
px[4::9, 3::7] = 0
for predictor in range(1, 8):
    got = read(dng(px, 32, 48, predictor=predictor), px.shape)
    check(f"DNG with rule {predictor}: every sample right", got is not None and np.array_equal(got, px))
for order, parts, tw, th in ((">", 2, 32, 48), ("<", 1, 48, 32), ("<", 4, 64, 80), ("<", 2, 100, 70)):
    got = read(dng(px, tw, th, order, parts), px.shape)
    check(f"DNG {order} {parts} parts, tiles {tw}x{th}: every sample right", got is not None and np.array_equal(got, px))
small = (px >> 2).astype(np.uint16)
got = read(dng(small, 32, 48, bits=14), px.shape)
check("DNG of 14 bits: every sample right", got is not None and np.array_equal(got, small))
raw = dng(px, 32, 48)
for n in (1, 3):
    sd._effective_threads = lambda _: n
    check(f"DNG: the same on {n} threads", np.array_equal(read(raw, px.shape), px))
sd._effective_threads = threads
check("DNG cut short is refused", read(raw[:-3], px.shape) is None)
check("DNG of another size is refused", read(raw, (70, 102)) is None)
check("DNG with a value table is left to LibRaw", read(dng(px, 32, 48, extra=[(0xC618, 3, 1, 5)]), px.shape) is None)
survived = 0
for i in range(400):  # damage may change samples, as with any JPEG, but never more than that
    bad = bytearray(raw)
    for _ in range(1 + i % 3):
        bad[int(rng.integers(0, len(raw)))] ^= 1 << int(rng.integers(8))
    got = read(bytes(bad), px.shape)
    survived += got is None or got.shape == px.shape
check("DNG: 400 damaged files read or refused, never worse", survived == 400)

# ---- Sony
points = (8000, 10400, 12900, 14100)


def arw(data, w, h, bps, kind):
    head = b"II" + struct.pack("<HI", 42, 8) + struct.pack("<HHHII", 1, 0x14A, 4, 1, 26) + bytes(4)
    tags = [(0x100, 4, 1, w), (0x101, 4, 1, h), (0x102, 3, 1, bps), (0x103, 3, 1, kind), (0x111, 4, 1, 200),
            (0x117, 4, 1, len(data)), (0x7010, 3, 4, 150)]
    head += struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags) + bytes(4)
    head = head.ljust(150, b"\0") + struct.pack("<4H", *points)
    return head.ljust(200, b"\0") + data


def by_hand(data, w, h):
    """The published layout, one sample at a time."""
    curve = np.arange(0x4001)
    ends = [0, *(p >> 2 & 0xFFF for p in points), 4095]
    for i in range(5):
        for j in range(ends[i] + 1, ends[i + 1] + 1):
            curve[j] = curve[j - 1] + (1 << i)
    out = np.zeros((h, w), np.uint16)
    for y in range(h):
        row = data[y * w : (y + 1) * w] + bytes(2)
        for at in range(0, w, 16):
            head = int.from_bytes(row[at : at + 4], "little")
            top, low, i_top, i_low = head & 0x7FF, head >> 11 & 0x7FF, head >> 22 & 15, head >> 26 & 15
            shift = 0
            while shift < 4 and 0x80 << shift <= top - low:
                shift += 1
            bit = 30
            for i in range(16):
                if i == i_top:
                    v = top
                elif i == i_low:
                    v = low
                else:
                    b = at + (bit >> 3)
                    v = min((((row[b] | row[b + 1] << 8) >> (bit & 7) & 0x7F) << shift) + low, 0x7FF)
                    bit += 7
                out[y, at // 32 * 32 + (at // 16 % 2) + i * 2] = curve[v << 1]
    return out


path = os.path.join(tmp.name, "a.arw")
w, h = 128, 60
data = rng.integers(0, 256, w * h, dtype=np.uint8).tobytes()  # any bytes at all are a valid picture
got = read(arw(data, w, h, 12, 32767), (h, w))
check("ARW compressed: every sample right", got is not None and np.array_equal(got, by_hand(data, w, h)))
check("ARW compressed, cut short, is refused", read(arw(data, w, h, 12, 32767)[:-1], (h, w)) is None)
plain = rng.integers(0, 16384, (h, w)).astype("<u2")
got = read(arw(plain.tobytes(), w, h, 14, 1), (h, w))
check("ARW uncompressed: every sample right", got is not None and np.array_equal(got, plain))
plain[3, 3] = 16384
check("ARW uncompressed with a sample out of range is refused", read(arw(plain.tobytes(), w, h, 14, 1), (h, w)) is None)
check("ARW of the newer lossless kind is left to LibRaw", read(arw(data, w, h, 14, 7), (h, w)) is None)
check("another kind of file is left to LibRaw", sd.read_mosaic("a.raf", h, w) is None)

# ---- Canon CR3, lossless: four planes per tile, median prediction, Golomb codes, run lengths
RUNS = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15]


def crx_plane(px, bits):
    """One plane's codes, written a sample at a time."""
    h, w = px.shape
    out, k, run = [], 0, 0

    def golomb(d):
        value = 2 * d if d >= 0 else -2 * d - 1
        if value >> k < 41:
            out.append("0" * (value >> k) + "1" + (format(value & (1 << k) - 1, f"0{k}b") if k else ""))
        else:
            out.append("0" * 41 + "1" + format(value, "021b"))
        return value

    def grow(value):
        high = value >> k
        return min(k + (high > 2) + (high > 5) - (value < (1 << k >> 1)), 15)

    v = (px.astype(int) - (1 << (bits - 1))).tolist()
    for y in range(h):
        # The row above, one longer on both sides; above the first there is nothing.
        up = [v[y - 1][0], *v[y - 1], v[y - 1][-1] + 1] if y else None
        if y and y > 1:
            up[0] = v[y - 2][0]
        left = up[1] if y else 0
        x = 1
        while x <= w:
            flat = x < w and (left == up[x] == up[x + 1] if y else left == 0)
            predicted = up[x] if y else left
            if flat:
                room, count = w + 1 - x, 0
                while count < room and v[y][x - 1 + count] == left:
                    count += 1
                if not count:
                    out.append("0")
                else:
                    out.append("1")
                    done = 1
                    while done < room:
                        step = 1 << RUNS[run]
                        if done + step <= count or count == room:
                            out.append("1")
                            done += step
                            if done > room:
                                break
                            run = min(run + 1, 31)
                        else:
                            out.append("0" + (format(count - done, f"0{RUNS[run]}b") if RUNS[run] else ""))
                            run = max(run - 1, 0)
                            break
                x += count
                if x > w:
                    break
                predicted = up[x] if y else 0
            elif y:
                a, b, c = left, up[x], up[x - 1]
                predicted = min(max(a + b - c, min(a, b)), max(a, b))
            here = v[y][x - 1]
            value = golomb(here - predicted)
            if y and x < w:
                value = (value + 2 * abs(up[x + 1] - up[x])) >> 1
            k = grow(value)
            left = here
            x += 1
    bitsy = "".join(out)
    bitsy += "0" * (-len(bitsy) % 8)
    return int(bitsy, 2).to_bytes(len(bitsy) // 8, "big")


def box(kind, *body):
    body = b"".join(body)
    return struct.pack(">I4s", 8 + len(body), kind) + body


def cr3(px, tw, th, bits=14, levels=0, edit=None):
    h, w = px.shape
    marks, data = b"", b""
    for top in range(0, h, th):
        for left in range(0, w, tw):
            tile = px[top : top + th, left : left + tw]
            planes = [crx_plane(tile[i // 2 :: 2, i % 2 :: 2], bits) for i in range(4)]
            if edit:
                planes = [edit(p) for p in planes]
            filler = [-len(p) % 8 for p in planes]
            marks += struct.pack(">HHII", 0xFF01, 8, sum(map(len, planes)) + sum(filler), 0)
            for i, (p, extra) in enumerate(zip(planes, filler)):
                marks += struct.pack(">HHIB3x", 0xFF02, 8, len(p) + extra, i << 4 | 8)
                marks += struct.pack(">HHII", 0xFF03, 8, len(p) + extra, 4 << 19 | extra)
                data += p + bytes(extra)
    data = marks + data
    about = struct.pack(">H2xIIII4BI", 0x100, w, h, tw, th, bits, 0x40, levels, 0, len(marks))

    def movie(offset):
        table = box(b"stbl", box(b"stsd", bytes(20), box(b"CMP1", struct.pack(">I", 0), about)),
                    box(b"stsz", struct.pack(">III", 0, len(data), 1)), box(b"co64", struct.pack(">IIQ", 0, 1, offset)))
        return box(b"moov", box(b"trak", box(b"mdia", box(b"minf", table))))

    front = box(b"ftyp", b"crx ")
    offset = len(front) + len(movie(0)) + 8
    return front + movie(offset) + box(b"mdat", data)


path = os.path.join(tmp.name, "a.cr3")
top = (1 << 14) - 1
noise = np.clip(rng.normal(3000, 400, (60, 92)), 0, top).astype(np.uint16)
wild = rng.integers(0, top + 1, (40, 64)).astype(np.uint16)
wild[::3] = 8192
calm = np.full((64, 300), 2048, np.uint16)  # long runs, some to the end of a row
calm[20:40, 100:103] = 2050
calm[50:, 299] = 9000
calm[8, ::50] = 0
grey = np.full((32, 64), 8192, np.uint16)
smooth = (2000 + np.arange(80)[:, None] // 9 * 3 + np.arange(400)[None] // 40).astype(np.uint16)
crs = {"noise": noise, "largest differences": wild, "flat areas": calm, "one grey": grey, "steps": smooth}
for name, px in crs.items():
    h, w = px.shape
    for tw, th in ((w, h), (w // 4 * 2, h), (w, h // 4 * 2)):
        got = read(cr3(px, tw, th), px.shape)
        check(f"CR3 {name}, tiles {tw}x{th}: every sample right", got is not None and np.array_equal(got, px),
              "refused" if got is None else f"{(got != px).sum()} wrong")
small = (noise >> 2).astype(np.uint16)
got = read(cr3(small, 92, 60, bits=12), small.shape)
check("CR3 of 12 bits: every sample right", got is not None and np.array_equal(got, small))
raw = cr3(noise, 46, 60)
for n in (1, 3, 16):
    sd._effective_threads = lambda _: n
    check(f"CR3: the same on {n} threads", np.array_equal(read(raw, noise.shape), noise))
sd._effective_threads = threads
check("CR3 cut short is refused", read(raw[:-9], noise.shape) is None)
check("CR3 of another size is refused", read(raw, (60, 94)) is None)
check("C-RAW is left to LibRaw", read(cr3(noise, 46, 60, levels=3), noise.shape) is None)
check("CR3 with a sample out of range is refused", read(cr3(noise, 92, 60, bits=12), noise.shape) is None)
check("CR3 whose planes end early is refused", read(cr3(noise, 92, 60, edit=lambda p: p + bytes(8)), noise.shape) is None)
check("CR3 whose planes end late is refused", read(cr3(noise, 92, 60, edit=lambda p: p[:-8]), noise.shape) is None)
check("CR3 with a gap of zeros is refused",
      read(cr3(noise, 92, 60, edit=lambda p: p[:300] + bytes(200) + p[500:]), noise.shape) is None)
survived = 0
for i in range(400):  # a flipped bit may still end where it should: samples may change, never more
    bad = bytearray(raw)
    for _ in range(1 + i % 3):
        bad[int(rng.integers(0, len(raw)))] ^= 1 << int(rng.integers(8))
    got = read(bytes(bad), noise.shape)
    survived += got is None or got.shape == noise.shape
check("CR3: 400 damaged files read or refused, never worse", survived == 400)

# Black level from the covered columns beside the picture
from types import SimpleNamespace  # noqa: E402

full = np.full((20, 60), 5000, np.uint16)
full[4:, :10] = np.tile([[500, 510], [520, 530]], (8, 5))
sizes = SimpleNamespace(top_margin=4, left_margin=10, height=16, width=50)
head = SimpleNamespace(frame=(20, 60, 16, 50, 4, 10), mask=np.zeros((8, 4), np.int32), pattern=np.array([[0, 1], [3, 2]]))
check("CR3 black: one level per colour", sd._covered_black(full, sizes, head) == (500, 510, 530, 520),
      str(sd._covered_black(full, sizes, head)))
head.frame = (20, 60, 16, 50, 4, 12)
check("CR3 black: nothing if LibRaw sees another picture area", sd._covered_black(full, sizes, head) is None)
head.frame = (20, 60, 16, 50, 4, 10)
full[4:, :10] = 0
check("CR3 black: nothing from empty columns", sd._covered_black(full, sizes, head) is None)

# ---- Real photos, where the sample folders exist
photos = {}
folders = [Path(p) for p in os.environ.get("RAWVIEWER_TEST_RAWS", "").split(os.pathsep) if p]
folders = folders or [ROOT.parent / f"{brand}_Sample" for brand in ("Canon", "Nikon", "Sony", "DNG")]
for folder in folders:
    for f in sorted(glob.glob(str(folder / "**" / "*"), recursive=True)):
        if f.lower().endswith((".arw", ".cr3", ".dng", ".nef")):
            photos.setdefault(os.path.basename(f)[:4 if f.lower().endswith(".cr3") else 8], f)
if not photos:
    print("SKIP  no sample photos")
else:
    import rawpy

    from fast_raw_decode import _visible_pattern

    used = 0
    crs = [f for f in photos.values() if f.lower().endswith(".cr3")]
    for f in crs[:12] + [f for f in photos.values() if f not in crs][:20]:
        with rawpy.imread(f) as raw:
            got = sd.read_sensor(f, raw)
            if got is None:
                continue
            used += 1
            raw.raw_image  # LibRaw knows a CR3's black level only after decoding
            same = (np.array_equal(got.raw_image_visible, raw.raw_image_visible)
                    and np.array_equal(got.raw_pattern, _visible_pattern(raw))
                    and got.black_level_per_channel == list(raw.black_level_per_channel)
                    and got.white_level == raw.white_level
                    and np.array_equal(got.rgb_xyz_matrix, raw.rgb_xyz_matrix)
                    and np.array_equal(got.color_matrix, raw.color_matrix)
                    and np.allclose(got.camera_whitebalance, raw.camera_whitebalance, rtol=0, atol=0))
        check(f"{os.path.basename(f)}: LibRaw's samples and levels", same)
    check("our reader was used on real photos", used > 0)
    os.environ["RAWVIEWER_SENSOR_DECODE"] = "0"
    with rawpy.imread(f) as raw:
        check("it can be turned off", sd.read_sensor(f, raw) is None)
tmp.cleanup()
sys.exit(FAILED)
