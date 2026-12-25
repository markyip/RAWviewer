"""nikon_check notices any difference between a decoded lossless NEF and the file.

Codes a made-up picture with a plain Python version of Nikon's coding, wraps it
in the parts of a NEF the check reads, and checks that only the right pixels
are accepted.
"""

import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import nikon_check as nc  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool) -> None:
    print(f"  {'OK  ' if ok else 'FAIL'} {name}")
    if not ok:
        FAILURES.append(name)


def code(px: np.ndarray, start: tuple, bps: int, codes: dict = nc._CODES) -> bytes:
    """Nikon's coding, written out as a string of 0s and 1s."""
    counts, sizes = codes[bps]
    table, value, k = {}, 0, 0
    for i, n in enumerate(counts):
        value <<= 1
        for size in sizes[k : k + n]:
            table[size] = format(value, f"0{i + 1}b")
            value += 1
        k += n
    out = []
    for y, row in enumerate(px.tolist()):
        above = start[2 * y : 2 * y + 2] if y < 2 else px[y - 2, :2].tolist()
        for a, b in zip(row, [*above, *row]):
            d = a - b
            n = abs(d).bit_length()
            low = d if d >= 0 else d + (1 << n) - 1
            out.append(table[n] + (format(low, f"0{n}b") if n else ""))
    bits = "".join(out)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def nef(px: np.ndarray, bps: int, order: str = "<", version: bytes = b"F0") -> bytes:
    start = (1000, 1001, 1002, 1003)
    data = code(px, start, bps)
    mark = b"II" if order == "<" else b"MM"

    def directory(*tags) -> bytes:
        body = struct.pack(order + "H", len(tags))
        for tag, kind, count, value in tags:
            body += struct.pack(order + "HHII", tag, kind, count, value)
        return body + bytes(4)

    short = 1 if order == "<" else 1 << 16  # a 16-bit value sits first in its 4 bytes
    note = b"Nikon\0\2\0\0\0" + mark + struct.pack(order + "HI", 42, 8)
    note += directory((0x96, 7, 10, 8 + 18)) + version + struct.pack(order + "4H", *start)
    h, w = px.shape
    head = mark + struct.pack(order + "HI", 42, 8)
    head += directory((0x14A, 4, 1, 38), (0x8769, 4, 1, 116))
    head += directory(
        (0x100, 4, 1, w), (0x101, 4, 1, h), (0x102, 3, 1, bps * short),
        (0x103, 3, 1, 34713 * short), (0x111, 4, 1, 200), (0x117, 4, 1, len(data)),
    )
    head += directory((0x927C, 7, len(note), 134))
    assert len(head) == 134
    return (head + note).ljust(200, b"\0") + data


def accepted(path: Path, raw: bytes, px: np.ndarray) -> bool:
    path.write_bytes(raw)
    lossless = nc.LosslessNef.read(str(path), *px.shape)
    return lossless is not None and lossless.matches(px)


def main() -> int:
    if getattr(nc.get_rust_core(), "rv_nikon_codes_back", None) is None:
        print("SKIP: no Rust library")
        return 0
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.nef"
        for bps, order, shape in ((14, "<", (300, 502)), (12, ">", (64, 66)), (14, ">", (5, 7)), (12, "<", (2, 2))):
            top = (1 << bps) - 1
            px = np.clip(rng.normal(top / 2, top / 5, shape), 0, top).astype(np.uint16)
            px[: shape[0] // 2] = 700 + rng.integers(0, 9, (shape[0] // 2, shape[1]))
            raw = nef(px, bps, order)
            name = f"{bps} bit {shape}"
            check(f"{name}: right pixels accepted", accepted(path, raw, px))
            missed = 0
            for _ in range(60):
                bad = px.copy()
                y, x = rng.integers(shape[0]), rng.integers(shape[1])
                bad[y, x] ^= 1 << int(rng.integers(bps))
                missed += accepted(path, raw, bad)
            check(f"{name}: one wrong pixel always noticed", missed == 0)
            missed = 0
            for _ in range(60):
                bad = bytearray(raw)
                # The last byte can hold unused bits.
                bad[int(rng.integers(200, len(raw) - 1))] ^= 1 << int(rng.integers(8))
                missed += accepted(path, bytes(bad), px)
            check(f"{name}: one changed bit always noticed", missed == 0)
            check(f"{name}: a file cut short", not accepted(path, raw[:-1], px))

        px = np.full((40, 40), 16383, np.uint16)
        check("lossy compression is not accepted", not accepted(path, nef(px, 14, version=b"D "), px))
        raw = nef(px, 14)
        check("values above the sensor's range", not accepted(path, raw, px + 1))
        check("another size", not accepted(path, raw, px[:-1]))
        check("not a NEF", not accepted(path, b"nothing", px))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
