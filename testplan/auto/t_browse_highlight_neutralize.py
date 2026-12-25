#!/usr/bin/env python3
"""Browse RAW highlight neutralization.

Clipped Sony-style highlights decode magenta because green never reaches
the clip point. The browse pass should turn those sparkles white and leave
saturated colour, skin, and sky alone.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

from raw_highlight_neutralize import neutralize_browse_highlights  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  OK   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def _flat(color, size=24):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = color
    return img


def _sparkle(color, bg=(28, 32, 36), size=32):
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:] = bg
    img[14:18, 14:18] = color
    return img


def main() -> int:
    magenta = neutralize_browse_highlights(_flat((255, 204, 255)))
    check(
        "clipped magenta highlight becomes white",
        tuple(int(v) for v in magenta[12, 12]) == (255, 255, 255),
        str(tuple(int(v) for v in magenta[12, 12])),
    )

    sparkle = neutralize_browse_highlights(_sparkle((255, 198, 255)))
    got = tuple(int(v) for v in sparkle[16, 16])
    check("magenta sparkle becomes white", got == (255, 255, 255), str(got))
    check(
        "sparkle surround stays dark",
        int(sparkle[2, 2].max()) <= 40,
        str(tuple(int(v) for v in sparkle[2, 2])),
    )

    for name, color in (
        ("saturated red", (255, 40, 40)),
        ("orange", (250, 140, 60)),
        ("yellow", (255, 220, 40)),
        ("skin", (240, 200, 180)),
        ("sky", (180, 200, 230)),
        ("magenta cloth", (200, 40, 160)),
    ):
        out = neutralize_browse_highlights(_flat(color))
        got = tuple(int(v) for v in out[12, 12])
        check(f"{name} stays unchanged", got == color, str(got))

    src = _flat((80, 90, 100))
    out = neutralize_browse_highlights(src)
    check("midtone frame is unchanged", np.array_equal(out, src))

    for size, color in ((300, (214, 160, 50)), (1800, (105, 180, 205))):
        card = _flat((40, 38, 48), size)
        card[size // 4:size // 2, size // 4:size // 2] = color
        check(
            f"no outline around a bright coloured patch ({size} px)",
            np.array_equal(neutralize_browse_highlights(card), card),
        )

    linear = np.full((8, 8, 3), 40000, dtype=np.uint16)
    check(
        "16-bit edit buffers are left alone",
        neutralize_browse_highlights(linear) is linear,
    )

    encoded = np.zeros((24, 24, 3), dtype=np.uint16)
    encoded[:] = (65535, 204 * 257, 65535)
    lifted = neutralize_browse_highlights(encoded, encoded=True)
    check(
        "encoded 16-bit magenta highlight lifts green",
        int(lifted[12, 12, 1]) > 204 * 257,
        str(tuple(int(v) for v in lifted[12, 12])),
    )

    if FAILURES:
        print(f"\nFAIL t_browse_highlight_neutralize ({len(FAILURES)})")
        return 1
    print("\nPASS t_browse_highlight_neutralize")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
