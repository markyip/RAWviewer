#!/usr/bin/env python3
"""16-bit browse / Adjust preview keeps more than 8-bit code values."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  OK   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def main() -> int:
    from fast_raw_decode import encoded_uint16_to_uint8, gamma_curve16
    from raw_edit_pipeline import PreviewStageCache, render_adjust_preview_uint16
    from raw_highlight_neutralize import neutralize_browse_highlights

    curve = gamma_curve16()
    check("gamma curve is 16-bit", curve.dtype == np.uint16 and curve.shape == (65536,))
    check(
        "gamma curve has more than 8-bit steps",
        len(np.unique(curve)) > 256,
        str(len(np.unique(curve))),
    )

    encoded = np.zeros((4, 8, 3), dtype=np.uint16)
    encoded[..., 0] = np.arange(8, dtype=np.uint16) * 64
    encoded[..., 1] = encoded[..., 0]
    encoded[..., 2] = encoded[..., 0]
    down = encoded_uint16_to_uint8(encoded)
    check("uint16 browse downconvert is uint8", down.dtype == np.uint8)
    check(
        "nearby 16-bit codes collapse in 8-bit",
        int(down[0, 0, 0]) == int(down[0, 1, 0]),
        f"{down[0, 0, 0]} vs {down[0, 1, 0]}",
    )

    linear = np.full((8, 8, 3), 40000, dtype=np.uint16)
    check(
        "linear uint16 edit buffers stay untouched",
        neutralize_browse_highlights(linear) is linear,
    )
    magenta = np.zeros((24, 24, 3), dtype=np.uint16)
    magenta[:] = (65535, 204 * 257, 65535)
    fixed = neutralize_browse_highlights(magenta, encoded=True)
    check(
        "encoded 16-bit magenta highlight lifts toward white",
        int(fixed[12, 12, 1]) > 204 * 257,
        str(tuple(int(v) for v in fixed[12, 12])),
    )

    ramp = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    linear_rgb = np.stack([ramp, ramp, ramp], axis=-1)[None, ...].repeat(8, axis=0)
    preview = render_adjust_preview_uint16(linear_rgb, {}, PreviewStageCache())
    check("adjust preview can emit uint16", preview.dtype == np.uint16, str(preview.dtype))
    check(
        "adjust 16-bit ramp has more than 8-bit unique values",
        len(np.unique(preview[..., 1])) > 256,
        str(len(np.unique(preview[..., 1]))),
    )
    preview8 = (preview.astype(np.uint32) >> 8).astype(np.uint8)
    check(
        "8-bit view of the same ramp has fewer codes",
        len(np.unique(preview8[..., 1])) < len(np.unique(preview[..., 1])),
    )

    try:
        from PyQt6.QtGui import QImage
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        packed = np.empty((2, 4, 4), dtype=np.uint16)
        packed[..., 0] = np.array([0, 64, 128, 192], dtype=np.uint16)
        packed[..., 1] = packed[..., 0]
        packed[..., 2] = packed[..., 0]
        packed[..., 3] = 65535
        qimg = QImage(packed.data, 4, 2, 32, QImage.Format.Format_RGBX64).copy()
        check(
            "RGBX64 QImage keeps 16-bit format",
            qimg.format() == QImage.Format.Format_RGBX64,
            str(qimg.format()),
        )
        bits = qimg.bits()
        bits.setsize(qimg.sizeInBytes())
        back = np.frombuffer(bits, dtype=np.uint16).reshape(2, 4, 4)
        check(
            "RGBX64 QImage preserves sub-8-bit steps",
            list(back[0, :, 0]) == [0, 64, 128, 192],
            str(list(back[0, :, 0])),
        )
        crushed = qimg.convertToFormat(QImage.Format.Format_RGB32)
        check("QPixmap-class conversion drops to 8-bit depth", crushed.depth() == 32)
        del app
    except Exception as exc:
        check("Qt RGBX64 probe", False, str(exc))

    if FAILURES:
        print(f"\nFAIL t_display_highbit_preview ({len(FAILURES)})")
        return 1
    print("\nPASS t_display_highbit_preview")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
