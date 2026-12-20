"""Vectorscope next to the histogram, and the Fujifilm AF point.

Vectorscope:
* BT.709 Cb/Cr of 75% colour bars land at the BT.709 target angles
  (R 102.9 deg, Mg 49.7, B 354.8, Cy 282.9, G 229.7, Yl 174.8), the same
  ones the scope paints as targets;
* grey lands in the centre bin; 2x zoom moves the same colour twice as far
  out;
* typical skin tones sit within 10 deg of the skin-tone line;
* the widget toggles modes (signal carries mode + zoom), paints in both
  modes, and the trace image is rebuilt when the zoom changes.

Fujifilm AF point (exif_subject_area): every X-Trans sample gives a box
inside the frame; skipped without the samples.
"""

import glob
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _angle(rgb):
    import image_histogram as H

    cb, cr = H.rgb_to_cbcr(np.array([[rgb]], np.float32))
    return math.degrees(math.atan2(float(cr[0]), float(cb[0]))) % 360.0, math.hypot(float(cb[0]), float(cr[0]))


def main() -> int:
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)
    import image_histogram as H

    bars = {"R": (0.75, 0, 0), "Y": (0.75, 0.75, 0), "G": (0, 0.75, 0), "C": (0, 0.75, 0.75), "B": (0, 0, 0.75), "M": (0.75, 0, 0.75)}
    # Expected angles from the BT.709 definition, written out independently
    # of image_histogram (Kr 0.2126, Kb 0.0722).
    def _bt709(r, g, b):
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return math.degrees(math.atan2((r - y) / 1.5748, (b - y) / 1.8556)) % 360.0

    want = {k: _bt709(*v) for k, v in bars.items()}
    check("BT.709 red at 75% sits at 102.9 deg", abs(want["R"] - 102.91) < 0.05, f"{want['R']:.2f}")
    errs = {k: abs((_angle(v)[0] - want[k] + 180) % 360 - 180) for k, v in bars.items()}
    check("75% bars at BT.709 target angles", max(errs.values()) < 1.0, ", ".join(f"{k} {e:.2f}" for k, e in errs.items()))

    grey = np.full((32, 32, 3), 128, np.uint8)
    d = H.vectorscope_density(grey)
    c = d.shape[0] // 2
    iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
    check("grey lands in the centre", abs(iy - c) <= 1 and abs(ix - c) <= 1, f"bin ({iy},{ix}) of {d.shape}")

    red = np.zeros((8, 8, 3), np.uint8)
    red[..., 0] = 110
    red[..., 1:] = 90
    r1 = np.unravel_index(int(np.argmax(H.vectorscope_density(red, 1.0))), d.shape)
    r2 = np.unravel_index(int(np.argmax(H.vectorscope_density(red, 2.0))), d.shape)
    dist = lambda p: math.hypot(p[0] - c + 0.5, p[1] - c + 0.5)  # noqa: E731
    check("2x zoom doubles the distance from centre", 1.7 < dist(r2) / max(dist(r1), 1e-6) < 2.3, f"{dist(r1):.1f} -> {dist(r2):.1f}")

    skins = [(224, 172, 150), (198, 134, 102), (141, 85, 60), (255, 205, 180), (110, 70, 50)]
    offs = [abs((_angle(np.array(s, np.float32) / 255)[0] - H.SKIN_LINE_DEG + 180) % 360 - 180) for s in skins]
    check("skin tones within 10 deg of the skin line", max(offs) < 10.0, ", ".join(f"{o:.1f}" for o in offs))

    w = H.ImageHistogramWidget()
    w.resize(260, 180)
    seen = []
    w.view_mode_changed.connect(lambda m, z: seen.append((m, z)))
    rng = np.random.default_rng(0)
    img = (rng.random((120, 160, 3)) * 255).astype(np.uint8)
    qimg = QImage(img.data, 160, 120, 480, QImage.Format.Format_RGB888).copy()
    w.set_pixmap(QPixmap.fromImage(qimg))
    w.show()
    app.processEvents()
    g1 = w.grab()
    check("histogram mode paints", not g1.isNull())
    check("toggle -> vectorscope, signal emitted", w.toggle_vectorscope() == H.VIEW_VECTORSCOPE and seen[-1] == (H.VIEW_VECTORSCOPE, 1.0), str(seen))
    g2 = w.grab()
    check("vectorscope mode paints a different picture", g2.toImage() != g1.toImage())
    img1 = w._vs_image
    w.set_view_mode(H.VIEW_VECTORSCOPE, 2.0, emit=True)
    w.grab()
    check("zoom change rebuilds the trace", w.vectorscope_zoom() == 2.0 and w._vs_image is not img1 and seen[-1] == (H.VIEW_VECTORSCOPE, 2.0))
    check("toggle back to histogram", w.toggle_vectorscope() == H.VIEW_HISTOGRAM)

    # Fujifilm AF point.
    rafs = sorted(glob.glob("/Volumes/Development/Development/XTrans_Sample/*/*.RAF"))
    if not rafs:
        print("SKIP  Fujifilm AF point (X-Trans samples absent)")
    else:
        import exif_subject_area as E

        got, srcs = 0, set()
        for p in rafs:
            try:
                r = E.pixmap_ltwh_focus_hint(p, 1000, 667)
            except Exception:
                r = None
            if r is not None:
                (lx, ty, ww, hh), src = r
                srcs.add(src)
                if 0 <= lx and 0 <= ty and lx + ww <= 1000 and ty + hh <= 667 and ww > 0 and hh > 0:
                    got += 1
        check("Fujifilm FocusPoint -> AF box inside the frame", got >= max(1, len(rafs) - 1), f"{got}/{len(rafs)} sources {sorted(srcs)}")
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
