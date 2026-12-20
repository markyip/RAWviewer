"""Golden spiral composition guide: fits the photo's own aspect ratio.

Checks:
- on a 1.618:1 frame the pieces are squares and the arcs circles (classic);
- on other frames the subdivision fills the frame (no letterbox) and the
  spiral's eye sits at phi^2/(1+phi^2) ~ 72.4% of each axis (where the
  frame's diagonal crosses the first remainder's);
- portrait frames start across the long side (turned, not squashed);
- the arcs join into one continuous curve;
- the four orientations mirror it into each corner;
- the mode is in the G cycle / Settings list and draws without error.

Set RAWVIEWER_SPIRAL_PNG_DIR to also save PNGs of 3:2, 16:9, 4:5 and 1:1.
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

FAILURES = []
PHI = (1 + 5 ** 0.5) / 2


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtGui import QColor, QImage, QPainter
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])  # noqa: F841
    from app_settings import COMPOSITION_GRIDS
    from rawviewer_ui import composition_grid as CG

    # Classic golden rectangle: first piece is a square, arc is circular.
    w, h = 1618.0, 1000.0
    lines, pts = CG.golden_spiral_geometry(w, h)
    check("golden rect: first cut at 1/phi of the width (a square)", abs(lines[0][0] - h) < 1.0, f"{lines[0]}")
    r = [math.hypot(x - lines[0][0], y - h) for x, y in pts[: CG._SPIRAL_ARC_POINTS + 1]]
    check("golden rect: first arc is a circle", max(r) - min(r) < 1.0, f"{min(r):.1f}..{max(r):.1f}")

    for name, (fw, fh) in {"3:2": (1500, 1000), "16:9": (1920, 1080), "4:5": (800, 1000), "1:1": (1000, 1000), "3:1 pano": (3000, 1000)}.items():
        lines, pts = CG.golden_spiral_geometry(fw, fh)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        check(
            f"{name}: spiral spans the whole frame (not letterboxed)",
            min(xs) < 1 and max(xs) > fw - 1 and min(ys) < 1 and max(ys) > fh - 1,
            f"x {min(xs):.0f}..{max(xs):.0f} y {min(ys):.0f}..{max(ys):.0f}",
        )
        ex, ey = pts[-1]
        eye = PHI ** 2 / (1 + PHI ** 2)
        tx, ty = (fw * eye, fh * eye) if fw >= fh else (fw * (1 - eye), fh * eye)
        check(
            f"{name}: eye at 72.4% of each axis",
            abs(ex / fw - tx / fw) < 0.03 and abs(ey / fh - ty / fh) < 0.03,
            f"end ({ex / fw:.3f}, {ey / fh:.3f}) vs ({tx / fw:.3f}, {ty / fh:.3f})",
        )
        gaps = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
        check(f"{name}: one continuous curve", max(gaps) < 0.1 * max(fw, fh), f"max step {max(gaps):.1f}px")
        first = lines[0]
        vertical = abs(first[0] - first[2]) < 1e-6
        check(f"{name}: first cut across the long side", vertical == (fw >= fh), str(first))

    # Orientations mirror the end point into each corner region.
    ends = set()
    for o in range(CG.SPIRAL_ORIENTATIONS):
        _l, p = CG.golden_spiral_geometry(1500, 1000, o)
        ends.add((p[-1][0] > 750, p[-1][1] > 500))
    check("4 orientations wind into 4 different quadrants", len(ends) == 4, str(sorted(ends)))
    check("orientation wraps around", CG.set_spiral_orientation(5) == 1 and CG.spiral_orientation() == 1)
    CG.set_spiral_orientation(0)

    check("Golden spiral is in the G cycle", "golden_spiral" in CG.GRID_MODES)
    check("…and in the Settings list", "golden_spiral" in dict(COMPOSITION_GRIDS))
    check("cycle reaches it after the phi grid", CG.next_grid_mode("golden") == "golden_spiral")

    src = open(os.path.join(ROOT, "src", "main.py"), encoding="utf-8").read()
    check("old golden_spiral setting no longer migrated away", 'if self._composition_grid_mode == "golden_spiral":' not in src)
    check("Shift+G turns the spiral", "_rotate_golden_spiral" in src and "Qt.KeyboardModifier.ShiftModifier | Qt.Key.Key_G" in src)

    out_dir = os.environ.get("RAWVIEWER_SPIRAL_PNG_DIR", "")
    for name, (fw, fh) in {"3x2": (900, 600), "16x9": (960, 540), "4x5": (480, 600), "1x1": (600, 600)}.items():
        img = QImage(fw, fh, QImage.Format.Format_RGB32)
        img.fill(QColor(40, 44, 52))
        p = QPainter(img)
        CG.draw_composition_grid(p, fw, fh, "golden_spiral")
        p.end()
        lit = sum(1 for y in range(0, fh, 3) for x in range(0, fw, 3) if QColor(img.pixel(x, y)).red() > 90)
        check(f"draws the {name} spiral", lit > 50, f"{lit} lit samples")
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            img.save(os.path.join(out_dir, f"golden_spiral_{name}.png"))

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
