#!/usr/bin/env python3
"""Dust: found on smooth areas only, shown on request, healed spot by spot."""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok and str(detail) else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    import cv2
    import numpy as np

    import raw_dust as rd
    from raw_spot_heal import HealMask, apply_spot_heal, stamp_heal_brush

    rng = np.random.default_rng(5)
    H, W = 1600, 2400
    sky = np.linspace(0.35, 0.6, H, dtype=np.float32)[:, None, None] * np.ones((1, W, 3), np.float32)
    sky += rng.normal(0, 0.004, sky.shape).astype(np.float32)
    clean = sky.copy()
    spots = [(300, 200, 5.0), (900, 400, 8.0), (1700, 300, 10.0), (2100, 700, 6.0), (500, 650, 7.0)]
    yy, xx = np.mgrid[0:H, 0:W]
    for x, y, r in spots:
        sky *= (1 - 0.15 / (1 + np.exp((np.hypot(xx - x, yy - y) - r) / (r * 0.2))))[..., None].astype(np.float32)
    ground = cv2.GaussianBlur(rng.random((H - 900, W)).astype(np.float32), (0, 0), 5)
    ground = 0.3 + (ground - 0.5) * 6
    sky[900:] = ground[..., None].clip(0.02, 1)
    clean[900:] = sky[900:]
    cv2.line(sky, (1200, 100), (1500, 700), (0.2, 0.2, 0.2), 5)
    cv2.circle(sky, (1500, 150), 14, (0.02, 0.02, 0.02), -1)  # a bird: too dark

    u16 = lambda a: (a.clip(0, 1) * 65535).astype(np.uint16)  # noqa: E731
    found = rd.find_dust(u16(sky))
    near = lambda x, y: any(np.hypot(a * W - x, b * H - y) < 8 for a, b, _r in found)  # noqa: E731
    check("every spot in the sky is found", all(near(x, y) for x, y, _r in spots), found)
    check("nothing else is: ground, wire or bird", len(found) == len(spots), found)
    check("a clean sky has none", rd.find_dust(u16(clean)) == [], rd.find_dust(u16(clean)))
    check("the size fits the spot", all(r < rr * W < 2.6 * r for (x, y, r) in spots
          for a, b, rr in found if np.hypot(a * W - x, b * H - y) < 8), found)

    mask = HealMask.empty(H, W)
    check("spots become heal marks", rd.add_spots(mask, found) == len(found))
    check("searching again adds nothing", rd.add_spots(mask, found) == 0)
    healed = apply_spot_heal(sky, mask)
    left = max(float(np.abs(healed[y - 3:y + 4, x - 3:x + 4].mean() - clean[y - 3:y + 4, x - 3:x + 4].mean()))
               for x, y, _r in spots)
    check("and they are gone", left < 0.012, left)
    alone = HealMask.empty(H, W)
    stamp_heal_brush(alone, 900, 400, 14, 1.0)
    many = HealMask.empty(H, W)
    for x, y, _r in spots:
        stamp_heal_brush(many, x, y, 14, 1.0)
    a, b = apply_spot_heal(sky, alone), apply_spot_heal(sky, many)
    win = np.s_[380:421, 880:921]
    check("a spot heals the same whatever else is healed", np.array_equal(a[win], b[win]))
    check("untouched pixels stay exact", np.array_equal(b[1000:], sky[1000:]))

    gray = (sky.clip(0, 1) ** (1 / 2.2) * 255).mean(2).astype(np.uint8)
    lo, hi = rd.render_spot_view(gray, 20), rd.render_spot_view(gray, 80)
    check("the spot view shows a spot on black", hi[400, 900] > 200 and np.median(hi[:800]) == 0, hi[400, 900])
    check("higher sensitivity shows more", (hi > 128).sum() > (lo > 128).sum())

    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    p.show()
    p.show_local_tab()
    asked, find = [], []
    p.inspection_requested.connect(asked.append)
    p.dust_find_requested.connect(find.append)
    p._dust_show_btn.setChecked(True)
    p._dust_slider.setValue(70)
    p._dust_find_btn.click()
    check("the slider updates the view and the search", asked == ["spots", "spots"] and find == [70], (asked, find))
    p.show_masks_tab()
    check("leaving the tab brings the photo back", asked[-1] == "", asked)
    p.show_local_tab()
    p.hide()
    check("so does closing the panel", asked[-1] == "" and not p._dust_show_btn.isChecked(), asked)
    app.processEvents()

    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
