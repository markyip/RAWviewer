"""Edge Assist keeps brush paint on the subject under the tip.

Each scene is an edge the brush used to get wrong: in linear light a dark
subject beside a slightly lighter one leaked, and high-ISO grain left only
speckles of paint.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from raw_dodge_burn import _edge_assist_gate, build_edge_guides  # noqa: E402

FAILURES = []
SIZE, EDGE, CY = 300, 160, 150
rng = np.random.default_rng(3)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def scene(near, far, *, noise=0.002, grain=0.0, blur=0.7, line_gap=None):
    a = np.empty((SIZE, SIZE, 3), np.float32)
    a[:, :EDGE] = near
    a[:, EDGE:] = far
    if line_gap is not None:
        a[:, EDGE - 2 : EDGE + 2] = 0.02
        a[CY : CY + line_gap, EDGE - 2 : EDGE + 2] = near
    a = cv2.GaussianBlur(a, (0, 0), blur)
    n = rng.standard_normal(a.shape).astype(np.float32)
    if grain:
        n = cv2.GaussianBlur(n, (0, 0), grain)
        n /= n.std()
    return np.maximum(a + n * noise * np.sqrt(np.maximum(a, 1e-4) / 0.18), 0.0)


def paint(img, cx=130, r=60, ev=0.0):
    luma, colour = build_edge_guides(img, ev)
    y0, x0, y1, x1 = CY - r, cx - r, CY + r + 1, cx + r + 1
    gate = _edge_assist_gate(luma, y0, x0, y1, x1, cx, CY, chroma=colour)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = (yy - CY) ** 2 + (xx - cx) ** 2 < (0.93 * r) ** 2
    beyond = disc & (xx >= EDGE + 4)
    return (
        float(gate[disc & (xx < EDGE - 4)].mean()),
        float(gate[beyond].mean()) if beyond.any() else 0.0,
    )


def main() -> int:
    grey = lambda v: (v, v, v)  # noqa: E731
    scenes = {
        "midtones": scene(grey(0.18), grey(0.40)),
        "near white": scene(grey(0.80), grey(1.0)),
        "deep shadow": scene(grey(0.01), grey(0.04)),
        "soft edge in shadow": scene(grey(0.02), grey(0.06), blur=1.8),
        "similar tones": scene(grey(0.18), grey(0.22)),
        "same brightness, other colour": scene((0.30, 0.10, 0.08), (0.08, 0.165, 0.08)),
        "dark green beside dark red": scene((0.01, 0.03, 0.01), (0.04, 0.015, 0.01)),
        "ISO 12800": scene(grey(0.18), grey(0.40), noise=0.027),
        "ISO 12800 in shadow": scene(grey(0.02), grey(0.08), noise=0.027),
        "coarse grain": scene(grey(0.18), grey(0.40), noise=0.02, grain=1.8),
        "outline with a small gap": scene(grey(0.18), grey(0.18), line_gap=3),
    }
    for name, img in scenes.items():
        for cx, r in ((130, 60), (130, 24), (154, 60)):
            near, far = paint(img, cx, r)
            check(
                f"{name}, tip {EDGE - cx}px from the edge, radius {r}",
                near > 0.85 and far < 0.03,
                f"covered {near:.2f}, spilled {far:.2f}",
            )

    # A small bright dot on the subject is not a speck of grain.
    dot = scene(grey(0.05), grey(0.05))
    cv2.circle(dot, (150, 165), 4, (0.9, 0.9, 0.9), -1)
    luma, colour = build_edge_guides(dot)
    gate = _edge_assist_gate(luma, 90, 70, 211, 191, 130, CY, chroma=colour)
    check("a small white dot stays unpainted", gate[165 - 90, 150 - 70] < 0.05)

    # The tip always paints something, whatever is under it.
    chaos = rng.random((SIZE, SIZE, 3)).astype(np.float32)
    luma, colour = build_edge_guides(chaos)
    gate = _edge_assist_gate(luma, 90, 70, 211, 191, 130, CY, chroma=colour)
    check("the brush is never dead", gate[60, 60] > 0.05, f"{gate[60, 60]:.2f}")

    # Corners and tiny brushes.
    for y0, x0, y1, x1, cx, cy in ((0, 0, 9, 9, 0, 0), (0, 0, 1, 1, 0, 0), (0, 0, 2, 5, 3, 1),
                                   (290, 290, 300, 300, 299.6, 299.6), (0, 0, 300, 4, 1, 150)):
        gate = _edge_assist_gate(luma, y0, x0, y1, x1, cx, cy, chroma=colour)
        check(
            f"patch {y1 - y0}x{x1 - x0} is handled",
            gate.shape == (y1 - y0, x1 - x0) and bool(np.isfinite(gate).all()),
        )

    # The guides follow the photo's Exposure.
    lifted, _ = build_edge_guides(scenes["deep shadow"], 3.0)
    plain, _ = build_edge_guides(scenes["deep shadow"])
    check("exposure opens up the shadows", np.ptp(lifted) > 1.5 * np.ptp(plain))

    # The app rebuilds them when Exposure moves, and only then.
    from types import SimpleNamespace

    import main as mainmod

    adj = {"Exposure2012": 0.0}
    host = SimpleNamespace(
        single_image_adjust_panel=SimpleNamespace(get_adjustments=lambda: adj),
        _wb_linear_sample_buffer=lambda _adj: scenes["deep shadow"],
    )
    guides = mainmod.RAWImageViewer._ensure_brush_guides
    first, colour = guides(host, SIZE, SIZE)
    check("the app builds both guides", first is not None and colour.shape == (SIZE, SIZE, 2))
    check("and keeps them between dabs", guides(host, SIZE, SIZE)[0] is first)
    adj["Exposure2012"] = 2.0
    check("until Exposure changes", guides(host, SIZE, SIZE)[0] is not first)

    print(f"\n{len(FAILURES)} failures")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
