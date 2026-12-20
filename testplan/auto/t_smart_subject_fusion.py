"""Smart Subject: blend subject mattes from several models.

Synthetic mattes, no models needed:
- a salience model that also grabs a background blob is cleaned up by the
  AF / face prompts (the blob touches no prompt and no other source);
- a person the salience model missed but SAM (prompted at a face) found is
  included;
- agreement (mean pairwise IoU) is reported;
- segment_subject_smart routes: single source -> passthrough, two -> fused.
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np  # noqa: E402

import raw_ai_masks as M  # noqa: E402

H, W = 120, 160


def disk(cx, cy, r):
    yy, xx = np.mgrid[:H, :W]
    return (((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r).astype(np.float32)


person_a = disk(50, 60, 20)
person_b = disk(110, 60, 18)
blob = disk(150, 10, 8)  # background clutter

salience = np.clip(person_a + blob, 0, 1)  # missed person B, grabbed clutter
sam = np.clip(person_a + person_b, 0, 1)  # prompted at AF (A) + face (B)
alpha, info = M.fuse_subject_mattes(
    [("vision", salience, 1.0), ("sam_prompted", sam, 1.2)], [(50, 60), (110, 60)]
)
assert alpha is not None
assert alpha[60, 50] > 0.9, "person A (both agree) solid"
assert alpha[60, 110] > 0.3, "person B (prompted face) included"
assert alpha[10, 150] == 0.0, "unprompted background blob dropped"
assert info["sources"] == ["vision", "sam_prompted"] and 0 < info["agreement"] < 1
print(f"  OK   fusion keeps prompted subjects, drops clutter (agreement {info['agreement']:.2f})")

# No prompts: plain weighted vote with a confident core.
alpha2, _ = M.fuse_subject_mattes([("a", person_a, 1.0), ("b", person_a, 1.0)], [])
assert alpha2[60, 50] > 0.99 and alpha2[0, 0] == 0.0
print("  OK   unprompted vote")

# Routing through segment_subject_smart with stubbed sources.
rgb = np.zeros((H, W, 3), np.uint8)
orig = (M.segment_subject, M.op_is_ready, M.SamPredictor, M.edge_snap_alpha)


class FakeSam:
    def set_image(self, rgb, image_key=None):
        return True

    def predict(self, pts, labels, hw):
        return sam


try:
    M.segment_subject = lambda rgb, hw, focus_xy=None, edge_snap=True: salience
    M.edge_snap_alpha = lambda a, rgb, is_depth=False: a
    M.op_is_ready = lambda op: False
    a1, i1 = M.segment_subject_smart(rgb, (H, W), (50, 60), face_points=[])
    assert len(i1["sources"]) == 1 and np.array_equal(a1, salience), i1
    M.op_is_ready = lambda op: op == "click"
    M.SamPredictor = FakeSam
    M._bokeh_sam_predictor = None
    a2, i2 = M.segment_subject_smart(rgb, (H, W), (50, 60), face_points=[(110.0, 60.0)])
    assert i2["sources"][1] == "sam_prompted" and i2["prompts"] == 2
    assert a2[10, 150] == 0.0 and a2[60, 110] > 0.3
finally:
    M.segment_subject, M.op_is_ready, M.SamPredictor, M.edge_snap_alpha = orig
    M._bokeh_sam_predictor = None
print("  OK   smart subject routing (1 source passthrough, 2 sources fused)")
print("ALL SMART SUBJECT FUSION TESTS PASSED")
