"""Depth and cut-outs a phone stored in the photo feed the masks and the brush.

The fixtures are drawn, not photographed: a figure in front of a plain wall of
almost the same tone as its body, once as HEIC and once as a JPEG that has to be
turned upright. Both were written by Apple's ImageIO, so the maps are stored the
way an iPhone stores them.
"""

import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import photo_aux_maps as aux  # noqa: E402

HEIC = os.path.join(ROOT, "fixtures", "phone_portrait.heic")
JPEG = os.path.join(ROOT, "fixtures", "phone_portrait.jpg")
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if detail != '' else ''}")
    if not ok:
        FAILURES.append(name)


def turn(a):
    """The JPEG fixture is stored on its side (orientation 6)."""
    return np.rot90(a, -1)


def expected():
    yy, xx = np.mgrid[0:480, 0:640].astype(np.float32)
    head = ((xx - 250) / 70) ** 2 + ((yy - 190) / 90) ** 2 < 1
    teeth = (abs(xx - 250) < 22) & (abs(yy - 235) < 7)
    body = ((xx - 250) / 170) ** 2 + ((yy - 480) / 190) ** 2 < 1
    hair = (
        (((xx - 250) / 100) ** 2 + ((yy - 170) / 120) ** 2 < 1)
        & ~((yy > 170) & (abs(xx - 250) < 70))
        & ~head
    )
    person = head | hair | body
    return {
        "person": person, "hair": hair, "skin": head & ~teeth, "teeth": teeth,
        "sky": (yy < 150) & ~person, "depth": person,
    }


def overlap(got, want):
    a = got > 0.5
    return float((a & want).sum()) / float((a | want).sum())


def make_host(path, rgb, adj):
    """Just enough of the window for the real mask methods to run."""
    import main as mainmod

    cls = mainmod.RAWImageViewer
    host = SimpleNamespace(
        current_file_path=path,
        _adjust_preview_base_rgb=rgb,
        single_image_adjust_panel=SimpleNamespace(get_adjustments=lambda: adj),
        _dodge_burn_mask_shape=lambda: rgb.shape[:2],
    )
    for name in ("_mask_frame_geometry", "_stored_mask_map", "_get_cached_smart_depth",
                 "_depth_frame_key", "_store_smart_depth", "_brush_depth_guide"):
        setattr(host, name, getattr(cls, name).__get__(host))
    return host


def main() -> int:
    want = expected()
    for label, path in (("HEIC", HEIC), ("sideways JPEG", JPEG)):
        kinds = aux.available(path)
        check(f"{label}: every map is found", set(want) <= set(kinds), sorted(kinds))
        for kind, area in want.items():
            area = turn(area) if path is JPEG else area
            got = aux.load(path, kind)
            ok = got is not None
            score = 0.0
            if ok:
                full = aux.place_in_frame(got, area.shape, {}, area.shape)
                score = overlap(full, area)
                ok = got.dtype == np.float32 and score > (0.75 if kind == "teeth" else 0.9)
            check(f"{label}: {kind} is upright and in place", ok, f"{score:.2f}")
        check(f"{label}: an empty cut-out is ignored", aux.load(path, "glasses") is None)

    # Stored as distance, the scale runs the other way.
    raw = np.array([[0, 128, 255]] * 3, np.uint8)
    near = aux._nearness(raw, True, 0.5, 4.0)
    check("distance is turned into nearness", near[0, 0] == 1.0 and near[0, 2] == 0.0)
    check("and spaced like disparity", near[0, 1] < 0.3, f"{near[0, 1]:.2f}")
    check("a flat map is no map", aux._nearness(np.full((3, 3), 9, np.uint8), False, None, None) is None)

    # Files without any, and broken ones.
    with tempfile.TemporaryDirectory() as tmp:
        from PIL import Image

        plain = os.path.join(tmp, "plain.jpg")
        Image.new("RGB", (64, 48), (90, 90, 90)).save(plain)
        broken = os.path.join(tmp, "broken.heic")
        with open(HEIC, "rb") as f, open(broken, "wb") as g:
            g.write(f.read()[:900])
        for name in (plain, broken, os.path.join(tmp, "missing.jpg"), "x.NEF", ""):
            check(f"nothing in {os.path.basename(name) or 'no path'!r}",
                  aux.available(name) == frozenset() and aux.load(name, "depth") is None)

    # --- the window's own methods ---
    import pillow_heif

    rgb = (np.asarray(pillow_heif.open_heif(HEIC))[..., :3].astype(np.float32) / 255.0) ** 2.2
    adj = {}
    host = make_host(HEIC, rgb, adj)
    person = host._stored_mask_map("person", rgb.shape[:2])
    check("the person cut-out lines up with the photo", overlap(person, want["person"]) > 0.95)
    check("it is used when the focus is on the person",
          host._stored_mask_map("person", rgb.shape[:2], focus_xy=(250, 200)) is not None)
    check("and not when the focus is elsewhere",
          host._stored_mask_map("person", rgb.shape[:2], focus_xy=(600, 100)) is None)

    depth = host._get_cached_smart_depth()
    check("Smart Refine finds depth without a model", depth is not None)
    check("and keeps it", host._get_cached_smart_depth() is depth)
    adj.update(CropLeft=0.25, CropTop=0.25, CropRight=1.0, CropBottom=1.0, HasCrop=True)
    from raw_transform import apply_geometry

    cropped_rgb = apply_geometry(rgb, adj)
    host._dodge_burn_mask_shape = lambda: cropped_rgb.shape[:2]
    cropped = host._get_cached_smart_depth()
    truth = apply_geometry(np.repeat(want["person"][..., None], 3, 2).astype(np.float32), adj)[..., 0] > 0.5
    check("the crop really changed the frame", cropped_rgb.shape != rgb.shape, cropped_rgb.shape)
    check("after a crop the depth follows", cropped is not depth and overlap(cropped, truth) > 0.93)
    adj.clear()

    # An estimate made before a crop must not be reused after it.
    raw_host = make_host("x.NEF", rgb, adj)
    raw_host._store_smart_depth("x.NEF", want["person"].astype(np.float32))
    check("an estimated depth is reused", raw_host._get_cached_smart_depth() is not None)
    adj["CropAngle"] = 5.0
    check("but not after straightening", raw_host._get_cached_smart_depth() is None)
    adj.clear()

    # Adjust has to let these photos in, or none of the above is reachable.
    import main as mainmod

    gate = mainmod.RAWImageViewer._editing_supported_for_file
    window = SimpleNamespace(is_animated_image=lambda _p: False)
    for name in (HEIC, JPEG):
        check(f"Adjust opens {os.path.splitext(name)[1]}", gate(window, name))
    check("but not a video", not gate(window, "clip.mov"))

    # --- the worker uses it instead of a model ---
    import raw_ai_masks

    def no_model(*_a, **_k):
        raise AssertionError("a model was asked for")

    saved = (raw_ai_masks._get_session, raw_ai_masks._apple_vision_subject_available)
    raw_ai_masks._get_session = no_model
    raw_ai_masks._apple_vision_subject_available = lambda: False
    try:
        for kind, key in (("depth", "depth"), ("smart_depth", "depth"), ("subject", "person"),
                          ("bokeh", "person"), ("sky", "sky")):
            got = []
            signals = SimpleNamespace(finished=SimpleNamespace(emit=lambda *a: got.append(a)))
            mainmod._AIMaskWorker(
                1, HEIC, kind, rgb, rgb.shape[:2], signals,
                stored=host._stored_mask_map(key, rgb.shape[:2]),
            ).run()
            alpha = got[0][3]
            check(f"{kind} needs no model",
                  alpha is not None and overlap(alpha, want[key]) > 0.85,
                  "" if alpha is None else f"{overlap(alpha, want[key]):.2f}")
    finally:
        raw_ai_masks._get_session, raw_ai_masks._apple_vision_subject_available = saved

    # --- face masks ---
    from face_analysis import FaceAnalysis, generate_face_part_mask

    face = FaceAnalysis(index=1, bbox=(180 / 640, 100 / 480, 140 / 640, 180 / 480))
    other = FaceAnalysis(index=2, bbox=(500 / 640, 100 / 480, 90 / 640, 120 / 480))
    stored = {k: host._stored_mask_map(k, rgb.shape[:2]) for k in ("skin", "teeth", "hair")}
    for part, key in (("face_skin", "skin"), ("teeth", "teeth"), ("hair", "hair")):
        m = generate_face_part_mask(rgb, [face, other], part, face_indices=[1],
                                    target_hw=rgb.shape[:2], stored=stored)
        check(f"{part} follows the cut-out", m is not None and overlap(m, want[key]) > 0.7,
              "" if m is None else f"{overlap(m, want[key]):.2f}")
    check("no hair for a face without any",
          generate_face_part_mask(rgb, [face, other], "hair", face_indices=[2],
                                  target_hw=rgb.shape[:2], stored=stored) is None)
    check("and no hair without a cut-out",
          generate_face_part_mask(rgb, [face], "hair", target_hw=rgb.shape[:2]) is None)

    # --- the brush: body and wall share a tone, so only depth tells them apart ---
    from raw_dodge_burn import _depth_gate, build_edge_guides
    from raw_mask_layers import MaskLayer, stamp_mask_layer_brush

    luma, colour = build_edge_guides(rgb)
    guide = host._brush_depth_guide(*rgb.shape[:2])
    spill = {}
    for name, d in (("without", None), ("with", guide)):
        layer = MaskLayer(np.zeros(rgb.shape[:2], np.float32))
        for y in range(380, 460, 8):
            stamp_mask_layer_brush(layer, 380, y, 60, 1.0, luminance=luma, chroma=colour, depth=d)
        yy, xx = np.mgrid[0:480, 0:640]
        reach = (abs(xx - 380) < 45) & (yy > 385) & (yy < 455)
        spill[name] = float(layer.alpha[reach & ~want["person"]].mean())
        kept = float(layer.alpha[reach & want["person"]].mean())
        check(f"the body is painted {name} depth", kept > 0.75, f"{kept:.2f}")
    check("depth keeps paint off the wall", spill["with"] < 0.4 * spill["without"], spill)

    ones = np.ones((101, 101), np.float32)
    ramp = np.repeat(np.linspace(0, 1, 600, dtype=np.float32)[:, None], 600, 1)
    out = _depth_gate(ones, ramp, ramp.shape, 250, 250, 351, 351, 50.0, 50.0)
    check("a floor running away is one surface", float(out.min()) > 0.95, f"{out.min():.2f}")
    step = np.zeros((600, 600), np.float32)
    step[:, 303:] = 1.0  # the map has the jump 3px off; the picture's edge is at 300
    right_only = ones * (np.arange(101) >= 50)
    out = _depth_gate(right_only, step, step.shape, 250, 250, 351, 351, 50.0, 50.0)
    check("a misplaced map cannot stop the brush", float(out.sum()) > 0.25 * float(right_only.sum()))

    print(f"\n{len(FAILURES)} failures")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
