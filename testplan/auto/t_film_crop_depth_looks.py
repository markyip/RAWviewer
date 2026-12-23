#!/usr/bin/env python3
"""Film negative, crop suggestions, and the Fog / Even color mask sliders."""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["RAWVIEWER_ENABLE_EDITING"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + str(detail)) if not ok else ''}")
    if not ok:
        FAILURES.append(name)


def scene(h=360, w=540):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = 0.004 * 2.0 ** (7.0 * xx / w)
    tint = np.stack([1 + 0.2 * np.sin(yy / 40), np.ones_like(yy), 1 + 0.2 * np.cos(yy / 25)], -1)
    return np.clip(ramp[..., None] * tint, 0, 1).astype(np.float32)


def negatives():
    from film_negative import NEGATIVE_KEYS, apply_film_negative, measure_negative
    from raw_adjustments import (is_default_adjustments, load_adjustments_from_xmp,
                                 write_xmp_adjustments)
    from raw_edit_pipeline import (PreviewStageCache, _process_linear_edit_buffer_banded,
                                   _process_linear_edit_tail, process_linear_edit_buffer,
                                   process_linear_edit_buffer_staged)

    pos = scene()
    base, gamma = np.array([0.75, 0.42, 0.22], np.float32), np.array([0.55, 0.62, 0.68], np.float32)
    neg = (base * (pos / 0.002 + 1.0) ** -gamma).astype(np.float32)
    got = measure_negative(neg)
    check("a negative is measured", got is not None)
    back = apply_film_negative(neg, got)
    core = (slice(40, -40), slice(80, -80))
    a, b = np.log2(np.maximum(pos[core], 1e-3)).ravel(), np.log2(np.maximum(back[core], 1e-3)).ravel()
    check("converted tones follow the scene", np.corrcoef(a, b)[0, 1] > 0.97, np.corrcoef(a, b)[0, 1])
    grey = back[core].reshape(-1, 3).mean(0)
    check("the orange base is gone", grey.max() / grey.min() < 1.25, grey)
    check("a flat frame is refused", measure_negative(np.full((200, 300, 3), 0.3, np.float32)) is None)
    check("off leaves the photo alone", apply_film_negative(neg, {}) is neg)
    check("a negative counts as an edit", not is_default_adjustments(got))

    adj = dict(got, Exposure2012=0.4)
    direct = process_linear_edit_buffer(neg, adj, preview=True)
    cache = PreviewStageCache()
    staged = process_linear_edit_buffer_staged(neg, adj, cache)
    check("preview matches export path", np.abs(direct - staged).max() < 1e-4)
    lite = process_linear_edit_buffer_staged(neg, adj, PreviewStageCache(), preview_lite=True)
    check("live drag matches too", np.abs(direct - lite).mean() < 0.01)
    off = process_linear_edit_buffer_staged(neg, {"Exposure2012": 0.4}, cache)
    check("switching off is not served from cache", np.abs(off - staged).mean() > 0.01)

    from camera_match import with_camera_match, camera_match_lut
    check("Camera Match stays out of it", camera_match_lut(dict(got, CameraMatch=1.0, _x=1)) is None
          and with_camera_match(got, "/nope.CR3") is got)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.xmp")
        write_xmp_adjustments(path, dict(adj))
        read = load_adjustments_from_xmp(path)
        same = all(abs(read.get(k, 0.0) - got[k]) < 1e-6 for k in NEGATIVE_KEYS)
        check("saved and reopened unchanged", same, read)
        text = open(path, encoding="utf-8").read()
        check("kept out of Adobe's namespace", "crs:FilmNeg" not in text and "rv:FilmNegative" in text)


def crops():
    from crop_suggest import CROP_RULES, find_interest, interest_map, suggest_crop

    img = np.full((240, 360, 3), 90, np.uint8)
    img[100:140, 200:235] = (230, 60, 40)
    s = find_interest(interest_map(img))
    check("the odd one out is found", s is not None and abs(s.x - 0.604) < 0.02 and abs(s.y - 0.5) < 0.02, s)
    for rule, line in CROP_RULES.items():
        for ratio in (1.0, 0.7, 1.4):
            l, r, t, b = suggest_crop(s, rule, ratio)
            x, y = (s.x - l) / (1 - l - r), (s.y - t) / (1 - t - b)
            near = min(abs(x - line), abs(x - 1 + line)), min(abs(y - line), abs(y - 1 + line))
            check(f"{rule} at {ratio}", near[0] < 0.06 and near[1] < 0.12, (x, y))
            check(f"{rule} at {ratio} keeps the shape", abs((1 - l - r) / (1 - t - b) - ratio) < 1e-6)
            check(f"{rule} at {ratio} keeps the subject whole", l <= s.left and t <= s.top
                  and 1 - r >= s.right and 1 - b >= s.bottom)
    check("an even picture gets no suggestion",
          find_interest(interest_map(np.full((240, 360, 3), 128, np.uint8))) is None)
    ramp = np.repeat(np.linspace(0, 255, 360).astype(np.uint8)[None, :, None], 240, 0).repeat(3, 2)
    check("nor does a plain gradient", find_interest(interest_map(ramp)) is None)


def mask_sliders():
    from mask_layers_xmp import deserialize_stack, serialize_stack
    from raw_mask_layers import (FOG_COLOR, MASK_LAYERS_OBJ_KEY, MaskLayer, MaskLayerStack,
                                 _composite_one_layer)
    from raw_edit_pipeline import _process_linear_edit_buffer_banded, _process_linear_edit_tail
    from raw_adjustments import DEFAULT_ADJUSTMENTS

    img = scene(400, 300)
    depth = np.repeat(np.linspace(0, 1, 400, dtype=np.float32)[:, None], 300, 1)
    fog = MaskLayer(depth.copy(), {"Fog": 100.0}, source="depth", invert=True)
    out = _composite_one_layer(img, fog)
    check("fog is full at the far end", np.abs(out[0] - FOG_COLOR).max() < 0.01)
    check("and absent up close", np.abs(out[-1] - img[-1]).max() < 1e-4)

    skin = np.full((400, 300, 3), (0.42, 0.28, 0.22), np.float32)
    skin[:, 150:] = (0.46, 0.24, 0.20)
    skin *= np.linspace(0.5, 1.2, 400, dtype=np.float32)[:, None, None]
    alpha = np.zeros((400, 300), np.float32)
    alpha[50:350, 50:250] = 1
    layer = MaskLayer(alpha, {"SkinEven": 100.0})
    even = _composite_one_layer(skin, layer)
    ratio = lambda a: a[200, 60, 0] / a[200, 60, 1] - a[200, 240, 0] / a[200, 240, 1]
    check("skin patches move together", abs(ratio(even)) < 0.25 * abs(ratio(skin)), (ratio(skin), ratio(even)))
    lum = np.array((0.2126, 0.7152, 0.0722), np.float32)
    check("light and shadow stay", np.abs(even @ lum - skin @ lum).max() < 1e-3)
    check("outside the mask is untouched", np.array_equal(even[:40], skin[:40]))

    stack = MaskLayerStack()
    stack.layers = [layer, fog]
    merged = {**DEFAULT_ADJUSTMENTS, MASK_LAYERS_OBJ_KEY: stack}
    whole = _process_linear_edit_tail(skin.copy(), merged, preview=False, chroma_denoise=False)
    bands = _process_linear_edit_buffer_banded(skin.copy(), merged, 4, chroma_denoise=False)
    check("a banded export has no seams", np.abs(whole - bands).max() < 1e-4, np.abs(whole - bands).max())

    back = deserialize_stack(serialize_stack(stack))
    check("both sliders are saved", [l.adjustments for l in back.layers] == [{"SkinEven": 100.0}, {"Fog": 100.0}],
          [l.adjustments for l in back.layers])


def panel():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from film_negative import NEGATIVE_DEFAULTS, NEGATIVE_KEYS
    from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget

    p = ImageAdjustPanelWidget()
    asked, saved = [], []
    p.film_negative_toggled.connect(asked.append)
    p.editing_finished.connect(saved.append)
    p._film_negative_btn.click()
    check("pressing asks the host to measure", asked == [True])
    vals = dict(zip(NEGATIVE_KEYS, (1.0, -5.0, -6.0, -7.0, -2.0, -3.0, -4.0)))
    p.apply_film_negative(vals)
    check("the measurement is saved", {k: saved[-1][k] for k in vals} == vals and p._film_negative_btn.isChecked())
    p.apply_film_negative(None)
    check("a refused photo turns the button off", not p._film_negative_btn.isChecked()
          and p.get_adjustments()["FilmNegative"] == 0.0)
    p.set_adjustments(vals)
    p.set_adjustments({})
    check("the next photo starts clean", {k: p.get_adjustments()[k] for k in NEGATIVE_KEYS} == NEGATIVE_DEFAULTS)
    check("suggestions wait for crop mode", p._crop_suggest_wrap.isHidden())
    p._crop_btn.click()
    check("and show with it", not p._crop_suggest_wrap.isHidden())
    rules = []
    p.crop_suggest_requested.connect(rules.append)
    for btn in p._crop_suggest_btns.values():
        btn.click()
    check("each suggestion says which rule", rules == ["thirds", "golden", "centre"])
    app.processEvents()


if __name__ == "__main__":
    negatives()
    crops()
    mask_sliders()
    panel()
    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nall passed")
    sys.stdout.flush()
    os._exit(1 if FAILURES else 0)
