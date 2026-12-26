#!/usr/bin/env python3
"""Gallery and single-image browsing: navigation hold, preview tier, layout seed."""
import io
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def _nav_probe():
    from PyQt6.QtCore import QObject
    from main import RAWImageViewer

    class Probe(QObject):
        def __init__(self):
            super().__init__()
            self.image_files = ["a.CR3", "b.CR3", "c.CR3", "d.CR3"]
            self.current_file_index = 0
            self.steps = []
            self.allow_nav = True

        def can_navigate(self):
            return self.allow_nav

        def _capture_nav_zoom_state_before_load(self):
            pass

        def navigate_to_next_image(self):
            self.current_file_index = (self.current_file_index + 1) % len(self.image_files)
            self.steps.append(("next", self.current_file_index))

        def navigate_to_previous_image(self):
            self.current_file_index = (self.current_file_index - 1) % len(self.image_files)
            self.steps.append(("prev", self.current_file_index))

        _schedule_coalesced_navigation = RAWImageViewer._schedule_coalesced_navigation
        _flush_coalesced_navigation = RAWImageViewer._flush_coalesced_navigation
        _navigation_steps_for_filter = RAWImageViewer._navigation_steps_for_filter

    return Probe()


def test_navigation(app):
    # A wait of 10 s would show, however busy the machine is; no events are
    # processed here, so a step left to the timer would not arrive at all.
    os.environ["RAWVIEWER_NAV_COALESCE_MS"] = "10000"
    probe = _nav_probe()
    t0 = time.perf_counter()
    probe._schedule_coalesced_navigation(1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    check(
        "an isolated navigation step is dispatched immediately",
        probe.steps == [("next", 1)] and elapsed_ms < 5000.0,
        f"{elapsed_ms:.1f}ms steps={probe.steps}",
    )
    os.environ["RAWVIEWER_NAV_COALESCE_MS"] = "40"

    probe.steps.clear()
    probe._schedule_coalesced_navigation(1)
    probe._schedule_coalesced_navigation(1)
    check(
        "a rapid repeat waits instead of decoding every step",
        probe.steps == [],
        f"steps={probe.steps}",
    )
    deadline = time.time() + 0.4
    while time.time() < deadline and not probe.steps:
        app.processEvents()
        time.sleep(0.01)
    check(
        "the rapid repeat flushes as one jump",
        probe.steps == [("next", 3)],
        f"steps={probe.steps}",
    )

    blocked = _nav_probe()
    blocked.allow_nav = False
    blocked._nav_coalesce_last_flush = 0.0
    blocked._schedule_coalesced_navigation(1)
    check(
        "a step that arrives while navigation is busy is kept",
        blocked.steps == [] and blocked._nav_coalesce_delta == 1,
        f"delta={getattr(blocked, '_nav_coalesce_delta', None)}",
    )
    blocked.allow_nav = True
    deadline = time.time() + 0.4
    while time.time() < deadline and not blocked.steps:
        app.processEvents()
        time.sleep(0.01)
    check(
        "the kept step runs once navigation is free",
        blocked.steps == [("next", 1)],
        f"steps={blocked.steps}",
    )


def test_preview_tier():
    import numpy as np
    import image_load_manager as ilm

    browse = np.zeros((1080, 1620, 3), np.uint8)
    tiny = np.zeros((341, 512, 3), np.uint8)
    display = np.zeros((1280, 1920, 3), np.uint8)
    path = "/tmp/ordinary.CR3"
    check(
        "a 1620px Canon preview is large enough to browse",
        ilm._preview_ready_for_browse(browse, path),
    )
    check(
        "a 512px gallery tile is not a browse preview",
        not ilm._preview_ready_for_browse(tiny, path),
    )
    check(
        "a 1920px preview already meets the display tier",
        ilm._buffer_max_dim(display) >= ilm._min_acceptable_preview_dim(path),
    )
    check(
        "1620px is below the old display-tier cutoff",
        ilm._buffer_max_dim(browse) < ilm._min_acceptable_preview_dim(path),
        f"min={ilm._min_acceptable_preview_dim(path)}",
    )


def test_jpeg_draft():
    from PIL import Image, JpegImagePlugin
    import numpy as np
    from common_image_loader import decode_embedded_jpeg_bytes

    image = Image.fromarray(np.zeros((3000, 4500, 3), np.uint8))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    jpeg = buf.getvalue()

    calls = []
    original = JpegImagePlugin.JpegImageFile.draft

    def _draft(self, mode, size):
        calls.append(tuple(size))
        return original(self, mode, size)

    JpegImagePlugin.JpegImageFile.draft = _draft
    try:
        decoded = decode_embedded_jpeg_bytes(jpeg, 2048)
    finally:
        JpegImagePlugin.JpegImageFile.draft = original

    check("a 2048px request still returns a 2048px image", decoded is not None and max(decoded.shape[:2]) == 2048)
    check("a 2048px request uses JPEG draft decode", bool(calls), f"drafts={calls}")
    if calls:
        width, height = calls[0]
        check(
            "draft size follows the image aspect rather than a square box",
            width != height and max(width, height) == 2048,
            f"draft={calls[0]}",
        )


def test_layout_seed():
    from main import _gallery_layout_paths_to_seed

    files = ["a.CR3", "b.CR3", "c.CR3"]
    bulk = {"a.CR3": {"original_width": 6000}, "b.CR3": {"original_width": 0}}
    missing = _gallery_layout_paths_to_seed(files, bulk, {"c.CR3"})
    check(
        "layout seed skips paths that already have dimensions or were already queried",
        missing == ["b.CR3"],
        f"missing={missing}",
    )


def test_canon_preview():
    sample = "/Volumes/Development/Development/Canon_Sample/6J8A0376.CR3"
    if not os.path.isfile(sample):
        print("SKIP  Canon CR3 sample absent")
        return
    from enhanced_raw_processor import extract_embedded_jpeg_by_scan
    import image_load_manager as ilm

    preview = extract_embedded_jpeg_by_scan(sample, 1920)
    dim = 0 if preview is None else max(preview.shape[:2])
    check(
        "Canon CR3 fast preview is browse-sized even when below 1920px",
        preview is not None
        and ilm._preview_ready_for_browse(preview, sample)
        and dim < ilm._min_acceptable_preview_dim(sample),
        f"dim={dim}",
    )


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    test_navigation(app)
    test_preview_tier()
    test_jpeg_draft()
    test_layout_seed()
    test_canon_preview()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
