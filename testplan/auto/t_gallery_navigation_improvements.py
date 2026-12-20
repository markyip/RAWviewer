"""Regression tests for gallery navigation, scheduling, and badge fixes."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtWidgets import QApplication

_app = QApplication.instance() or QApplication(sys.argv)


def test_image_load_manager_batch_cancel_and_reaim_prune() -> None:
    from image_load_manager import ImageLoadManager, ImageLoadTask, Priority

    mgr = ImageLoadManager(max_workers=2)
    try:
        # Enqueue 10 dummy gallery tasks directly without starting workers
        mgr._stopped = True
        for i in range(10):
            p = f"/tmp/fake_{i}.jpg"
            t = ImageLoadTask(p, Priority.CURRENT, {"thumbnail"}, gallery_thumbnail=True)
            t.task_key = (p, "thumb")
            mgr._active_tasks[t.task_key] = t
            mgr._task_keys_by_path[p].add(t.task_key)
            mgr._work_queue.put(t)

        # Single-pass reaim_and_prune drops items with distance > 4
        rescored, dropped = mgr.reaim_and_prune(
            lambda p: int(p.split("_")[1].split(".")[0]), max_distance=4
        )
        assert rescored == 5, f"Expected 5 rescored, got {rescored}"
        assert len(dropped) == 5, f"Expected 5 dropped, got {len(dropped)}"
        assert "/tmp/fake_9.jpg" in dropped
        assert "/tmp/fake_0.jpg" not in dropped

        # Batch cancel_tasks cancels remaining 3 paths in one lock/compaction
        cancelled = mgr.cancel_tasks(["/tmp/fake_0.jpg", "/tmp/fake_1.jpg", "/tmp/fake_2.jpg"])
        assert cancelled == 3
        assert mgr._work_queue.qsize() == 2
    finally:
        if hasattr(mgr, "shutdown"):
            mgr.shutdown()

    # A failed distance lookup must not be treated as the current row.
    mgr = ImageLoadManager(max_workers=2)
    try:
        mgr._stopped = True
        unknown = ImageLoadTask(
            "/tmp/unknown.jpg", Priority.CURRENT, {"thumbnail"}, gallery_thumbnail=True
        )
        unknown.task_key = ("/tmp/unknown.jpg", "thumb")
        mgr._active_tasks[unknown.task_key] = unknown
        mgr._task_keys_by_path["/tmp/unknown.jpg"].add(unknown.task_key)
        mgr._work_queue.put(unknown)

        def _boom(_path):
            raise RuntimeError("distance unavailable")

        rescored, dropped = mgr.reaim_and_prune(_boom, max_distance=4)
        assert "/tmp/unknown.jpg" not in dropped
        assert mgr._work_queue.qsize() == 1
        assert rescored == 0
        assert not unknown.is_cancelled()
    finally:
        if hasattr(mgr, "shutdown"):
            mgr.shutdown()


def test_thumbnail_label_badge_short_circuit() -> None:
    from PyQt6.QtGui import QPixmap
    from rawviewer_ui.widgets import ThumbnailLabel

    w = ThumbnailLabel()
    pm = QPixmap(64, 64)
    pm.fill()
    w.setPixmap(pm)

    w.set_gallery_color_label("Red")
    badge = w._color_label_badge
    assert badge is not None and not badge.isHidden()

    calls = {"n": 0}
    orig_ss = badge.setStyleSheet

    def _counting_ss(s):
        calls["n"] += 1
        return orig_ss(s)

    badge.setStyleSheet = _counting_ss
    # Repeating the same color label must NOT re-apply stylesheet
    w.set_gallery_color_label("Red")
    w.set_gallery_rating(3)
    w.set_gallery_rating(3)
    w.set_gallery_edited(True)
    w.set_gallery_edited(True)
    assert calls["n"] == 0, f"Unexpected stylesheet churn: {calls['n']}"


if __name__ == "__main__":
    test_image_load_manager_batch_cancel_and_reaim_prune()
    test_thumbnail_label_badge_short_circuit()
    print("PASS: t_gallery_navigation_improvements.py")
