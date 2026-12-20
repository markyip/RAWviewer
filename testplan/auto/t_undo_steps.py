#!/usr/bin/env python3
"""Cmd+Z undoes exactly the last edit; Cmd+Shift+Z redoes it.

Regressions covered:
1. A commit that changes nothing (panel open/close, a repeated slider
   release) used to count as a change, because the panel reports
   CreativeLUTName="" / CreativeLUTWorkingSpace="Rec709" with no LUT while
   the sidecar stores neither. Each one rewrote the XMP and stacked an undo
   step equal to the current state, so Cmd+Z lagged one edit behind.
2. Redo was bound twice to Ctrl+Shift+Z (StandardKey.Redo + an explicit
   alt); Qt treats that as ambiguous and fires neither.
"""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv)
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def test_no_change_matches():
    import main as M

    match = M.RAWImageViewer._adjustments_match
    panel_adj = {"Exposure2012": 1.0, "CreativeLUTName": "", "CreativeLUTWorkingSpace": "Rec709"}
    disk_adj = {"Exposure2012": 1.0}
    check("empty LUT fields == absent", match(panel_adj, disk_adj))
    check("None == absent", match({"Exposure2012": 1.0, "Foo": None}, disk_adj))
    check("real change still differs", not match({"Exposure2012": 1.5}, disk_adj))
    with_lut = {"Exposure2012": 1.0, "CreativeLUTName": "Film.cube", "CreativeLUTWorkingSpace": "Rec709"}
    check("a set LUT is a change", not match(with_lut, disk_adj))
    check(
        "LUT space matters once a LUT is set",
        not match(with_lut, dict(with_lut, CreativeLUTWorkingSpace="Linear")),
    )


def test_record_undo_step():
    import main as M

    host = types.SimpleNamespace()
    host._adjustments_match = M.RAWImageViewer._adjustments_match
    rec = M.RAWImageViewer._record_undo_step.__get__(host)
    host._redo_stack = {"a.jpg": [{"Exposure2012": 2.0}]}
    rec("a.jpg", {"Exposure2012": 0.0})
    check("one step recorded", len(host._undo_stack["a.jpg"]) == 1)
    check("new edit clears redo", "a.jpg" not in host._redo_stack)
    rec("a.jpg", {"Exposure2012": 0.0, "CreativeLUTName": ""})
    check("equivalent snapshot not stacked twice", len(host._undo_stack["a.jpg"]) == 1)
    rec("a.jpg", {"Exposure2012": 1.0})
    check("distinct snapshot stacked", len(host._undo_stack["a.jpg"]) == 2)


def test_undo_recorded_only_on_write():
    src = open(os.path.join(ROOT, "src", "main.py"), encoding="utf-8").read()
    start = src.index("    def _on_adjust_panel_editing_finished(self, adj: dict)")
    body = src[start : src.index("\n    def ", start + 10)]
    rec_at = body.find("self._record_undo_step(path, old_adj)")
    write_at = body.find("write_xmp_adjustments_for_file(path, adj)")
    nochange_at = body.find("if self._adjustments_match(adj, old_adj):")
    check("undo step recorded in editing_finished", rec_at > 0)
    check(
        "undo step recorded after the no-change check, before the write",
        0 < nochange_at < rec_at < write_at,
        f"nochange={nochange_at} rec={rec_at} write={write_at}",
    )


def test_redo_binding_not_ambiguous():
    from PyQt6.QtGui import QKeySequence

    redo = {k.toString() for k in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo)}
    src = open(os.path.join(ROOT, "src", "main.py"), encoding="utf-8").read()
    guarded = 'if "Ctrl+Shift+Z" not in _redo_keys:' in src
    check(
        "extra Ctrl+Shift+Z redo only when the platform Redo lacks it",
        guarded,
        f"platform Redo={sorted(redo)}",
    )
    check(
        "key fallback sends Shift+Cmd+Z to redo, not undo",
        "if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:\n                self._shortcut_activate_redo()"
        in src,
    )


def main() -> int:
    test_no_change_matches()
    test_record_undo_step()
    test_undo_recorded_only_on_write()
    test_redo_binding_not_ambiguous()
    print(f"\n{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
