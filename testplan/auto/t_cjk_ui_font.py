#!/usr/bin/env python3
"""Chinese and Japanese labels use the system's own font for them. On Windows Qt took
PMingLiU, a jagged bitmap font at these sizes, and labels lost their left edge."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if sys.platform == "win32":
    os.environ["QT_QPA_PLATFORM"] = "windows"  # the offscreen one has other fonts
else:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtGui import QFontDatabase, QTextLayout
from PyQt6.QtWidgets import QApplication, QLabel

import i18n
import theme

app = QApplication([])
failures = 0


def check(name, ok, detail=""):
    global failures
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {detail}"))
    failures += not ok


def used(font, text):
    layout = QTextLayout(text, font)
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    return {run.rawFont().familyName() for run in layout.glyphRuns()}


def label_font():
    label = QLabel("x")
    label.setStyleSheet("font-size: 12px;")  # as in the Adjust panel
    label.ensurePolished()
    return label.font()


before = app.font().families()
i18n.set_language("zh_TW")
check("the language alone does not replace a font the app has not set", app.font().families() == before)

font = app.font()
font.setFamilies(theme.font_families())
app.setFont(font)
check("the platform's own font still comes first", app.font().families()[:4] == list(theme.FONT_FAMILIES))
if sys.platform != "win32":
    check("nothing is added elsewhere", theme.font_families() == list(theme.FONT_FAMILIES))
else:
    here = set(QFontDatabase.families())
    for language, name, text in (
        ("zh_TW", "Microsoft JhengHei UI", "曝光相機匹配底片負片"),
        ("ja", "Yu Gothic UI", "露光量シャドウ編集"),
        ("zh_TW", "Microsoft JhengHei UI", "曝光相機匹配底片負片"),
        ("en", "Microsoft JhengHei UI", "照片"),
    ):
        i18n.set_language(language)
        if name not in here:
            print(f"SKIP  {name} is not installed")
            continue
        # Qt remembers a few characters' font from the language before, until restart.
        ours = {"Microsoft JhengHei UI", "Yu Gothic UI"}
        check(f"{language}: {name} comes first", app.font().families()[4] == name, app.font().families())
        check(f"{language}: labels use it, never PMingLiU", name in used(label_font(), text) <= ours, used(label_font(), text))
        check(f"{language}: Latin text stays in Segoe UI", used(label_font(), "Exposure") == {"Segoe UI"})
        check(f"{language}: so do fonts made in code", name in used(theme.ui_font(12), text) <= ours)

print(f"{failures} failure(s)")
sys.stdout.flush()
os._exit(1 if failures else 0)
