#!/usr/bin/env python3
"""Qt's own strings must survive a switch to Chinese or Japanese.

The app's QTranslator is asked about every Qt string, including ones the
catalog does not have. Answering "" means "translated to nothing": the Mac
application menu lost its labels and macOS hid the File and Tools menus.
"No translation" has to be None, so Qt falls back to the source text.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "src"))

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from PyQt6.QtCore import QCoreApplication
    from PyQt6.QtWidgets import QApplication

    import i18n

    app = QApplication.instance() or QApplication([])
    for lang in ("zh_TW", "ja"):
        i18n.set_language(lang, app=app)
        for text in ("Hide %1", "Hide Others", "Quit %1", "Not in the catalog"):
            got = QCoreApplication.translate("MAC_APPLICATION_MENU", text)
            check(f"{lang}: unknown Qt text {text!r} is kept", got == text, repr(got))
        got = QCoreApplication.translate("RAWImageViewer", "File")
        check(f"{lang}: known text is translated", got not in ("", "File"), repr(got))
    i18n.set_language("en", app=app)
    got = QCoreApplication.translate("RAWImageViewer", "File")
    check("en: text is unchanged", got == "File", repr(got))

    print(f"{'FAILED: ' + ', '.join(FAILURES) if FAILURES else 'ALL PASS'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
