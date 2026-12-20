"""Overflowing Adjust content scrolls; it never squeezes the rows.

QScrollArea sizes resizable content to max(viewport, minimumSizeHint). With
a Preferred policy that let every row shrink toward its minimum once the
sections overflowed, so opening or closing a section re-spaced the whole
panel (it looked like the content scaling and flashing).
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from PyQt6.QtCore import QSize  # noqa: E402
from PyQt6.QtWidgets import QApplication, QSizePolicy, QWidget  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])

from rawviewer_ui.adjust_panel import ImageAdjustPanelWidget  # noqa: E402


class _Squishy(QWidget):
    """A row that would accept being squeezed: hint 200, minimum 20."""

    def sizeHint(self):  # noqa: N802
        return QSize(100, 200)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(10, 20)


def main() -> int:
    p = ImageAdjustPanelWidget()
    p.resize(420, 900)
    p.show()
    sa = p._scroll_area
    inner = sa.widget()
    assert inner.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Minimum
    row = _Squishy()
    row.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    inner.layout().addWidget(row)
    for s in (p.sect_light, p.sect_color, p.sect_noise, p.sect_detail):
        s.set_expanded(True)
    for h in (420, 520, 640, 900):
        p.resize(420, h)
        for _ in range(3):
            app.processEvents()
        hint = inner.sizeHint().height()
        assert inner.height() >= hint, (h, inner.height(), hint)
        assert row.height() >= 199, f"row squeezed to {row.height()} at panel height {h}"
    print("  OK   overflowing sections scroll at their full height (no squeeze)")
    print("ALL ADJUST NO-SQUEEZE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
