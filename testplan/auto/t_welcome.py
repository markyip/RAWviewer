"""The opening screen: recent folders, and names that are not interface text."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QMimeData, QSettings
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

import i18n
from rawviewer_ui.welcome import RECENT_MAX, WelcomeView, recent_folders, remember_folder

app = QApplication([])
tmp = os.path.realpath(tempfile.mkdtemp())
s = QSettings(os.path.join(tmp, "s.ini"), QSettings.Format.IniFormat)
assert recent_folders(s) == []
s.setValue("last_opened_dir", tmp)
assert recent_folders(s) == [tmp], "an existing user starts with the last folder"
dirs = [os.path.join(tmp, f"d{i}") for i in range(RECENT_MAX + 2)]
for d in dirs:
    os.mkdir(d)
    remember_folder(s, d)
    s.sync()
remember_folder(s, dirs[3])
got = recent_folders(s)
assert got[0] == dirs[3] and got[1] == dirs[-1] and len(got) == RECENT_MAX and len(set(got)) == len(got), got
os.rmdir(dirs[-1])
assert dirs[-1] not in recent_folders(s), "a folder that is gone is not offered"
one = QSettings(os.path.join(tmp, "one.ini"), QSettings.Format.IniFormat)
remember_folder(one, tmp)
one.sync()
assert recent_folders(QSettings(os.path.join(tmp, "one.ini"), QSettings.Format.IniFormat)) == [tmp]

sky = os.path.join(tmp, "Sky")
os.mkdir(sky)
host = QWidget()
host.resize(900, 700)
i18n.set_language("en")
v = WelcomeView(host, lambda m: True, lambda m: True)
v.set_recent([sky])
host.show()
v.cover(host.rect)
i18n.set_language("zh_TW")
i18n.retranslate_widget_tree(host)
texts = [b.text() for b in v.findChildren(QPushButton)]
assert "開啟資料夾" in texts and "開啟照片" in texts, texts
row = v._recent.itemAt(0).widget()
assert row.folder == sky and row.accessibleName() == sky and row.text() == ""
chosen = []
v.folder_chosen.connect(chosen.append)
row.click()
assert chosen == [sky]
host.resize(1000, 800)
for _ in range(5):
    app.processEvents()
assert v.geometry() == host.rect(), "follows the window"
i18n.set_language("en")
print("ok")

# --- the tour: every page draws, can be skipped, and fits its words ---
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest

from rawviewer_ui.tour import LOOP_S, SLIDES, TourDialog

for lang in ("en", "zh_TW", "ja"):
    i18n.set_language(lang)
    for draw, title, line in SLIDES:
        assert lang == "en" or i18n.translate_message(title) != title, (lang, title)
        assert lang == "en" or i18n.translate_message(line) != line, (lang, line)
        for t in (0.0, 1.0, 2.5, LOOP_S):
            from PyQt6.QtGui import QPainter

            image = QImage(584, 292, QImage.Format.Format_ARGB32)
            p = QPainter(image)
            draw(p, 584, 292, t)
            p.end()
    tour = TourDialog()
    tour.show()
    for i in range(len(SLIDES)):
        assert tour.stage.index == i
        room = tour._line.width() - 80
        needed = tour._line.fontMetrics().boundingRect(0, 0, room, 500, int(Qt.TextFlag.TextWordWrap), tour._line.text())
        assert needed.height() <= tour._line.height(), (lang, i, needed.height())
        if i < len(SLIDES) - 1:
            QTest.keyClick(tour, Qt.Key.Key_Right)
    QTest.keyClick(tour, Qt.Key.Key_Left)
    assert tour.stage.index == len(SLIDES) - 2
    QTest.keyClick(tour, Qt.Key.Key_Escape)
    assert not tour.isVisible(), "Escape skips it"
i18n.set_language("en")
print("tour ok")
