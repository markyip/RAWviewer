"""Messages with names and numbers in them are translated, and follow a language switch."""
import json
import os
import re
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))

from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit, QVBoxLayout, QWidget

import i18n
from i18n import translate_message as msg

app = QApplication.instance() or QApplication([])

# Every translation uses only placeholders the English text has.
strings = json.load(open(os.path.join(ROOT, "i18n", "catalog.json"), encoding="utf-8"))["strings"]
for key, entry in strings.items():
    have = set(re.findall(r"\{\d+\}", entry["en"]))
    for loc in ("zh_TW", "ja"):
        used = set(re.findall(r"\{\d+\}", entry.get(loc) or ""))
        assert used <= have, (key, loc, used - have)

i18n.set_language("zh_TW")
assert msg("Deleted 3 images") == "已刪除 3 張照片"
assert msg("Deleted 1 image") == "已刪除 1 張照片"
assert msg("Could not delete file:\nline 1\nline 2") == "無法刪除檔案：\nline 1\nline 2"
# Several in one, and a full stop added at the end.
assert msg("Edit settings pasted to 4 photo(s) · 2 already matched") == (
    "已將編輯設定貼到 4 張照片 · 2 張原本就相同"
)
assert msg("Could not find a subject in this photo.") == "在這張照片中找不到主體。"
# A pattern never takes a text it was not written for.
assert msg("Delete files?\n3 images were kept — see image list") == "Delete files?\n3 images were kept — see image list"
assert msg("New brush mask — start here") == "New brush mask — start here"
assert msg("Are you sure you want to delete 1 file?") == "確定要刪除 1 個檔案嗎？"
assert msg("Are you sure you want to move 'a b.jpg' to the Recycle Bin/Trash?").startswith("確定要將「a b.jpg」")
assert msg("Your computer was low on memory, so this photo has half the usual width and height. Merging 9 photos at full size needs about 7.6 GB of free memory; 3.0 GB was free. Close other apps or select fewer photos, then merge again.").startswith("電腦的")
assert "首次使用" in msg("Downloading the Depth model (first use, ~100 MB).\nThis happens once.")
assert msg("Radial mask placed. Use Add / Erase to refine.").startswith("已放置")
assert msg("Deleted mask “Sky 2”") == "已刪除遮罩「Sky 2」"
# What the user typed keeps its name, even when it is also a word in the app.
assert "Sky" in msg("Showing 4 photo(s) of Sky"), msg("Showing 4 photo(s) of Sky")
assert "Sky" in msg("Keywords: Sky") and "Sky" in msg("Saved version “Sky”")
assert msg("Showing 4 matching bookmarked, 3★+ images") == "正在顯示 4 張符合的3★ 以上書籤照片"
# Names and unknown text are left alone.
for text in ("IMG_0042.ARW", "Lee & Sam wedding", "", "2024 · Oslo"):
    assert msg(text) == text, text

from rawviewer_ui.widgets import LocalizedStatusBar

bar = LocalizedStatusBar()
bar.showMessage("Deleted 3 images", 0)
assert bar.currentMessage() == "已刪除 3 張照片"

# Text that changes with the state follows a switch and is never pinned.
host = QWidget()
box = QVBoxLayout(host)
typed = QLineEdit("Sky")  # A keyword the user typed is never translated.
box.addWidget(typed)
label = QLabel(msg("Deleted 3 images"))
box.addWidget(label)
i18n.set_language("ja")
i18n.retranslate_widget_tree(host)
assert label.text() == "3枚の写真を削除しました", label.text()
assert typed.text() == "Sky"
label.setText(msg("Deleted 5 images"))
i18n.set_language("en")
i18n.retranslate_widget_tree(host)
assert label.text() == "Deleted 5 images", label.text()

# The search field recognises its own progress text in any language.
i18n.set_language("ja")
shown = msg("Metadata: 5/10")
assert shown != "Metadata: 5/10" and i18n.english_source(shown) == "Metadata: 5/10"
# Translating what is already translated keeps the way back to English.
assert msg(msg("Metadata: 5/10")) == shown
assert i18n.english_source(shown) == "Metadata: 5/10"
label.setText(msg(shown))
i18n.set_language("zh_TW")
i18n.retranslate_widget_tree(host)
assert label.text() == "中繼資料：5/10", label.text()
i18n.set_language("en")
print("ok")
