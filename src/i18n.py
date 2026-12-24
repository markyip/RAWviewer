"""In-app UI localization engine backed by ``i18n/catalog.json``.

Supports English (``en``), Traditional Chinese (``zh_TW``), and Japanese
(``ja``), plus ``auto`` (detects the OS locale via ``QLocale.system()``).

Provides:
- Key-based translation ``tr(key, fallback=None)``
- Source-string translation ``translate_text(en_text)``
- Qt ``CatalogTranslator(QTranslator)`` for ``QCoreApplication.translate`` / ``tr()``
- Instant live widget-tree retranslation ``retranslate_widget_tree(root)`` that
  preserves each widget's canonical English source text in a Qt dynamic property
  so switching ``en -> zh_TW -> ja -> en`` is 100% lossless with zero restart.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

_KELVIN_ITEM_RE = re.compile(r"^(?P<name>.+) \((?P<kelvin>\d+)K\)$")
_APPLIED_ITEM_RE = re.compile(r"^(?P<name>.+) \(Applied\)$")
# Trailing shortcut added by theme.with_shortcut / inline tips: "Save (⌘S)",
# "Close Adjust (E)", "Settings (Ctrl+,)". Body is translated; the key stays.
_SHORTCUT_TAIL_RE = re.compile(
    r"^(?P<body>.+) \((?P<sc>"
    r"(?:⌘|⌥|⌃|⇧)[^)]{0,8}"
    r"|(?:Ctrl|Alt|Shift|Cmd|Option|Control|Command)(?:\+[^)]{1,12})?"
    r"|Delete|Esc|Enter|Return|Space|Tab"
    r"|[A-Za-z0-9][A-Za-z0-9+/,.?]{0,11}"
    r")\)$",
    re.DOTALL,
)
_RATE_STAR_RE = re.compile(r"^Rate (?P<n>\d+) stars? \((?P=n)\)$")
_SHOW_STAR_RE = re.compile(
    r"^Show (?P<n>\d+)★ and above(?: \(click again to clear\))?$"
)
_COLOR_LABEL_RE = re.compile(
    r"^(?P<name>.+) label(?: \((?P<sc>[^)]+)\))?"
    r"(?: — active \(click to clear\))?$"
)
_ALREADY_MASKED_RE = re.compile(
    r"^(?P<label>.+) — already masked in this photo\.\n\n"
    r"It would return exactly the same selection again\. Select the "
    r"existing\n(?P=label) mask to adjust it, delete it to start over, "
    r"or use Smart Object\nto pick a specific object instead\.$"
)
_MASKS_PARTIAL_RE = re.compile(
    r"^Only (?P<loaded>\d+) of this photo's (?P<total>\d+) masks loaded\.\n\n"
    r"Mask edits are not being saved, so the ones that did not "
    r"load stay safe on disk\. Open the Masks tab to raise the "
    r"limit or to keep just these\.$"
)
_MASKS_LIMIT_RE = re.compile(
    r"^Only (?P<loaded>\d+) masks loaded — the limit was reached\.\n\n"
    r"Mask edits are not being saved, so the ones that did not "
    r"load stay safe on disk\. Open the Masks tab to raise the "
    r"limit or to keep just these\.$"
)

logger = logging.getLogger(__name__)

LANGUAGE_SETTING_KEY = "ui/language"
SUPPORTED_LANGUAGES: Tuple[Tuple[str, str], ...] = (
    ("auto", "System Default"),
    ("en", "English"),
    ("zh_TW", "繁體中文 (Traditional Chinese)"),
    ("ja", "日本語 (Japanese)"),
)

# Extra UI labels added alongside catalog.json so every top-level menu/dialog
# item translates cleanly even if not yet mirrored in catalog.json.
_EXTRA_STRINGS: Dict[str, Dict[str, str]] = {
    "menu.language": {"en": "Language", "zh_TW": "語言", "ja": "言語"},
    "menu.language.auto": {"en": "System Default", "zh_TW": "跟隨系統", "ja": "システム設定"},
    "menu.people": {"en": "People…", "zh_TW": "人物…", "ja": "人物…"},
    "menu.album_map": {"en": "Album Location Map…", "zh_TW": "相簿地點地圖…", "ja": "アルバム撮影地マップ…"},
    "menu.ingest": {"en": "Ingest from Card…", "zh_TW": "從記憶卡匯入…", "ja": "カードから読み込み…"},
    "menu.rank_burst": {"en": "Rank Burst by Sharpness", "zh_TW": "依銳利度排序連拍", "ja": "シャープネスで連写をランク付け"},
    "menu.export_queue": {"en": "Export Queue…", "zh_TW": "匯出佇列…", "ja": "書き出しキュー…"},
    "menu.add_queue": {"en": "Add to Export Queue", "zh_TW": "加入匯出佇列", "ja": "書き出しキューに追加"},
    "menu.keywords": {"en": "Keywords…", "zh_TW": "關鍵字…", "ja": "キーワード…"},
    "export.ai_upscale_strength": {"en": "AI upscale strength", "zh_TW": "AI 放大強度", "ja": "AI超解像の強さ"},
}

_CATALOG_LOADED = False
_BY_KEY: Dict[str, Dict[str, str]] = {}
_BY_EN: Dict[str, Dict[str, str]] = {}
_BY_EN_LOWER: Dict[str, Dict[str, str]] = {}
_CURRENT_LOCALE = "en"
# Catalog entries with {0}, {1}… as patterns, the most specific first.
_TEMPLATES: List[Tuple["re.Pattern[str]", Dict[str, str]]] = []
# Text produced by translate_message -> its English source, for live switches.
_SHOWN: Dict[str, str] = {}
_SHOWN_MAX = 20000
_ACTIVE_TRANSLATOR = None


def _catalog_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "i18n", "catalog.json"),
        os.path.join(here, "i18n", "catalog.json"),
    ]
    meipass = getattr(__import__("sys"), "_MEIPASS", None)
    if meipass:
        candidates.insert(0, os.path.join(meipass, "i18n", "catalog.json"))
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    return os.path.abspath(candidates[0])


def _ensure_catalog_loaded() -> None:
    global _CATALOG_LOADED
    if _CATALOG_LOADED:
        return
    _CATALOG_LOADED = True
    _BY_KEY.clear()
    _BY_EN.clear()
    _BY_EN_LOWER.clear()

    path = _catalog_path()
    entries: Dict[str, Dict[str, str]] = {}
    try:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            raw = data.get("strings") if isinstance(data, dict) else None
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        entries[str(k)] = {
                            loc: str(val)
                            for loc, val in v.items()
                            if loc in ("en", "zh_TW", "ja", "names") and isinstance(val, str)
                        }
    except Exception as exc:
        logger.warning("[I18N] Could not load %s: %s", path, exc)

    for k, v in _EXTRA_STRINGS.items():
        entries.setdefault(k, dict(v))

    _TEMPLATES.clear()
    for key, loc_map in entries.items():
        _BY_KEY[key] = loc_map
        en_val = loc_map.get("en", "")
        if "{0}" in en_val:
            _TEMPLATES.append((_template_pattern(en_val), loc_map))
            continue
        if en_val and en_val not in _BY_EN:
            _BY_EN[en_val] = loc_map
        if en_val:
            _BY_EN_LOWER.setdefault(en_val.lower(), loc_map)
            amp = en_val.replace("&", "&&")
            if amp != en_val and amp not in _BY_EN:
                _BY_EN[amp] = loc_map
                _BY_EN_LOWER.setdefault(amp.lower(), loc_map)
    _TEMPLATES.sort(key=lambda t: len(t[1]["en"]), reverse=True)


_NOUNS = "class|file|image|mask|match|photo|point|preview|result|star"
_COUNTED_RE = re.compile(
    rf" (?:(?:bookmarked |focus |search )?(?:{_NOUNS})|detected|failed)(?! placed| added)"
)
_PLURAL_RE = re.compile(rf"(?:{_NOUNS})$")


def _template_pattern(english: str) -> "re.Pattern[str]":
    """Regex for a ``{0}`` entry; strict where a loose one takes other text."""
    parts = re.split(r"\{\d+\}", english)
    out = re.escape(parts[0])
    for before, after in zip(parts, parts[1:]):
        if _PLURAL_RE.search(before) and not after[:1].isalpha():
            value = r"(|s|es)"  # image{1}: the plural ending
        elif _COUNTED_RE.match(after) or before in ("Face ", "Subject ", "Version "):
            value = r"([\d,./]+)"
        else:
            value = r"(.*?)"
        out += value + re.escape(after)
    return re.compile(out, re.DOTALL)


def normalize_locale(code: Optional[str]) -> str:
    """Normalize a locale / preference string into 'en', 'zh_TW', or 'ja'."""
    raw = str(code or "").strip()
    if not raw or raw.lower() == "auto":
        return detect_system_locale()
    low = raw.lower().replace("-", "_")
    if low.startswith("zh"):
        return "zh_TW"
    if low.startswith("ja"):
        return "ja"
    return "en"


def detect_system_locale() -> str:
    """Map the OS locale (via QLocale or LANG) to a supported app locale."""
    try:
        from PyQt6.QtCore import QLocale

        name = QLocale.system().name() or ""
        low = name.lower().replace("-", "_")
        if low.startswith("zh"):
            return "zh_TW"
        if low.startswith("ja"):
            return "ja"
    except Exception:
        pass
    env_lang = (os.environ.get("LC_ALL") or os.environ.get("LANG") or "").lower()
    if env_lang.startswith("zh"):
        return "zh_TW"
    if env_lang.startswith("ja"):
        return "ja"
    return "en"


def get_language() -> str:
    """Return the active resolved locale ('en', 'zh_TW', or 'ja')."""
    return _CURRENT_LOCALE


def load_language_pref(settings) -> str:
    """Read stored preference ('auto', 'en', 'zh_TW', 'ja') from QSettings."""
    try:
        val = str(settings.value(LANGUAGE_SETTING_KEY, "auto") or "auto").strip()
        if val in {code for code, _ in SUPPORTED_LANGUAGES}:
            return val
    except Exception:
        pass
    return "auto"


def save_language_pref(settings, pref: str) -> None:
    """Persist chosen language preference ('auto', 'en', 'zh_TW', 'ja')."""
    valid = {code for code, _ in SUPPORTED_LANGUAGES}
    chosen = pref if pref in valid else "auto"
    try:
        settings.setValue(LANGUAGE_SETTING_KEY, chosen)
    except Exception:
        pass


def set_language(code: Optional[str], *, app=None, root_widget=None) -> str:
    """Switch active UI language, install QTranslator, and retranslate live widgets.

    Returns the resolved locale ('en', 'zh_TW', or 'ja').
    """
    global _CURRENT_LOCALE, _ACTIVE_TRANSLATOR
    _ensure_catalog_loaded()
    resolved = normalize_locale(code)
    _CURRENT_LOCALE = resolved

    if app is None:
        try:
            from PyQt6.QtWidgets import QApplication

            app = QApplication.instance()
        except Exception:
            app = None

    if app is not None:
        try:
            if _ACTIVE_TRANSLATOR is not None:
                app.removeTranslator(_ACTIVE_TRANSLATOR)
                _ACTIVE_TRANSLATOR = None
            if resolved != "en":
                trans = _make_qt_translator(resolved)
                if trans is not None:
                    app.installTranslator(trans)
                    _ACTIVE_TRANSLATOR = trans
        except Exception as exc:
            logger.debug("[I18N] QTranslator install skipped: %s", exc)
        try:
            # Chinese and Japanese want different fonts; only once the app has its own.
            import theme

            font = app.font()
            names = theme.font_families()
            if font.families() != names and set(theme.FONT_FAMILIES) <= set(font.families()):
                font.setFamilies(names)
                app.setFont(font)
        except Exception as exc:
            logger.debug("[I18N] Font not changed: %s", exc)

    if root_widget is not None:
        retranslate_widget_tree(root_widget)
    elif app is not None:
        try:
            for w in app.topLevelWidgets():
                retranslate_widget_tree(w)
        except Exception:
            pass

    return resolved


def tr(key: str, fallback: Optional[str] = None, *, locale: Optional[str] = None) -> str:
    """Translate a catalog key (e.g. 'menu.file.open') into the active locale."""
    _ensure_catalog_loaded()
    loc = normalize_locale(locale) if locale is not None else _CURRENT_LOCALE
    entry = _BY_KEY.get(key)
    if entry:
        val = entry.get(loc) or entry.get("en")
        if val:
            return val
    return fallback if fallback is not None else key


def _can_anchor_english(text: str) -> bool:
    """True when ``text`` is an English UI string the catalog can restore later."""
    if not text:
        return False
    if _lookup_english(text) is not None:
        return True
    base = text[:-1] if text.endswith(":") or text.endswith("：") else text
    if base != text and _lookup_english(base) is not None:
        return True
    shortcut = _SHORTCUT_TAIL_RE.fullmatch(text)
    if shortcut and _can_anchor_english(shortcut.group("body")):
        return True
    return translate_text(text, locale="zh_TW") != text


def set_translated_tooltip(widget, english: str) -> None:
    """Store the English tooltip source and show it in the active language."""
    source = str(english or "")
    try:
        widget.setProperty("_i18n_en_tip", source if source else None)
    except Exception:
        pass
    try:
        widget.setToolTip(translate_text(source) if source else "")
    except Exception:
        try:
            widget.setToolTip(source)
        except Exception:
            pass


def _lookup_english(text: str) -> Optional[Dict[str, str]]:
    """Return the catalog entry for an English UI string, ignoring case and &&."""
    if not text:
        return None
    entry = _BY_EN.get(text)
    if entry:
        return entry
    stripped = text.replace("&&", "&")
    if stripped != text:
        entry = _BY_EN.get(stripped)
        if entry:
            return entry
    return _BY_EN_LOWER.get(text.lower()) or _BY_EN_LOWER.get(stripped.lower())


def translate_text(text: str, *, locale: Optional[str] = None) -> str:
    """Translate an exact English UI string via the catalog reverse index.

    Returns ``text`` unchanged if not present in the catalog or if locale is 'en'.
    Adjust section headers are stored uppercase (``LIGHT``); those still match
    the catalog's ``Light`` entry.
    """
    if not text:
        return text
    _ensure_catalog_loaded()
    loc = normalize_locale(locale) if locale is not None else _CURRENT_LOCALE
    if loc == "en":
        return text
    entry = _lookup_english(text)
    if entry:
        return entry.get(loc) or text
    # Also try stripping trailing colon (common for QFormLayout labels like "Exposure:").
    if text.endswith(":") or text.endswith("："):
        base = text[:-1]
        entry2 = _lookup_english(base)
        if entry2 and entry2.get(loc):
            return entry2[loc] + "："
    kelvin = _KELVIN_ITEM_RE.fullmatch(text)
    if kelvin:
        name = translate_text(kelvin.group("name"), locale=loc)
        if name != kelvin.group("name"):
            return f"{name} ({kelvin.group('kelvin')}K)"
    applied = _APPLIED_ITEM_RE.fullmatch(text)
    if applied:
        name = translate_text(applied.group("name"), locale=loc)
        suffix = translate_text("Applied", locale=loc)
        if name != applied.group("name") or suffix != "Applied":
            return f"{name} ({suffix})"
    shortcut = _SHORTCUT_TAIL_RE.fullmatch(text)
    if shortcut:
        body = shortcut.group("body")
        translated_body = translate_text(body, locale=loc)
        if translated_body != body:
            return f"{translated_body} ({shortcut.group('sc')})"
    rate = _RATE_STAR_RE.fullmatch(text)
    if rate:
        n = rate.group("n")
        if loc == "zh_TW":
            return f"評 {n} 星（{n}）"
        if loc == "ja":
            return f"{n}つ星を付ける（{n}）"
    show = _SHOW_STAR_RE.fullmatch(text)
    if show:
        n = show.group("n")
        clear = "click again to clear" in text
        if loc == "zh_TW":
            return f"顯示 {n}★ 以上" + ("（再按一次可清除）" if clear else "")
        if loc == "ja":
            return f"{n}★以上を表示" + ("（再クリックで解除）" if clear else "")
    color = _COLOR_LABEL_RE.fullmatch(text)
    if color:
        name = translate_text(color.group("name"), locale=loc)
        label_word = translate_text("label", locale=loc)
        if label_word == "label":
            label_word = {"zh_TW": "標籤", "ja": "ラベル"}.get(loc, "label")
        sc = color.group("sc")
        active = "active (click to clear)" in text
        piece = f"{name} {label_word}" if loc != "en" else f"{name} label"
        if loc == "zh_TW":
            piece = f"{name}{label_word}"
        if sc:
            piece = f"{piece} ({sc})"
        if active:
            if loc == "zh_TW":
                piece = f"{piece} — 使用中（按一下清除）"
            elif loc == "ja":
                piece = f"{piece} — 使用中（クリックで解除）"
            else:
                piece = f"{piece} — active (click to clear)"
        if piece != text:
            return piece
    masked = _ALREADY_MASKED_RE.fullmatch(text)
    if masked:
        label = translate_text(masked.group("label"), locale=loc)
        if loc == "zh_TW":
            return (
                f"{label} — 這張照片已經有此遮罩。\n\n"
                f"再做一次會得到完全相同的選取。請選取現有的\n{label} 遮罩來調整、刪除後重做，"
                f"或改用智慧物件\n挑選特定物件。"
            )
        if loc == "ja":
            return (
                f"{label} — この写真にはすでにマスクがあります。\n\n"
                f"同じ選択が再び返るだけです。既存の\n{label} マスクを選んで調整するか、削除してやり直すか、"
                f"スマートオブジェクト\nで特定の対象を選んでください。"
            )
    partial = _MASKS_PARTIAL_RE.fullmatch(text)
    if partial:
        loaded, total = partial.group("loaded"), partial.group("total")
        if loc == "zh_TW":
            return (
                f"這張照片只載入了 {loaded} / {total} 個遮罩。\n\n"
                "遮罩編修目前不會儲存，未載入的遮罩仍安全留在磁碟上。"
                "請開啟遮罩分頁以提高上限，或只保留目前這些。"
            )
        if loc == "ja":
            return (
                f"この写真のマスクは {total} 個中 {loaded} 個だけ読み込まれました。\n\n"
                "マスク編集は保存されないため、読み込まれなかったマスクはディスクに残ります。"
                "マスクタブを開いて上限を上げるか、今あるものだけ残してください。"
            )
    limit = _MASKS_LIMIT_RE.fullmatch(text)
    if limit:
        loaded = limit.group("loaded")
        if loc == "zh_TW":
            return (
                f"只載入了 {loaded} 個遮罩 — 已達上限。\n\n"
                "遮罩編修目前不會儲存，未載入的遮罩仍安全留在磁碟上。"
                "請開啟遮罩分頁以提高上限，或只保留目前這些。"
            )
        if loc == "ja":
            return (
                f"{loaded} 個のマスクだけ読み込まれました — 上限に達しました。\n\n"
                "マスク編集は保存されないため、読み込まれなかったマスクはディスクに残ります。"
                "マスクタブを開いて上限を上げるか、今あるものだけ残してください。"
            )
    return text


def translate_message(text: str) -> str:
    """Translate a message that may contain names or numbers.

    Pass the finished English text ("Exported a.jpg: /out/a.jpg"). It is matched
    against the catalog's ``{0}`` entries; no match returns it unchanged. Use it
    for messages and dialogs, not for text that is purely the user's own.
    """
    if not text or not isinstance(text, str):
        return text
    # Text that is already translated comes back in (a status shown again).
    text = _SHOWN.get(text, text)
    result = _translate_message(text)
    if len(_SHOWN) >= _SHOWN_MAX:
        for old in list(_SHOWN)[: _SHOWN_MAX // 2]:
            del _SHOWN[old]
    _SHOWN[result] = text
    return result


def english_source(text: str) -> str:
    """The English text that ``translate_message`` turned into ``text``."""
    return _SHOWN.get(text, text)


def _translate_message(text: str) -> str:
    result = translate_text(text)
    if result == text and _CURRENT_LOCALE != "en":
        for pattern, loc_map in _TEMPLATES:
            match = pattern.fullmatch(text)
            if match is None or not loc_map.get(_CURRENT_LOCALE):
                continue
            result = loc_map[_CURRENT_LOCALE]
            # "names" lists the places that hold what the user typed: kept as is.
            names = loc_map.get("names", "")
            values = [
                v if str(i) in names else _translate_message(v)
                for i, v in enumerate(match.groups())
            ]
            return re.sub(r"\{(\d+)\}", lambda m: values[int(m.group(1))], result)
        # Several messages in one, or one with a full stop added.
        for joint in ("\n\n", " · "):
            if joint in text:
                return joint.join(_translate_message(part) for part in text.split(joint))
        if text.endswith(".") and not text.endswith(".."):
            body = _translate_message(text[:-1])
            if body != text[:-1]:
                return body if body.endswith("。") else body + "。"
    return result


def _make_qt_translator(locale: str):
    try:
        from PyQt6.QtCore import QTranslator

        class CatalogTranslator(QTranslator):
            def __init__(self, loc: str):
                super().__init__()
                self._loc = loc

            def isEmpty(self) -> bool:  # noqa: N802
                return False

            def translate(self, context, source_text, disambiguation=None, n=-1):  # noqa: N802
                # None means "no translation, keep the source text". An empty
                # string would mean "translated to nothing": Qt then blanked its
                # own strings, and macOS hid the File and Tools menus.
                if not source_text:
                    return None
                translated = translate_text(str(source_text), locale=self._loc)
                return translated if translated != source_text else None

        return CatalogTranslator(locale)
    except Exception:
        return None


def _retranslate_prop(obj, getter_name: str, setter_name: str, prop_name: str) -> None:
    getter = getattr(obj, getter_name, None)
    setter = getattr(obj, setter_name, None)
    if not callable(getter) or not callable(setter):
        return
    try:
        shown = str(getter() or "")
        if shown in _SHOWN:
            # Text that changes with the state: follow it, never pin it.
            new_text = translate_message(_SHOWN[shown])
            if new_text != shown:
                setter(new_text)
            return
        saved = obj.property(prop_name)
        if saved is None:
            cur = str(getter() or "")
            if not cur:
                return
            # Only anchor English source strings we actually know how to translate
            # so dynamic counters / filenames are never frozen in properties.
            _ensure_catalog_loaded()
            if not _can_anchor_english(cur):
                return
            obj.setProperty(prop_name, cur)
            src = cur
        else:
            src = str(saved)
        new_text = translate_text(src)
        if str(getter() or "") != new_text:
            setter(new_text)
    except Exception:
        pass


def _native_menubar_object_ids() -> Optional[set]:
    """IDs of the realized macOS menu bar, its menus, and their actions.

    Returns ``None`` when the bar cannot be inspected, so callers can skip
    every menu rather than risk retitling a native NSMenuItem.
    """
    ids: set[int] = set()
    try:
        from PyQt6.QtWidgets import QApplication, QMenuBar

        app = QApplication.instance()
        if app is None:
            return ids

        def _walk_menu(menu) -> None:
            if menu is None:
                return
            ids.add(id(menu))
            menu_action = menu.menuAction()
            if menu_action is not None:
                ids.add(id(menu_action))
            for act in menu.actions():
                ids.add(id(act))
                submenu = act.menu()
                if submenu is not None:
                    _walk_menu(submenu)

        for widget in app.topLevelWidgets():
            menubar = None
            try:
                getter = getattr(widget, "menuBar", None)
                if callable(getter):
                    menubar = getter()
            except Exception:
                menubar = None
            if menubar is None or not isinstance(menubar, QMenuBar):
                continue
            ids.add(id(menubar))
            for act in menubar.actions():
                ids.add(id(act))
                submenu = act.menu()
                if submenu is not None:
                    _walk_menu(submenu)
        return ids
    except Exception:
        return None


def _is_native_menubar_object(obj, native_ids: Optional[set]) -> bool:
    """True when ``obj`` belongs to the macOS menu bar and must not be retitled."""
    if native_ids is None:
        return True
    if id(obj) in native_ids:
        return True
    try:
        from PyQt6.QtWidgets import QMenuBar

        parent = obj.parent() if hasattr(obj, "parent") else None
        hops = 0
        while parent is not None and hops < 16:
            if isinstance(parent, QMenuBar) or id(parent) in native_ids:
                return True
            parent = parent.parent() if hasattr(parent, "parent") else None
            hops += 1
    except Exception:
        return True
    return False


def retranslate_widget_tree(root) -> int:
    """Walk ``root`` and its child widgets/actions, updating translatable labels live.

    Returns the number of widgets/actions inspected.
    """
    if root is None:
        return 0
    _ensure_catalog_loaded()
    count = 0
    try:
        import sys
        from PyQt6.QtGui import QAction
        from PyQt6.QtWidgets import (
            QComboBox,
            QLineEdit,
            QMenu,
            QTabWidget,
            QTableWidget,
            QWidget,
        )
    except Exception:
        return 0

    # Mutating QAction/QMenu text after the native macOS menu bar is realized
    # leaves dangling NSMenuItems (setSubmenu:/setState: crashes on focus).
    # Popup menus on Adjust/Share buttons are ordinary Qt menus and still
    # need live retranslation.
    skip_native_menus = sys.platform == "darwin"
    native_menu_ids = _native_menubar_object_ids() if skip_native_menus else set()

    objects: List[object] = [root]
    try:
        objects.extend(root.findChildren(QWidget))
        objects.extend(root.findChildren(QAction))
    except Exception:
        pass

    seen: set[int] = set()
    for obj in objects:
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        count += 1
        if isinstance(obj, QMenu):
            if not (skip_native_menus and _is_native_menubar_object(obj, native_menu_ids)):
                _retranslate_prop(obj, "title", "setTitle", "_i18n_en_title")
            continue
        if isinstance(obj, QAction):
            if not (skip_native_menus and _is_native_menubar_object(obj, native_menu_ids)):
                _retranslate_prop(obj, "text", "setText", "_i18n_en_text")
                _retranslate_prop(obj, "statusTip", "setStatusTip", "_i18n_en_statustip")
                _retranslate_prop(obj, "toolTip", "setToolTip", "_i18n_en_tip")
            continue
        if not isinstance(obj, QLineEdit):  # What the user typed is theirs.
            _retranslate_prop(obj, "text", "setText", "_i18n_en_text")
        _retranslate_prop(obj, "title", "setTitle", "_i18n_en_title")
        _retranslate_prop(obj, "windowTitle", "setWindowTitle", "_i18n_en_window_title")
        _retranslate_prop(obj, "placeholderText", "setPlaceholderText", "_i18n_en_placeholder")
        _retranslate_prop(obj, "toolTip", "setToolTip", "_i18n_en_tip")
        if isinstance(obj, QComboBox):
            try:
                en_items = obj.property("_i18n_en_combo_items")
                n = int(obj.count())
                if not isinstance(en_items, list) or len(en_items) != n:
                    en_items = [english_source(str(obj.itemText(i))) for i in range(n)]
                    obj.setProperty("_i18n_en_combo_items", en_items)
                current = obj.currentIndex()
                for i, orig in enumerate(en_items):
                    new_txt = translate_text(str(orig).replace("&&", "&"))
                    if new_txt != obj.itemText(i):
                        obj.setItemText(i, new_txt)
                if current >= 0:
                    obj.setCurrentIndex(current)
            except Exception:
                pass
        if isinstance(obj, QTableWidget):
            try:
                cols = int(obj.columnCount())
                en_headers = obj.property("_i18n_en_table_headers")
                if not isinstance(en_headers, list) or len(en_headers) != cols:
                    en_headers = []
                    for i in range(cols):
                        item = obj.horizontalHeaderItem(i)
                        en_headers.append(
                            english_source(str(item.text())) if item is not None else ""
                        )
                    obj.setProperty("_i18n_en_table_headers", en_headers)
                for i, orig in enumerate(en_headers):
                    new_txt = translate_text(orig)
                    item = obj.horizontalHeaderItem(i)
                    if item is not None and new_txt != item.text():
                        item.setText(new_txt)
            except Exception:
                pass
        # QTabWidget tab titles. QTabBar also has tabText/setTabText; walking
        # it after the parent QTabWidget would snapshot already-translated
        # captions as the English source and freeze Settings tabs.
        if isinstance(obj, QTabWidget):
            try:
                en_tabs = obj.property("_i18n_en_tabs")
                n = int(obj.count())
                if not isinstance(en_tabs, list) or len(en_tabs) != n:
                    en_tabs = [english_source(str(obj.tabText(i))) for i in range(n)]
                    obj.setProperty("_i18n_en_tabs", en_tabs)
                for i, orig in enumerate(en_tabs):
                    lookup = orig.replace("&&", "&")
                    new_txt = translate_text(lookup)
                    if "&&" in orig and "&" in new_txt and "&&" not in new_txt:
                        new_txt = new_txt.replace("&", "&&")
                    if new_txt != obj.tabText(i):
                        obj.setTabText(i, new_txt)
            except Exception:
                pass
    return count
