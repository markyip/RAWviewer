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
                            if loc in ("en", "zh_TW", "ja") and isinstance(val, str)
                        }
    except Exception as exc:
        logger.warning("[I18N] Could not load %s: %s", path, exc)

    for k, v in _EXTRA_STRINGS.items():
        entries.setdefault(k, dict(v))

    for key, loc_map in entries.items():
        _BY_KEY[key] = loc_map
        en_val = loc_map.get("en", "")
        if en_val and en_val not in _BY_EN:
            _BY_EN[en_val] = loc_map
        if en_val:
            _BY_EN_LOWER.setdefault(en_val.lower(), loc_map)
            amp = en_val.replace("&", "&&")
            if amp != en_val and amp not in _BY_EN:
                _BY_EN[amp] = loc_map
                _BY_EN_LOWER.setdefault(amp.lower(), loc_map)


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
    return text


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
                if not source_text:
                    return ""
                translated = translate_text(str(source_text), locale=self._loc)
                return translated if translated != source_text else ""

        return CatalogTranslator(locale)
    except Exception:
        return None


def _retranslate_prop(obj, getter_name: str, setter_name: str, prop_name: str) -> None:
    getter = getattr(obj, getter_name, None)
    setter = getattr(obj, setter_name, None)
    if not callable(getter) or not callable(setter):
        return
    try:
        saved = obj.property(prop_name)
        if saved is None:
            cur = str(getter() or "")
            if not cur:
                return
            # Only anchor English source strings we actually know how to translate
            # so dynamic counters / filenames are never frozen in properties.
            _ensure_catalog_loaded()
            base = cur[:-1] if cur.endswith(":") or cur.endswith("：") else cur
            if _lookup_english(cur) is None and _lookup_english(base) is None:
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
        from PyQt6.QtWidgets import QComboBox, QMenu, QTabWidget, QTableWidget, QWidget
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
                    en_items = [str(obj.itemText(i)) for i in range(n)]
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
                        en_headers.append(str(item.text()) if item is not None else "")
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
                    en_tabs = [str(obj.tabText(i)) for i in range(n)]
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
