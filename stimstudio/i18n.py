"""Interface languages: View → Language (applied at the next start).

The program's strings stay English in the code. A catalog per language,
``resources/i18n/<lang>.json``, maps each English string to its translation;
strings built at run time (f-strings) are matched by patterns: a key such as
``"Saved {0} in {1} s"`` matches "Saved demo.hwl in 0.4 s" and its translation
gets the same pieces, in any order (``"{1} s: {0} gespeichert"``). A string with
no translation stays English, so a catalog can be completed bit by bit
(``python tools/i18n_extract.py`` shows the coverage).

:func:`install` (before the main window is built) loads the catalog and Qt's
own translations (standard buttons, text field menus), then translates text on
its way into Qt: the usual setters (``setText``, ``setToolTip``, ``showMessage``,
``addRow``, the static message and file dialogs…) are wrapped, and every widget
is translated once when it is polished, for the text given to its constructor.
English needs none of it: nothing is installed.
"""

from __future__ import annotations

import json
import locale
import os
import re
from functools import lru_cache
from pathlib import Path

LANGUAGES = {"en": "English", "ru": "Русский", "de": "Deutsch", "es": "Español",
             "zh": "中文（简体）", "ja": "日本語"}
QT_NAMES = {"ru": "ru", "de": "de", "es": "es", "zh": "zh_CN", "ja": "ja"}
SETTING_KEY = "ui/language"           # "" = the system's language when available
ENV_KEY = "STIMSTUDIO_LANG"
CATALOG_DIR = Path(__file__).resolve().parent / "resources" / "i18n"
_PLACEHOLDER = re.compile(r"\{(\d+)\}")
_LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)

_exact: dict[str, str] = {}
_patterns: list[tuple[re.Pattern, str, list[int]]] = []
_by_prefix: dict[str, list[tuple[re.Pattern, str, list[int]]]] = {}
current = "en"


def system_language() -> str:
    """The OS language if there is a catalog for it, else English."""
    try:
        from PyQt6.QtCore import QLocale
        name = QLocale.system().name()            # ru_RU, zh_CN, …
    except Exception:  # noqa: BLE001
        name = locale.getlocale()[0] or ""
    code = (name or "en").split("_")[0].split("-")[0].lower()
    return code if code in LANGUAGES else "en"


def chosen_language(settings=None) -> str:
    """The language to use: the environment, then the setting, then the system."""
    env = os.environ.get(ENV_KEY, "").strip().lower()
    if env in LANGUAGES:
        return env
    saved = ""
    if settings is not None:
        saved = str(settings.value(SETTING_KEY, "") or "").strip().lower()
    if saved in LANGUAGES:
        return saved
    return system_language()


def load(lang: str) -> int:
    """Load *lang*'s catalog; returns the number of entries (0 for English)."""
    global current
    _exact.clear()
    _patterns.clear()
    _by_prefix.clear()
    translate.cache_clear()
    current = lang if lang in LANGUAGES else "en"
    if current == "en":
        return 0
    path = CATALOG_DIR / f"{current}.json"
    if not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    for src, dst in data.items():
        if not isinstance(dst, str) or not dst:
            continue
        if _PLACEHOLDER.search(src):
            _add_pattern(src, dst)
        else:
            _exact[src.replace("{{", "{").replace("}}", "}")] = dst
    return len(data)


def use(lang: str, catalog: dict[str, str] | None = None) -> None:
    """Switch the current language (tests: with *catalog* instead of the file)."""
    global current
    if catalog is None:
        load(lang)
        return
    load("en")
    current = lang
    for src, dst in catalog.items():
        if _PLACEHOLDER.search(src):
            _add_pattern(src, dst)
        else:
            _exact[src] = dst


def _add_pattern(src: str, dst: str) -> None:
    order, parts, pos = [], [], 0
    for m in _PLACEHOLDER.finditer(src):
        parts.append(re.escape(src[pos:m.start()].replace("{{", "{").replace("}}", "}")))
        parts.append("(.+?)")
        order.append(int(m.group(1)))
        pos = m.end()
    parts.append(re.escape(src[pos:].replace("{{", "{").replace("}}", "}")))
    rx = re.compile("^" + "".join(parts) + "$", re.DOTALL)
    entry = (rx, dst, order)
    prefix = src[:src.find("{")] if not src.startswith("{") else ""
    key = prefix[:4] if len(prefix) >= 4 else ""    # short prefixes: the shared bucket
    _by_prefix.setdefault(key, []).append(entry)
    _patterns.append(entry)


@lru_cache(maxsize=8192)
def translate(text: str) -> str:
    """*text* in the current language (unchanged when there is no translation)."""
    if current == "en" or not text or not _LETTERS.search(text):
        return text
    hit = _exact.get(text)
    if hit is not None:
        return hit
    stripped = text.strip()
    if stripped != text and stripped in _exact:       # "  Snap " → keep the padding
        lead = text[:len(text) - len(text.lstrip())]
        tail = text[len(text.rstrip()):]
        return lead + _exact[stripped] + tail
    for entry in [*_by_prefix.get(text[:4], ()), *_by_prefix.get("", ())]:
        rx, dst, order = entry
        m = rx.match(text)
        if m:
            pieces = {n: translate(g) for n, g in zip(order, m.groups())}
            return _PLACEHOLDER.sub(lambda mm: pieces.get(int(mm.group(1)), mm.group(0)), dst)
    return text


def tr(text):
    """Translate *text* if it is a string; anything else passes through."""
    return translate(text) if isinstance(text, str) else text


# ── Qt ──────────────────────────────────────────────────────────────────────
_installed = False


def install(app, settings=None, lang: str | None = None) -> str:
    """Load the language and hook the translation into Qt. Returns the language."""
    global _installed
    lang = lang or chosen_language(settings)
    load(lang)
    if lang == "en" or _installed:
        return lang
    _load_qt_translations(app, lang)
    _cjk_font(app, lang)
    _wrap_setters()
    from PyQt6.QtCore import QObject

    class _Polisher(QObject):
        def eventFilter(self, obj, event):
            if event.type() == _POLISH:
                try:
                    translate_widget(obj)
                except Exception:  # noqa: BLE001 — never break the UI over a label
                    pass
            return False

    from PyQt6.QtCore import QEvent
    global _POLISH, _polisher
    _POLISH = QEvent.Type.Polish
    _polisher = _Polisher(app)
    app.installEventFilter(_polisher)
    _installed = True
    return lang


#: Han characters look different in Chinese and Japanese: prefer the matching
#: Windows UI font after the normal one (other systems keep their fallback)
CJK_FONTS = {"zh": ("Microsoft YaHei UI", "Microsoft YaHei"), "ja": ("Yu Gothic UI", "Meiryo UI")}


def _cjk_font(app, lang: str) -> None:
    if lang not in CJK_FONTS:
        return
    font = app.font()
    font.setFamilies([font.family(), *CJK_FONTS[lang]])
    app.setFont(font)


_POLISH = None
_polisher = None
_qt_translators: list = []


def _load_qt_translations(app, lang: str) -> None:
    from PyQt6.QtCore import QLibraryInfo, QTranslator
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for base in ("qtbase", "qt"):
        t = QTranslator(app)
        if t.load(f"{base}_{QT_NAMES.get(lang, lang)}", folder):
            app.installTranslator(t)
            _qt_translators.append(t)
            break


def _wrap(cls, name: str, positions=(0,), keywords=()) -> None:
    """Translate the string arguments at *positions* of ``cls.name``."""
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_stim_tr", False):
        return

    def wrapper(*args, **kwargs):
        args = list(args)
        for i in positions:
            if i < len(args):
                a = args[i]
                if isinstance(a, str):
                    args[i] = translate(a)
                elif isinstance(a, (list, tuple)) and a and all(isinstance(x, str) for x in a):
                    args[i] = type(a)(translate(x) for x in a)
        for k in keywords:
            if isinstance(kwargs.get(k), str):
                kwargs[k] = translate(kwargs[k])
        return original(*args, **kwargs)

    wrapper._stim_tr = True
    if isinstance(cls.__dict__.get(name), staticmethod):
        setattr(cls, name, staticmethod(wrapper))
    else:
        setattr(cls, name, wrapper)


def _wrap_static(cls, name: str, positions) -> None:
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_stim_tr", False):
        return

    def wrapper(*args, **kwargs):
        args = list(args)
        for i in positions:
            if i < len(args) and isinstance(args[i], str):
                args[i] = translate(args[i])
            elif i < len(args) and isinstance(args[i], list):
                args[i] = [translate(x) if isinstance(x, str) else x for x in args[i]]
        return original(*args, **kwargs)

    wrapper._stim_tr = True
    setattr(cls, name, staticmethod(wrapper))


def _wrap_setters() -> None:
    from PyQt6 import QtWidgets as W
    from PyQt6.QtGui import QAction
    # self is position 0 for methods
    for cls, names in (
            (W.QWidget, ("setWindowTitle", "setToolTip", "setStatusTip", "setWhatsThis")),
            (W.QLabel, ("setText",)), (W.QAbstractButton, ("setText",)),
            (W.QGroupBox, ("setTitle",)), (W.QMenu, ("setTitle",)),
            (W.QLineEdit, ("setPlaceholderText",)), (W.QStatusBar, ("showMessage",)),
            (W.QProgressDialog, ("setLabelText", "setCancelButtonText")),
            (W.QMessageBox, ("setText", "setInformativeText", "setDetailedText")),
            (W.QAbstractSpinBox, ("setSpecialValueText",)),
            (W.QSpinBox, ("setSuffix", "setPrefix")),
            (W.QDoubleSpinBox, ("setSuffix", "setPrefix")),
            (QAction, ("setText", "setToolTip", "setStatusTip", "setIconText")),
            (W.QTreeWidget, ("setHeaderLabels", "setHeaderLabel")),
            (W.QTableWidget, ("setHorizontalHeaderLabels", "setVerticalHeaderLabels")),
            (W.QComboBox, ("setPlaceholderText",))):
        for n in names:
            _wrap(cls, n, (1,))
    _wrap(W.QTabWidget, "setTabText", (2,))
    _wrap(W.QTabWidget, "setTabToolTip", (2,))
    _wrap(W.QTabBar, "setTabText", (2,))
    _wrap(W.QTabBar, "setTabToolTip", (2,))
    _wrap(W.QTabWidget, "addTab", (2, 3))
    _wrap(W.QTabWidget, "insertTab", (3, 4))
    _wrap(W.QMenu, "addMenu", (1, 2))
    _wrap(W.QMenu, "addAction", (1, 2))
    _wrap(W.QMenu, "addSection", (1, 2))
    _wrap(W.QMenuBar, "addMenu", (1, 2))
    _wrap(W.QToolBar, "addAction", (1, 2))
    _wrap(W.QFormLayout, "addRow", (1,))
    _wrap(W.QFormLayout, "insertRow", (2,))
    _wrap(W.QDialogButtonBox, "addButton", (1,))
    _wrap(W.QComboBox, "addItem", (1, 2))
    _wrap(W.QComboBox, "addItems", (1,))
    _wrap(W.QComboBox, "insertItem", (2, 3))
    _wrap(W.QComboBox, "setItemText", (2,))
    for name in ("about", "critical", "information", "question", "warning"):
        _wrap_static(W.QMessageBox, name, (1, 2))
    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName",
                 "getExistingDirectory"):
        _wrap_static(W.QFileDialog, name, (1, 3))
    for name in ("getItem", "getText", "getInt", "getDouble", "getMultiLineText"):
        _wrap_static(W.QInputDialog, name, (1, 2, 3))
    _wrap_static(W.QToolTip, "showText", (1,))


def translate_widget(obj) -> None:
    """Translate the texts a widget got before it was shown (constructor texts)."""
    from PyQt6 import QtWidgets as W
    from PyQt6.QtGui import QAction
    if not isinstance(obj, W.QWidget) or obj.property("stimTr"):
        return
    obj.setProperty("stimTr", True)
    t = obj.windowTitle()
    if t:
        obj.setWindowTitle(t)
    if obj.toolTip():
        obj.setToolTip(obj.toolTip())
    if obj.statusTip():
        obj.setStatusTip(obj.statusTip())
    if isinstance(obj, (W.QLabel, W.QAbstractButton)) and obj.text():
        obj.setText(obj.text())
    if isinstance(obj, W.QGroupBox) and obj.title():
        obj.setTitle(obj.title())
    if isinstance(obj, W.QLineEdit) and obj.placeholderText():
        obj.setPlaceholderText(obj.placeholderText())
    if isinstance(obj, (W.QSpinBox, W.QDoubleSpinBox)):
        for get, put in ((obj.suffix, obj.setSuffix), (obj.prefix, obj.setPrefix),
                         (obj.specialValueText, obj.setSpecialValueText)):
            if get():
                put(get())
    if isinstance(obj, W.QComboBox):
        for i in range(obj.count()):
            obj.setItemText(i, obj.itemText(i))
    if isinstance(obj, W.QTabBar):
        for i in range(obj.count()):
            obj.setTabText(i, obj.tabText(i))
            if obj.tabToolTip(i):
                obj.setTabToolTip(i, obj.tabToolTip(i))
    if isinstance(obj, W.QTreeWidget):
        head = obj.headerItem()
        for i in range(head.columnCount()):
            head.setText(i, translate(head.text(i)))
    if isinstance(obj, W.QTableWidget):
        for i in range(obj.columnCount()):
            item = obj.horizontalHeaderItem(i)
            if item is not None:
                item.setText(translate(item.text()))
    if isinstance(obj, W.QMenu):
        obj.setTitle(obj.title())
    actions = list(obj.actions())
    if isinstance(obj, W.QMainWindow):
        actions += obj.findChildren(QAction)
    for a in actions:
        if a.property("stimTr"):
            continue
        a.setProperty("stimTr", True)
        if a.text():
            # a tool button with its own text (■ PANIC  Esc) would take the action's
            own = [(w, w.text()) for w in a.associatedObjects()
                   if isinstance(w, W.QToolButton) and w.text() != a.iconText()]
            a.setText(a.text())
            for w, text in own:
                w.setText(text)
        if a.toolTip() and a.toolTip() != a.text().replace("&", ""):
            a.setToolTip(a.toolTip())
        if a.statusTip():
            a.setStatusTip(a.statusTip())
