"""Browser dock: generators and clip presets. Drag an entry onto a track to add a
clip there, or double-click it to add it at the edit cursor.

Both tabs have a search field (name, id, group; every word must match) and
favourites: right-click an entry → Add to favourites puts it in the ★ group at
the top. Favourites are kept in the settings (generator ids / preset paths)."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QMimeData, QStandardPaths, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QHBoxLayout, QLineEdit, QMenu, QPushButton, QTabWidget, QTreeWidget,
                             QTreeWidgetItem, QVBoxLayout, QWidget)

from ...generators import list_generators
from ...i18n import tr
from ...io.presets import BUNDLED_DIR, list_presets
from ..settings import app_settings
from ..song.view import GENERATOR_MIME, PRESET_MIME

CATEGORIES = (
    ("activity", "Howl activities"),
    ("scene", "Scenes"),
    ("physics", "Physical models"),
    ("shape", "Shapes"),
    ("rhythm", "Rhythm"),
    ("stim", "Electrotherapy"),
    ("illusion", "Tactile illusions"),
    ("chaos", "Noise & chaos"),
    ("body", "Breath & body"),
    ("triphase", "Triphase (3 electrodes)"),
    ("manual", "Manual"),
    ("import", "Import"),
    ("plugin", "Plugins"),
)

_ROLE = Qt.ItemDataRole.UserRole
_SEARCH_ROLE = Qt.ItemDataRole.UserRole + 1     # lower-case text the search looks in
FAV_TITLE = "★ Favourites"
FAV_GENERATORS_KEY = "browser/favourite_generators"
FAV_PRESETS_KEY = "browser/favourite_presets"


def load_favourites(key: str) -> list[str]:
    value = app_settings().value(key, [])
    if isinstance(value, str):
        value = [value] if value else []
    return [str(v) for v in (value or [])]


def save_favourites(key: str, values) -> None:
    app_settings().setValue(key, list(values))


def matches(text: str, query: str) -> bool:
    """Every word of *query* occurs in *text* (both compared in lower case)."""
    text = text.lower()
    return all(word in text for word in query.lower().split())


def _search_field(placeholder: str) -> QLineEdit:
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setClearButtonEnabled(True)
    edit.setObjectName("browserSearch")
    return edit


def filter_tree(tree: QTreeWidget, query: str) -> int:
    """Hide the leaves that don't match *query* and the groups left empty;
    groups open while searching. Returns the number of visible leaves."""
    shown = 0

    def walk(item) -> bool:
        nonlocal shown
        if item.childCount() == 0:
            payload = item.data(0, _ROLE)
            ok = bool(payload) and matches(item.data(0, _SEARCH_ROLE) or item.text(0), query)
            if not payload:                     # hints ("save a clip as preset…")
                ok = not query
            item.setHidden(not ok)
            shown += ok and bool(payload)
            return ok
        any_child = False
        for i in range(item.childCount()):
            any_child |= walk(item.child(i))
        item.setHidden(not any_child)
        if query and any_child:
            item.setExpanded(True)
        return any_child

    for i in range(tree.topLevelItemCount()):
        walk(tree.topLevelItem(i))
    return shown


def user_preset_dir() -> Path:
    docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    return Path(docs or Path.home()) / "StimStudio" / "Presets"


class _DragTree(QTreeWidget):
    """Tree whose leaves carry a payload (generator id or preset path) under *mime*."""

    def __init__(self, mime: str, parent=None):
        super().__init__(parent)
        self._mime = mime
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QTreeWidget.DragDropMode.DragOnly)

    def mimeData(self, items):
        mime = QMimeData()
        payload = items[0].data(0, _ROLE) if items else None
        if payload:
            mime.setData(self._mime, str(payload).encode("utf-8"))
        return mime

    def mimeTypes(self):
        return [self._mime]


class GeneratorBrowser(QWidget):
    generatorActivated = pyqtSignal(str)   # double-click: add at the cursor

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.search = _search_field("Search generators…")
        self.search.textChanged.connect(self.apply_filter)
        lay.addWidget(self.search)
        self.tree = _DragTree(GENERATOR_MIME)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        lay.addWidget(self.tree)
        self.favourites = load_favourites(FAV_GENERATORS_KEY)
        self.tree.itemDoubleClicked.connect(self._on_double)
        self.rebuild()
        self.select("waveform")

    def rebuild(self) -> None:
        current = self.tree.currentItem().data(0, _ROLE) if self.tree.currentItem() else None
        self.tree.clear()
        gens = {g.type_id: g for g in list_generators()}
        titles = dict(CATEGORIES)
        fav = QTreeWidgetItem([tr(FAV_TITLE)])
        fav.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.fav_group = fav
        self.tree.addTopLevelItem(fav)
        groups = {}
        for cat, title in CATEGORIES:
            g = QTreeWidgetItem([tr(title)])
            g.setFlags(Qt.ItemFlag.ItemIsEnabled)
            groups[cat] = g
            self.tree.addTopLevelItem(g)

        def leaf(gen, star: bool = False):
            it = QTreeWidgetItem([("★ " if star else "") + tr(gen.label)])
            it.setData(0, _ROLE, gen.type_id)
            tags = [gen.type_id] + ([tr("random (seed)")] if gen.stochastic else []) + \
                ([tr("follows BPM")] if gen.tempo_synced else [])
            it.setToolTip(0, " · ".join(tags))
            group = titles.get(gen.category, titles["shape"])
            # the translated and the English names both find it
            it.setData(0, _SEARCH_ROLE, f"{tr(gen.label)} {gen.label} {gen.type_id} "
                                        f"{tr(group)} {group}".lower())
            return it

        for gen in gens.values():
            fallback = groups["plugin"] if gen.plugin_file else groups["shape"]
            groups.get(gen.category, fallback).addChild(
                leaf(gen, gen.type_id in self.favourites))
        for type_id in self.favourites:
            if type_id in gens:
                fav.addChild(leaf(gens[type_id]))
        for g in (fav, *groups.values()):
            g.setExpanded(True)
            g.setHidden(g.childCount() == 0)
        self.apply_filter()
        if current:
            self.select(current)

    def apply_filter(self, *_):
        query = self.search.text().strip()
        filter_tree(self.tree, query)
        if not query:
            self.fav_group.setHidden(self.fav_group.childCount() == 0)

    def is_favourite(self, type_id: str) -> bool:
        return type_id in self.favourites

    def set_favourite(self, type_id: str, on: bool) -> None:
        if on == self.is_favourite(type_id):
            return
        if on:
            self.favourites.append(type_id)
        else:
            self.favourites.remove(type_id)
        save_favourites(FAV_GENERATORS_KEY, self.favourites)
        self.rebuild()

    def _menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        type_id = item.data(0, _ROLE) if item else None
        if not type_id:
            return
        menu = QMenu(self)
        fav = self.is_favourite(type_id)
        menu.addAction("Remove from favourites" if fav else "Add to favourites",
                       lambda: self.set_favourite(type_id, not fav))
        menu.addAction("Add at the cursor", lambda: self.generatorActivated.emit(type_id))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def current_type(self) -> str:
        it = self.tree.currentItem()
        return (it.data(0, _ROLE) if it else None) or "waveform"

    def select(self, type_id: str) -> None:
        for i in range(self.tree.topLevelItemCount()):
            g = self.tree.topLevelItem(i)
            if g is self.fav_group:
                continue                       # the entry in its own group
            for j in range(g.childCount()):
                if g.child(j).data(0, _ROLE) == type_id:
                    self.tree.setCurrentItem(g.child(j))
                    return

    def _on_double(self, item, _col):
        if item.data(0, _ROLE):
            self.generatorActivated.emit(item.data(0, _ROLE))


class PresetBrowser(QWidget):
    presetActivated = pyqtSignal(str)      # double-click: add at the cursor (path)

    def __init__(self, user_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.user_dir = Path(user_dir) if user_dir else user_preset_dir()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.search = _search_field("Search presets…")
        self.search.textChanged.connect(self.apply_filter)
        lay.addWidget(self.search)
        self.favourites = load_favourites(FAV_PRESETS_KEY)
        self.tree = _DragTree(PRESET_MIME)
        self.tree.itemDoubleClicked.connect(
            lambda it, _c: it.data(0, _ROLE) and self.presetActivated.emit(it.data(0, _ROLE)))
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        lay.addWidget(self.tree, 1)
        row = QHBoxLayout()
        row.setContentsMargins(4, 2, 4, 4)
        for text, slot in (("Refresh", self.refresh), ("Open folder", self.open_folder)):
            b = QPushButton(text)
            b.setObjectName("secondary")
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        self.refresh()

    def refresh(self) -> None:
        self.tree.clear()
        fav = QTreeWidgetItem([tr(FAV_TITLE)])
        fav.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.fav_group = fav
        self.tree.addTopLevelItem(fav)
        for path in self.favourites:
            if Path(path).is_file():
                it = QTreeWidgetItem([Path(path).stem])
                it.setData(0, _ROLE, path)
                it.setData(0, _SEARCH_ROLE, f"{Path(path).stem} {Path(path).parent.name}".lower())
                it.setToolTip(0, path)
                fav.addChild(it)
        fav.setExpanded(True)
        for title, folder in (("Bundled", BUNDLED_DIR), ("My presets", self.user_dir)):
            root = QTreeWidgetItem([tr(title)])
            root.setFlags(Qt.ItemFlag.ItemIsEnabled)
            root.setToolTip(0, str(folder))
            self.tree.addTopLevelItem(root)
            subgroups: dict[Path, QTreeWidgetItem] = {}
            for path in list_presets(folder):
                parent = root
                rel_dir = path.parent.relative_to(folder)
                if rel_dir != Path("."):
                    parent = subgroups.get(rel_dir)
                    if parent is None:
                        parent = subgroups[rel_dir] = QTreeWidgetItem([str(rel_dir)])
                        parent.setFlags(Qt.ItemFlag.ItemIsEnabled)
                        root.addChild(parent)
                        parent.setExpanded(True)
                star = "★ " if str(path) in self.favourites else ""
                it = QTreeWidgetItem([star + path.stem])
                it.setData(0, _ROLE, str(path))
                it.setData(0, _SEARCH_ROLE, f"{path.stem} {rel_dir} {title}".lower())
                it.setToolTip(0, str(path))
                parent.addChild(it)
            root.setExpanded(True)
            if root.childCount() == 0:
                hint = QTreeWidgetItem([tr("(save a clip as preset to add one)")])
                hint.setFlags(Qt.ItemFlag.NoItemFlags)
                root.addChild(hint)
        self.apply_filter()

    def apply_filter(self, *_):
        query = self.search.text().strip()
        filter_tree(self.tree, query)
        if not query:
            self.fav_group.setHidden(self.fav_group.childCount() == 0)

    def set_favourite(self, path: str, on: bool) -> None:
        if on == (path in self.favourites):
            return
        if on:
            self.favourites.append(path)
        else:
            self.favourites.remove(path)
        save_favourites(FAV_PRESETS_KEY, self.favourites)
        self.refresh()

    def _menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        path = item.data(0, _ROLE) if item else None
        if not path:
            return
        menu = QMenu(self)
        fav = path in self.favourites
        menu.addAction("Remove from favourites" if fav else "Add to favourites",
                       lambda: self.set_favourite(path, not fav))
        menu.addAction("Add at the cursor", lambda: self.presetActivated.emit(path))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def open_folder(self) -> None:
        self.user_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.user_dir)))


class Browser(QTabWidget):
    """The left dock: Generators and Presets tabs."""

    def __init__(self, user_preset_dir: Path | None = None, parent=None):
        super().__init__(parent)
        self.generators = GeneratorBrowser()
        self.presets = PresetBrowser(user_preset_dir)
        self.addTab(self.generators, "Generators")
        self.addTab(self.presets, "Presets")
        self.setDocumentMode(True)

    # generator API used by the main window / song editor
    def current_type(self) -> str:
        return self.generators.current_type()

    def select(self, type_id: str) -> None:
        self.generators.select(type_id)
