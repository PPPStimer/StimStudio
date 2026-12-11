"""Customisable keyboard shortcuts: Help → Customize shortcuts….

Every command of the main window (its ``a_*`` actions and the Tools), the power
keys and Hold to pause can get another key. A changed key is kept in the
settings (``shortcuts/<id>``; the power keys keep theirs under ``power_keys/``);
a command without a saved key uses its default. PANIC stays on Esc: the
app-wide Esc handling (``MainWindow.eventFilter``) does not depend on the
shortcut, and it can't be moved off it here.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QColor, QKeySequence
from PyQt6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView, QKeySequenceEdit, QLabel,
                             QLineEdit, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from . import metrics, theme
from .settings import app_settings

PREFIX = "shortcuts/"
DEFAULT_PROP = "stimDefaultKeys"
LOCKED = {"panic"}                    # PANIC is always Esc
FMT = QKeySequence.SequenceFormat.PortableText
NATIVE = QKeySequence.SequenceFormat.NativeText


@dataclass
class Command:
    id: str
    label: str
    group: str
    action: QAction
    default: list[str]
    store_key: str

    @property
    def locked(self) -> bool:
        return self.id in LOCKED


def keys_of(action: QAction) -> list[str]:
    return [s.toString(FMT) for s in action.shortcuts() if not s.isEmpty()]


def _menu_groups(window) -> dict[int, str]:
    """id(action) → the title of the top menu it is in (recursively)."""
    out: dict[int, str] = {}

    def walk(menu, title):
        for a in menu.actions():
            if a.menu() is not None:
                walk(a.menu(), title)
            elif not a.isSeparator():
                out.setdefault(id(a), title)

    for top in window.menuBar().actions():
        if top.menu() is not None:
            walk(top.menu(), top.text().replace("&", ""))
    return out


def commands(window) -> list[Command]:
    """The customisable commands of *window*, in menu order where possible."""
    groups = _menu_groups(window)
    out: list[Command] = []
    seen: set[int] = set()

    def add(cid, action, store_key, default=None, group=None):
        if action is None or id(action) in seen:
            return
        seen.add(id(action))
        if default is None:
            stored = action.property(DEFAULT_PROP)
            default = list(stored) if stored is not None else keys_of(action)
        label = action.text().replace("&", "").strip()
        out.append(Command(cid, label, group or groups.get(id(action), "Other"), action,
                           default, store_key))

    for name, value in vars(window).items():
        if name.startswith("a_") and isinstance(value, QAction):
            add(name[2:], value, PREFIX + name[2:])
    for tid, action in getattr(window, "tool_actions", {}).items():
        add(f"tool_{tid}", action, PREFIX + f"tool_{tid}")
    keys = getattr(window, "power_keys", None)
    if keys is not None:
        from .power_keys import KEY_PREFIX
        defaults = keys.defaults()
        for key_id, action in keys.actions.items():
            add(f"power_{key_id}", action, KEY_PREFIX + key_id, [defaults[key_id]],
                groups.get(id(action), "Transport"))
    order = {g: i for i, g in enumerate(dict.fromkeys(groups.values()))}
    out.sort(key=lambda c: (order.get(c.group, len(order)), c.label.lower()))
    return out


def capture_defaults(window) -> None:
    """Remember every action's built-in keys (once, before any saved key is applied)."""
    for name, value in vars(window).items():
        if name.startswith("a_") and isinstance(value, QAction) and value.property(DEFAULT_PROP) is None:
            value.setProperty(DEFAULT_PROP, keys_of(value))
    for action in getattr(window, "tool_actions", {}).values():
        if action.property(DEFAULT_PROP) is None:
            action.setProperty(DEFAULT_PROP, keys_of(action))


def _apply(command: Command, keys: list[str]) -> None:
    command.action.setShortcuts([QKeySequence(k, FMT) for k in keys if k])


def apply_saved(window) -> None:
    """At start-up: the keys the user chose, over the defaults."""
    capture_defaults(window)
    settings = app_settings()
    for c in commands(window):
        if c.store_key.startswith(PREFIX) and not c.locked and settings.contains(c.store_key):
            _apply(c, split(str(settings.value(c.store_key, ""))))


def split(text: str) -> list[str]:
    return [s.toString(FMT) for s in QKeySequence.listFromString(text, FMT) if not s.isEmpty()]


def set_keys(command: Command, keys: list[str]) -> None:
    """Give *command* these keys (empty: none) and keep them in the settings."""
    if command.locked:
        return
    keys = [k for k in keys if k]
    _apply(command, keys)
    app_settings().setValue(command.store_key, "; ".join(keys))


def reset(command: Command) -> None:
    """Back to the default keys; the saved key is forgotten."""
    if command.locked:
        return
    _apply(command, command.default)
    app_settings().remove(command.store_key)


def conflicts(cmds: list[Command]) -> dict[str, list[str]]:
    """Key → labels of the commands that share it (only keys used twice)."""
    users: dict[str, list[str]] = {}
    for c in cmds:
        for k in keys_of(c.action):
            users.setdefault(k, []).append(c.label)
    return {k: v for k, v in users.items() if len(v) > 1}


def native(keys: list[str]) -> str:
    return ", ".join(QKeySequence(k, FMT).toString(NATIVE) for k in keys)


class ShortcutEditor(QDialog):
    """Help → Customize shortcuts…: search, pick a command, press the new key.
    Changes apply at once; Reset to default per command or for all."""

    COLS = ("Command", "Shortcut", "Default")

    def __init__(self, window):
        super().__init__(window)
        self.window_ = window
        self.setWindowTitle("Customize shortcuts")
        self.setModal(False)
        lay = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search commands or keys…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        lay.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(self.COLS))
        self.tree.setRootIsDecorated(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.currentItemChanged.connect(self._select)
        lay.addWidget(self.tree, 1)

        row = QHBoxLayout()
        self.chosen = QLabel("Choose a command")
        row.addWidget(self.chosen, 1)
        self.edit = QKeySequenceEdit()
        self.edit.setMaximumSequenceLength(1)
        self.edit.setClearButtonEnabled(True)
        self.edit.editingFinished.connect(self._edited)
        row.addWidget(self.edit)
        self.clear_btn = QPushButton("No key")
        self.clear_btn.setObjectName("secondary")
        self.clear_btn.clicked.connect(lambda: self._set([]))
        row.addWidget(self.clear_btn)
        self.reset_btn = QPushButton("Reset to default")
        self.reset_btn.setObjectName("secondary")
        self.reset_btn.clicked.connect(self._reset_one)
        row.addWidget(self.reset_btn)
        lay.addLayout(row)

        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #e0a040;")
        lay.addWidget(self.warning)
        note = QLabel("PANIC is always Esc. Keys without Ctrl or Alt don't work while you type "
                      "in a text field.")
        note.setWordWrap(True)
        note.setObjectName("hint")
        lay.addWidget(note)
        bottom = QHBoxLayout()
        all_btn = QPushButton("Reset all to defaults")
        all_btn.setObjectName("secondary")
        all_btn.clicked.connect(self.reset_all)
        bottom.addWidget(all_btn)
        bottom.addStretch(1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        bottom.addWidget(close)
        lay.addLayout(bottom)

        self.commands: list[Command] = []
        self.items: dict[str, QTreeWidgetItem] = {}
        self.reload()
        metrics.fit_to_screen(self, 640, 640)

    # ── model ───────────────────────────────────────────────────────────────
    def reload(self) -> None:
        current = self.current()
        self.commands = commands(self.window_)
        self.tree.clear()
        self.items.clear()
        groups: dict[str, QTreeWidgetItem] = {}
        for c in self.commands:
            parent = groups.get(c.group)
            if parent is None:
                parent = groups[c.group] = QTreeWidgetItem(self.tree, [c.group])
                parent.setFirstColumnSpanned(True)
                parent.setFlags(parent.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                parent.setExpanded(True)
            item = QTreeWidgetItem(parent, [c.label, native(keys_of(c.action)),
                                            native(c.default)])
            item.setData(0, Qt.ItemDataRole.UserRole, c.id)
            item.setForeground(2, QColor(theme.TEXT_DIM))   # the default: secondary
            if c.locked:
                item.setToolTip(0, "PANIC always stays on Esc")
            self.items[c.id] = item
        self._mark_conflicts()
        self._filter(self.search.text())
        if current is not None and current.id in self.items:
            self.tree.setCurrentItem(self.items[current.id])
        else:
            self._select(None)

    def command(self, cid: str) -> Command | None:
        return next((c for c in self.commands if c.id == cid), None)

    def current(self) -> Command | None:
        item = self.tree.currentItem()
        cid = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        return self.command(cid) if cid else None

    def _mark_conflicts(self) -> None:
        clash = conflicts(self.commands)
        bad_labels = {label for labels in clash.values() for label in labels}
        for c in self.commands:
            item = self.items[c.id]
            bad = c.label in bad_labels and bool(keys_of(c.action))
            if bad:
                item.setForeground(1, QColor("#f14c4c"))
            else:   # the theme's colour (a fixed palette colour ignores the style sheet)
                item.setData(1, Qt.ItemDataRole.ForegroundRole, None)
        self.warning.setText("Used twice: " + "; ".join(
            f"{native([k])} ({', '.join(v)})" for k, v in clash.items()) if clash else "")

    # ── UI ──────────────────────────────────────────────────────────────────
    def _filter(self, text: str) -> None:
        words = text.lower().split()
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            visible = 0
            for k in range(group.childCount()):
                item = group.child(k)
                hay = f"{group.text(0)} {item.text(0)} {item.text(1)}".lower()
                show = all(w in hay for w in words)
                item.setHidden(not show)
                visible += show
            group.setHidden(visible == 0)

    def _select(self, *_):
        c = self.current()
        for w in (self.edit, self.clear_btn, self.reset_btn):
            w.setEnabled(c is not None and not c.locked)
        self.edit.blockSignals(True)
        keys = keys_of(c.action) if c is not None else []
        self.edit.setKeySequence(QKeySequence(keys[0], FMT) if keys else QKeySequence())
        self.edit.blockSignals(False)
        self.chosen.setText(c.label if c is not None else "Choose a command")

    def _edited(self) -> None:
        seq = self.edit.keySequence()
        self._set([seq.toString(FMT)] if not seq.isEmpty() else [])

    def _set(self, keys: list[str]) -> None:
        c = self.current()
        if c is None or c.locked:
            return
        set_keys(c, keys)
        self.reload()

    def _reset_one(self) -> None:
        c = self.current()
        if c is not None:
            reset(c)
            self.reload()

    def reset_all(self) -> None:
        for c in self.commands:
            reset(c)
        self.reload()
