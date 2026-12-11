"""Tools → Plugins…: user generator plugins (see ``generators/plugins.py``).

Non-modal (PANIC stays reachable). Plugins are off until the user ticks
"Enable plugins"; each file has to be trusted before it runs, and a changed
file has to be trusted again.
"""

from __future__ import annotations

from PyQt6.QtCore import QUrl, Qt, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
                             QMessageBox, QPushButton, QTreeWidget, QTreeWidgetItem,
                             QVBoxLayout)

from . import metrics
from ..generators import plugins
from ..i18n import tr
from .settings import app_settings

ENABLED_KEY = "plugins/enabled"

STATUS_TEXT = {
    plugins.LOADED: "Loaded",
    plugins.ERROR: "Error",
    plugins.UNTRUSTED: "New — not trusted",
    plugins.CHANGED: "Changed — trust again",
    plugins.TRUSTED: "Trusted (plugins off)",
}
STATUS_COLOR = {plugins.LOADED: "#6fcf73", plugins.ERROR: "#e05050",
                plugins.UNTRUSTED: "#e0a040", plugins.CHANGED: "#e0a040"}


def plugins_enabled() -> bool:
    return app_settings().value(ENABLED_KEY, False, type=bool)


def load_plugins(window=None) -> plugins.PluginManager:
    """Load (or reload) the plugins as the settings say; refresh the window's
    generator browser and re-render the project."""
    mgr = plugins.manager()
    mgr.load(plugins_enabled())
    if window is not None:
        refresh_after_reload(window)
    return mgr


def refresh_after_reload(window) -> None:
    browser = getattr(window, "browser", None)
    if browser is not None:
        browser.generators.rebuild()
    doc = getattr(window, "doc", None)
    if doc is not None:
        doc.cache.clear()
        doc.notify()


class PluginsDialog(QDialog):
    reloaded = pyqtSignal()

    COLS = ("File", "Status", "Generators", "Details")

    def __init__(self, window=None):
        super().__init__(window)
        self.window_ = window
        self.mgr = plugins.manager()
        self.setWindowTitle("Plugins")
        self.setModal(False)
        lay = QVBoxLayout(self)

        intro = QLabel("Generator plugins are Python files in the plugin folder. They run "
                       "with your user rights: only trust files you wrote or checked. "
                       "Projects store the type id and the rendered pulses of plugin clips, "
                       "never the plugin itself.")
        intro.setWordWrap(True)
        intro.setObjectName("hint")
        lay.addWidget(intro)

        self.enable = QCheckBox("Enable plugins")
        self.enable.setChecked(plugins_enabled())
        self.enable.toggled.connect(self._toggle)
        lay.addWidget(self.enable)

        row = QHBoxLayout()
        self.folder = QLabel(str(self.mgr.folder))
        self.folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.folder.setWordWrap(True)
        row.addWidget(self.folder, 1)
        open_btn = QPushButton("Open folder")
        open_btn.setObjectName("secondary")
        open_btn.clicked.connect(self.open_folder)
        row.addWidget(open_btn)
        lay.addLayout(row)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(self.COLS))
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tree.currentItemChanged.connect(self._update_buttons)
        lay.addWidget(self.tree, 1)

        buttons = QHBoxLayout()
        self.trust_btn = QPushButton("Trust")
        self.trust_btn.clicked.connect(self.trust_current)
        buttons.addWidget(self.trust_btn)
        self.revoke_btn = QPushButton("Revoke")
        self.revoke_btn.setObjectName("secondary")
        self.revoke_btn.clicked.connect(self.revoke_current)
        buttons.addWidget(self.revoke_btn)
        example = QPushButton("Create example")
        example.setObjectName("secondary")
        example.clicked.connect(self.create_example)
        buttons.addWidget(example)
        buttons.addStretch(1)
        reload_btn = QPushButton("Reload plugins")
        reload_btn.clicked.connect(self.reload)
        buttons.addWidget(reload_btn)
        close = QPushButton("Close")
        close.setObjectName("secondary")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        lay.addLayout(buttons)

        self.fill()
        metrics.fit_to_screen(self, 760, 460)

    # ── list ────────────────────────────────────────────────────────────────
    def fill(self) -> None:
        current = self.current_name()
        self.tree.clear()
        if not self.mgr.files:
            self.mgr.files = self.mgr.scan()
        for pf in self.mgr.files:
            details = pf.error
            for type_id in pf.type_ids:
                n = self.mgr.errors.count.get(type_id, 0)
                if n:
                    details = (f"{details}; " if details else "") + \
                        tr("{0}: {1} render errors, last: {2}").format(
                            type_id, n, self.mgr.errors.last.get(type_id, ""))
            it = QTreeWidgetItem([pf.name, tr(STATUS_TEXT.get(pf.status, pf.status)),
                                  ", ".join(pf.type_ids), details])
            it.setData(0, Qt.ItemDataRole.UserRole, pf.name)
            it.setToolTip(0, str(pf.path))
            it.setToolTip(3, details)
            color = STATUS_COLOR.get(pf.status)
            if color:
                it.setForeground(1, _brush(color))
            self.tree.addTopLevelItem(it)
            if pf.name == current:
                self.tree.setCurrentItem(it)
        if not self.mgr.files:
            it = QTreeWidgetItem([tr("No plugin files yet — press Create example.")])
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.tree.addTopLevelItem(it)
            it.setFirstColumnSpanned(True)
        else:
            for c in range(3):
                self.tree.resizeColumnToContents(c)
        self._update_buttons()

    def current_name(self) -> str:
        it = self.tree.currentItem()
        return it.data(0, Qt.ItemDataRole.UserRole) or "" if it else ""

    def _current_file(self):
        name = self.current_name()
        return next((f for f in self.mgr.files if f.name == name), None)

    def _update_buttons(self, *_):
        pf = self._current_file()
        self.trust_btn.setEnabled(bool(pf and pf.status in (plugins.UNTRUSTED, plugins.CHANGED)))
        self.revoke_btn.setEnabled(bool(pf and pf.status in
                                        (plugins.LOADED, plugins.TRUSTED, plugins.ERROR)
                                        and self.mgr.trust.known(pf.name)))

    # ── actions ─────────────────────────────────────────────────────────────
    def _toggle(self, on: bool) -> None:
        app_settings().setValue(ENABLED_KEY, bool(on))
        self.reload()

    def reload(self) -> None:
        load_plugins(self.window_)
        self.fill()
        self.reloaded.emit()

    def trust_current(self) -> None:
        pf = self._current_file()
        if pf is None:
            return
        answer = QMessageBox.question(
            self, "Trust plugin",
            tr("Trust \"{0}\"?\n\nA plugin is a Python program: it can do anything your "
               "user account can. Trust only files you wrote or checked.").format(pf.name))
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.mgr.trust_file(pf.name)
        self.reload()

    def revoke_current(self) -> None:
        pf = self._current_file()
        if pf is not None:
            self.mgr.revoke_file(pf.name)
            self.reload()

    def create_example(self) -> None:
        path = self.mgr.create_template()
        self.mgr.files = self.mgr.scan()
        self.fill()
        for i in range(self.tree.topLevelItemCount()):
            if self.tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole) == path.name:
                self.tree.setCurrentItem(self.tree.topLevelItem(i))

    def open_folder(self) -> None:
        self.mgr.folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.mgr.folder)))


def _brush(color: str):
    from PyQt6.QtGui import QBrush, QColor
    return QBrush(QColor(color))
