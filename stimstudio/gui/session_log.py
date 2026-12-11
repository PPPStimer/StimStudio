"""Session log in the GUI: a recorder that follows playback, and its window.

``SessionLogger`` samples the running output once a second (effective power
A/B, the clips under the playhead) and hands each finished run to
:class:`stimstudio.core.session_log.SessionLog`, which merges runs of one
session. Tools → Session log… shows the sessions; the Note column is
editable. Logging can be turned off in that window (setting ``session_log/on``).
"""

from __future__ import annotations

import time
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QAbstractItemView, QCheckBox, QFileDialog, QHBoxLayout, QHeaderView,
                             QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                             QVBoxLayout)

from ..core.session_log import RunRecorder, SessionLog, fmt_duration, fmt_time
from . import metrics, theme
from .settings import app_settings
from .tools.base import ToolWindow

SAMPLE_MS = 1000
ENABLED_KEY = "session_log/on"


def logging_enabled() -> bool:
    value = app_settings().value(ENABLED_KEY, True)
    return value not in (False, "false", "0", 0)


def clips_at(project, t: float) -> list[str]:
    """Names of the audible clips under timeline time *t* (name, else generator)."""
    from ..core.render import audible_tracks
    from ..generators import get_generator
    names = []
    for track in audible_tracks(project):
        if track.type not in ("standard", "triphase"):
            continue
        for clip in track.clips:
            if clip.muted or not (clip.start_s <= t < clip.end_s):
                continue
            name = clip.name
            if not name:
                type_id = getattr(clip.source, "type_id", None)
                try:
                    name = get_generator(type_id).label if type_id else clip.source.kind
                except (KeyError, AttributeError):
                    name = str(type_id or "clip")
            names.append(name)
    return names


class SessionLogger(QObject):
    def __init__(self, window, log: SessionLog | None = None):
        super().__init__(window)
        self.window = window
        self.log = log or SessionLog()
        self.recorder: RunRecorder | None = None
        self._last = 0.0
        self._panic = False
        self._just_logged = None
        self._logged_at = 0.0
        self.timer = QTimer(self)
        self.timer.setInterval(SAMPLE_MS)
        self.timer.timeout.connect(self.sample)
        pb = window.playback
        pb.playingChanged.connect(self._on_playing)
        pb.panicked.connect(self._on_panic)

    @property
    def enabled(self) -> bool:
        return logging_enabled()

    def _on_playing(self, playing: bool) -> None:
        if playing:
            if self.recorder is None and self.enabled:
                doc = self.window.doc
                info = self.window.playback.info
                self.recorder = RunRecorder(
                    Path(doc.path).stem if doc.path else "untitled",
                    str(doc.path or ""), info.label if info else "")
                self._last = time.monotonic()
                self._panic = False
                self.timer.start()
        else:
            self.finish()

    def _on_panic(self) -> None:
        """PANIC stops the output first (the run is already logged), then says so."""
        self._panic = True
        if self.recorder is not None:
            self.finish()
        elif self._just_logged is not None and time.monotonic() - self._logged_at < 2.0:
            self._just_logged.panic = True
            try:
                self.log.save()
            except OSError:
                pass
            self._refresh_window()

    def sample(self) -> None:
        if self.recorder is None:
            return
        now = time.monotonic()
        dt, self._last = now - self._last, now
        controls = self.window.playback.source.controls
        a, b = (0, 0) if controls.muted else (controls.effective_a, controls.effective_b)
        t = self.window.playback.position_s()
        self.recorder.sample(dt, a, b, clips_at(self.window.doc.project, t))

    def finish(self) -> None:
        if self.recorder is None:
            return
        self.sample()
        self.timer.stop()
        run = self.recorder.finish(panic=self._panic)
        self.recorder = None
        self._just_logged = None
        if run.played_s >= 1.0:          # a click on Play and Stop is not a session
            try:
                self._just_logged = self.log.add_run(run)
                self._logged_at = time.monotonic()
            except OSError as e:
                self.window.statusBar().showMessage(f"Session log not saved: {e}", 5000)
        self._refresh_window()

    def _refresh_window(self) -> None:
        win = getattr(self.window, "_tool_windows", {}).get("session_log")
        if win is not None:
            win.refresh()


COLUMNS = ("Start", "Length", "Played", "Project", "Output", "Power A max / avg",
           "Power B max / avg", "PANIC", "Played clips", "Note")
NOTE_COL = COLUMNS.index("Note")


class SessionLogWindow(ToolWindow):
    title = "Session log"

    def __init__(self, main_window):
        super().__init__(main_window)
        self.logger: SessionLogger = main_window.session_logger
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.enabled = QCheckBox("Keep a session log")
        self.enabled.setChecked(logging_enabled())
        self.enabled.setToolTip("Record every playback: time, length, power and the clips "
                                "played. Stored only on this computer.")
        self.enabled.toggled.connect(lambda on: app_settings().setValue(ENABLED_KEY, on))
        top.addWidget(self.enabled)
        top.addStretch(1)
        self.summary = QLabel()
        self.summary.setStyleSheet(f"color: {theme.TEXT_DIM};")
        top.addWidget(self.summary)
        lay.addLayout(top)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                   | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COLUMNS.index("Played clips"), QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(NOTE_COL, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._on_item)
        lay.addWidget(self.table, 1)

        row = QHBoxLayout()
        for text, slot, tip in (
                ("Export CSV…", self.export_csv, "Save the log as a spreadsheet"),
                ("Delete selected", self.delete_selected, "Remove the selected sessions"),
                ("Open folder", self.open_folder, "The folder with sessions.json")):
            b = QPushButton(text)
            b.setObjectName("secondary")
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self._filling = False
        self.refresh()
        metrics.fit_to_screen(self, 1000, 480)

    @property
    def log(self) -> SessionLog:
        return self.logger.log

    def refresh(self) -> None:
        self._filling = True
        entries = self.log.entries
        self.table.setRowCount(len(entries))
        for r, e in enumerate(reversed(entries)):      # newest first
            index = len(entries) - 1 - r
            cells = (fmt_time(e.start), fmt_duration(e.duration_s), fmt_duration(e.played_s),
                     e.project, e.output, f"{e.max_a} / {e.avg_a:.0f}",
                     f"{e.max_b} / {e.avg_b:.0f}", "yes" if e.panic else "",
                     ", ".join(e.content), e.note)
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, index)
                if c != NOTE_COL:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c == COLUMNS.index("Played clips"):
                    item.setToolTip("\n".join(e.content))
                if c == COLUMNS.index("Project"):
                    item.setToolTip(e.project_path)
                self.table.setItem(r, c, item)
        total = sum(e.played_s for e in entries)
        self.summary.setText(f"{len(entries)} session(s), {fmt_duration(total)} played")
        self._filling = False

    def _on_item(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() != NOTE_COL:
            return
        self.log.set_note(item.data(Qt.ItemDataRole.UserRole), item.text())

    def selected_indexes(self) -> list[int]:
        rows = {i.row() for i in self.table.selectedIndexes()}
        return [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]

    def delete_selected(self) -> None:
        indexes = self.selected_indexes()
        if not indexes:
            return
        if QMessageBox.question(self, "Session log",
                                f"Delete {len(indexes)} session(s) from the log?") \
                != QMessageBox.StandardButton.Yes:
            return
        self.log.delete(indexes)
        self.refresh()

    def export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export session log", str(Path(self.main_window._last_dir()) / "sessions.csv"),
            "CSV (*.csv)")
        if path:
            self.log.export_csv(path)
            self.main_window._remember_dir(path)

    def open_folder(self) -> None:
        self.log.path.parent.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.log.path.parent)))
