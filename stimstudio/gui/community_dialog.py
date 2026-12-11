"""Community projects (see ``io/community.py``): find ready-made projects for
the open video, download and open one, publish your own.

Opt-in: nothing is looked up until the user enables it. The lookup downloads
the public index and matches on this computer; nothing about the user's video
is sent. Windows are non-modal (PANIC stays reachable).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PyQt6.QtCore import QThreadPool, QTimer, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                             QPlainTextEdit, QPushButton, QTreeWidget, QTreeWidgetItem,
                             QVBoxLayout)

from . import metrics
from ..i18n import tr
from ..io import community
from .package_job import _Job
from .settings import app_settings

ENABLED_KEY = "community/enabled"
REPO_KEY = "community/repo"
AUTHOR_KEY = "community/author"
NOTICE_MS = 60_000


def community_enabled() -> bool:
    return app_settings().value(ENABLED_KEY, True, type=bool)   # on unless turned off


def community_repo() -> str:
    return str(app_settings().value(REPO_KEY, community.DEFAULT_REPO) or community.DEFAULT_REPO)


def _app_version() -> str:
    from .. import __version__
    return __version__


# ── jobs ────────────────────────────────────────────────────────────────────
class LookupJob(_Job):
    def __init__(self, video_path: str, duration_s: float, force: bool = False):
        super().__init__()
        self.video_path, self.duration_s, self.force = video_path, duration_s, force

    def work(self):
        info = community.VideoInfo.of(self.video_path, self.duration_s)
        repo = community_repo()
        return info, community.find_projects(info, community.index_url(repo), force=self.force)


class InstallJob(_Job):
    def __init__(self, entry, video_path: str, repo: str):
        super().__init__()
        self.entry, self.video_path, self.repo = entry, video_path, repo

    def work(self):
        fd, tmp = tempfile.mkstemp(suffix=".stimzip")
        os.close(fd)
        try:
            community.download_package(self.entry, tmp, repo=self.repo)
            return str(community.install(self.entry, tmp, self.video_path))
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass


class PublishJob(_Job):
    def __init__(self, project, zip_path: str, name: str, video_path: str, duration_s: float):
        super().__init__()
        self.project, self.zip_path, self.name = project, zip_path, name
        self.video_path, self.duration_s = video_path, duration_s

    def work(self):
        result = community.pack_for_community(self.project, self.zip_path, self.name)
        result["video"] = community.VideoInfo.of(self.video_path, self.duration_s)
        return result


def _start(job, done, failed=None):
    """Run *job* on the thread pool; *done(result)* / *failed(message)* on the GUI thread."""
    job.signals.done.connect(done)
    if failed is not None:
        job.signals.failed.connect(failed)
    QThreadPool.globalInstance().start(job)
    return job


def project_video(project):
    """``(path, duration_s)`` of the project's video clip, or None."""
    track = project.video_track()
    if track is None:
        return None
    for clip in track.clips:
        path = getattr(clip.source, "path", "")
        if path:
            return path, float(getattr(clip.source, "duration_s", 0.0) or clip.length_s)
    return None


# ── lookup when a video is opened ───────────────────────────────────────────
def lookup_on_open(window, video_path: str, duration_s: float):
    """If enabled: look for community projects in the background; a button in
    the status bar says how many were found (nothing is shown otherwise)."""
    if not community_enabled():
        return None

    def done(result):
        info, entries = result
        show_notice(window, info, entries)

    job = LookupJob(video_path, duration_s)
    window._community_job = job          # keep it alive until it reports
    return _start(job, done, lambda msg: None)


def show_notice(window, info, entries) -> None:
    old = getattr(window, "_community_notice", None)
    if old is not None:
        window.statusBar().removeWidget(old)
        old.deleteLater()
        window._community_notice = None
    if not entries:
        return
    exact = sum(e.match == community.EXACT for e in entries)
    text = (tr("{0} community projects for this video").format(len(entries)) if exact
            else tr("{0} community projects, possibly for this video").format(len(entries)))
    btn = QPushButton("★ " + text)
    btn.setObjectName("secondary")
    btn.setToolTip(tr("Open the list of community projects"))

    def open_list():
        window.statusBar().removeWidget(btn)
        btn.deleteLater()
        window._community_notice = None
        window.show_community(info.path, info.duration_s, entries, info)

    btn.clicked.connect(open_list)
    window.statusBar().addPermanentWidget(btn)
    window._community_notice = btn

    def expire():
        if getattr(window, "_community_notice", None) is btn:
            window.statusBar().removeWidget(btn)
            btn.deleteLater()
            window._community_notice = None

    QTimer.singleShot(NOTICE_MS, expire)


# ── the list ────────────────────────────────────────────────────────────────
class CommunityDialog(QDialog):
    COLS = ("Title", "Author", "Rating", "Votes", "Match", "Made with", "Tags")

    def __init__(self, window, video_path: str = "", duration_s: float = 0.0,
                 entries=None, info=None):
        super().__init__(window)
        self.window_ = window
        self.video_path, self.duration_s = video_path, duration_s
        self.info = info
        self.entries = list(entries or [])
        self._job = None
        self.setWindowTitle("Community projects")
        self.setModal(False)
        lay = QVBoxLayout(self)

        hint = QLabel("Ready-made projects other users shared for a video. The list is "
                      "downloaded once a day and compared with your video on this computer: "
                      "nothing about your files is sent. Projects contain no video; check "
                      "them before you play — power starts at 0.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lay.addWidget(hint)

        self.enable = QCheckBox("Look for community projects when I open a video")
        self.enable.setChecked(community_enabled())
        self.enable.toggled.connect(self._toggle)
        lay.addWidget(self.enable)

        self.video_label = QLabel()
        self.video_label.setWordWrap(True)
        lay.addWidget(self.video_label)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(list(self.COLS))
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.currentItemChanged.connect(self._update_buttons)
        self.tree.itemDoubleClicked.connect(lambda *_: self.download_current())
        lay.addWidget(self.tree, 1)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        buttons = QHBoxLayout()
        self.check_btn = QPushButton("Check now")
        self.check_btn.setObjectName("secondary")
        self.check_btn.clicked.connect(lambda: self.lookup(force=True))
        buttons.addWidget(self.check_btn)
        publish = QPushButton("Publish this project…")
        publish.setObjectName("secondary")
        publish.clicked.connect(lambda: window.publish_to_community())
        buttons.addWidget(publish)
        buttons.addStretch(1)
        self.open_btn = QPushButton("Download && open")
        self.open_btn.clicked.connect(self.download_current)
        buttons.addWidget(self.open_btn)
        close = QPushButton("Close")
        close.setObjectName("secondary")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        lay.addLayout(buttons)

        self.fill()
        metrics.fit_to_screen(self, 820, 460)

    def set_video(self, video_path: str, duration_s: float, entries=None, info=None) -> None:
        self.video_path, self.duration_s, self.info = video_path, duration_s, info
        self.entries = list(entries or [])
        self.fill()

    def fill(self) -> None:
        self.video_label.setText(tr("Video: {0}").format(Path(self.video_path).name)
                                 if self.video_path else tr("Open a video first (File → Open video)."))
        self.tree.clear()
        version = _app_version()
        for e in self.entries:
            match = tr("same file") if e.match == community.EXACT else tr("possibly the same video")
            made = e.app_version + (" ⚠" if community.needs_newer_app(e, version) else "")
            it = QTreeWidgetItem([e.title, e.author, f"{e.rating:.1f}", str(e.votes), match,
                                  made, ", ".join(e.tags)])
            it.setData(0, Qt.ItemDataRole.UserRole, e.id)
            if community.needs_newer_app(e, version):
                it.setToolTip(5, tr("Made with a newer StimStudio ({0}); update to open it "
                                    "safely.").format(e.app_version))
            self.tree.addTopLevelItem(it)
        if self.entries:
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        for c in range(1, len(self.COLS)):
            self.tree.resizeColumnToContents(c)
        self._update_buttons()

    def current(self):
        it = self.tree.currentItem()
        key = it.data(0, Qt.ItemDataRole.UserRole) if it else None
        return next((e for e in self.entries if e.id == key), None)

    def _update_buttons(self, *_):
        self.open_btn.setEnabled(self.current() is not None and bool(self.video_path))
        self.check_btn.setEnabled(bool(self.video_path) and self._job is None)

    def _toggle(self, on: bool) -> None:
        app_settings().setValue(ENABLED_KEY, bool(on))

    # ── actions ─────────────────────────────────────────────────────────────
    def lookup(self, force: bool = False):
        if not self.video_path or self._job is not None:
            return None
        self.status.setText(tr("Looking for projects…"))

        def done(result):
            self._job = None
            self.info, self.entries = result
            self.fill()
            self.status.setText(tr("{0} project(s) found.").format(len(self.entries))
                                if self.entries else tr("No community projects for this video yet."))

        def failed(msg):
            self._job = None
            self._update_buttons()
            self.status.setText(tr("Could not get the project list: {0}").format(msg))

        self._job = _start(LookupJob(self.video_path, self.duration_s, force), done, failed)
        self._update_buttons()
        return self._job

    def download_current(self) -> str | None:
        entry = self.current()
        if entry is None or not self.video_path:
            return None
        if community.needs_newer_app(entry, _app_version()):
            answer = QMessageBox.question(
                self, "Community projects",
                tr("This project was made with StimStudio {0}; you have {1}. It may not open "
                   "correctly. Open anyway?").format(entry.app_version, _app_version()))
            if answer != QMessageBox.StandardButton.Yes:
                return None
        return self.window_.open_community_project(entry, self.video_path)


# ── publishing ──────────────────────────────────────────────────────────────
class PublishForm(QDialog):
    """Title, author, tags and notes of a submission."""

    def __init__(self, parent, title: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Publish to community")
        lay = QVBoxLayout(self)
        note = QLabel("A package without the video (and without audio files) is written, "
                      "then a GitHub issue opens in your browser with the details filled in: "
                      "attach the package there. Published: the project, the video's file "
                      "name, size, duration and fingerprint. Share only your own work and "
                      "never links to the video.")
        note.setWordWrap(True)
        note.setObjectName("hint")
        lay.addWidget(note)
        form = QFormLayout()
        self.title = QLineEdit(title)
        self.author = QLineEdit(str(app_settings().value(AUTHOR_KEY, "") or ""))
        self.tags = QLineEdit()
        self.tags.setPlaceholderText(tr("e.g. slow, edging, beat"))
        self.notes = QPlainTextEdit()
        self.notes.setFixedHeight(self.fontMetrics().height() * 5)
        form.addRow("Title", self.title)
        form.addRow("Author", self.author)
        form.addRow("Tags", self.tags)
        form.addRow("Notes", self.notes)
        lay.addLayout(form)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                               | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        metrics.fit_to_screen(self, 520, 360)

    def values(self) -> dict:
        app_settings().setValue(AUTHOR_KEY, self.author.text().strip())
        return {"title": self.title.text().strip(), "author": self.author.text().strip(),
                "tags": [t.strip() for t in self.tags.text().replace(";", ",").split(",")
                         if t.strip()],
                "notes": self.notes.toPlainText().strip()}


def publish(window, values: dict | None = None, zip_path: str | None = None,
            open_browser: bool = True):
    """File → Publish to community…: returns ``(zip path, issue url)`` or None."""
    from .audio_import import run_job
    found = project_video(window.doc.project)
    if found is None or not Path(found[0]).is_file():
        QMessageBox.information(window, "Publish to community",
                                "Community projects belong to a video: open the video "
                                "(File → Open video) the project was made for, then publish.")
        return None
    video_path, duration = found
    stem = Path(window.doc.path).stem if window.doc.path else Path(video_path).stem
    if values is None:
        form = PublishForm(window, stem)
        if form.exec() != QDialog.DialogCode.Accepted:
            return None
        values = form.values()
    if not zip_path:
        folder = Path(window.doc.path).parent if window.doc.path else Path(video_path).parent
        zip_path, _ = QFileDialog.getSaveFileName(
            window, "Publish to community",
            str(folder / f"{community.safe_name(values['title'] or stem)}.stimzip"),
            "StimStudio package (*.stimzip)")
        if not zip_path:
            return None
    if not zip_path.lower().endswith(".stimzip"):
        zip_path += ".stimzip"
    window.playback.stop()
    try:
        result = run_job(window, PublishJob(window.doc.project.clone(), zip_path,
                                            community.safe_name(values["title"] or stem),
                                            video_path, duration),
                         "Packing the project", "Publish to community")
    except RuntimeError as e:
        QMessageBox.critical(window, "Publish to community", f"Could not pack:\n{e}")
        return None
    if result is None:
        return None
    entry = community.submission_entry(values["title"] or stem, values["author"],
                                       result["video"], result["sha256"], _app_version(),
                                       values["tags"])
    url = community.issue_url(entry, values.get("notes", ""), community_repo())
    if open_browser:
        QDesktopServices.openUrl(QUrl(url))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(zip_path).parent)))
        window.statusBar().showMessage(
            tr("Attach {0} to the GitHub issue that opened in your browser.").format(
                Path(zip_path).name), 15000)
    return zip_path, url
