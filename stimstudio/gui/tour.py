"""Interactive tour: Help → Interactive tour…, and on the very first start.

A small panel walks through the main parts of the window, one step at a time,
and a frame lights up the part each step is about (docks are shown and raised
first; a floating dock works too: the frame is a window of its own). Nothing is
modal: PANIC and every other control stay usable during the tour. The last step
offers the demo project.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPoint, QRect, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import (QComboBox, QDockWidget, QFrame, QHBoxLayout, QLabel,
                             QPushButton, QVBoxLayout, QWidget)

from . import theme
from .settings import app_settings

DONE_KEY = "tour/done"
FRAME_PAD = 6
TRACK_MS = 300


@dataclass(frozen=True)
class Step:
    target: str          # see Tour.target_widget; "" = no highlight
    title: str
    text: str


STEPS = (
    Step("", "Welcome to StimStudio",
         "A short tour of the main parts of the window — about a minute. Use Next and Back; "
         "you can close the tour at any time and start it again from Help → Interactive "
         "tour."),
    Step("browser", "Browser",
         "Generators and presets. Drag one onto a track, or double-click it, to add a clip. "
         "The search field filters the list; right-click → Add to favourites keeps the ones "
         "you use most at the top."),
    Step("editor", "Song editor",
         "Tracks and their clips over time. Drag a clip to move it, its edges to trim it, "
         "Ctrl+drag the right edge to stretch it. Ctrl+G groups clips; right-click a clip "
         "for more."),
    Step("inspector", "Inspector",
         "The selected clip: start, length, stretch, fades, gain and the generator's "
         "parameters."),
    Step("pattern", "Pattern editor",
         "The selected clip's curves — amplitude and frequency of channels A and B (on a "
         "triphase track: volume, position and frequency). Draw and edit them here."),
    Step("effects", "Effects",
         "Effect chains of the clip, the track and the master output. Automate draws an "
         "envelope for a parameter."),
    Step("output", "Output",
         "Choose the device or sound card, connect, and set the power of A and B with their "
         "max limits. Start low and raise the power slowly."),
    Step("transport", "Play",
         "Space plays from the edit cursor and stops. Hold H (or the Hold button) to pause "
         "smoothly; Alt+Up / Alt+Down change the power."),
    Step("panic", "PANIC",
         "Esc or this button silences the output at once — from any window of the program. "
         "If the program stops responding for 3 seconds while playing, the output is "
         "silenced automatically."),
    Step("safety", "Safety check",
         "Sudden jumps, long peaks and other risky places of the project are listed here. "
         "Click one to jump there; Fix repairs it."),
    Step("help", "Help",
         "Keyboard shortcuts (F1) and Customize shortcuts, this tour, and Support. A "
         "PDF report of the project is in File → Project report."),
    Step("", "Try it",
         "Open the demo project to see a finished example — or close the tour and start "
         "your own: Track → Add track, then drag a generator onto it."),
)


class _Spotlight(QWidget):
    """A frame around the highlighted part: its own window, so it also covers a
    floating dock, and transparent for the mouse."""

    def __init__(self):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(theme.ACCENT), 3)
        p.setPen(pen)
        p.drawRoundedRect(self.rect().adjusted(2, 2, -2, -2), 6, 6)


class Tour(QFrame):
    """The tour panel. ``Tour(window).start()``; ``finished`` when it closes."""

    finished = pyqtSignal()

    def __init__(self, window):
        super().__init__(window, Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint)
        self.window_ = window
        self.setObjectName("tourPanel")
        self.setWindowTitle("Tour")
        self.index = 0
        self.spot = _Spotlight()
        lay = QVBoxLayout(self)
        self.counter = QLabel()
        self.counter.setObjectName("hint")
        lay.addWidget(self.counter)
        self.title = QLabel()
        f = self.title.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.25)
        self.title.setFont(f)
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setMinimumWidth(self.fontMetrics().averageCharWidth() * 44)   # ~44 chars
        lay.addWidget(self.text)
        self.lang_box = self._language_box()
        lay.addWidget(self.lang_box)
        self.demo_btn = QPushButton("Open the demo project")
        self.demo_btn.clicked.connect(self._open_demo)
        lay.addWidget(self.demo_btn)
        row = QHBoxLayout()
        self.close_btn = QPushButton("Close")
        self.close_btn.setObjectName("secondary")
        self.close_btn.clicked.connect(self.close)
        row.addWidget(self.close_btn)
        row.addStretch(1)
        self.back_btn = QPushButton("Back")
        self.back_btn.setObjectName("secondary")
        self.back_btn.clicked.connect(lambda: self.go(self.index - 1))
        row.addWidget(self.back_btn)
        self.next_btn = QPushButton("Next")
        self.next_btn.clicked.connect(lambda: self.go(self.index + 1))
        row.addWidget(self.next_btn)
        lay.addLayout(row)
        self._timer = QTimer(self)
        self._timer.setInterval(TRACK_MS)
        self._timer.timeout.connect(self._place)

    # ── targets ─────────────────────────────────────────────────────────────
    def _dock_of(self, widget) -> QDockWidget | None:
        w = widget
        while w is not None and not isinstance(w, QDockWidget):
            w = w.parentWidget()
        return w

    def target_widget(self, name: str):
        """The widget a step lights up (its dock for a docked panel), or None."""
        win = self.window_
        if not name:
            return None
        if name == "transport":
            return win.findChild(QWidget, "transportBar")
        if name == "panic":
            return getattr(win, "panic_button", None)
        if name == "help":
            return win.menuBar()
        if name == "editor":
            return getattr(win, "editor", None)
        inner = {"browser": "browser", "inspector": "inspector", "pattern": "pattern",
                 "effects": "effects", "output": "device_panel",
                 "safety": "safety_panel"}.get(name)
        widget = getattr(win, inner, None) if inner else None
        return self._dock_of(widget) or widget

    def target_rect(self, name: str) -> QRect | None:
        """Global rectangle of the step's target (the Help menu title for "help")."""
        w = self.target_widget(name)
        if w is None or not w.isVisible():
            return None
        if name == "help":
            bar = w
            from PyQt6.QtWidgets import QMenu
            menu = self.window_.findChild(QMenu, "helpMenu")
            action = menu.menuAction() if menu is not None else (bar.actions() or [None])[-1]
            if action is None:
                return None
            r = bar.actionGeometry(action)
            return QRect(bar.mapToGlobal(r.topLeft()), r.size())
        return QRect(w.mapToGlobal(QPoint(0, 0)), w.size())

    # ── steps ───────────────────────────────────────────────────────────────
    # ── language (first step) ───────────────────────────────────────────────
    def _language_box(self) -> QWidget:
        """Language choice on the welcome step: saved at once; a restart applies
        it (the tour then starts again in that language)."""
        from .. import i18n
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Language"))
        self.lang_combo = QComboBox()
        self.lang_combo.setProperty("stimTr", True)    # language names stay as they are
        self.lang_combo.addItem(f"System ({i18n.LANGUAGES[i18n.system_language()]})", "")
        for code, name in i18n.LANGUAGES.items():
            self.lang_combo.addItem(name, code)
        saved = str(app_settings().value(i18n.SETTING_KEY, "") or "")
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(saved)))
        self.lang_combo.currentIndexChanged.connect(self._language_chosen)
        row.addWidget(self.lang_combo, 1)
        lay.addLayout(row)
        self.restart_btn = QPushButton("Restart in this language")
        self.restart_btn.clicked.connect(self._restart)
        lay.addWidget(self.restart_btn)
        self.restart_btn.setVisible(False)
        return box

    def chosen_language(self) -> str:
        from .. import i18n
        return self.lang_combo.currentData() or i18n.system_language()

    def _language_chosen(self, *_):
        from .. import i18n
        app_settings().setValue(i18n.SETTING_KEY, self.lang_combo.currentData() or "")
        self.restart_btn.setVisible(self.chosen_language() != i18n.current)
        self.fit_height()

    def fit_height(self) -> None:
        """adjustSize() with room for the wrapped text: a top-level window sizes
        itself from minimum heights, not from its labels' height-for-width."""
        for label in (self.title, self.text):
            width = max(label.minimumWidth(), label.width(), label.sizeHint().width())
            label.setMinimumHeight(label.heightForWidth(width))
        self.adjustSize()

    def _restart(self) -> None:
        self._restarting = True             # the tour shows again after the restart
        if not self.window_.restart_app():
            self._restarting = False

    def start(self, index: int = 0) -> None:
        self.go(index)
        self.show()
        self.raise_()
        self._timer.start()

    def go(self, index: int) -> None:
        if index >= len(STEPS):
            self.close()
            return
        self.index = max(0, index)
        step = STEPS[self.index]
        w = self.target_widget(step.target)
        dock = w if isinstance(w, QDockWidget) else None
        if dock is not None:
            dock.show()
            dock.raise_()
        self.counter.setText(f"{self.index + 1} / {len(STEPS)}")
        self.title.setText(step.title)
        self.text.setText(step.text)
        last = self.index == len(STEPS) - 1
        self.lang_box.setVisible(self.index == 0)
        self.demo_btn.setVisible(last)
        self.back_btn.setEnabled(self.index > 0)
        self.next_btn.setText("Finish" if last else "Next")
        self.fit_height()
        self._place()

    def _place(self) -> None:
        if not self.isVisible() and not self.spot.isVisible():
            pass
        rect = self.target_rect(STEPS[self.index].target)
        if rect is None or rect.isEmpty():
            self.spot.hide()
            self._park(None)
            return
        frame = rect.adjusted(-FRAME_PAD, -FRAME_PAD, FRAME_PAD, FRAME_PAD)
        if self.spot.geometry() != frame:
            self.spot.setGeometry(frame)
        if not self.spot.isVisible():
            self.spot.show()
        self._park(frame)

    def _park(self, frame: QRect | None) -> None:
        """Put the panel next to the frame (right, left, below, above), on screen."""
        screen = (QGuiApplication.screenAt(frame.center()) if frame is not None else None) \
            or self.window_.screen() or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        size = self.sizeHint().expandedTo(self.size())
        if frame is None:
            win = self.window_.frameGeometry()
            pos = QPoint(win.center().x() - size.width() // 2,
                         win.center().y() - size.height() // 2)
        else:
            gap = self.fontMetrics().height() // 2 + 4
            options = (QPoint(frame.right() + gap, frame.top()),
                       QPoint(frame.left() - gap - size.width(), frame.top()),
                       QPoint(frame.left(), frame.bottom() + gap),
                       QPoint(frame.left(), frame.top() - gap - size.height()))
            pos = next((p for p in options if area.contains(QRect(p, size))), None)
            if pos is None:   # big target (the song editor): inside its top-right corner
                pos = QPoint(frame.right() - size.width() - gap, frame.top() + gap)
        pos.setX(max(area.left(), min(pos.x(), area.right() - size.width())))
        pos.setY(max(area.top(), min(pos.y(), area.bottom() - size.height())))
        if self.pos() != pos:
            self.move(pos)

    def _open_demo(self) -> None:
        self.window_.open_demo_project()
        self.close()

    def closeEvent(self, event):
        self._timer.stop()
        self.spot.hide()
        self.spot.deleteLater()
        if not getattr(self, "_restarting", False):
            app_settings().setValue(DONE_KEY, True)
        self.finished.emit()
        super().closeEvent(event)


def first_start(window) -> bool:
    """True if the tour has never been finished or closed."""
    return not bool(app_settings().value(DONE_KEY, False, type=bool))
