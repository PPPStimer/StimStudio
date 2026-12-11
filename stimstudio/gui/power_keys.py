"""Keyboard control of the output power: A, B or both up / down by a step.

Each key press moves a *target*; the power follows it. Going up is limited to
``rate`` units per second (0 = no limit), so holding a key (auto-repeat) can't
jump the level; going down is always immediate. The limits of the Output panel
(the *max* fields) still apply, and the link A/B switch is honoured.

The keys, the step and the rate are set in Transport → Power keys… and kept in
the settings. The shortcuts work in every window of the program (floating
docks and full-screen video included), but not under a modal dialog.

**Hold to pause** (H by default, or the Hold button of the transport bar): while
the key is held the power fades to 0 within 0.15 s; on release it comes back in
``hold_up_s`` (1.5 s by default). The fade runs in the output's own thread
(``Controls.level``), so it stays smooth whatever the GUI does.
"""

from __future__ import annotations

import time

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QDoubleSpinBox,
                             QFormLayout, QKeySequenceEdit, QLabel, QPushButton, QSpinBox,
                             QVBoxLayout)

from ..outputs.base import POWER_MAX
from . import metrics
from .settings import app_settings

#: (id, label, channels, direction, default keys)
KEYS = (
    ("both_up", "Power A+B up", ("a", "b"), +1, "Alt+Up"),
    ("both_down", "Power A+B down", ("a", "b"), -1, "Alt+Down"),
    ("a_up", "Power A up", ("a",), +1, "Alt+Q"),
    ("a_down", "Power A down", ("a",), -1, "Alt+A"),
    ("b_up", "Power B up", ("b",), +1, "Alt+W"),
    ("b_down", "Power B down", ("b",), -1, "Alt+S"),
)
DEFAULT_STEP = 2
DEFAULT_RATE = 20          # units per second going up; 0 = no limit
TICK_MS = 25
#: a late tick (busy GUI thread) moves at most this much time's worth: no jumps
MAX_TICK_S = 0.1
KEY_PREFIX = "power_keys/"
#: hold to pause: key id, label and default key; how fast the power comes back
HOLD_ID, HOLD_LABEL, HOLD_DEFAULT = "hold", "Hold to pause", "H"
DEFAULT_HOLD_UP_S = 1.5


class PowerKeys(QObject):
    """The power actions of the main window and the ramp that follows them."""

    def __init__(self, window, panel):
        super().__init__(window)
        self.window = window
        self.panel = panel
        self.settings = app_settings()
        self.step = int(self.settings.value(KEY_PREFIX + "step", DEFAULT_STEP))
        self.rate = int(self.settings.value(KEY_PREFIX + "rate", DEFAULT_RATE))
        self.targets: dict[str, float] = {}
        self._levels: dict[str, float] = {}
        self.timer = QTimer(self)
        self.timer.setInterval(TICK_MS)
        self.timer.timeout.connect(self._tick)
        self.actions: dict[str, QAction] = {}
        for key_id, label, sides, direction, default in KEYS:
            a = QAction(label, window)
            a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            a.setAutoRepeat(True)
            a.triggered.connect(lambda _c=False, s=sides, d=direction: self.nudge(s, d))
            window.addAction(a)
            self.actions[key_id] = a
        self.hold_up_s = float(self.settings.value(KEY_PREFIX + "hold_up_s", DEFAULT_HOLD_UP_S))
        self.holding = False
        self.hold_action = QAction(HOLD_LABEL, window)
        self.hold_action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self.hold_action.setAutoRepeat(False)
        self.hold_action.setStatusTip("While held, the output fades to 0; on release it "
                                      "comes back smoothly")
        self.hold_action.triggered.connect(lambda: self.set_hold(True))
        window.addAction(self.hold_action)
        self.actions[HOLD_ID] = self.hold_action
        self.apply_keys(self.load_keys())

    # ── settings ────────────────────────────────────────────────────────────
    def load_keys(self) -> dict[str, str]:
        keys = {k: str(self.settings.value(KEY_PREFIX + k, default))
                for k, _l, _s, _d, default in KEYS}
        keys[HOLD_ID] = str(self.settings.value(KEY_PREFIX + HOLD_ID, HOLD_DEFAULT))
        return keys

    @staticmethod
    def defaults() -> dict[str, str]:
        out = {k: default for k, _l, _s, _d, default in KEYS}
        out[HOLD_ID] = HOLD_DEFAULT
        return out

    def apply_keys(self, keys: dict[str, str]) -> None:
        for key_id, text in keys.items():
            self.actions[key_id].setShortcut(QKeySequence(text))

    def save(self, keys: dict[str, str], step: int, rate: int,
             hold_up_s: float | None = None) -> None:
        self.step, self.rate = int(step), int(rate)
        self.settings.setValue(KEY_PREFIX + "step", self.step)
        self.settings.setValue(KEY_PREFIX + "rate", self.rate)
        if hold_up_s is not None:
            self.hold_up_s = max(0.0, float(hold_up_s))
            self.settings.setValue(KEY_PREFIX + "hold_up_s", self.hold_up_s)
        for key_id, text in keys.items():
            self.settings.setValue(KEY_PREFIX + key_id, text)
        self.apply_keys(keys)

    # ── power ───────────────────────────────────────────────────────────────
    def value(self, side: str) -> int:
        return self.panel.spins[side].value()

    def limit(self, side: str) -> int:
        return self.panel.limits[side].value()

    def _sides(self, sides) -> tuple[str, ...]:
        """With A/B linked, any key moves both."""
        return ("a", "b") if self.panel.link.isChecked() else tuple(sides)

    def nudge(self, sides, direction: int) -> None:
        for side in self._sides(sides):
            base = self.targets.get(side, self.value(side))
            target = min(self.limit(side), max(0, base + direction * self.step))
            self.targets[side] = target
            if direction < 0 or self.rate <= 0 or target < self.value(side):
                self._set(side, target)         # down: at once
                self._levels[side] = target
        self._report()
        if any(self.targets.get(s, self.value(s)) > self.value(s) for s in ("a", "b")):
            if not self.timer.isActive():
                self._t_last = time.monotonic()
                self.timer.start()
        else:
            self._done()

    def _set(self, side: str, value: float) -> None:
        self.panel.spins[side].setValue(int(round(value)))

    def _tick(self) -> None:
        now_t = time.monotonic()
        elapsed = min(MAX_TICK_S, max(0.0, now_t - getattr(self, "_t_last", now_t)))
        self._t_last = now_t
        dv = self.rate * elapsed
        busy = False
        for side, target in list(self.targets.items()):
            target = min(target, self.limit(side))
            now = self._levels.get(side, float(self.value(side)))
            if abs(now - self.value(side)) >= 1.0:     # moved by hand meanwhile
                now = float(self.value(side))
            if now < target:
                now = min(target, now + dv)
                busy = busy or now < target
            elif now > target:
                now = target
            self._levels[side] = now
            self._set(side, now)
        self._report()
        if not busy:
            self._done()

    def _done(self) -> None:
        self.timer.stop()
        self.targets.clear()
        self._levels.clear()

    def stop(self) -> None:
        """PANIC / stop: forget a ramp in progress. A hold ends too; its level is
        reset once the output has stopped (``PlaybackController._stopped``), not
        here, so a graceful stop's fade can't bring the power back."""
        self._done()
        if self.holding:
            self.holding = False
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self)
            button = getattr(self.window, "hold_button", None)
            if button is not None:
                button.setDown(False)

    # ── hold to pause ───────────────────────────────────────────────────────
    def set_hold(self, on: bool) -> None:
        """Press (*on*) or release the hold."""
        on = bool(on)
        if on == self.holding:
            return
        self.holding = on
        app = QApplication.instance()
        if app is not None:
            # the key release ends the hold: watched only while holding
            if on:
                app.installEventFilter(self)
            else:
                app.removeEventFilter(self)
        playback = getattr(self.window, "playback", None)
        if playback is not None:
            playback.set_hold(on, self.hold_up_s)
        bar = self.window.statusBar() if hasattr(self.window, "statusBar") else None
        if bar is not None:
            bar.showMessage("Hold: output paused — release to continue" if on else
                            f"Hold released: back in {self.hold_up_s:g} s", 3000)
        button = getattr(self.window, "hold_button", None)
        if button is not None and button.isDown() != on and not button.underMouse():
            button.setDown(on)

    def _hold_key(self) -> int | None:
        seq = self.hold_action.shortcut()
        if seq.isEmpty():
            return None
        return seq[0].key()

    def eventFilter(self, obj, event):
        if (getattr(self, "holding", False) and event.type() == QEvent.Type.KeyRelease
                and not event.isAutoRepeat()):
            key = self._hold_key()
            if key is not None and event.key() == key:
                self.set_hold(False)
        return False

    def _report(self) -> None:
        bar = self.window.statusBar() if hasattr(self.window, "statusBar") else None
        if bar is not None:
            shown = {s: int(round(self.targets.get(s, self.value(s)))) for s in ("a", "b")}
            bar.showMessage(f"Power A {self.value('a')} → {shown['a']}   ·   "
                            f"B {self.value('b')} → {shown['b']}", 2000)


class PowerKeysDialog(QDialog):
    """Transport → Power keys…: the keys, the step and the ramp rate."""

    def __init__(self, keys: PowerKeys, parent=None):
        super().__init__(parent)
        self.keys = keys
        self.setWindowTitle("Power keys")
        lay = QVBoxLayout(self)
        intro = QLabel("Keys that raise or lower the output power. Going up follows the "
                       "ramp below, going down is immediate. The max fields of the Output "
                       "panel still cap the power; with link A/B every key moves both.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        form = QFormLayout()
        self.step = QSpinBox()
        self.step.setRange(1, 50)
        self.step.setValue(keys.step)
        self.step.setToolTip(f"Power units per key press (the power runs 0–{POWER_MAX})")
        form.addRow("Step per press", self.step)
        self.rate = QSpinBox()
        self.rate.setRange(0, 400)
        self.rate.setSingleStep(5)
        self.rate.setSpecialValueText("no limit")
        self.rate.setSuffix(" / s")
        self.rate.setValue(keys.rate)
        self.rate.setToolTip("How fast the power may rise, in units per second "
                             "(0 = jump at once)")
        form.addRow("Ramp up", self.rate)
        self.hold_up = QDoubleSpinBox()
        self.hold_up.setRange(0.0, 10.0)
        self.hold_up.setSingleStep(0.5)
        self.hold_up.setDecimals(1)
        self.hold_up.setSuffix(" s")
        self.hold_up.setValue(keys.hold_up_s)
        self.hold_up.setToolTip("Hold to pause: how long the power takes to come back "
                                "after the key is released")
        form.addRow("Hold: back in", self.hold_up)
        self.edits: dict[str, QKeySequenceEdit] = {}
        current = keys.load_keys()
        for key_id, label in [(k[0], k[1]) for k in KEYS] + [(HOLD_ID, HOLD_LABEL)]:
            edit = QKeySequenceEdit(QKeySequence(current[key_id]))
            edit.setMaximumSequenceLength(1)
            edit.setClearButtonEnabled(True)
            self.edits[key_id] = edit
            form.addRow(label, edit)
        lay.addLayout(form)
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #e0a040;")
        lay.addWidget(self.warning)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        reset = QPushButton("Defaults")
        reset.setObjectName("secondary")
        reset.clicked.connect(self.reset)
        buttons.addButton(reset, QDialogButtonBox.ButtonRole.ResetRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        for edit in self.edits.values():
            edit.keySequenceChanged.connect(self._check)
        self._check()
        metrics.fit_to_screen(self, 420, 460)

    def values(self) -> dict[str, str]:
        return {k: e.keySequence().toString() for k, e in self.edits.items()}

    def reset(self) -> None:
        for key_id, default in self.keys.defaults().items():
            self.edits[key_id].setKeySequence(QKeySequence(default))
        self.step.setValue(DEFAULT_STEP)
        self.rate.setValue(DEFAULT_RATE)
        self.hold_up.setValue(DEFAULT_HOLD_UP_S)

    def conflicts(self) -> list[str]:
        """Keys used twice here, or already taken by another command."""
        mine = [v for v in self.values().values() if v]
        out = sorted({v for v in mine if mine.count(v) > 1})
        own = set(self.keys.actions.values())
        for a in self.keys.window.findChildren(QAction):
            if a in own:
                continue
            for seq in a.shortcuts():
                text = seq.toString()
                if text and text in mine:
                    out.append(f"{text} ({a.text().replace('&', '')})")
        return out

    def _check(self, *_):
        bad = self.conflicts()
        self.warning.setText("Already in use: " + ", ".join(bad) if bad else "")

    def accept(self):
        self.keys.save(self.values(), self.step.value(), self.rate.value(),
                       self.hold_up.value())
        super().accept()
