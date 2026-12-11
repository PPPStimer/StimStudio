"""Watchdog: silence the output when the program stops responding.

A timer on the GUI thread stamps a heartbeat every ``BEAT_MS``. A thread of its
own checks it: while output is playing and the heartbeat is older than
``TIMEOUT_S``, it sets ``Controls.frozen`` (power 0 on every output, from that
thread, without waiting for the GUI). When the GUI thread runs again, the next
heartbeat sees the trip, stops the output like PANIC, clears the flag and tells
the user. Playing again needs a new Play.
"""

from __future__ import annotations

import threading
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

TIMEOUT_S = 3.0
BEAT_MS = 200
CHECK_S = 0.1


class Watchdog(QObject):
    #: the output was silenced: how long the program did not respond (s)
    tripped = pyqtSignal(float)

    def __init__(self, playback, timeout_s: float = TIMEOUT_S, parent=None):
        super().__init__(parent)
        self.playback = playback
        self.timeout_s = float(timeout_s)
        self._beat = time.monotonic()
        self._fired_after: float | None = None   # set by the thread, read by the GUI
        self._stop = threading.Event()
        self._timer = QTimer(self)
        self._timer.setInterval(BEAT_MS)
        self._timer.timeout.connect(self._heartbeat)
        self._timer.start()
        self._thread = threading.Thread(target=self._run, name="stimstudio-watchdog",
                                        daemon=True)
        self._thread.start()

    # ── the GUI thread ──────────────────────────────────────────────────────
    def _heartbeat(self) -> None:
        self._beat = time.monotonic()
        after = self._fired_after
        if after is None:
            return
        self._fired_after = None
        self.playback.panic()
        self.playback.source.set_controls(frozen=False)
        self.tripped.emit(after)

    def shutdown(self) -> None:
        self._timer.stop()
        self._stop.set()
        self._thread.join(timeout=1.0)

    # ── the watchdog thread ─────────────────────────────────────────────────
    def _playing(self) -> bool:
        try:
            return bool(self.playback.playing)
        except Exception:  # noqa: BLE001 — a sink being swapped: count it as playing
            return True

    def check(self, now: float | None = None) -> bool:
        """One check (the thread calls it every ``CHECK_S``); True when it trips."""
        if self._fired_after is not None:
            return False
        now = time.monotonic() if now is None else now
        stale = now - self._beat
        if stale <= self.timeout_s or not self._playing():
            return False
        self.playback.source.set_controls(frozen=True)
        self._fired_after = stale
        return True

    def _run(self) -> None:
        while not self._stop.wait(CHECK_S):
            self.check()
