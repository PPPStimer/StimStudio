"""Session log: what was played, for how long and at what power.

One entry per *session*: playback runs of the same project that follow each
other within ``MERGE_GAP_S`` are one session. An entry keeps the start and end
(local time), the time the output actually played, the output used, power A/B
(peak and time-weighted average of the effective power), whether PANIC was
pressed, the clips heard (name or generator) and a free-text note.

Stored as a JSON list in ``sessions.json`` (in the app data folder); the file
is small and rewritten on every change. Qt-free.
"""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

MERGE_GAP_S = 10 * 60
MAX_CONTENT = 40           # clip names kept per session
TIME_FMT = "%Y-%m-%d %H:%M:%S"


@dataclass
class SessionEntry:
    start: float                    # epoch seconds
    end: float
    project: str = ""
    project_path: str = ""
    output: str = ""
    played_s: float = 0.0           # seconds the output was playing
    runs: int = 1                   # playback runs merged into this session
    max_a: int = 0
    max_b: int = 0
    avg_a: float = 0.0              # time-weighted over played_s
    avg_b: float = 0.0
    panic: bool = False
    content: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionEntry":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        entry = cls(**known)
        entry.content = [str(c) for c in entry.content or []]
        return entry

    def merge(self, run: "SessionEntry") -> None:
        """Add a later run of the same session."""
        total = self.played_s + run.played_s
        if total > 0:
            self.avg_a = (self.avg_a * self.played_s + run.avg_a * run.played_s) / total
            self.avg_b = (self.avg_b * self.played_s + run.avg_b * run.played_s) / total
        self.played_s = total
        self.end = max(self.end, run.end)
        self.runs += run.runs
        self.max_a = max(self.max_a, run.max_a)
        self.max_b = max(self.max_b, run.max_b)
        self.panic = self.panic or run.panic
        for name in run.content:
            if name not in self.content and len(self.content) < MAX_CONTENT:
                self.content.append(name)
        if run.output and run.output not in self.output.split(", "):
            self.output = ", ".join(x for x in (self.output, run.output) if x)


def default_log_path() -> Path:
    env = os.environ.get("STIMSTUDIO_SESSION_LOG")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "StimStudio" / "sessions.json"


class SessionLog:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else default_log_path()
        self.entries: list[SessionEntry] = self._load()

    def _load(self) -> list[SessionEntry]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        out = []
        for d in data if isinstance(data, list) else []:
            try:
                out.append(SessionEntry.from_dict(d))
            except (TypeError, ValueError):
                continue
        return out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([e.to_dict() for e in self.entries], ensure_ascii=False,
                                  indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def add_run(self, run: SessionEntry, gap_s: float = MERGE_GAP_S) -> SessionEntry:
        """Add one playback run: merged into the last session when it is the same
        project and started within *gap_s* of its end; returns the session."""
        last = self.entries[-1] if self.entries else None
        if (last is not None and last.project_path == run.project_path
                and last.project == run.project and 0 <= run.start - last.end <= gap_s):
            last.merge(run)
            session = last
        else:
            self.entries.append(run)
            session = run
        self.save()
        return session

    def set_note(self, index: int, note: str) -> None:
        self.entries[index].note = note
        self.save()

    def delete(self, indexes) -> None:
        for i in sorted(set(indexes), reverse=True):
            if 0 <= i < len(self.entries):
                del self.entries[i]
        self.save()

    def export_csv(self, path) -> None:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["start", "end", "duration_min", "played_min", "runs", "project",
                        "output", "max_a", "avg_a", "max_b", "avg_b", "panic", "content",
                        "note"])
            for e in self.entries:
                w.writerow([fmt_time(e.start), fmt_time(e.end), round(e.duration_s / 60, 1),
                            round(e.played_s / 60, 1), e.runs, e.project, e.output, e.max_a,
                            round(e.avg_a, 1), e.max_b, round(e.avg_b, 1),
                            "yes" if e.panic else "", "; ".join(e.content), e.note])


def fmt_time(epoch: float) -> str:
    return time.strftime(TIME_FMT, time.localtime(epoch))


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class RunRecorder:
    """Accumulates one playback run from periodic samples (Qt-free)."""

    def __init__(self, project: str, project_path: str, output: str, now: float | None = None):
        self.entry = SessionEntry(start=now if now is not None else time.time(), end=0.0,
                                  project=project, project_path=project_path, output=output)
        self._sum_a = 0.0
        self._sum_b = 0.0

    def sample(self, dt: float, power_a: int, power_b: int, content=()) -> None:
        e = self.entry
        dt = max(0.0, float(dt))
        e.played_s += dt
        self._sum_a += power_a * dt
        self._sum_b += power_b * dt
        e.max_a = max(e.max_a, int(power_a))
        e.max_b = max(e.max_b, int(power_b))
        for name in content:
            if name and name not in e.content and len(e.content) < MAX_CONTENT:
                e.content.append(name)

    def finish(self, now: float | None = None, panic: bool = False) -> SessionEntry:
        e = self.entry
        e.end = now if now is not None else time.time()
        if e.played_s > 0:
            e.avg_a = self._sum_a / e.played_s
            e.avg_b = self._sum_b / e.played_s
        e.panic = e.panic or panic
        return e
