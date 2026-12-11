"""Project report as PDF: File → Export project report (PDF)….

One document to keep or send with a project: what it contains, how loud it
gets and where, and what the safety check found. :func:`project_stats` is plain
numbers (no Qt); :func:`write_report` draws them with ``QPdfWriter`` (QtGui
only, so it can run on a worker thread).
"""

from __future__ import annotations

import datetime as _dt
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import __version__
from ..core.pulse import FS

HIGH_LEVEL = 0.7          # "high intensity" for the time-above figures
GRAPH_POINTS = 900


def _fmt_time(s: float) -> str:
    s = max(0.0, float(s))
    h, rem = divmod(int(round(s)), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _longest_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max())


SOURCE_LABELS = {"pulses": "Pulse data", "audio": "Audio (modulator)", "video": "Video",
                 "marks": "Beat marks", "pattern": "Pattern"}


def source_label(source) -> str:
    """The name a user knows a clip's source by (generator label, or the kind)."""
    type_id = getattr(source, "type_id", None)
    if type_id:
        from ..generators import get_generator
        try:
            return get_generator(type_id).label
        except KeyError:
            return type_id
    return SOURCE_LABELS.get(source.kind, source.kind)


def effect_label(effect: dict) -> str:
    type_id = str(effect.get("type", "?"))
    from ..effects import get_effect
    try:
        return get_effect(type_id).label
    except KeyError:
        return type_id


@dataclass
class TrackStats:
    name: str
    type: str
    clips: int
    effects: int
    gain: float
    muted: bool
    solo: bool
    peak_a: float = 0.0
    peak_b: float = 0.0
    active_s: float = 0.0


@dataclass
class ProjectStats:
    name: str
    duration_s: float
    bpm: float
    n_tracks: int
    n_clips: int
    n_markers: int
    active_s: float = 0.0
    peak_a: float = 0.0
    peak_b: float = 0.0
    mean_a: float = 0.0
    mean_b: float = 0.0
    high_s: float = 0.0
    longest_high_s: float = 0.0
    tracks: list[TrackStats] = field(default_factory=list)
    #: generator type / source kind → (clips, seconds)
    sources: dict[str, tuple[int, float]] = field(default_factory=dict)
    effects: dict[str, int] = field(default_factory=dict)


def project_stats(project, render) -> ProjectStats:
    """Numbers for the report from *project* and its ``ProjectRender``."""
    master = np.asarray(render.master, dtype=np.float32)
    clips = [c for t in project.tracks for c in t.clips]
    st = ProjectStats(project.name or "Untitled", len(master) / FS, float(project.bpm),
                      len(project.tracks), len(clips), len(project.markers))
    if len(master):
        a, b = master[:, 0], master[:, 1]
        lv = np.maximum(a, b)
        active = lv > 0.01
        st.active_s = float(active.sum()) / FS
        st.peak_a, st.peak_b = float(a.max()), float(b.max())
        if active.any():
            st.mean_a, st.mean_b = float(a[active].mean()), float(b[active].mean())
        high = lv >= HIGH_LEVEL
        st.high_s = float(high.sum()) / FS
        st.longest_high_s = _longest_run(high) / FS
    for t in project.tracks:
        ts = TrackStats(t.name, t.type, len(t.clips), len(t.effects), float(t.gain),
                        bool(t.muted), bool(t.solo))
        r = render.tracks.get(t.id)
        if r is not None and len(r.pulses):
            ts.peak_a, ts.peak_b = float(r.pulses[:, 0].max()), float(r.pulses[:, 1].max())
            ts.active_s = float(np.asarray(r.active).sum()) / FS
        st.tracks.append(ts)
    sources: dict[str, list] = defaultdict(lambda: [0, 0.0])
    effects: dict[str, int] = defaultdict(int)
    for c in clips:
        key = source_label(c.source)
        sources[key][0] += 1
        sources[key][1] += c.length_s
        for e in c.effects:
            effects[effect_label(e)] += 1
    for t in project.tracks:
        for e in t.effects:
            effects[effect_label(e)] += 1
    for e in getattr(project, "master_effects", []) or []:
        effects[effect_label(e)] += 1
    st.sources = {k: (v[0], v[1]) for k, v in sorted(sources.items(), key=lambda kv: -kv[1][1])}
    st.effects = dict(sorted(effects.items(), key=lambda kv: -kv[1]))
    return st


def envelope(values: np.ndarray, points: int = GRAPH_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """(t, max per bin) of a long signal, for drawing."""
    n = len(values)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    bins = max(1, min(points, n))
    edges = np.linspace(0, n, bins + 1).astype(int)
    peaks = np.maximum.reduceat(values, edges[:-1])
    t = (edges[:-1] + edges[1:]) / 2 / FS
    return t, peaks


# ── drawing ─────────────────────────────────────────────────────────────────
def write_report(path, project, render, safety_report=None, project_path: str | None = None,
                 progress=None, cancel=None) -> Path:
    """Write the PDF report to *path*; returns the path."""
    from PyQt6.QtCore import QMarginsF, QPointF, QRectF, Qt
    from PyQt6.QtGui import (QColor, QFont, QFontMetricsF, QPageLayout, QPageSize, QPainter,
                             QPainterPath, QPdfWriter, QPen)

    from ..core.media import Cancelled

    def step(name, frac):
        if cancel is not None and cancel():
            raise Cancelled()
        if progress is not None:
            progress(name, frac)

    path = Path(path)
    if path.suffix.lower() != ".pdf":
        path = path.with_suffix(".pdf")
    step("statistics", 0.05)
    st = project_stats(project, render)
    tmp = path.with_name(path.name + ".part")

    writer = QPdfWriter(str(tmp))
    writer.setResolution(150)
    writer.setTitle(f"StimStudio report — {st.name}")
    writer.setCreator(f"StimStudio {__version__}")
    writer.setPageLayout(QPageLayout(QPageSize(QPageSize.PageSizeId.A4),
                                     QPageLayout.Orientation.Portrait,
                                     QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter))
    painter = QPainter(writer)
    try:
        page = writer.pageLayout().paintRectPixels(writer.resolution())
        W, H = float(page.width()), float(page.height())
        INK, DIM, ACCENT = QColor("#202020"), QColor("#707070"), QColor("#1f8f7a")
        COL_A, COL_B, WARN = QColor("#d9534f"), QColor("#337ab7"), QColor("#e0a040")
        fonts = {"title": QFont("Segoe UI", 18, QFont.Weight.Bold),
                 "h": QFont("Segoe UI", 12, QFont.Weight.Bold),
                 "body": QFont("Segoe UI", 9), "small": QFont("Segoe UI", 7)}
        state = {"y": 0.0, "page": 1}

        def fm(kind):
            return QFontMetricsF(fonts[kind], writer)

        def footer():
            painter.setFont(fonts["small"])
            painter.setPen(DIM)
            painter.drawText(QRectF(0, H - fm("small").height(), W, fm("small").height()),
                             Qt.AlignmentFlag.AlignRight,
                             f"StimStudio {__version__} · page {state['page']}")

        def new_page():
            footer()
            writer.newPage()
            state["page"] += 1
            state["y"] = 0.0

        def need(h):
            if state["y"] + h > H - fm("small").height() * 2:
                new_page()

        def text(s, kind="body", color=INK, indent=0.0, gap=0.25):
            painter.setFont(fonts[kind])
            painter.setPen(color)
            rect = QRectF(indent, 0, W - indent, 10_000)
            br = painter.boundingRect(rect, int(Qt.TextFlag.TextWordWrap), s)
            need(br.height())
            painter.drawText(QRectF(indent, state["y"], W - indent, br.height()),
                             int(Qt.TextFlag.TextWordWrap), s)
            state["y"] += br.height() + fm(kind).height() * gap

        def heading(s):
            need(fm("h").height() * 3)
            state["y"] += fm("h").height() * 0.6
            text(s, "h", ACCENT, gap=0.3)

        def table(headers, rows, widths):
            """*headers* None: no header row."""
            painter.setFont(fonts["body"])
            lh = fm("body").height() * 1.35
            total = sum(widths)
            xs = np.cumsum([0] + [w / total * W for w in widths])

            def row(cells, bold=False, shade=False):
                need(lh)
                if shade:
                    painter.fillRect(QRectF(0, state["y"], W, lh), QColor("#f2f2f2"))
                f = QFont(fonts["body"])
                f.setBold(bold)
                painter.setFont(f)
                painter.setPen(INK)
                for i, c in enumerate(cells):
                    r = QRectF(xs[i] + 4, state["y"], xs[i + 1] - xs[i] - 8, lh)
                    el = QFontMetricsF(f, writer).elidedText(str(c), Qt.TextElideMode.ElideRight,
                                                             r.width())
                    painter.drawText(r, int(Qt.AlignmentFlag.AlignVCenter), el)
                state["y"] += lh

            if headers:
                row(headers, bold=True, shade=True)
            for k, cells in enumerate(rows):
                row(cells, shade=(k % 2 == 1) == bool(headers))
            state["y"] += lh * 0.4

        def graph(height):
            need(height + fm("small").height() * 2)
            top = state["y"]
            rect = QRectF(0, top, W, height)
            painter.setPen(QPen(QColor("#c8c8c8"), 1))
            painter.drawRect(rect)
            dur = max(st.duration_s, 1e-6)
            if safety_report is not None:
                for issue in safety_report.issues:
                    x0 = rect.left() + issue.t0 / dur * W
                    x1 = rect.left() + max(issue.t1, issue.t0 + dur / 400) / dur * W
                    c = QColor(WARN)
                    c.setAlpha(60)
                    painter.fillRect(QRectF(x0, rect.top(), x1 - x0, height), c)
            for col, color in ((0, COL_A), (1, COL_B)):
                t, v = envelope(np.asarray(render.master[:, col], np.float32))
                if not len(t):
                    continue
                p = QPainterPath(QPointF(rect.left(), rect.bottom()))
                for ti, vi in zip(t, v):
                    p.lineTo(QPointF(rect.left() + ti / dur * W, rect.bottom() - vi * height))
                p.lineTo(QPointF(rect.right(), rect.bottom()))
                fill = QColor(color)
                fill.setAlpha(70)
                painter.fillPath(p, fill)
                painter.setPen(QPen(color, 1.2))
                painter.drawPath(p)
            painter.setFont(fonts["small"])
            for m in project.markers:
                x = rect.left() + m.t_s / dur * W
                painter.setPen(QPen(QColor(m.color or "#888888"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.setPen(DIM)
                painter.drawText(QPointF(x + 3, rect.top() + fm("small").height()), m.name or "")
            painter.setPen(DIM)
            for k in range(6):
                x = rect.left() + k / 5 * W
                label = _fmt_time(dur * k / 5)
                w = fm("small").horizontalAdvance(label)
                painter.drawText(QPointF(min(max(x - w / 2, 0), W - w),
                                         rect.bottom() + fm("small").height()), label)
            state["y"] = rect.bottom() + fm("small").height() * 1.8

        # ── page 1: summary ──
        step("summary", 0.15)
        text("StimStudio project report", "title", ACCENT, gap=0.1)
        text(st.name, "h", INK, gap=0.1)
        where = project_path or "(not saved)"
        text(f"{where}\nCreated {_dt.datetime.now():%Y-%m-%d %H:%M} with StimStudio {__version__}",
             "small", DIM, gap=0.8)
        rows = [("Duration", _fmt_time(st.duration_s)),
                ("Time with output", _fmt_time(st.active_s)),
                ("Tempo", f"{st.bpm:g} BPM"),
                ("Tracks / clips / markers", f"{st.n_tracks} / {st.n_clips} / {st.n_markers}"),
                ("Peak level A / B", f"{st.peak_a * 100:.0f} % / {st.peak_b * 100:.0f} %"),
                ("Average level A / B (while active)",
                 f"{st.mean_a * 100:.0f} % / {st.mean_b * 100:.0f} %"),
                (f"Time at {HIGH_LEVEL * 100:.0f} % or more", _fmt_time(st.high_s)),
                ("Longest stretch at that level", _fmt_time(st.longest_high_s))]
        if safety_report is not None:
            rows.append(("Safety check", f"{len(safety_report.issues)} issue(s)"
                         if safety_report.issues else "no issues"))
        table(None, rows, [1.2, 1.0])
        heading("Output level over time")
        text("Red: channel A, blue: channel B (peak per slice). Shaded: places the safety "
             "check flagged. Dashed: markers.", "small", DIM)
        graph(H * 0.22)

        # ── tracks ──
        step("tracks", 0.35)
        heading("Tracks")
        table(["Track", "Type", "Clips", "Effects", "Gain", "State", "Peak A / B", "Active"],
              [(t.name, t.type, t.clips, t.effects, f"{t.gain:.2f}",
                "muted" if t.muted else ("solo" if t.solo else ""),
                f"{t.peak_a * 100:.0f} / {t.peak_b * 100:.0f} %", _fmt_time(t.active_s))
               for t in st.tracks], [2.6, 1.0, 0.7, 0.8, 0.7, 0.8, 1.3, 0.9])
        if st.sources:
            heading("Content")
            table(["Generator / source", "Clips", "Total length"],
                  [(k, n, _fmt_time(s)) for k, (n, s) in st.sources.items()], [3, 1, 1.2])
        if st.effects:
            heading("Effects in use")
            table(["Effect", "Times used"], list(st.effects.items()), [3, 1])

        # ── safety ──
        step("safety", 0.55)
        if safety_report is not None:
            heading("Safety check")
            if safety_report.issues:
                table(["Time", "Severity", "Issue", "Details"],
                      [(f"{_fmt_time(i.t0)}–{_fmt_time(i.t1)}", i.severity, i.label, i.message)
                       for i in safety_report.issues], [1.2, 0.8, 1.4, 4.0])
            else:
                text("The safety check found nothing to flag.")

        # ── markers ──
        if project.markers:
            heading("Markers")
            table(["Time", "Name"], [(_fmt_time(m.t_s), m.name or "") for m in
                                     sorted(project.markers, key=lambda m: m.t_s)], [1, 5])

        # ── clips per track ──
        step("clips", 0.75)
        heading("Clips")
        for t in project.tracks:
            if not t.clips:
                continue
            text(f"{t.name} ({t.type})", "body", ACCENT, gap=0.1)
            table(["Start", "Length", "Name", "Source", "Gain", ""],
                  [(_fmt_time(c.start_s), _fmt_time(c.length_s), c.name or "",
                    source_label(c.source), f"{c.gain:.2f}",
                    "muted" if c.muted else "")
                   for c in sorted(t.clips, key=lambda c: c.start_s)],
                  [0.9, 0.9, 2.4, 1.6, 0.6, 0.7])
        footer()
    finally:
        painter.end()
    step("saving", 0.95)
    tmp.replace(path)
    return path
