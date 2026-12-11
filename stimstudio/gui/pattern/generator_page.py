"""Generator clip page: rendered preview plus stage navigation for Howl activities.

Many activities run through internal stages. The page marks the stage
boundaries inside the clip and can snap the clip to one stage (trim + length),
step to the previous / next stage, and freeze the activity's state at the clip
into manual-mode parameters. With "Edit stage lengths" on (inspector) a slider
strip under the graph holds a handle per stage border: dragging one changes the
lengths of the two stages around it (Shift: the later stages move along).
"""

from __future__ import annotations

import json

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ...core.model import GeneratorSource
from ...core.pulse import FS
from ...core.render import manual_params_at
from ...core.stages import border_limits, is_stage_edited, move_border, stage_plan
from .. import theme
from ..widgets.master_preview import TimeAxisItem
from .curves import Y_TICKS, lane_pen

#: How far into an activity stages are searched (s).
STAGE_HORIZON = 600.0


def _btn(text, tip, slot) -> QPushButton:
    b = QPushButton(text)
    b.setObjectName("secondary")
    b.setToolTip(tip)
    b.clicked.connect(slot)
    return b


class GeneratorPage(QWidget):
    #: (attribute changes, undo text) to apply to the clip
    editRequested = pyqtSignal(dict, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.clip = None
        self.stages: list[tuple[float, float]] = []
        self.snapshot: dict = {}
        self._stage_key = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)
        bar = QHBoxLayout()
        self.stage_lbl = QLabel()
        self.prev_btn = _btn("◀ Stage", "Snap the clip to the previous stage", lambda: self._step(-1))
        self.next_btn = _btn("Stage ▶", "Snap the clip to the next stage", lambda: self._step(+1))
        self.fit_btn = _btn("Fit stage", "Snap the clip to the stage it starts in",
                            lambda: self._step(0))
        self.full_btn = _btn("From start", "Remove the trim: play the activity from its start",
                             self._from_start)
        for w in (self.stage_lbl, self.prev_btn, self.fit_btn, self.next_btn, self.full_btn):
            bar.addWidget(w)
        bar.addSpacing(16)
        self.manual_lbl = QLabel()
        self.manual_lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.manual_btn = _btn("Freeze as manual",
                               "Switch the activity to manual mode with its parameters at "
                               "the middle of the clip", self._freeze_manual)
        bar.addWidget(self.manual_lbl, 1)
        bar.addWidget(self.manual_btn)
        lay.addLayout(bar)

        self.plot_widget = pg.GraphicsLayoutWidget()
        lay.addWidget(self.plot_widget, 1)
        self.plots, self.curves = [], []
        for row, (label, cols) in enumerate((("Amp", (0, 1)), ("Freq", (2, 3)))):
            p = self.plot_widget.addPlot(row=row, col=0,
                                         axisItems={"bottom": TimeAxisItem(orientation="bottom")})
            p.setYRange(0, 1.02, padding=0)
            p.setMouseEnabled(x=False, y=False)
            p.setMenuEnabled(False)
            p.hideButtons()
            p.showGrid(x=True, y=True, alpha=0.12)
            p.setLabel("left", label, color=theme.TEXT_DIM, size="8pt")
            p.getAxis("left").setWidth(44)
            p.getAxis("left").setTicks([Y_TICKS])
            p.setDownsampling(auto=True, mode="peak")
            p.setClipToView(True)
            if row:
                p.setXLink(self.plots[0])
            for col in cols:
                self.curves.append(p.plot(pen=lane_pen(col, width=1.2)))
            self.plots.append(p)
        self._markers: list[tuple[pg.PlotItem, pg.InfiniteLine]] = []
        #: marker lines per stage border index (moved along while a handle is dragged)
        self._marker_at: dict[int, list[pg.InfiniteLine]] = {}

        # stage-length sliders: one handle per stage border (inspector: Edit stage lengths)
        self.strip = self.plot_widget.addPlot(row=2, col=0)
        self.strip.setXLink(self.plots[0])
        self.strip.setYRange(0, 1, padding=0)
        self.strip.setMouseEnabled(x=False, y=False)
        self.strip.setMenuEnabled(False)
        self.strip.hideButtons()
        self.strip.hideAxis("bottom")
        self.strip.setLabel("left", "Stages", color=theme.TEXT_DIM, size="8pt")
        self.strip.getAxis("left").setWidth(44)
        self.strip.getAxis("left").setTicks([[]])
        self.strip.getViewBox().setBackgroundColor(pg.mkColor(theme.ACCENT).darker(400))
        self._strip_h = 34
        self.plan: list[tuple[float, object]] = []
        self._handles: list[tuple[int, pg.InfiniteLine]] = []
        self._drag_guard = False
        self._show_strip(False)

    # ── data ────────────────────────────────────────────────────────────────
    def show_clip(self, clip, rendered: np.ndarray) -> None:
        self.clip = clip
        t = clip.trim_s + np.arange(len(rendered)) / FS / clip.stretch
        for col, curve in enumerate(self.curves):
            curve.setData(t, rendered[:, col], skipFiniteCheck=True)
        self.plots[0].setXRange(clip.trim_s, clip.trim_s + max(clip.source_len_s, 0.1),
                                padding=0.0)
        self._update_stages()

    def _update_stages(self) -> None:
        clip = self.clip
        src = clip.source
        is_gen = isinstance(src, GeneratorSource)
        key = (src.type_id, json.dumps(src.params, sort_keys=True, default=str), src.seed) \
            if is_gen else None
        if key != self._stage_key:
            self._stage_key = key
            try:
                self.plan = stage_plan(src.type_id, src.params, src.seed,
                                       STAGE_HORIZON) if is_gen else []
            except Exception:  # noqa: BLE001 — a broken generator must not kill the panel
                self.plan = []
            starts = [t for t, _k in self.plan]
            edges = [*starts, STAGE_HORIZON]
            self.stages = ([(a, b) for a, b in zip(edges, edges[1:]) if b > a]
                           if len(starts) > 1 else [])
        for plot, line in self._markers:
            plot.removeItem(line)
        self._markers = []
        self._marker_at = {}
        lo, hi = clip.trim_s, clip.trim_s + clip.source_len_s
        pen = pg.mkPen(theme.ACCENT, width=1.5, style=Qt.PenStyle.DashLine)
        for index, (a, _b) in enumerate(self.stages[1:], start=1):
            if lo < a < hi:
                for p in self.plots:
                    m = pg.InfiniteLine(pos=a, angle=90, movable=False, pen=pen)
                    p.addItem(m, ignoreBounds=True)
                    self._markers.append((p, m))
                    self._marker_at.setdefault(index, []).append(m)
        self._update_handles(is_gen and is_stage_edited(src.params)
                             and not src.params.get("manual"), lo, hi)

        has_stages = bool(self.stages)
        for w in (self.prev_btn, self.next_btn, self.fit_btn):
            w.setVisible(has_stages)
        self.full_btn.setVisible(is_gen and clip.trim_s > 0)
        if has_stages:
            idx = self._stage_index(lo)
            self.stage_lbl.setText(f"Stage {idx + 1} / {len(self.stages)}"
                                   f"{'+' if self.stages[-1][1] >= STAGE_HORIZON else ''}")
        else:
            self.stage_lbl.setText("No stages" if is_gen else "Pulse data")

        self.snapshot = {}
        if is_gen:
            try:
                self.snapshot = manual_params_at(src.type_id, src.params, src.seed,
                                                 lo + clip.length_s / 2)
            except Exception:  # noqa: BLE001
                self.snapshot = {}
        can_freeze = bool(self.snapshot.get("manual")) and not src.params.get("manual")
        self.manual_btn.setVisible(can_freeze)
        self.manual_lbl.setText(", ".join(f"{k}={_fmt(v)}" for k, v in self.snapshot.items()
                                          if k != "manual") if can_freeze else "")

    # ── stage-length sliders ────────────────────────────────────────────────
    def _show_strip(self, on: bool) -> None:
        self.strip.setVisible(on)
        h = self._strip_h if on else 0
        self.strip.setMinimumHeight(h)
        self.strip.setMaximumHeight(h)

    def _update_handles(self, edited: bool, lo: float, hi: float) -> None:
        for _i, line in self._handles:
            self.strip.removeItem(line)
        self._handles = []
        self._show_strip(edited)
        if not edited:
            return
        pen = pg.mkPen(theme.ACCENT, width=2)
        hover = pg.mkPen(theme.TEXT, width=3)
        for index, (a, _b) in enumerate(self.stages[1:], start=1):
            if not lo < a < hi:
                continue
            line = pg.InfiniteLine(pos=a, angle=90, movable=True, pen=pen, hoverPen=hover)
            line.addMarker("<|>", position=0.5, size=14)
            line.setToolTip(f"Border before stage {index + 1}: drag to change the stage "
                            "lengths; Shift: move the later stages too")
            line.setCursor(Qt.CursorShape.SizeHorCursor)
            line.sigDragged.connect(lambda ln, i=index: self._handle_dragged(i, ln))
            line.sigPositionChangeFinished.connect(lambda ln, i=index: self._handle_released(i, ln))
            self.strip.addItem(line, ignoreBounds=True)
            self._handles.append((index, line))

    @staticmethod
    def _ripple() -> bool:
        return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)

    def _handle_dragged(self, index: int, line: pg.InfiniteLine) -> None:
        if self._drag_guard or self.clip is None:
            return
        params = self.clip.source.params
        ripple = self._ripple()
        lo, hi = border_limits(params, self.plan, index, ripple)
        t = round(min(max(line.value(), lo), hi) * FS) / FS
        if t != line.value():
            self._drag_guard = True
            line.setValue(t)
            self._drag_guard = False
        old = self.stages[index][0]
        delta = t - old
        for i, lines in self._marker_at.items():
            if i == index or (ripple and i > index):
                for m in lines:
                    m.setValue(self.stages[i][0] + delta)
            elif i > index:
                for m in lines:
                    m.setValue(self.stages[i][0])
        before = t - self.stages[index - 1][0]
        text = f"Stage {index}: {before:.2f} s"
        if not ripple and index < len(self.stages):
            after = self.stages[index][1] - t
            text += f"  ·  stage {index + 1}: {after:.2f} s"
        self.stage_lbl.setText(text)

    def _handle_released(self, index: int, line: pg.InfiniteLine) -> None:
        clip = self.clip
        if clip is None or not isinstance(clip.source, GeneratorSource):
            return
        if abs(line.value() - self.stages[index][0]) < 0.5 / FS:
            return
        src = clip.source.clone()
        src.params = move_border(src.params, self.plan, index, line.value(), self._ripple())
        self.editRequested.emit({"source": src}, "Move stage border")

    def _stage_index(self, t: float) -> int:
        for i, (a, b) in enumerate(self.stages):
            if a - 1e-6 <= t < b - 1e-6:
                return i
        return len(self.stages) - 1

    # ── actions ─────────────────────────────────────────────────────────────
    def _step(self, delta: int) -> None:
        if not self.stages or self.clip is None:
            return
        idx = max(0, min(len(self.stages) - 1, self._stage_index(self.clip.trim_s) + delta))
        a, b = self.stages[idx]
        span = (b - a) * self.clip.stretch          # timeline length of the stage
        self.editRequested.emit({"trim_s": a, "length_s": span,
                                 "fade_in_s": min(self.clip.fade_in_s, span),
                                 "fade_out_s": min(self.clip.fade_out_s, span)},
                                f"Clip to stage {idx + 1}")

    def _from_start(self) -> None:
        if self.clip is not None:
            self.editRequested.emit({"trim_s": 0.0}, "Clip from activity start")

    def _freeze_manual(self) -> None:
        clip = self.clip
        if clip is None or not self.snapshot.get("manual"):
            return
        src = clip.source.clone()
        src.params = {**src.params, **self.snapshot, "manual": True}
        self.editRequested.emit({"source": src}, "Freeze activity as manual")


def _fmt(v) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)
