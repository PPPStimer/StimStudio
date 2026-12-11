"""Variations window: several mutated copies of a clip to pick from.

Edit → Variations of clip… (or the clip's right-click menu). The original is
shown first, then the variations, each with what changed. **Use** puts a
variation in place of the clip (one undo step), **Add** puts it on the same
track right after the clip, **Evolve** makes it the base of the next round.
**Shuffle** draws new variations; **Strength** is how far parameters move.
The window is not modal, so PANIC stays within reach of the mouse.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                             QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget)

from ..core.pulse import FS
from ..core.variations import can_vary, describe_changes, make_variations, preview
from . import metrics, theme

COLS = 3


class _Cell(QFrame):
    def __init__(self, title: str, data: np.ndarray, tri: bool, text: str, buttons=()):
        super().__init__()
        self.setObjectName("fxCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(3)
        head = QLabel(title)
        head.setStyleSheet("font-weight: bold;")
        lay.addWidget(head)
        plot = pg.PlotWidget()
        plot.setBackground(theme.BG)
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.setYRange(0, 1, padding=0.02)
        plot.getAxis("left").setWidth(26)
        plot.setMinimumHeight(110)
        t = np.arange(len(data)) / FS
        cols = ((0, theme.LANE_COLORS[0]),) if tri else ((0, theme.LANE_COLORS[0]),
                                                         (1, theme.LANE_COLORS[1]))
        for col, color in cols:
            if len(data):
                plot.plot(t, data[:, col], pen=pg.mkPen(color, width=1.2))
        lay.addWidget(plot, 1)
        info = QLabel(text)
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(info)
        if buttons:
            row = QHBoxLayout()
            for b in buttons:
                row.addWidget(b)
            lay.addLayout(row)
        self.plot = plot


class VariationsDialog(QDialog):
    def __init__(self, main_window, clip_id: str):
        super().__init__(main_window)
        self.main_window = main_window
        self.doc = main_window.doc
        self.clip_id = clip_id
        found = self.doc.project.find_clip(clip_id)
        if found is None or not can_vary(found[1]):
            raise ValueError("choose one generator or pattern clip")
        self.track_id = found[0].id
        self.domain = self.doc.track_domain(found[0])
        self.base = found[1].clone()
        self.variations = []
        self.round = 0
        self._evolved = False
        self.setWindowTitle(f"Variations — {self.base.name or 'clip'}")

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("Strength"))
        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(5, 60)
        self.strength.setValue(20)
        self.strength.setToolTip("How far each parameter may move, in % of its range")
        self.strength_lbl = QLabel()
        self.strength.valueChanged.connect(
            lambda v: self.strength_lbl.setText(f"{v} %"))
        self.strength_lbl.setText(f"{self.strength.value()} %")
        top.addWidget(self.strength, 1)
        top.addWidget(self.strength_lbl)
        top.addWidget(QLabel("Count"))
        self.count = QSpinBox()
        self.count.setRange(2, 9)
        self.count.setValue(5)
        top.addWidget(self.count)
        self.keep_level = QCheckBox("Not louder than the original")
        self.keep_level.setChecked(True)
        self.keep_level.setToolTip("A variation that would peak higher gets a lower clip gain")
        top.addWidget(self.keep_level)
        shuffle = QPushButton("Shuffle")
        shuffle.setDefault(True)
        shuffle.clicked.connect(self.shuffle)
        top.addWidget(shuffle)
        lay.addLayout(top)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {theme.TEXT_DIM};")
        lay.addWidget(self.note)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(6)
        lay.addWidget(self.grid_host, 1)
        close = QPushButton("Close")
        close.setObjectName("secondary")
        close.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        metrics.fit_to_screen(self, 980, 700)
        self.shuffle()

    @property
    def bpm(self) -> float:
        return self.doc.project.bpm

    def shuffle(self) -> None:
        self.round += 1
        self.variations = make_variations(
            self.base, self.count.value(), self.strength.value() / 100.0,
            seed=None, keep_level=self.keep_level.isChecked(), bpm=self.bpm,
            domain=self.domain)
        self._fill()

    def _fill(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        tri = self.domain == "triphase"
        long = self.base.length_s > 60
        self.note.setText("Previews show the first 60 s." if long else "")
        cells = [_Cell("Original (base)", preview(self.base, self.bpm, self.domain), tri,
                       "the variation you evolved from" if self._evolved
                       else "the clip as it is")]
        for i, var in enumerate(self.variations, start=1):
            use = QPushButton("Use")
            use.setToolTip("Put this variation in place of the clip")
            use.clicked.connect(lambda _c=False, v=var: self.use(v))
            add = QPushButton("Add")
            add.setObjectName("secondary")
            add.setToolTip("Add it as a new clip right after the clip")
            add.clicked.connect(lambda _c=False, v=var: self.add(v))
            evolve = QPushButton("Evolve")
            evolve.setObjectName("secondary")
            evolve.setToolTip("Make this the base and draw new variations from it")
            evolve.clicked.connect(lambda _c=False, v=var: self.evolve(v))
            cells.append(_Cell(f"Variation {i}", preview(var, self.bpm, self.domain), tri,
                               describe_changes(self.base, var), (use, add, evolve)))
        for k, cell in enumerate(cells):
            self.grid.addWidget(cell, k // COLS, k % COLS)
        self.cells = cells

    def evolve(self, var) -> None:
        self.base = var.clone()
        self._evolved = True
        self.shuffle()

    def _target(self):
        return self.doc.project.find_clip(self.clip_id)

    def use(self, var) -> None:
        found = self._target()
        if found is None:
            return
        self.doc.set_clip_attrs(self.clip_id, text="Use variation",
                                source=var.source.clone(), gain=var.gain)
        self.main_window.statusBar().showMessage("Variation applied (Ctrl+Z undoes it)", 4000)

    def add(self, var):
        found = self._target()
        if found is None:
            return None
        track, clip = found
        new = var.clone(fresh_id=True)
        new.start_s = clip.end_s
        new.group = ""
        new.name = f"{clip.name or 'clip'} (variation)"
        self.doc.add_clip(track.id, new)
        self.main_window.editor.select_clips([new.id])
        return new
