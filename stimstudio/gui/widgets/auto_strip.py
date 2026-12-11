"""A small automation envelope editor shown inside an effect card.

Clip and master effects have no lane in the song editor, so an automated
parameter of theirs is drawn here: a strip over a time window (the clip's
source span, or the song editor's visible range for the master).

* click on empty space — add a point (and keep dragging it);
* drag a point — move it (snapped; hold Alt for free movement);
* right-click a point — delete it; right-click empty space — curve menu.

A gesture edits a local copy; the release emits ``committed`` with the new
point list, which the effect chain turns into one undoable command.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QBrush, QColor, QPainterPath, QPen
from PyQt6.QtWidgets import QFrame, QGraphicsScene, QMenu, QSizePolicy

from ...core.automation import evaluate
from ...core.model import Envelope
from .. import theme
from ..gl import GLGraphicsView
from ..metrics import paint_font

STRIP_H = 64
PAD = 5          # vertical padding
HPAD = 6         # horizontal padding: points at the window's ends stay whole
HIT_PX = 6
SAMPLE_PX = 3
INTERPS = (("linear", "Linear"), ("smooth", "Smooth"), ("hold", "Hold (steps)"))


class AutomationStrip(GLGraphicsView):
    committed = pyqtSignal(list)      # new points [(t, v), ...]
    interpChanged = pyqtSignal(str)

    def __init__(self, color: str = "#c586c0", parent=None):
        super().__init__(QGraphicsScene(), parent)
        self.color = QColor(color)
        self.points: list[tuple[float, float]] = []
        self.interp = "linear"
        self.window = (0.0, 1.0)
        #: time → displayed time on the timeline (clips: source → timeline)
        self.to_timeline = lambda t: t
        #: snap(t) on the timeline; None = pulse grid only
        self.snap = None
        #: 0..1 → parameter text for the drag readout
        self.value_text = lambda v: f"{v:.2f}"
        self.playhead: float | None = None
        self._drag: int | None = None
        self._moved = False
        self._readout = ""
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(STRIP_H)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setToolTip("Click: add a point · drag: move (Alt: no snap) · "
                        "right-click a point: delete · right-click empty space: curve")

    # ── data ────────────────────────────────────────────────────────────────
    @property
    def dragging(self) -> bool:
        return self._drag is not None

    def set_envelope(self, points, interp: str) -> None:
        if self.dragging:
            return
        self.points = sorted((float(t), float(v)) for t, v in points)
        self.interp = interp
        self.viewport().update()

    def set_window(self, t0: float, t1: float) -> None:
        if t1 <= t0:
            t1 = t0 + 1.0
        if (t0, t1) != self.window:
            self.window = (t0, t1)
            self.viewport().update()

    def set_playhead(self, t: float | None) -> None:
        if t != self.playhead:
            self.playhead = t
            self.viewport().update()

    # ── geometry ────────────────────────────────────────────────────────────
    def resizeEvent(self, event):
        super().resizeEvent(event)
        vp = self.viewport().rect()
        self.setSceneRect(QRectF(0, 0, vp.width(), vp.height()))

    def _w(self) -> float:
        return max(1.0, float(self.viewport().width()))

    def _h(self) -> float:
        return float(self.viewport().height())

    def _x(self, t: float) -> float:
        t0, t1 = self.window
        return HPAD + (t - t0) / (t1 - t0) * max(1.0, self._w() - 2 * HPAD)

    def _t(self, x: float) -> float:
        t0, t1 = self.window
        return t0 + (x - HPAD) / max(1.0, self._w() - 2 * HPAD) * (t1 - t0)

    def _y(self, v: float) -> float:
        return PAD + (self._h() - 2 * PAD) * (1.0 - v)

    def _v(self, y: float) -> float:
        return float(np.clip(1.0 - (y - PAD) / max(1.0, self._h() - 2 * PAD), 0.0, 1.0))

    # ── painting ────────────────────────────────────────────────────────────
    def drawBackground(self, painter, rect):
        w, h = self._w(), self._h()
        painter.fillRect(QRectF(0, 0, w, h), QColor(theme.BG))
        painter.setPen(QPen(QColor(theme.GRID), 1))
        for v in (0.25, 0.5, 0.75):
            painter.drawLine(QPointF(0, self._y(v)), QPointF(w, self._y(v)))
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.drawRect(QRectF(0.5, 0.5, w - 1, h - 1))
        if not self.points:
            return
        t0, t1 = self.window
        n = max(2, int(w / SAMPLE_PX) + 2)
        times = np.linspace(self._t(0.0), self._t(w), n)
        inside = [t for t, _ in self.points if t0 < t < t1]
        if inside:
            times = np.unique(np.concatenate([times, inside, np.nextafter(inside, -np.inf)]))
        vals = evaluate(Envelope(self.points, interp=self.interp), times)
        path = QPainterPath()
        path.moveTo(self._x(times[0]), self._y(vals[0]))
        for t, v in zip(times[1:], vals[1:]):
            path.lineTo(self._x(t), self._y(v))
        painter.setPen(QPen(self.color, 1.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.setBrush(QBrush(self.color))
        for i, (t, v) in enumerate(self.points):
            if t0 - 1e-9 <= t <= t1 + 1e-9:
                r = 4.5 if i == self._drag else 3.5
                painter.drawRect(QRectF(self._x(t) - r, self._y(v) - r, 2 * r, 2 * r))

    def drawForeground(self, painter, rect):
        if self.playhead is not None:
            t0, t1 = self.window
            if t0 <= self.playhead <= t1:
                x = self._x(self.playhead)
                painter.setPen(QPen(QColor(theme.DANGER), 1))
                painter.drawLine(QPointF(x, 0), QPointF(x, self._h()))
        if self._readout:
            painter.setFont(paint_font(10))
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(QRectF(4, 2, self._w() - 8, 14),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                             self._readout)

    # ── editing ─────────────────────────────────────────────────────────────
    def _hit(self, pos: QPointF) -> int | None:
        for i, (t, v) in enumerate(self.points):
            if abs(self._x(t) - pos.x()) <= HIT_PX and abs(self._y(v) - pos.y()) <= HIT_PX:
                return i
        return None

    def _time(self, x: float, modifiers) -> float:
        t = max(0.0, self._t(x))
        if modifiers & Qt.KeyboardModifier.AltModifier:
            return t
        if self.snap is not None:
            shift = self.to_timeline(t) - t
            return max(0.0, self.snap(t + shift) - shift)
        return round(t * 40) / 40

    def _status(self, i: int) -> None:
        t, v = self.points[i]
        self._readout = f"{self.to_timeline(t):.3f} s · {self.value_text(v)}"

    def mouseMoveEvent(self, event):
        pos = event.position()
        i = self._drag
        if i is None:
            self.viewport().setCursor(Qt.CursorShape.SizeAllCursor if self._hit(pos) is not None
                                      else Qt.CursorShape.CrossCursor)
            return
        t = self._time(pos.x(), event.modifiers())
        lo = self.points[i - 1][0] if i > 0 else 0.0
        hi = self.points[i + 1][0] if i + 1 < len(self.points) else float("inf")
        self.points[i] = (min(max(t, lo), hi), self._v(pos.y()))
        self._moved = True
        self._status(i)
        self.viewport().update()

    def mousePressEvent(self, event):
        pos = event.position()
        hit = self._hit(pos)
        if event.button() == Qt.MouseButton.RightButton:
            if hit is not None:
                del self.points[hit]
                self.viewport().update()
                self.committed.emit(list(self.points))
            else:
                self._curve_menu(event.globalPosition().toPoint())
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if hit is None:
            point = (self._time(pos.x(), event.modifiers()), self._v(pos.y()))
            self.points.append(point)
            self.points.sort()
            hit = self.points.index(point)
            self._moved = True
        else:
            self._moved = False
        self._drag = hit
        self._status(hit)
        self.viewport().update()

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            return
        self._drag = None
        self._readout = ""
        if self._moved:
            self.committed.emit(list(self.points))
        self.viewport().update()

    def mouseDoubleClickEvent(self, event):
        self.mousePressEvent(event)

    def wheelEvent(self, event):
        event.ignore()           # let the effect list scroll

    def _curve_menu(self, global_pos) -> None:
        menu = QMenu(self)
        group = QActionGroup(menu)
        for key, label in INTERPS:
            a = QAction(label, menu, checkable=True)
            a.setChecked(key == self.interp)
            a.triggered.connect(lambda _c=False, k=key: self.interpChanged.emit(k))
            group.addAction(a)
            menu.addAction(a)
        menu.addSeparator()
        flat = QAction("Flatten (keep the first value)", menu)
        flat.setEnabled(len(self.points) > 1)
        flat.triggered.connect(lambda: self.committed.emit(self.points[:1]))
        menu.addAction(flat)
        menu.exec(global_pos)
