"""Effect chain editor for a clip, a track or the master bus.

Each effect is a card: on/off, channel A/B switches, move up/down, remove, its
parameters, and automation toggles for automatable parameters. On a track an
automated parameter gets its own lane under the track in the song editor; on a
clip or the master it gets an envelope strip inside the card (clip curves run
in the clip's source time, the master's in timeline time).
Every edit replaces the target's effect list through one undoable command;
consecutive edits of the same parameter merge into one undo step.
"""

from __future__ import annotations

import copy

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel, QMenu, QScrollArea,
                             QToolButton, QVBoxLayout, QWidget)

from ...effects import get_effect, list_effects
from .. import theme
from .auto_strip import AutomationStrip
from .param_form import ParamForm

CATEGORY_TITLES = (("amplitude", "Amplitude"), ("frequency", "Frequency"),
                   ("channels", "Channels"), ("time", "Time / rhythm"), ("safety", "Safety"))


def _tool(text, tip, checkable=False, name="") -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if name:
        b.setObjectName(name)
    return b


class EffectCard(QFrame):
    def __init__(self, chain: "FxChainEditor", index: int, eff: dict):
        super().__init__()
        self.chain = chain
        self.index = index
        self.type_id = eff.get("type")
        self.setObjectName("fxCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        lay.setSpacing(3)

        head = QHBoxLayout()
        head.setSpacing(3)
        try:
            self.definition = get_effect(self.type_id)
            title = self.definition.label
        except KeyError:
            self.definition = None
            title = f"{self.type_id} (unknown)"
        self.enabled = QCheckBox(title)
        self.enabled.setToolTip("Enable / bypass this effect")
        self.enabled.toggled.connect(lambda on: chain.edit(index, lambda e: e.__setitem__(
            "enabled", on), "Bypass effect" if not on else "Enable effect"))
        head.addWidget(self.enabled, 1)
        self.ch_a = _tool("A", "Apply to channel A", True, "chan")
        self.ch_b = _tool("B", "Apply to channel B", True, "chan")
        for btn in (self.ch_a, self.ch_b):
            btn.toggled.connect(lambda _on: self._channels_changed())
            head.addWidget(btn)
        up = _tool("▲", "Move up")
        down = _tool("▼", "Move down")
        rm = _tool("✕", "Remove effect")
        up.clicked.connect(lambda: chain.move(index, -1))
        down.clicked.connect(lambda: chain.move(index, +1))
        rm.clicked.connect(lambda: chain.remove(index))
        for b in (up, down, rm):
            head.addWidget(b)
        lay.addLayout(head)

        self.form = ParamForm()
        self.form.paramChanged.connect(self._param_changed)
        lay.addWidget(self.form)
        self.auto_buttons: dict[str, QToolButton] = {}
        if self.definition is not None and self.definition.automatable and chain.allow_automation:
            row = QHBoxLayout()
            row.setSpacing(3)
            lbl = QLabel("Automate:")
            lbl.setStyleSheet(f"color: {theme.TEXT_DIM};")
            row.addWidget(lbl)
            tip = {"track": "Draw this parameter over time in a lane under the track",
                   "clip": "Draw this parameter over the clip in a strip below "
                           "(the curve moves with the clip)",
                   "master": "Draw this parameter over the timeline in a strip below "
                             "(it follows the song editor's view)"}[chain.kind]
            for key in self.definition.automatable:
                b = _tool(self.definition.spec(key).label, tip, True, "auto")
                b.toggled.connect(lambda on, k=key: chain.set_automation(index, k, on))
                row.addWidget(b)
                self.auto_buttons[key] = b
            row.addStretch(1)
            lay.addLayout(row)
        self.strips: dict[str, AutomationStrip] = {}
        self.strip_box = QVBoxLayout()
        self.strip_box.setSpacing(3)
        lay.addLayout(self.strip_box)
        self.sync(eff)

    def _sync_strips(self, automation: dict) -> None:
        """Clip / master cards: one envelope strip per automated parameter."""
        if self.chain.kind == "track" or self.definition is None:
            return
        keys = [k for k in self.definition.automatable if k in automation]
        for key in [k for k in self.strips if k not in keys]:
            strip = self.strips.pop(key)
            for w in (strip.label, strip):
                self.strip_box.removeWidget(w)
                w.deleteLater()
        for key in keys:
            strip = self.strips.get(key)
            if strip is None:
                spec = self.definition.spec(key)
                strip = AutomationStrip()
                strip.label = QLabel(f"{spec.label} over "
                                     + ("the clip" if self.chain.kind == "clip" else "time"))
                strip.label.setStyleSheet(f"color: {theme.TEXT_DIM};")
                strip.value_text = lambda v, k=key: self._value_text(k, v)
                strip.committed.connect(lambda pts, k=key: self.chain.set_auto_points(
                    self.index, k, pts))
                strip.interpChanged.connect(lambda it, k=key: self.chain.set_auto_interp(
                    self.index, k, it))
                self.strip_box.addWidget(strip.label)
                self.strip_box.addWidget(strip)
                self.strips[key] = strip
            env = automation[key]
            strip.set_envelope(env.get("points", []), env.get("interp", "linear"))
        self.chain.place_strips(self)

    def _value_text(self, key: str, unit: float) -> str:
        return f"{self.definition.spec(key).label} {self.definition.from_unit(key, unit):.3g}"

    def sync(self, eff: dict) -> None:
        widgets = (self.enabled, self.ch_a, self.ch_b, *self.auto_buttons.values())
        for w in widgets:
            w.blockSignals(True)
        self.enabled.setChecked(eff.get("enabled", True))
        chs = set(eff.get("channels", ["A", "B"]))
        self.ch_a.setChecked("A" in chs)
        self.ch_b.setChecked("B" in chs)
        automation = eff.get("automation") or {}
        for key, b in self.auto_buttons.items():
            b.setChecked(key in automation)
        for w in widgets:
            w.blockSignals(False)
        if self.definition is not None:
            values = {**self.definition.default_params(), **eff}
            self.form.set_specs(self.definition.params, values)
            for key in self.definition.automatable:
                self.form.set_enabled(key, key not in automation)
        self._sync_strips(automation)

    def _channels_changed(self) -> None:
        chs = [c for c, b in (("A", self.ch_a), ("B", self.ch_b)) if b.isChecked()]
        self.chain.edit(self.index, lambda e: e.__setitem__("channels", chs), "Effect channels")

    def _param_changed(self, key: str, value) -> None:
        self.chain.edit(self.index, lambda e: e.__setitem__(key, value), "Edit effect",
                        merge_key=("fx", self.index, key))


class FxChainEditor(QScrollArea):
    """Edits ``effects`` of one target: ``kind`` is "clip", "track" or "master"."""

    automationAdded = pyqtSignal(str)   # track id: show its lanes

    def __init__(self, doc, kind: str, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.kind = kind
        self.target_id: str | None = None
        self.allow_automation = True
        self.cards: list[EffectCard] = []
        self._sig: tuple | None = None
        #: master strips follow this time window (the song editor's view)
        self.view_range: tuple[float, float] | None = None
        #: snap(t) on the timeline, set by the main window (song editor grid)
        self.snap = None
        self.playhead: float | None = None
        self.setWidgetResizable(True)
        body = QWidget()
        self.setWidget(body)
        self.box = QVBoxLayout(body)
        self.box.setContentsMargins(6, 6, 6, 6)
        self.box.setSpacing(6)

        top = QHBoxLayout()
        self.title = QLabel()
        self.title.setStyleSheet(f"color: {theme.TEXT_DIM};")
        self.add_btn = QToolButton()
        self.add_btn.setText("+ Add effect")
        self.add_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.add_btn.setMenu(self._build_add_menu())
        top.addWidget(self.title, 1)
        top.addWidget(self.add_btn)
        self.box.addLayout(top)
        self.cards_box = QVBoxLayout()
        self.cards_box.setSpacing(6)
        self.box.addLayout(self.cards_box)
        self.empty = QLabel("No effects. Effects run top to bottom.")
        self.empty.setStyleSheet(f"color: {theme.TEXT_DIM}; padding: 8px 2px;")
        self.box.addWidget(self.empty)
        self.box.addStretch(1)
        doc.modelChanged.connect(self.refresh)
        self.refresh()

    def _build_add_menu(self) -> QMenu:
        menu = QMenu(self)
        by_cat: dict[str, list] = {}
        for d in list_effects():
            by_cat.setdefault(d.category, []).append(d)
        for cat, title in CATEGORY_TITLES:
            if cat not in by_cat:
                continue
            sub = menu.addMenu(title)
            for d in by_cat[cat]:
                a = QAction(d.label + ("  ⟿" if d.automatable and self.allow_automation else ""),
                            sub)
                a.triggered.connect(lambda _c=False, t=d.type_id: self.add(t))
                sub.addAction(a)
        return menu

    # ── target ──────────────────────────────────────────────────────────────
    def set_target(self, target_id: str | None) -> None:
        if target_id != self.target_id:
            self.target_id = target_id
            self._sig = None
        self.refresh()

    def effects(self) -> list[dict] | None:
        p = self.doc.project
        if self.kind == "master":
            return p.master_effects
        if self.target_id is None:
            return None
        if self.kind == "track":
            try:
                return p.track_by_id(self.target_id).effects
            except KeyError:
                return None
        found = p.find_clip(self.target_id)
        return found[1].effects if found else None

    def _target_name(self) -> str:
        p = self.doc.project
        if self.kind == "master":
            return "Master bus (after all tracks)"
        if self.kind == "track":
            return f"Track: {p.track_by_id(self.target_id).name}"
        return f"Clip: {p.find_clip(self.target_id)[1].name or '(unnamed)'}"

    def _commit(self, effects: list[dict], text: str, merge_key=None) -> None:
        if self.kind == "master":
            self.doc.set_project_attrs(merge_key=merge_key, text=text, master_effects=effects)
        elif self.kind == "track":
            self.doc.set_track_attrs(self.target_id, merge_key=merge_key, text=text,
                                     effects=effects)
        else:
            self.doc.set_clip_attrs(self.target_id, merge_key=merge_key, text=text,
                                    effects=effects)

    # ── edits ───────────────────────────────────────────────────────────────
    def edit(self, index: int, fn, text: str, merge_key=None) -> None:
        effects = copy.deepcopy(self.effects())
        fn(effects[index])
        self._commit(effects, text, merge_key)

    def add(self, type_id: str) -> None:
        if self.effects() is None:
            return
        effects = copy.deepcopy(self.effects())
        effects.append(get_effect(type_id).make())
        self._commit(effects, f"Add {get_effect(type_id).label}")

    def remove(self, index: int) -> None:
        effects = copy.deepcopy(self.effects())
        del effects[index]
        self._commit(effects, "Remove effect")

    def move(self, index: int, delta: int) -> None:
        effects = copy.deepcopy(self.effects())
        j = index + delta
        if 0 <= j < len(effects):
            effects[index], effects[j] = effects[j], effects[index]
            self._commit(effects, "Reorder effects")

    def set_automation(self, index: int, key: str, on: bool) -> None:
        """Start automating a parameter (flat at its current value) or stop."""
        def fn(eff):
            definition = get_effect(eff["type"])
            automation = eff.setdefault("automation", {})
            if on:
                value = eff.get(key, definition.default_params()[key])
                automation[key] = {"points": [[0.0, round(definition.to_unit(key, value), 4)]],
                                   "interp": "linear", "enabled": True}
            else:
                automation.pop(key, None)
                if not automation:
                    eff.pop("automation", None)
        self.edit(index, fn, "Automate parameter" if on else "Remove automation")
        if on and self.kind == "track":
            self.automationAdded.emit(self.target_id)

    def _set_env(self, index: int, key: str, field: str, value, text: str) -> None:
        def fn(eff):
            env = (eff.get("automation") or {}).get(key)
            if env is not None:
                env[field] = value
        self.edit(index, fn, text)

    def set_auto_points(self, index: int, key: str, points) -> None:
        pts = [[round(float(t), 4), round(float(v), 4)] for t, v in points]
        self._set_env(index, key, "points", pts, "Edit automation")

    def set_auto_interp(self, index: int, key: str, interp: str) -> None:
        self._set_env(index, key, "interp", interp, "Automation curve")

    # ── strips (clip / master automation) ───────────────────────────────────
    def _clip(self):
        if self.kind != "clip" or not self.target_id:
            return None
        found = self.doc.project.find_clip(self.target_id)
        return found[1] if found else None

    def strip_window(self) -> tuple[float, float]:
        """Time window of the strips: the clip's source span, or the master's view."""
        clip = self._clip()
        if self.kind == "clip":
            if clip is None:
                return 0.0, 1.0
            return clip.trim_s, clip.trim_s + max(0.025, clip.source_len_s)
        if self.view_range is not None:
            return self.view_range
        return 0.0, max(1.0, self.doc.project.duration_s())

    def place_strips(self, card: EffectCard | None = None) -> None:
        """Window, timeline mapping, snap and playhead of the envelope strips."""
        clip = self._clip()
        shift = (clip.start_s - clip.trim_s) if clip is not None else 0.0
        window = self.strip_window()
        if clip is not None and clip.stretch != 1.0:
            playhead = None if self.playhead is None else clip.source_time(self.playhead)
            to_timeline = clip.timeline_time
        else:
            playhead = None if self.playhead is None else self.playhead - shift
            to_timeline = None
        for c in ([card] if card is not None else self.cards):
            for strip in c.strips.values():
                strip.to_timeline = to_timeline or (lambda t, d=shift: t + d)
                strip.snap = self.snap
                strip.set_window(*window)
                strip.set_playhead(playhead)

    def set_view_range(self, t0: float, t1: float) -> None:
        self.view_range = (t0, t1)
        if self.kind == "master":
            self.place_strips()

    def set_playhead(self, t: float | None) -> None:
        self.playhead = t
        if any(c.strips for c in self.cards):
            self.place_strips()

    # ── view ────────────────────────────────────────────────────────────────
    def refresh(self) -> None:
        effects = self.effects()
        has_target = effects is not None
        self.add_btn.setEnabled(has_target)
        if not has_target:
            self.title.setText({"clip": "Select one clip", "track": "Select a track"}
                               .get(self.kind, ""))
            self._rebuild([])
            return
        self.title.setText(self._target_name())
        sig = tuple(e.get("type") for e in effects)
        if sig != self._sig:
            self._rebuild(effects)
            self._sig = sig
        else:
            for card, eff in zip(self.cards, effects):
                card.sync(eff)
            self.place_strips()
        self.empty.setVisible(not effects)

    def _rebuild(self, effects) -> None:
        for card in self.cards:
            card.deleteLater()
        self.cards = [EffectCard(self, i, eff) for i, eff in enumerate(effects)]
        for card in self.cards:
            self.cards_box.addWidget(card)
        self.empty.setVisible(not effects)
        self._sig = tuple(e.get("type") for e in effects) if effects else None


class EffectsPanel(QWidget):
    """The Effects dock: Clip / Track / Master chains."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        from PyQt6.QtWidgets import QTabWidget
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.clip = FxChainEditor(doc, "clip")
        self.track = FxChainEditor(doc, "track")
        self.master = FxChainEditor(doc, "master")
        self.tabs.addTab(self.track, "Track")
        self.tabs.addTab(self.clip, "Clip")
        self.tabs.addTab(self.master, "Master")
        lay.addWidget(self.tabs)

    def set_clip_selection(self, clip_ids: list[str]) -> None:
        self.clip.set_target(clip_ids[0] if len(clip_ids) == 1 else None)

    def set_track(self, track_id: str) -> None:
        self.track.set_target(track_id or None)
