"""Effect registry and the chain runner.

An effect is a vectorised operation on a pulse array (see ``core.pulse``).
Effects are listed as dicts ``{"type": ..., "channels": ["A", "B"],
"enabled": True, <params>}`` and run in list order; the user owns the order.

Each effect function receives the working float64 array and modifies it in
place. The :class:`EffectContext` tells it which columns the A/B channel
switches selected and where the array sits on the timeline (for tempo- and
time-synced effects).

Parameters listed in ``EffectDef.automatable`` may be automated: the effect
dict then carries ``"automation": {key: envelope}`` where the envelope is
``{"points": [[time_s, 0..1], ...], "interp": ..., "enabled": ...}`` and the
0..1 values span the parameter's min..max. On tracks and the master the times
are timeline seconds; on a clip they are seconds of the clip's source (0 is
the source start, so the curve stays with the content when the clip is moved,
split or trimmed; see ``core.render.render_clip``). Automated
parameters reach the effect function as an (n,) array instead of a float.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..core.automation import evaluate
from ..core.model import Envelope
from ..core.params import ParamSpec, defaults
from ..core.pulse import AMP_COLS, FREQ_COLS, FS

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EffectContext:
    n: int
    a: bool                      # channel A selected
    b: bool                      # channel B selected
    amps: list = field(default_factory=list)   # selected amplitude columns
    freqs: list = field(default_factory=list)  # selected frequency columns
    fs: int = FS
    t0: float = 0.0              # timeline time (s) of row 0
    bpm: float = 120.0

    def times(self) -> np.ndarray:
        """Timeline time (s) of every row."""
        return self.t0 + np.arange(self.n, dtype=np.float64) / self.fs


EffectFn = Callable[[np.ndarray, dict, EffectContext], None]


@dataclass(frozen=True)
class EffectDef:
    type_id: str
    label: str
    params: tuple[ParamSpec, ...]
    fn: EffectFn
    category: str = "amplitude"  # "amplitude" | "frequency" | "channels" | "time" | "safety"
    automatable: tuple[str, ...] = ()

    def default_params(self) -> dict:
        return defaults(self.params)

    def spec(self, key: str) -> ParamSpec:
        return next(s for s in self.params if s.key == key)

    def to_unit(self, key: str, value: float) -> float:
        """Parameter value → 0..1 position in its range (for automation)."""
        s = self.spec(key)
        lo, hi = float(s.min), float(s.max)
        return 0.0 if hi == lo else min(1.0, max(0.0, (float(value) - lo) / (hi - lo)))

    def to_unit_array(self, key: str, value) -> np.ndarray | float:
        s = self.spec(key)
        lo, hi = float(s.min), float(s.max)
        if hi == lo:
            return 0.0 * np.asarray(value, dtype=np.float64)
        return np.clip((np.asarray(value, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)

    def from_unit(self, key: str, unit):
        s = self.spec(key)
        return float(s.min) + (float(s.max) - float(s.min)) * unit

    def make(self, channels=("A", "B"), **overrides) -> dict:
        """A ready-to-use effect dict with defaults filled in."""
        return {"type": self.type_id, **self.default_params(), **overrides,
                "channels": list(channels), "enabled": True}


_REGISTRY: dict[str, EffectDef] = {}


def register_effect(type_id: str, label: str, params=(), category: str = "amplitude",
                    automatable=()):
    def deco(fn: EffectFn) -> EffectFn:
        specs = tuple(params)
        keys = {s.key for s in specs}
        assert set(automatable) <= keys, f"{type_id}: unknown automatable params"
        _REGISTRY[type_id] = EffectDef(type_id, label, specs, fn, category, tuple(automatable))
        return fn
    return deco


def automated_keys(eff: dict) -> list[str]:
    """Parameters of *eff* that have an active automation envelope."""
    definition = _REGISTRY.get(eff.get("type"))
    if definition is None:
        return []
    out = []
    for key, env in (eff.get("automation") or {}).items():
        if key in definition.automatable and env.get("enabled", True) and env.get("points"):
            out.append(key)
    return out


def shift_automation(effects, dt: float) -> list[dict]:
    """A copy of *effects* with every automation curve moved *dt* seconds
    earlier (a clip whose source now starts *dt* later). Points that would land
    before 0 are dropped and the curve's value at the new 0 is kept as a point."""
    import copy
    out = copy.deepcopy(list(effects or []))
    if not dt:
        return out
    for eff in out:
        for key, env in (eff.get("automation") or {}).items():
            pts = sorted((float(t), float(v)) for t, v in env.get("points", []))
            if not pts:
                continue
            moved = [(round(t - dt, 4), v) for t, v in pts if t - dt >= 0.0]
            if not moved or moved[0][0] > 0.0:
                e = Envelope(pts, interp=env.get("interp", "linear"))
                at0 = float(evaluate(e, np.array([dt]))[0])
                if not moved or any(t - dt < 0.0 for t, _ in pts):
                    moved.insert(0, (0.0, round(at0, 4)))
            env["points"] = [list(p) for p in moved]
    return out


def get_effect(type_id: str) -> EffectDef:
    try:
        return _REGISTRY[type_id]
    except KeyError:
        raise KeyError(f"unknown effect type: {type_id!r}") from None


def list_effects() -> list[EffectDef]:
    return list(_REGISTRY.values())


def apply_effects(pulses, effects, *, t0: float = 0.0, bpm: float = 120.0,
                  fs: int = FS, modulation: dict | None = None,
                  auto_t0: float | None = None) -> np.ndarray:
    """Run an effect chain over an (N, 4) pulse array.

    Returns a new float32 array; *pulses* is never modified. Arithmetic runs in
    float64. Disabled effects and effects with no channel selected are skipped;
    unknown effect types are skipped with a warning (an old project must still
    open).

    *modulation* maps ``effect index → {param: [fn, ...]}``; each ``fn`` takes
    the parameter's 0..1 position per pulse (static, automated or already
    modulated) and returns the modulated position.

    *auto_t0* is the automation time of row 0 (default: *t0*, timeline time);
    clips pass their trim so clip automation runs in source time.
    """
    pulses = np.asarray(pulses, dtype=np.float32)
    if not effects:
        return pulses
    result = np.array(pulses, dtype=np.float64)
    n = len(result)
    if n == 0:
        return result.astype(np.float32)

    modulation = modulation or {}
    auto_times = None
    for index, eff in enumerate(effects):
        if not eff.get("enabled", True):
            continue
        definition = _REGISTRY.get(eff.get("type"))
        if definition is None:
            log.warning("skipping unknown effect %r", eff.get("type"))
            continue
        chs = set(eff.get("channels", ["A", "B"]))
        a, b = "A" in chs, "B" in chs
        if not a and not b:
            continue
        ctx = EffectContext(
            n=n, a=a, b=b,
            amps=[c for c, on in zip(AMP_COLS, (a, b)) if on],
            freqs=[c for c, on in zip(FREQ_COLS, (a, b)) if on],
            fs=fs, t0=t0, bpm=bpm,
        )
        params = {**definition.default_params(), **eff}
        automated = automated_keys(eff)
        for key in automated:
            if auto_times is None:
                origin = t0 if auto_t0 is None else auto_t0
                auto_times = origin + np.arange(n, dtype=np.float64) / fs
            env = Envelope.from_dict(eff["automation"][key])
            params[key] = definition.from_unit(key, evaluate(env, auto_times))
        for key, fns in modulation.get(index, {}).items():
            if key not in definition.automatable:
                continue
            unit = definition.to_unit_array(key, params[key]) * np.ones(n)
            for fn in fns:
                unit = np.clip(fn(unit), 0.0, 1.0)
            params[key] = definition.from_unit(key, unit)
        definition.fn(result, params, ctx)

    return result.astype(np.float32)
