"""Staged scenes and physical models (StimStudio's own, not from Howl).

They run on the Howl activity engine (``ActivityGenerator``), so they get stage
markers, stage navigation and stage-length editing like the Howl activities:

* **Edging** — build → edge → drop → rest cycles, each peak a little higher.
* **Stroke designer** — strokes along the A ↔ B span with a chosen position,
  length, speed, grip and stroke shape; every new stroke pattern is a stage.
* **Bouncing ball** — bounces come faster and weaker until the ball lies
  still, then a new drop; every drop is a stage.
* **Surf** — swell, break, foam crackle and backwash; every wave is a stage.
"""

from __future__ import annotations

import math

from ..engine import mathutils as mu
from ..engine.components import NiceSmoother, Pulse, Timer, WaveManager
from .activities import ActivityGenerator, BaseActivity, _wave
from .base import ParamSpec, register


def _f(params, key, default):
    return float(params.get(key, default))


def _vary(seconds: float, variation: float) -> float:
    """*seconds* with a random ±*variation* share, never shorter than 0.1 s."""
    return max(0.1, seconds * (1.0 + mu.random_in_range(-variation, variation)))


# =====================================================================
# Edging
# =====================================================================
class EdgingActivity(BaseActivity):
    """Build-up to a peak, a held edge with small teasing dips, a quick drop
    and a rest; the peaks rise from *peak_start* to *peak_end* over *cycles*."""

    supports_stage_edit = True
    PHASES = ("build", "edge", "drop", "rest")

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        self.manual = bool(p.get("manual", False))
        self.cycles = max(1, int(p.get("cycles", 6)))
        self.build_s = _f(p, "build_s", 25.0)
        self.edge_s = _f(p, "edge_s", 8.0)
        self.drop_s = _f(p, "drop_s", 1.5)
        self.rest_s = _f(p, "rest_s", 12.0)
        self.variation = _f(p, "variation", 0.3)
        self.peak_start = _f(p, "peak_start", 0.75)
        self.peak_end = _f(p, "peak_end", 1.0)
        self.rest_level = _f(p, "rest_level", 0.15)
        self.tease = _f(p, "tease", 0.5)
        self.stroke_slow = _f(p, "stroke_slow", 0.5)
        self.stroke_fast = _f(p, "stroke_fast", 2.5)
        self.depth = _f(p, "depth", 0.4)
        self.freq_low = _f(p, "freq_low", 0.2)
        self.freq_high = _f(p, "freq_high", 0.85)
        self.level = NiceSmoother(self.rest_level)
        self.wave = WaveManager()
        self.phase = "build"
        self.cycle = 0
        self._timer_s = 1.0
        self.phase_timer = Timer(lambda: self._timer_s, False, self._timer_end)
        self.tease_timer = Timer(lambda: mu.random_in_range(0.8, 2.5), True, self._tease)

    def initialise(self):
        self.wave.add_wave(_wave("stroke", [(0.0, 0.0), (0.5, 1.0)]))
        self.wave.set_speed_jitter(0.15)
        for c in (self.level, self.phase_timer, self.tease_timer, self.wave):
            self.manager.register(c)
        if self.manual:
            self.level.set_immediately(_f(self.params, "level", 0.6))
            self.wave.set_speed(_f(self.params, "speed", 1.0))
        else:
            self.wave.set_speed(self.stroke_slow)
            self._build()

    # ── phases ──
    def peak(self) -> float:
        k = 0.0 if self.cycles <= 1 else min(1.0, self.cycle / (self.cycles - 1))
        return mu.lerp(self.peak_start, self.peak_end, k)

    def _rate_for(self, target: float, seconds: float) -> float:
        # NiceSmoother takes distance / rate + 0.2 / rate seconds
        return (abs(target - self.level.value) + 0.2) / max(0.1, seconds)

    def _build(self):
        self.phase = "build"
        self.phase_timer.cancel()
        target = self.peak()
        self.level.set_target(target, self._rate_for(target, _vary(self.build_s, self.variation)),
                              on_reached=lambda: self._natural(self._edge))

    def _edge(self):
        self.phase = "edge"
        self.level.set_target(self.peak(), 1.0)
        self._timer_s = _vary(self.edge_s, self.variation)
        self.phase_timer.reset()
        self.tease_timer.reset()

    def _drop(self):
        self.phase = "drop"
        self.phase_timer.cancel()
        self.tease_timer.cancel()
        self.level.set_target(self.rest_level,
                              self._rate_for(self.rest_level, _vary(self.drop_s, self.variation)),
                              on_reached=lambda: self._natural(self._rest))

    def _rest(self):
        self.phase = "rest"
        self.level.set_target(self.rest_level, 1.0)
        self._timer_s = _vary(self.rest_s, self.variation)
        self.phase_timer.reset()

    def _next_cycle(self):
        self.cycle += 1
        self._build()

    def _timer_end(self):
        if self.phase == "edge":
            self._natural(self._drop)
        elif self.phase == "rest":
            self._natural(self._next_cycle)

    def _tease(self):
        if self.phase != "edge" or self.tease <= 0.0:
            return
        peak = self.peak()
        dip = peak * self.tease * mu.random_in_range(0.1, 0.35)
        self.level.set_target(peak - dip, 1.5, on_reached=lambda: self._tease_back(peak))

    def _tease_back(self, peak):
        if self.phase == "edge":
            self.level.set_target(peak, 0.6)

    # ── simulation ──
    def _intensity(self) -> float:
        span = max(1e-6, self.peak_end - self.rest_level)
        return mu.clamp((self.level.value - self.rest_level) / span, 0.0, 1.0)

    def run_simulation(self, dt):
        super().run_simulation(dt)
        if not self.manual:
            self.wave.base_speed.set_immediately(
                mu.lerp(self.stroke_slow, self.stroke_fast, self._intensity()))

    def get_pulse(self):
        lvl = self.level.value
        pos = self.wave.get_position("stroke")
        d = self.depth
        amp_a = lvl * (1.0 - d + d * pos)
        amp_b = lvl * (1.0 - d + d * (1.0 - pos))
        f = mu.lerp(self.freq_low, self.freq_high, self._intensity())
        return Pulse(amp_a, amp_b, mu.clamp(f - 0.02 + 0.04 * pos, 0.0, 1.0),
                     mu.clamp(f + 0.02 - 0.04 * pos, 0.0, 1.0))

    def segment_label(self):
        return None if self.manual else (self.cycle, self.phase)

    def advance_stage(self, kind=None):
        {"build": self._edge, "edge": self._drop, "drop": self._rest,
         "rest": self._next_cycle}[self.phase]()

    def manual_snapshot(self):
        return {"manual": True, "level": round(self.level.value, 3),
                "speed": round(self.wave.base_speed.value, 3)}


# =====================================================================
# Stroke designer
# =====================================================================
#: one stroke cycle: position 0 (stroke start) → 1 (stroke end) → back
STROKE_SHAPES = {
    "smooth": [(0.0, 0.0), (0.5, 1.0)],
    "quick in": [(0.0, 0.0), (0.25, 1.0)],
    "quick out": [(0.0, 0.0), (0.75, 1.0)],
    "flick": [(0.0, 0.0), (0.35, 0.2), (0.5, 1.0), (0.65, 0.2)],
    "hold at end": [(0.0, 0.0), (0.3, 1.0), (0.55, 1.0)],
}
STROKE_SHAPE_CHOICES = (*STROKE_SHAPES, "random")


class StrokeActivity(BaseActivity):
    """Strokes along the A ↔ B span. Every few seconds a new stroke pattern
    (speed, position, length, grip, shape) is picked within the set ranges and
    glided to; in manual mode all of them are fixed."""

    supports_stage_edit = True

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        self.manual = bool(p.get("manual", False))
        self.ranges = {k: sorted((_f(p, f"{k}_min", lo), _f(p, f"{k}_max", hi)))
                       for k, lo, hi in (("speed", 0.5, 2.0), ("length", 0.3, 1.0),
                                         ("position", 0.25, 0.75), ("grip", 0.6, 1.0))}
        self.shape_mode = str(p.get("shape", "random"))
        self.change = sorted((_f(p, "change_min", 4.0), _f(p, "change_max", 15.0)))
        self.change = (max(0.5, self.change[0]), max(0.5, self.change[1]))
        self.glide = max(0.05, _f(p, "glide", 1.0))
        self.feel = _f(p, "motion_feel", 0.4)
        self.freq_low = _f(p, "freq_low", 0.3)
        self.freq_high = _f(p, "freq_high", 0.8)
        self.wave = WaveManager()
        self.position = NiceSmoother(0.5)
        self.length = NiceSmoother(0.6)
        self.grip = NiceSmoother(0.8)
        self.shape = "smooth"
        self._next_shape = None
        self._cycle = 0
        self._seg = 0
        self.pattern_timer = Timer(lambda: mu.random_in_range(*self.change), True,
                                   lambda: self._natural(self._new_pattern))

    def initialise(self):
        for name, points in STROKE_SHAPES.items():
            self.wave.add_wave(_wave(name, points))
        self.wave.set_speed_jitter(0.1)
        self.wave.set_amplitude_jitter(0.05)
        for c in (self.wave, self.position, self.length, self.grip, self.pattern_timer):
            self.manager.register(c)
        if self.manual:
            p = self.params
            self.position.set_immediately(_f(p, "position", 0.5))
            self.length.set_immediately(_f(p, "length", 0.6))
            self.grip.set_immediately(_f(p, "grip", 0.8))
            self.wave.set_speed(_f(p, "speed", 1.0))
            shape = str(p.get("shape", "smooth"))
            self.shape = shape if shape in STROKE_SHAPES else "smooth"
        else:
            self._new_pattern(first=True)
            self.pattern_timer.start()

    def _pick(self, key):
        return mu.random_in_range(*self.ranges[key])

    def _pick_shape(self):
        if self.shape_mode in STROKE_SHAPES:
            return self.shape_mode
        return mu.choice(tuple(STROKE_SHAPES))

    def _new_pattern(self, first=False):
        self._seg += 1
        speed, pos, length, grip = (self._pick(k) for k in ("speed", "position", "length", "grip"))
        shape = self._pick_shape()
        if first:
            self.wave.set_speed(speed)
            self.position.set_immediately(pos)
            self.length.set_immediately(length)
            self.grip.set_immediately(grip)
            self.shape = shape
            return
        rate = 1.0 / self.glide
        self.position.set_target(pos, rate)
        self.length.set_target(length, rate)
        self.grip.set_target(grip, rate)
        self.wave.set_target_speed(speed, max(0.05, abs(speed - self.wave.base_speed.value) * rate))
        self._next_shape = shape      # switched at the end of the stroke: no jump

    def run_simulation(self, dt):
        super().run_simulation(dt)
        cycle = int(self.wave.time)
        if cycle != self._cycle:
            self._cycle = cycle
            if self._next_shape is not None:
                self.shape, self._next_shape = self._next_shape, None

    def get_pulse(self):
        p, v = self.wave.get_position_and_velocity(self.shape)
        length = self.length.value
        pos = mu.clamp(self.position.value + (p - 0.5) * length, 0.0, 1.0)
        motion = mu.scale_velocity(v * length, 0.1)
        amp = self.grip.value * self.wave.current_amplitude * ((1.0 - self.feel) + self.feel * motion)
        amp_a, amp_b = mu.calculate_positional_effect(amp, pos, 1.0)
        f = mu.lerp(self.freq_low, self.freq_high, pos)
        return Pulse(amp_a, amp_b, f * 0.98, f)

    def segment_label(self):
        return None if self.manual else self._seg

    def advance_stage(self, kind=None):
        self._new_pattern()
        self.pattern_timer.reset()

    def manual_snapshot(self):
        return {"manual": True, "speed": round(self.wave.base_speed.value, 3),
                "position": round(self.position.value, 3),
                "length": round(self.length.value, 3), "grip": round(self.grip.value, 3),
                "shape": self._next_shape or self.shape}


# =====================================================================
# Bouncing ball
# =====================================================================
BOUNCE_TRAVEL = ("A → B", "B → A", "ping-pong", "centre", "random")


class BounceActivity(BaseActivity):
    """A dropped ball: each bounce comes *restitution* times sooner and hits
    weaker; when the gaps fall under *min_gap* the ball lies still for a rest,
    then it is dropped again (with some random variation)."""

    supports_stage_edit = True

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        self.drop_gap = _f(p, "drop_gap", 1.0)
        self.restitution = _f(p, "restitution", 0.75)
        self.variation = _f(p, "variation", 0.25)
        self.hit_s = max(0.01, _f(p, "hit_s", 0.15))
        self.min_gap = max(0.03, _f(p, "min_gap", 0.12))
        self.rest_s = _f(p, "rest_s", 1.5)
        self.amp = _f(p, "amp", 0.95)
        self.amp_floor = _f(p, "amp_floor", 0.2)
        self.travel = str(p.get("travel", "A → B"))
        self.freq_hit = _f(p, "freq_hit", 0.85)
        self.freq_tail = _f(p, "freq_tail", 0.35)
        self._seg = 0
        self.t = 0.0
        self.next_hit = 0.0
        self.gap = 1.0
        self.e = 0.75
        self.k = 0
        self.n_est = 1
        self.resting = False
        self.hit_amp = 0.0
        self.age = 1e9
        self.pos = 0.5
        self.ends = (0.15, 0.85)
        self._rest_len = 1.0
        self.rest_timer = Timer(lambda: self._rest_len, False,
                                lambda: self._natural(self._drop))

    def initialise(self):
        self.manager.register(self.rest_timer)
        self._drop()

    def _drop(self):
        self._seg += 1
        v = self.variation
        self.gap = max(self.min_gap * 1.01, self.drop_gap * (1.0 + mu.random_in_range(-v, v)))
        self.e = mu.clamp(self.restitution * (1.0 + mu.random_in_range(-v / 2, v / 2)), 0.2, 0.97)
        self.n_est = max(1, math.ceil(math.log(self.min_gap / self.gap) / math.log(self.e)))
        travel = self.travel
        if travel == "random":
            travel = mu.choice(BOUNCE_TRAVEL[:-1])
        self.ends = {"A → B": (0.15, 0.85), "B → A": (0.85, 0.15), "ping-pong": (0.2, 0.8),
                     "centre": (0.5, 0.5)}.get(travel, (0.15, 0.85))
        self._pingpong = travel == "ping-pong"
        self.k = 0
        self.t = 0.0
        self.next_hit = self.gap * 0.5          # the fall before the first bounce
        self.resting = False
        self.rest_timer.cancel()

    def _hit(self):
        speed = self.e ** self.k                # impact speed relative to the first
        self.hit_amp = self.amp_floor + (self.amp - self.amp_floor) * speed
        self.age = 0.0
        a, b = self.ends
        if self._pingpong:
            self.pos = a if self.k % 2 == 0 else b
        else:
            self.pos = mu.lerp(a, b, min(1.0, self.k / max(1, self.n_est - 1)))
        self.k += 1
        gap = self.gap * self.e ** self.k
        if gap < self.min_gap:
            self.resting = True
            self._rest_len = max(0.05, self.rest_s * (1.0 + mu.random_in_range(-self.variation,
                                                                                self.variation)))
            self.rest_timer.reset()
        else:
            self.next_hit += gap

    def run_simulation(self, dt):
        super().run_simulation(dt)
        self.t += dt
        self.age += dt
        if not self.resting and self.t >= self.next_hit:
            self._hit()

    def get_pulse(self):
        env = self.hit_amp * math.exp(-self.age / self.hit_s)
        f = self.freq_tail + (self.freq_hit - self.freq_tail) * math.exp(-self.age / (0.5 * self.hit_s))
        amp_a, amp_b = mu.calculate_positional_effect(env, self.pos, 0.9)
        return Pulse(amp_a, amp_b, f, f)

    def segment_label(self):
        return self._seg

    def advance_stage(self, kind=None):
        self._drop()


# =====================================================================
# Surf
# =====================================================================
SURF_DIRECTIONS = ("A → B", "B → A", "alternate")


class SurfActivity(BaseActivity):
    """Ocean waves: a swell rolls in (A → B), breaks, foams with a random
    crackle and washes back. Every *set_every* waves, a set of three bigger
    waves comes in."""

    supports_stage_edit = True
    SWELL, BREAK, FOAM = 0.45, 0.51, 0.78     # phase ends, as shares of a wave

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        self.period = max(2.0, _f(p, "period", 10.0))
        self.variation = _f(p, "variation", 0.3)
        self.size_range = sorted((_f(p, "size_min", 0.5), _f(p, "size_max", 0.9)))
        self.set_every = int(p.get("set_every", 8))
        self.set_size = _f(p, "set_size", 1.0)
        self.foam = _f(p, "foam", 0.6)
        self.foam_rate = _f(p, "foam_rate", 14.0)
        self.calm = _f(p, "calm", 0.1)
        self.direction = str(p.get("direction", "A → B"))
        self.freq_low = _f(p, "freq_low", 0.15)
        self.freq_high = _f(p, "freq_high", 0.9)
        self._seg = 0
        self.T = self.period
        self.size = 0.7
        self.u = 0.0
        self.crackle = 0.0
        self.calm_t = 0.0
        self.wave_timer = Timer(lambda: self.T, True,
                                lambda: self._natural(self._next_wave,
                                                      lambda: self.wave_timer.hold(3600.0)))

    def initialise(self):
        self.manager.register(self.wave_timer)
        self._next_wave()
        self.wave_timer.start()

    def _is_set_wave(self) -> bool:
        if self.set_every < 3:
            return False
        return (self._seg - 1) % self.set_every >= self.set_every - 3

    def _next_wave(self):
        self._seg += 1
        self.T = max(2.0, self.period * (1.0 + mu.random_in_range(-self.variation,
                                                                    self.variation)))
        if self._is_set_wave():
            self.size = self.set_size
            self.T *= 1.2
        else:
            self.size = mu.random_in_range(*self.size_range)
        self.u = 0.0

    def run_simulation(self, dt):
        super().run_simulation(dt)
        self.u += dt
        self.calm_t += dt
        self.crackle *= math.exp(-dt / 0.06)
        frac = self.u / self.T
        if self.SWELL <= frac < self.FOAM and mu.rng().random() < self.foam_rate * dt:
            self.crackle = min(1.0, self.crackle + mu.random_in_range(0.4, 1.0))

    def get_pulse(self):
        frac = self.u / self.T
        size, calm = self.size, self.calm
        lo, hi = self.freq_low, self.freq_high
        mid, late = lo + 0.4 * (hi - lo), lo + 0.5 * (hi - lo)
        if frac < self.SWELL:
            s = mu.smoothstep(frac / self.SWELL)
            lvl, pos, f = calm + (0.8 * size - calm) * s, mu.lerp(0.15, 0.65, s), mu.lerp(lo, mid, s)
        elif frac < self.BREAK:
            s = (frac - self.SWELL) / (self.BREAK - self.SWELL)
            lvl, pos, f = mu.lerp(0.8 * size, size, s), mu.lerp(0.65, 0.9, s), mu.lerp(mid, hi, s)
        elif frac < self.FOAM:
            s = (frac - self.BREAK) / (self.FOAM - self.BREAK)
            lvl, pos, f = (mu.lerp(size, 0.4 * size, mu.smoothstep(s)), 0.9 - 0.1 * s,
                           mu.lerp(hi, late, s))
        elif frac < 1.0:
            s = mu.smoothstep((frac - self.FOAM) / (1.0 - self.FOAM))
            lvl, pos, f = mu.lerp(0.4 * size, calm, s), mu.lerp(0.8, 0.15, s), mu.lerp(late, lo, s)
        else:                                   # a held stage: calm water, gently rocking
            rock = math.sin(2.0 * math.pi * 0.15 * self.calm_t)
            lvl, pos, f = calm * (1.0 + 0.3 * rock), 0.15 + 0.05 * rock, lo
        lvl = mu.clamp(lvl + self.foam * self.crackle * 0.35 * size, 0.0, 1.0)
        f = mu.clamp(f + 0.15 * self.crackle * self.foam, 0.0, 1.0)
        if self.direction == "B → A" or (self.direction == "alternate" and self._seg % 2 == 0):
            pos = 1.0 - pos
        amp_a, amp_b = mu.calculate_positional_effect(lvl, pos, 0.8)
        return Pulse(amp_a, amp_b, f * 0.98, f)

    def segment_label(self):
        return self._seg

    def advance_stage(self, kind=None):
        self._next_wave()
        self.wave_timer.reset()


# =====================================================================
# Registrations
# =====================================================================
def _make(type_id, label, activity, category, specs):
    cls = type(f"{activity.__name__}Generator", (ActivityGenerator,), {
        "type_id": type_id, "label": label, "activity_cls": activity, "category": category,
        "__module__": __name__,
        "param_specs": classmethod(lambda cls, _s=tuple(specs): list(_s)),
    })
    return register(cls)


_make("edging", "Edging", EdgingActivity, "scene", [
    ParamSpec("cycles", "Cycles to the last peak", "int", 6, 1, 30),
    ParamSpec("build_s", "Build (s)", "float", 25.0, 3.0, 180.0, 1.0),
    ParamSpec("edge_s", "Edge hold (s)", "float", 8.0, 1.0, 60.0, 0.5),
    ParamSpec("drop_s", "Drop (s)", "float", 1.5, 0.2, 10.0, 0.1),
    ParamSpec("rest_s", "Rest (s)", "float", 12.0, 1.0, 120.0, 0.5),
    ParamSpec("variation", "Time variation", "float", 0.3, 0.0, 0.8, 0.05),
    ParamSpec("peak_start", "First peak", "float", 0.75, 0.1, 1.0, 0.01),
    ParamSpec("peak_end", "Last peak", "float", 1.0, 0.1, 1.0, 0.01),
    ParamSpec("rest_level", "Rest level", "float", 0.15, 0.0, 0.8, 0.01),
    ParamSpec("tease", "Teasing at the edge", "float", 0.5, 0.0, 1.0, 0.05),
    ParamSpec("stroke_slow", "Stroke speed at rest (Hz)", "float", 0.5, 0.1, 3.0, 0.05),
    ParamSpec("stroke_fast", "Stroke speed at the peak (Hz)", "float", 2.5, 0.2, 6.0, 0.05),
    ParamSpec("depth", "Stroke depth", "float", 0.4, 0.0, 1.0, 0.05),
    ParamSpec("freq_low", "Freq at rest", "float", 0.2, 0.0, 1.0, 0.01),
    ParamSpec("freq_high", "Freq at the peak", "float", 0.85, 0.0, 1.0, 0.01),
    ParamSpec("manual", "Manual control", "bool", False),
    ParamSpec("level", "Level (manual)", "float", 0.6, 0.0, 1.0, 0.01),
    ParamSpec("speed", "Stroke speed (manual)", "float", 1.0, 0.1, 6.0, 0.05),
])
_make("stroke", "Stroke designer", StrokeActivity, "scene", [
    ParamSpec("speed_min", "Speed min (strokes/s)", "float", 0.5, 0.05, 6.0, 0.05),
    ParamSpec("speed_max", "Speed max (strokes/s)", "float", 2.0, 0.05, 6.0, 0.05),
    ParamSpec("position_min", "Centre min (0 = A, 1 = B)", "float", 0.25, 0.0, 1.0, 0.01),
    ParamSpec("position_max", "Centre max", "float", 0.75, 0.0, 1.0, 0.01),
    ParamSpec("length_min", "Stroke length min", "float", 0.3, 0.0, 1.0, 0.01),
    ParamSpec("length_max", "Stroke length max", "float", 1.0, 0.0, 1.0, 0.01),
    ParamSpec("grip_min", "Grip min", "float", 0.6, 0.0, 1.0, 0.01),
    ParamSpec("grip_max", "Grip max", "float", 1.0, 0.0, 1.0, 0.01),
    ParamSpec("shape", "Stroke shape", "choice", "random", choices=STROKE_SHAPE_CHOICES),
    ParamSpec("change_min", "New pattern after min (s)", "float", 4.0, 0.5, 120.0, 0.5),
    ParamSpec("change_max", "New pattern after max (s)", "float", 15.0, 0.5, 120.0, 0.5),
    ParamSpec("glide", "Glide between patterns (s)", "float", 1.0, 0.05, 10.0, 0.05),
    ParamSpec("motion_feel", "Motion accent", "float", 0.4, 0.0, 1.0, 0.05),
    ParamSpec("freq_low", "Freq at A", "float", 0.3, 0.0, 1.0, 0.01),
    ParamSpec("freq_high", "Freq at B", "float", 0.8, 0.0, 1.0, 0.01),
    ParamSpec("manual", "Manual control", "bool", False),
    ParamSpec("speed", "Speed (manual)", "float", 1.0, 0.05, 6.0, 0.05),
    ParamSpec("position", "Centre (manual)", "float", 0.5, 0.0, 1.0, 0.01),
    ParamSpec("length", "Stroke length (manual)", "float", 0.6, 0.0, 1.0, 0.01),
    ParamSpec("grip", "Grip (manual)", "float", 0.8, 0.0, 1.0, 0.01),
])
_make("bounce", "Bouncing ball", BounceActivity, "physics", [
    ParamSpec("drop_gap", "First bounce gap (s)", "float", 1.0, 0.2, 4.0, 0.05),
    ParamSpec("restitution", "Bounciness", "float", 0.75, 0.3, 0.95, 0.01),
    ParamSpec("variation", "Variation per drop", "float", 0.25, 0.0, 0.8, 0.05),
    ParamSpec("hit_s", "Hit decay (s)", "float", 0.15, 0.03, 1.0, 0.01),
    ParamSpec("min_gap", "Stops below gap (s)", "float", 0.12, 0.05, 0.5, 0.01),
    ParamSpec("rest_s", "Rest between drops (s)", "float", 1.5, 0.0, 20.0, 0.1),
    ParamSpec("amp", "First hit", "float", 0.95, 0.0, 1.0, 0.01),
    ParamSpec("amp_floor", "Last hit", "float", 0.2, 0.0, 1.0, 0.01),
    ParamSpec("travel", "Travel", "choice", "A → B", choices=BOUNCE_TRAVEL),
    ParamSpec("freq_hit", "Freq at impact", "float", 0.85, 0.0, 1.0, 0.01),
    ParamSpec("freq_tail", "Freq after impact", "float", 0.35, 0.0, 1.0, 0.01),
])
_make("surf", "Surf", SurfActivity, "physics", [
    ParamSpec("period", "Wave period (s)", "float", 10.0, 3.0, 40.0, 0.5),
    ParamSpec("variation", "Period variation", "float", 0.3, 0.0, 0.8, 0.05),
    ParamSpec("size_min", "Wave size min", "float", 0.5, 0.0, 1.0, 0.01),
    ParamSpec("size_max", "Wave size max", "float", 0.9, 0.0, 1.0, 0.01),
    ParamSpec("set_every", "Set of 3 big waves every (waves, 0 = off)", "int", 8, 0, 30),
    ParamSpec("set_size", "Set wave size", "float", 1.0, 0.0, 1.0, 0.01),
    ParamSpec("foam", "Foam crackle", "float", 0.6, 0.0, 1.0, 0.05),
    ParamSpec("foam_rate", "Crackle density (Hz)", "float", 14.0, 2.0, 30.0, 0.5),
    ParamSpec("calm", "Calm level", "float", 0.1, 0.0, 0.6, 0.01),
    ParamSpec("direction", "Direction", "choice", "A → B", choices=SURF_DIRECTIONS),
    ParamSpec("freq_low", "Freq low", "float", 0.15, 0.0, 1.0, 0.01),
    ParamSpec("freq_high", "Freq high", "float", 0.9, 0.0, 1.0, 0.01),
])
