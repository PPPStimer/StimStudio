"""Variations of a clip: copies whose generator parameters are nudged at random.

Every numeric parameter (float / int with a range) moves by up to *amount* of
its range, a choice parameter switches to another value with probability
*amount* / 2, booleans and text stay. Stochastic generators and patterns also
get a new seed. With *keep_level* a variation that peaks above the original
gets a clip gain that brings its peak back down, so a variation is never
louder than what it came from.
"""

from __future__ import annotations

import numpy as np

from .model import Clip, GeneratorSource, PatternSource

#: parameters never touched (structure, file paths, edited stage borders)
SKIP_KEYS = {"stage_lengths", "path", "file"}
PREVIEW_MAX_S = 60.0


def can_vary(clip: Clip) -> bool:
    return isinstance(clip.source, (GeneratorSource, PatternSource))


def mutate_params(specs, params: dict, amount: float, rng: np.random.Generator) -> dict:
    """A copy of *params* with each tunable parameter nudged (see module doc)."""
    out = dict(params)
    amount = float(np.clip(amount, 0.0, 1.0))
    for spec in specs:
        key = spec.key
        if key in SKIP_KEYS or key.startswith("_"):
            continue
        value = out.get(key, spec.default)
        if spec.kind in ("float", "int") and spec.min is not None and spec.max is not None:
            lo, hi = float(spec.min), float(spec.max)
            if hi <= lo:
                continue
            new = float(value) + rng.uniform(-amount, amount) * (hi - lo)
            new = min(hi, max(lo, new))
            if spec.kind == "int":
                new = int(round(new))
            elif spec.step:
                step = float(spec.step)
                new = round(round((new - lo) / step) * step + lo, 6)
                new = min(hi, max(lo, new))
            out[key] = new
        elif spec.kind == "choice" and spec.choices and rng.random() < amount / 2:
            options = [c[0] if isinstance(c, (tuple, list)) else c for c in spec.choices]
            others = [c for c in options if c != value]
            if others:
                out[key] = others[int(rng.integers(len(others)))]
    return out


def peak_level(data: np.ndarray, domain: str = "pulse") -> float:
    if not len(data):
        return 0.0
    cols = [0] if domain == "triphase" else [0, 1]
    return float(np.max(data[:, cols]))


def preview(clip: Clip, bpm: float = 120.0, domain: str = "pulse",
            max_s: float = PREVIEW_MAX_S) -> np.ndarray:
    """The clip rendered (gain, effects, fades), at most *max_s* seconds."""
    from .render import render_clip
    probe = clip.clone()
    probe.length_s = min(clip.length_s, max_s)
    probe.fade_out_s = min(probe.fade_out_s, probe.length_s)
    return render_clip(probe, None, bpm, domain)


def make_variation(clip: Clip, amount: float, rng: np.random.Generator) -> Clip:
    """One mutated copy of *clip* (fresh id, same place)."""
    var = clip.clone(fresh_id=True)
    src = var.source
    if isinstance(src, GeneratorSource):
        from ..generators import get_generator
        gen = get_generator(src.type_id)
        src.params = mutate_params(gen.param_specs(), gen.merged_params(src.params), amount, rng)
        if gen.stochastic:
            src.seed = int(rng.integers(1, 2**31 - 1))
    if isinstance(src, PatternSource):
        src.seed = int(rng.integers(1, 2**31 - 1))
    return var


def make_variations(clip: Clip, count: int = 6, amount: float = 0.2, seed: int | None = None,
                    keep_level: bool = True, bpm: float = 120.0,
                    domain: str = "pulse") -> list[Clip]:
    """*count* variations of *clip*. With *keep_level* each one's gain is lowered
    where its peak (first ``PREVIEW_MAX_S`` s) would pass the original's."""
    if not can_vary(clip):
        raise ValueError("only generator and pattern clips have variations")
    rng = np.random.default_rng(seed)
    ref = peak_level(preview(clip, bpm, domain), domain) if keep_level else 0.0
    out = []
    for _ in range(int(count)):
        var = make_variation(clip, amount, rng)
        if keep_level:
            peak = peak_level(preview(var, bpm, domain), domain)
            if peak > ref + 1e-6 and peak > 0:
                var.gain = round(var.gain * ref / peak, 4)
        out.append(var)
    return out


def describe_changes(original: Clip, variation: Clip, limit: int = 6) -> str:
    """Short text of what changed: "speed 1.2 → 1.6, shape sine → square, …"."""
    a, b = original.source, variation.source
    parts = []
    if isinstance(a, GeneratorSource) and isinstance(b, GeneratorSource):
        from ..generators import get_generator
        gen = get_generator(a.type_id)
        old = gen.merged_params(a.params)
        for spec in gen.param_specs():
            x = old.get(spec.key)
            y = b.params.get(spec.key, x)
            if x != y:
                fx = f"{x:.3g}" if isinstance(x, float) else str(x)
                fy = f"{y:.3g}" if isinstance(y, float) else str(y)
                parts.append(f"{spec.label} {fx} → {fy}")
    if getattr(a, "seed", None) != getattr(b, "seed", None):
        parts.append("new seed")
    if variation.gain != original.gain:
        parts.append(f"gain ×{variation.gain / max(original.gain, 1e-9):.2f}")
    more = len(parts) - limit
    text = ", ".join(parts[:limit])
    return text + (f" (+{more} more)" if more > 0 else "") if parts else "no change"
