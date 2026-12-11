"""Stage-length editing for staged activities.

A staged activity (Howl activities, scenes, physical models) runs through
stages on its own. With edited stage lengths its params carry

* ``stage_lengths`` — seconds per stage from the start of the activity;
* ``stage_kinds`` — what each stage was (only some activities need it).

The activity then holds every stage until its border, even past its natural
end (the simulation keeps going), and moves on to the next stage there, also
early. Stages after the last edited one run free again (see
``generators.activities.ActivityGenerator``).
"""

from __future__ import annotations

from .pulse import FS, n_pulses

STAGE_KEYS = ("stage_lengths", "stage_kinds")
#: How far past the clip end the stages are looked for when editing starts (s).
PLAN_MARGIN_S = 120.0


def _generator(type_id: str):
    from ..generators import get_generator  # lazy: populates the registry
    return get_generator(type_id)


def _min_stage_s() -> float:
    from ..generators.activities import MIN_STAGE_S
    return MIN_STAGE_S


def supports_stage_edit(type_id: str) -> bool:
    return _generator(type_id).supports_stage_edit()


def is_stage_edited(params: dict) -> bool:
    return bool(params.get("stage_lengths"))


def free_params(params: dict) -> dict:
    """*params* without the edited stage lengths (the stages run free)."""
    return {k: v for k, v in params.items() if k not in STAGE_KEYS}


def stage_plan(type_id: str, params: dict, seed: int,
               horizon_s: float) -> list[tuple[float, object]]:
    """``(start_s, kind)`` of each stage up to *horizon_s*, the first at 0."""
    return _generator(type_id).stage_plan(n_pulses(horizon_s), params, int(seed))


def _snap(t: float) -> float:
    return round(t * FS) / FS


def enable_stage_edit(type_id: str, params: dict, seed: int, upto_s: float) -> dict | None:
    """*params* with the current stages written down as edited lengths: every
    stage that starts before *upto_s* (the end of the clip in source time).
    ``None`` if the activity has no stage border before then."""
    horizon = upto_s + PLAN_MARGIN_S
    plan = stage_plan(type_id, free_params(params), seed, horizon)
    if len(plan) < 2 or plan[1][0] >= upto_s:
        return None
    starts = [t for t, _k in plan]
    kept = [i for i, t in enumerate(starts) if t < upto_s]
    ends = starts[1:] + [horizon]
    lengths = [round(ends[i] - starts[i], 4) for i in kept]
    kinds = [k for _t, k in plan[:len(lengths) + 1]]
    return {**params, "stage_lengths": lengths, "stage_kinds": kinds}


def _extend(lengths: list, kinds: list, plan, upto: int) -> None:
    """Grow the edited lengths from the current plan so they cover stages
    ``0..upto`` (as far as the plan knows their ends)."""
    starts = [t for t, _k in plan]
    while len(lengths) <= upto and len(lengths) + 1 < len(starts):
        k = len(lengths)
        lengths.append(round(starts[k + 1] - starts[k], 4))
    while len(kinds) < len(lengths) + 1 and len(kinds) < len(plan):
        kinds.append(plan[len(kinds)][1])


def border_limits(params: dict, plan, index: int, ripple: bool) -> tuple[float, float]:
    """Where the border at the start of stage *index* (≥ 1) may go: each stage
    keeps ``MIN_STAGE_S``; with *ripple* the later stages move along."""
    lengths = list(params.get("stage_lengths") or [])
    kinds = list(params.get("stage_kinds") or [])
    _extend(lengths, kinds, plan, index)
    start = sum(lengths[:index - 1])
    lo = start + _min_stage_s()
    if ripple or index >= len(lengths):
        return lo, float("inf")
    return lo, start + lengths[index - 1] + lengths[index] - _min_stage_s()


def move_border(params: dict, plan, index: int, t: float, ripple: bool = False) -> dict:
    """*params* with the border at the start of stage *index* (≥ 1) moved to
    *t* (source seconds). Without *ripple* only the two stages around the
    border change; with it the later borders shift by the same amount.
    *plan* is the clip's current stage plan: borders past the edited ones
    become edited when they are moved."""
    lengths = list(params.get("stage_lengths") or [])
    kinds = list(params.get("stage_kinds") or [])
    _extend(lengths, kinds, plan, index)
    if index < 1 or index > len(lengths):
        return params
    lo, hi = border_limits({"stage_lengths": lengths}, plan, index, ripple)
    t = _snap(min(max(t, lo), hi))
    delta = t - sum(lengths[:index])
    lengths[index - 1] = round(lengths[index - 1] + delta, 4)
    if not ripple and index < len(lengths):
        lengths[index] = round(lengths[index] - delta, 4)
    return {**params, "stage_lengths": lengths, "stage_kinds": kinds}
