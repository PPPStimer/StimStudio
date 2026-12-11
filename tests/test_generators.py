from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from stimstudio.generators import get_generator, list_generators

GENERATORS = list_generators()


@pytest.mark.parametrize("gen_cls", GENERATORS, ids=lambda c: c.type_id)
def test_generator_produces_valid_track(gen_cls):
    n = 160
    track = gen_cls().render(n, gen_cls.default_params(), 1)
    assert track.n == n
    for arr in track.channels:
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
    arr = track.clamp().to_array()
    assert arr.min() >= 0.0 and arr.max() <= 1.0


@pytest.mark.parametrize("gen_cls", [g for g in GENERATORS if g.stochastic],
                         ids=lambda c: c.type_id)
def test_stochastic_generators_are_deterministic(gen_cls):
    a = gen_cls().render(200, {}, 5).to_array()
    b = gen_cls().render(200, {}, 5).to_array()
    np.testing.assert_array_equal(a, b)


def test_parallel_renders_match_sequential():
    """The engine RNG is thread-local: parallel activity renders must not interfere."""
    jobs = [("licks", 1), ("chaos", 2), ("succubus", 3), ("milkmaster", 4)] * 2

    def run(job):
        type_id, seed = job
        return get_generator(type_id).render(400, {}, seed).to_array()

    sequential = [run(j) for j in jobs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(run, jobs))
    for s, p in zip(sequential, parallel):
        np.testing.assert_array_equal(s, p)


def test_segment_boundaries_for_staged_activity():
    gen = get_generator("milkmaster")
    bounds = gen.segment_boundaries(60 * 40, {}, 1)
    assert bounds and bounds == sorted(bounds)
    assert bounds == gen.segment_boundaries(60 * 40, {}, 1)


@pytest.mark.parametrize("type_id", ["licks", "luxury_hj", "penetration", "vibrator", "chaos",
                                     "succubus"])
def test_activities_expose_stages(type_id):
    """Activities with discrete internal changes report stage boundaries."""
    bounds = get_generator(type_id).segment_boundaries(600 * 40, {}, 3)
    assert len(bounds) > 3 and bounds == sorted(bounds)


def test_luxury_hj_bonus_freezes_as_manual():
    from stimstudio.core.render import manual_params_at, segment_stages
    snaps = [manual_params_at("luxury_hj", {}, 0, (a + b) / 2)
             for a, b in segment_stages("luxury_hj", {}, 0, 600.0)]
    assert any(s["bonus"] in ("A", "B") for s in snaps)
    assert all(s["manual"] is True for s in snaps)


STAGED = [g.type_id for g in GENERATORS if g.supports_stage_edit()]


def test_new_staged_generators_are_registered():
    assert {"edging", "stroke", "bounce", "surf"} <= set(STAGED)
    assert len(STAGED) >= 17


@pytest.mark.parametrize("type_id", STAGED)
def test_edited_stage_lengths_are_exact(type_id):
    """Held stages keep going past their natural end; short ones end early."""
    gen = get_generator(type_id)
    kinds = [k for _t, k in gen.stage_plan(60 * 40, {}, 4)]
    params = {"stage_lengths": [5.0, 12.0, 3.0, 8.0], "stage_kinds": kinds}
    bounds = gen.segment_boundaries(60 * 40, params, 4)
    assert bounds[:4] == pytest.approx([5.0, 17.0, 20.0, 28.0])
    out = gen.render(30 * 40, params, 4).to_array()
    assert np.isfinite(out).all() and out[:, :2].max() > 0.05
    assert gen.render(30 * 40, params, 4).to_array().tobytes() == out.tobytes()


def test_free_stages_unchanged_by_stage_support():
    """Without edited lengths a render is the same as before stage editing."""
    gen = get_generator("licks")
    np.testing.assert_array_equal(gen.render(400, {}, 3).to_array(),
                                  gen.render(400, {"stage_lengths": []}, 3).to_array())


def test_moving_a_border_keeps_the_later_stages():
    from stimstudio.core.stages import (border_limits, enable_stage_edit, free_params,
                                        move_border, stage_plan)
    params = enable_stage_edit("penetration", {}, 4, 40.0)
    lengths = params["stage_lengths"]
    assert len(lengths) >= 3 and free_params(params) == {}
    plan = stage_plan("penetration", params, 4, 120.0)
    start2, start3 = plan[2][0], plan[3][0]
    moved = move_border(params, plan, 2, start2 + 1.0)
    new = stage_plan("penetration", moved, 4, 120.0)
    assert new[2][0] == pytest.approx(start2 + 1.0) and new[3][0] == pytest.approx(start3)
    rippled = move_border(params, plan, 2, start2 + 1.0, ripple=True)
    new = stage_plan("penetration", rippled, 4, 120.0)
    assert new[3][0] == pytest.approx(start3 + 1.0)
    lo, hi = border_limits(params, plan, 2, ripple=False)
    clamped = move_border(params, plan, 2, 1e6)
    assert stage_plan("penetration", clamped, 4, 120.0)[2][0] == pytest.approx(hi, abs=0.03)
    assert lo == pytest.approx(plan[1][0] + 0.5)


def test_luxury_hj_bonus_stage_survives_editing():
    from stimstudio.core.stages import enable_stage_edit, stage_plan
    natural = stage_plan("luxury_hj", {}, 0, 120.0)
    assert any(k in ("bonus_A", "bonus_B") for _t, k in natural)
    params = enable_stage_edit("luxury_hj", {}, 0, 110.0)
    edited = stage_plan("luxury_hj", params, 0, 110.0)
    assert [k for _t, k in edited] == [k for _t, k in natural if _t < 110.0][:len(edited)]


def test_triphase_squeeze_breathes_out_and_back():
    from stimstudio.core.triphase import unit_to_xy
    out = get_generator("tri_squeeze").render(8 * 40, {"rate": 0.25, "r_min": 0.0}, 0).to_array()
    x, y = unit_to_xy(out[:, 1]), unit_to_xy(out[:, 2])
    r = np.hypot(x, y)
    assert r[0] < 0.05 and r.max() > 0.9 and r[-1] < 0.1


def test_manual_params_snapshot():
    snap = get_generator("licks").manual_params_at(12 * 40, {}, 2)
    assert snap.get("manual") is True and "speed" in snap


#: Generators that are new in StimStudio (no WaveHowl counterpart).
NEW_GENERATORS = {"noise", "euclid", "ramp", "tri_point", "tri_circle", "tri_pendulum",
                  "tri_spiral", "tri_wander", "tri_electrodes", "tri_lissajous", "tri_rabbit",
                  "tri_attractor", "tri_squeeze"}
NEW_GENERATORS |= {g.type_id for g in GENERATORS
                   if g.__module__.rsplit(".", 1)[-1] in {"stim", "perceptual", "complexity",
                                                          "longform", "scenes"}}


@pytest.mark.parametrize("type_id", [g.type_id for g in GENERATORS
                                     if g.type_id not in NEW_GENERATORS])
def test_parity_with_wavehowl(wavehowl, type_id):
    """Every generator ported from WaveHowl renders bit-identically."""
    from wavehowl.generators import get_generator as wh_get
    params = get_generator(type_id).default_params()
    ours = get_generator(type_id).render(300, params, 11).to_array()
    theirs = wh_get(type_id).render(300, params, 11)
    theirs = np.stack(theirs.channels, axis=1)
    np.testing.assert_array_equal(ours, theirs)
