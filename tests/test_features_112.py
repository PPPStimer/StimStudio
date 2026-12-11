"""Browser search and favourites, clip groups, variations, restim funscript
import, power keys, the session log, .stimzip packages and relative paths in
presets."""

import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt

from stimstudio.core.model import Clip, GeneratorSource, Project, Track
from stimstudio.core.pulse import FS


def flat(level=0.5, start=0.0, length=4.0, name=""):
    src = GeneratorSource("waveform", {"amp_speed": 0, "amp_min": level, "amp_max": level,
                                       "freq_speed": 0, "freq_min": 0.5, "freq_max": 0.5})
    return Clip(src, start_s=start, length_s=length, name=name)


# ── browser: search and favourites ──────────────────────────────────────────
def visible_leaves(tree):
    out = []

    def walk(item, hidden):
        hidden = hidden or item.isHidden()
        if item.childCount() == 0:
            if not hidden and item.data(0, Qt.ItemDataRole.UserRole):
                out.append(item.data(0, Qt.ItemDataRole.UserRole))
        for i in range(item.childCount()):
            walk(item.child(i), hidden)

    for i in range(tree.topLevelItemCount()):
        walk(tree.topLevelItem(i), False)
    return out


def test_matches_every_word():
    from stimstudio.gui.widgets.browser import matches
    assert matches("Burst train burst stim Electrotherapy", "burst electro")
    assert not matches("Burst train", "burst noise")
    assert matches("anything", "")


def test_generator_search(window):
    gens = window.browser.generators
    gens.search.setText("burst")
    from stimstudio.generators import get_generator
    shown = visible_leaves(gens.tree)
    assert shown and "waveform" not in shown
    for type_id in shown:
        gen = get_generator(type_id)
        assert "burst" in f"{gen.label} {gen.type_id}".lower() or "burst" in gen.category
    gens.search.setText("zzzz-no-such")
    assert visible_leaves(gens.tree) == []
    gens.search.setText("")
    assert "waveform" in visible_leaves(gens.tree)


def test_generator_favourites_persist(window, qapp):
    from stimstudio.gui.widgets.browser import FAV_GENERATORS_KEY, GeneratorBrowser, load_favourites
    gens = window.browser.generators
    gens.set_favourite("chaos", True)
    assert gens.fav_group.childCount() == 1 and not gens.fav_group.isHidden()
    assert gens.fav_group.child(0).data(0, Qt.ItemDataRole.UserRole) == "chaos"
    assert "chaos" in load_favourites(FAV_GENERATORS_KEY)
    gens.select("chaos")                      # selects the entry in its own group
    assert gens.tree.currentItem().parent() is not gens.fav_group
    again = GeneratorBrowser()                # a new window sees the favourite
    assert again.fav_group.childCount() == 1
    gens.set_favourite("chaos", False)
    assert gens.fav_group.isHidden()
    again.deleteLater()


def test_preset_search_and_favourites(window):
    presets = window.browser.presets
    all_presets = visible_leaves(presets.tree)
    assert all_presets
    first = all_presets[0]
    presets.set_favourite(first, True)
    assert presets.fav_group.childCount() == 1
    presets.search.setText(Path(first).stem)
    shown = visible_leaves(presets.tree)
    assert first in shown and len(shown) < len(all_presets) + 1
    presets.search.setText("")
    presets.set_favourite(first, False)
    assert presets.fav_group.isHidden()


# ── clip groups ─────────────────────────────────────────────────────────────
@pytest.fixture
def three(window):
    doc = window.doc
    clips = [flat(start=s, name=f"c{s:.0f}") for s in (0.0, 5.0, 10.0)]
    (track,) = doc.add_tracks_with_clips([("grp", clips)])
    window.editor.refresh()
    return track, clips


def test_group_selects_and_moves_together(window, three):
    doc, ed = window.doc, window.editor
    track, (a, b, c) = three
    ed.select_clips([a.id, b.id])
    ed.group_selected()
    assert a.group and a.group == b.group and not c.group
    ed.select_clips([a.id])
    assert set(ed.selected_clip_ids()) == {a.id, b.id}      # the whole group
    ed.select_clips([c.id])
    assert ed.selected_clip_ids() == [c.id]
    doc.undo.undo()
    assert not doc.project.find_clip(a.id)[1].group           # one undo step


def test_alt_click_picks_one_member(window, three):
    ed = window.editor
    _track, (a, b, _c) = three
    ed.select_clips([a.id, b.id])
    ed.group_selected()
    item = ed.clip_items[a.id]

    class Press:
        def button(self):
            return Qt.MouseButton.LeftButton

        def modifiers(self):
            return Qt.KeyboardModifier.AltModifier

        def pos(self):
            return QPointF(item.width / 2, 30)

        def scenePos(self):
            return item.mapToScene(self.pos())

        def accept(self):
            pass

    item.mousePressEvent(Press())
    ed.end_drag(Qt.KeyboardModifier.AltModifier)
    assert ed.selected_clip_ids() == [a.id]


def test_copies_get_their_own_group(window, three):
    doc, ed = window.doc, window.editor
    _track, (a, b, _c) = three
    ed.select_clips([a.id, b.id])
    ed.group_selected()
    dups = doc.duplicate_clips([a.id, b.id])
    assert dups[0].group and dups[0].group == dups[1].group != a.group
    pasted = doc.paste_clips([(_track.id, a.clone()), (_track.id, b.clone())], 30.0)
    assert pasted[0].group == pasted[1].group not in (a.group, dups[0].group)


def test_ungroup_and_save(window, three, tmp_path):
    from stimstudio.io.project_file import load_project, save_project
    doc, ed = window.doc, window.editor
    _track, (a, b, _c) = three
    ed.select_clips([a.id, b.id])
    ed.group_selected()
    save_project(doc.project, tmp_path / "g.stimproj")
    back = load_project(tmp_path / "g.stimproj")
    assert back.find_clip(a.id)[1].group == a.group
    ed.select_clips([a.id])
    ed.ungroup_selected()
    assert not doc.project.find_clip(a.id)[1].group and not doc.project.find_clip(b.id)[1].group
    assert "group" not in doc.project.find_clip(a.id)[1].to_dict()


# ── variations ──────────────────────────────────────────────────────────────
def test_mutate_params_stays_in_range():
    from stimstudio.core.variations import mutate_params
    from stimstudio.generators import get_generator
    gen = get_generator("waveform")
    rng = np.random.default_rng(1)
    base = gen.default_params()
    changed = 0
    for _ in range(20):
        out = mutate_params(gen.param_specs(), base, 0.3, rng)
        for spec in gen.param_specs():
            if spec.kind in ("float", "int") and spec.min is not None:
                assert spec.min <= out[spec.key] <= spec.max
        changed += out != base
    assert changed >= 15
    assert mutate_params(gen.param_specs(), base, 0.0, rng) == base


def test_variations_are_never_louder():
    from stimstudio.core.variations import make_variations, peak_level, preview
    clip = flat(0.4)
    clip.source.params.update(amp_speed=0.5, amp_min=0.1, amp_max=0.4)
    ref = peak_level(preview(clip))
    vars_ = make_variations(clip, 6, 0.5, seed=3, keep_level=True)
    assert len(vars_) == 6 and len({v.id for v in vars_}) == 6
    for v in vars_:
        assert peak_level(preview(v)) <= ref + 1e-4
    loud = make_variations(clip, 6, 0.5, seed=3, keep_level=False)
    assert any(peak_level(preview(v)) > ref + 0.01 for v in loud)


def test_variations_dialog_use_add_evolve(window, three):
    from stimstudio.core.variations import describe_changes
    doc = window.doc
    _track, (a, _b, _c) = three
    dlg = window.show_variations(a.id)
    assert len(dlg.variations) == dlg.count.value() and len(dlg.cells) == dlg.count.value() + 1
    var = dlg.variations[0]
    assert describe_changes(dlg.base, var) != "no change"
    dlg.use(var)
    assert doc.project.find_clip(a.id)[1].source.params == var.source.params
    doc.undo.undo()
    n = len(_track.clips)
    new = dlg.add(dlg.variations[1])
    assert len(doc.project.track_by_id(_track.id).clips) == n + 1
    assert new.start_s == pytest.approx(a.end_s)
    picked = dlg.variations[2]
    dlg.evolve(picked)
    assert dlg._evolved and dlg.base.source.params == picked.source.params
    assert len(dlg.variations) == dlg.count.value()
    dlg.close()


def test_variations_refuse_audio_like_clips(window):
    assert window.show_variations("no-such-clip") is None


# ── restim funscript import ─────────────────────────────────────────────────
def write_axis(path, points):
    path.write_text(json.dumps({"actions": [{"at": t, "pos": p} for t, p in points]}),
                    encoding="utf-8")
    return path


def test_restim_mapping_inverts_alpha_beta(tmp_path):
    from stimstudio.io.funscript import (auto_mapping, funscript_to_pulses, is_restim_set,
                                         load_funscript_axes, restim_siblings)
    a = write_axis(tmp_path / "s.alpha.funscript", [(0, 100), (1000, 100)])   # towards N
    write_axis(tmp_path / "s.beta.funscript", [(0, 50), (1000, 50)])
    write_axis(tmp_path / "s.volume.funscript", [(0, 80), (1000, 80)])
    sibs = restim_siblings(a)
    assert sorted(p.name for p in sibs) == ["s.alpha.funscript", "s.beta.funscript",
                                            "s.volume.funscript"]
    axes = [ax for p in sibs for ax in load_funscript_axes(p)]
    assert is_restim_set(axes)
    pulses = funscript_to_pulses(axes, auto_mapping(axes, "triphase"), FS)
    vol, x, y, freq = pulses[5]
    assert vol == pytest.approx(0.8, abs=0.01)
    assert x == pytest.approx(0.5, abs=0.01)      # beta 0 → centre
    assert y == pytest.approx(0.0, abs=0.01)      # alpha +1 → N at the bottom (y = −1)
    assert freq == pytest.approx(0.5)             # no frequency axis


def test_restim_roundtrip_through_export(tmp_path):
    from stimstudio.core.export import FunscriptSettings, export_mix, written_paths
    from stimstudio.core.render import render_project
    from stimstudio.io.funscript import auto_mapping, funscript_to_pulses, load_funscript_axes
    p = Project(tracks=[Track(name="tri", type="triphase",
                              clips=[Clip(GeneratorSource("tri_circle", {}), length_s=3.0)])])
    fs = FunscriptSettings("separate", 0.0)
    export_mix(p, tmp_path / "x.funscript", funscript=fs)
    paths = [q for q in written_paths(tmp_path / "x.funscript", "funscript", fs, p)
             if q.name.split(".")[1] in ("alpha", "beta", "volume", "pulse_frequency")]
    axes = [ax for q in paths for ax in load_funscript_axes(q)]
    back = funscript_to_pulses(axes, auto_mapping(axes, "triphase"), FS, duration_ms=3000)
    tri = render_project(p).triphase[:len(back)]
    assert np.abs(back[:, 1:3] - tri[:, 1:3]).max() < 0.02      # position (1 % steps)
    assert np.abs(back[:, 0] - tri[:, 0]).max() < 0.02          # volume


def test_restim_set_on_a_standard_track_makes_a_triphase_track(window, tmp_path):
    from stimstudio.io.funscript import auto_mapping, load_funscript_axes
    a = write_axis(tmp_path / "r.alpha.funscript", [(0, 0), (2000, 100)])
    write_axis(tmp_path / "r.beta.funscript", [(0, 100), (2000, 0)])
    n = len(window.doc.project.tracks)
    std = next(t for t in window.doc.project.tracks if t.type == "standard")
    axes = [ax for q in (a, tmp_path / "r.beta.funscript") for ax in load_funscript_axes(q)]
    clip = window.import_funscript([str(a)], start_s=0.0, track_id=std.id,
                                   mapping=auto_mapping(axes, "triphase"))
    assert len(window.doc.project.tracks) == n + 1
    track, _ = window.doc.project.find_clip(clip.id)
    assert track.type == "triphase"
    assert clip.source.data.shape[1] == 4


# ── power keys ──────────────────────────────────────────────────────────────
def test_power_keys_step_ramp_and_drop(window, qapp):
    from PyQt6.QtTest import QTest
    keys, panel = window.power_keys, window.device_panel
    panel.link.setChecked(False)
    panel.limits["a"].setValue(200)
    panel.set_power(0, 0)
    keys.step, keys.rate = 10, 400
    keys.nudge(("a",), +1)
    assert panel.spins["a"].value() < 10 or keys.rate == 0     # ramps, no jump
    for _ in range(150):
        if panel.spins["a"].value() == 10:
            break
        QTest.qWait(20)
    assert panel.spins["a"].value() == 10
    assert panel.spins["b"].value() == 0
    keys.nudge(("a",), -1)
    assert panel.spins["a"].value() == 0                       # down at once
    keys.rate = 0
    keys.nudge(("a", "b"), +1)
    assert (panel.spins["a"].value(), panel.spins["b"].value()) == (10, 10)
    panel.limits["b"].setValue(5)
    keys.nudge(("b",), +1)
    assert panel.spins["b"].value() == 5                       # the max field caps it
    panel.set_power(0, 0)


def test_power_keys_link_and_panic(window, qapp):
    keys, panel = window.power_keys, window.device_panel
    panel.set_power(0, 0)
    panel.limits["a"].setValue(200)
    panel.limits["b"].setValue(200)
    panel.link.setChecked(True)
    keys.step, keys.rate = 4, 10
    keys.nudge(("a",), +1)
    assert keys.timer.isActive() and set(keys.targets) == {"a", "b"}
    window.a_panic.trigger()
    assert not keys.timer.isActive() and not keys.targets
    panel.link.setChecked(False)
    panel.set_power(0, 0)


def test_power_keys_dialog_saves_and_warns(window):
    from stimstudio.gui.power_keys import PowerKeysDialog
    dlg = PowerKeysDialog(window.power_keys, window)
    dlg.edits["a_up"].setKeySequence("Space")          # taken by Play
    assert any("Space" in c for c in dlg.conflicts())
    dlg.edits["a_up"].setKeySequence("Alt+1")
    dlg.step.setValue(7)
    dlg.accept()
    assert window.power_keys.step == 7
    assert window.power_keys.actions["a_up"].shortcut().toString() == "Alt+1"
    dlg2 = PowerKeysDialog(window.power_keys, window)
    dlg2.reset()
    dlg2.accept()
    assert window.power_keys.actions["a_up"].shortcut().toString() == "Alt+Q"


# ── session log ─────────────────────────────────────────────────────────────
def test_run_recorder_and_merge(tmp_path):
    from stimstudio.core.session_log import RunRecorder, SessionLog
    log = SessionLog(tmp_path / "s.json")
    r = RunRecorder("p", "/p.stimproj", "Dry run", now=1000.0)
    r.sample(10, 20, 40, ["Waveform"])
    r.sample(10, 40, 0, ["Waveform", "Chaos"])
    run = r.finish(now=1020.0)
    assert (run.max_a, run.max_b, run.avg_a, run.avg_b) == (40, 40, 30.0, 20.0)
    log.add_run(run)
    r2 = RunRecorder("p", "/p.stimproj", "Audio", now=1100.0)    # 80 s later: same session
    r2.sample(20, 10, 10, ["Noise"])
    log.add_run(r2.finish(now=1120.0, panic=True))
    assert len(log.entries) == 1
    e = log.entries[0]
    assert e.runs == 2 and e.played_s == 40 and e.panic and e.content == ["Waveform", "Chaos",
                                                                           "Noise"]
    assert e.avg_a == pytest.approx(20.0) and e.output == "Dry run, Audio"
    r3 = RunRecorder("p", "/p.stimproj", "Audio", now=99999.0)   # hours later: new one
    r3.sample(5, 1, 1)
    log.add_run(r3.finish(now=100004.0))
    assert len(SessionLog(tmp_path / "s.json").entries) == 2     # saved
    log.set_note(0, "felt great")
    log.export_csv(tmp_path / "s.csv")
    assert "felt great" in (tmp_path / "s.csv").read_text(encoding="utf-8-sig")
    log.delete([0])
    assert len(SessionLog(tmp_path / "s.json").entries) == 1


def test_logger_follows_playback(window, qapp, tmp_path):
    from stimstudio.core.session_log import SessionLog
    from stimstudio.gui import session_log as sl
    logger = window.session_logger
    logger.log = SessionLog(tmp_path / "s.json")
    window.device_panel.set_power(30, 20)
    pb = window.playback
    assert pb.play()
    logger._last -= 5.0               # pretend five seconds passed
    logger.sample()
    pb.panic()
    assert len(logger.log.entries) == 1
    e = logger.log.entries[0]
    assert e.panic and e.max_a == 30 and e.max_b == 20 and e.played_s >= 5
    assert e.content                  # clips of the demo under the playhead
    win = window.show_tool("session_log")
    assert win.table.rowCount() == 1
    win.table.item(0, sl.NOTE_COL).setText("ok")
    assert logger.log.entries[0].note == "ok"
    win.enabled.setChecked(False)
    assert not sl.logging_enabled()
    assert pb.play()
    pb.stop()
    assert logger.recorder is None and len(logger.log.entries) == 1
    win.enabled.setChecked(True)
    window.device_panel.set_power(0, 0)


# ── .stimzip and preset paths ───────────────────────────────────────────────
def project_with_media(tmp_path):
    import soundfile as sf
    media = tmp_path / "elsewhere"
    media.mkdir()
    wav = media / "tone.wav"
    sf.write(str(wav), np.zeros((4000, 2), np.float32), 8000)
    clip = Clip(GeneratorSource("wav", {"path": str(wav)}), length_s=0.5)
    return Project(tracks=[Track(clips=[clip])]), wav


def test_pack_and_unpack(tmp_path):
    from stimstudio.core.package import pack_project, unpack_folder, unpack_project
    from stimstudio.io.project_file import load_project
    project, wav = project_with_media(tmp_path)
    zpath = tmp_path / "out" / "p.stimzip"
    zpath.parent.mkdir()
    info = pack_project(project, zpath, "p")
    assert info["files"] == 1 and not info["missing"]
    with zipfile.ZipFile(zpath) as zf:
        assert sorted(zf.namelist()) == ["media/tone.wav", "p.stimproj"]
        data = json.loads(zf.read("p.stimproj"))
    stored = data["tracks"][0]["clips"][0]["source"]
    assert stored["params"]["path"] == "media/tone.wav"
    assert os.path.normcase(stored["abs_paths"]["param:path"]) == os.path.normcase(str(wav))
    dest = unpack_folder(zpath)
    proj = unpack_project(zpath, dest)
    wav.unlink()                                       # only the packed copy is left
    back = load_project(proj)
    path = back.tracks[0].clips[0].source.params["path"]
    assert Path(path).is_file() and Path(path).parent == dest / "media"
    assert unpack_folder(zpath) != dest                # a second unpack gets a new folder


def test_unpack_refuses_escaping_names(tmp_path):
    from stimstudio.core.package import unpack_project
    z = tmp_path / "evil.stimzip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("p.stimproj", json.dumps(Project().to_dict()))
        zf.writestr("../escape.txt", "x")
        zf.writestr("media/../../escape2.txt", "x")
        zf.writestr("/abs.txt", "x")
        zf.writestr("other/file.txt", "x")
    proj = unpack_project(z, tmp_path / "dest")
    assert proj.name == "p.stimproj"
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "escape2.txt").exists()
    assert not (tmp_path / "dest" / "other").exists()
    bad = tmp_path / "bad.stimzip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("media/x.wav", "x")
    with pytest.raises(ValueError):
        unpack_project(bad, tmp_path / "dest2")


def test_pack_cancel_leaves_nothing(tmp_path):
    from stimstudio.core.media import Cancelled
    from stimstudio.core.package import pack_project
    project, _wav = project_with_media(tmp_path)
    z = tmp_path / "c.stimzip"
    with pytest.raises(Cancelled):
        pack_project(project, z, "c", cancel=lambda: True)
    assert not z.exists() and not list(tmp_path.glob("*.part"))


def test_window_pack_and_open(window, tmp_path, monkeypatch):
    from stimstudio.gui import audio_import
    project, _wav = project_with_media(tmp_path)
    window.doc.project.tracks[0].clips.append(project.tracks[0].clips[0])

    def sync_run(parent, job, title, window_title=""):
        job.run_result = None
        job.signals.done.connect(lambda r: setattr(job, "run_result", r))
        job.run()
        return job.run_result

    monkeypatch.setattr(audio_import, "run_job", sync_run)
    z = tmp_path / "w.stimzip"
    result = window.pack_project(str(z))
    assert result["files"] >= 1 and z.is_file()
    window.doc.undo.setClean()
    window.file_open(str(z))
    assert Path(window.doc.path).suffix == ".stimproj"
    assert Path(window.doc.path).parent == tmp_path / "w"


def test_preset_file_params_are_relative(tmp_path):
    from stimstudio.io.presets import load_preset, save_preset
    project, wav = project_with_media(tmp_path)
    clip = project.tracks[0].clips[0]
    preset = save_preset(clip, tmp_path / "elsewhere" / "p.parthwl")
    stored = json.loads(preset.read_text(encoding="utf-8"))
    assert stored["generator"]["params"]["path"] == "tone.wav"
    assert os.path.normcase(stored["abs_paths"]["path"]) == os.path.normcase(str(wav))
    moved = tmp_path / "moved"
    (tmp_path / "elsewhere").rename(moved)             # the folder moves with its sound
    back = load_preset(moved / "p.parthwl")
    assert Path(back.source.params["path"]) == (moved / "tone.wav").resolve() or \
        os.path.normcase(back.source.params["path"]) == os.path.normcase(str(moved / "tone.wav"))
