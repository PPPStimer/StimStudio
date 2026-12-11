"""Clip time stretch, standard ↔ triphase track conversion, hold to pause and the
watchdog, the PDF report, customizable shortcuts, the tour and the translations."""

import json
import time

import numpy as np
import pytest
from PyQt6.QtGui import QKeySequence

from stimstudio.core.model import (STRETCH_MAX, Clip, GeneratorSource, PulseDataSource,
                                   Track, clamp_stretch, stretchable)
from stimstudio.core.pulse import FS, n_pulses
from stimstudio.core.render import RenderCache, render_clip, render_track, stretch_rows


def wave(length=4.0, start=0.0):
    src = GeneratorSource("waveform", {"amp_speed": 1.0, "amp_min": 0.2, "amp_max": 0.9,
                                       "freq_speed": 0.5, "freq_min": 0.3, "freq_max": 0.7})
    return Clip(src, start_s=start, length_s=length)


# ── clip time stretch ───────────────────────────────────────────────────────
def test_stretch_rows_keeps_the_ends():
    data = np.linspace(0, 1, 40, dtype=np.float32)[:, None].repeat(4, axis=1)
    out = stretch_rows(data, 80)
    assert out.shape == (80, 4)
    assert out[0, 0] == pytest.approx(0.0) and out[-1, 0] == pytest.approx(1.0)
    assert np.all(np.diff(out[:, 0]) >= 0)


def test_stretched_clip_plays_the_source_slower():
    plain = wave(4.0)
    slow = wave(8.0)
    slow.stretch = 2.0
    a = render_clip(plain, RenderCache())
    b = render_clip(slow, RenderCache())
    assert len(b) == n_pulses(8.0) and slow.source_len_s == pytest.approx(4.0)
    # the same content, resampled over twice the time (both ends kept)
    assert np.allclose(b[:, :2], stretch_rows(a, len(b))[:, :2], atol=1e-4)
    assert np.allclose(b[[0, -1], :2], a[[0, -1], :2], atol=1e-4)


def test_stretch_maps_time_both_ways_and_clamps():
    c = wave(6.0, start=2.0)
    c.trim_s = 1.0
    c.stretch = 1.5
    assert c.source_time(c.timeline_time(2.5)) == pytest.approx(2.5)
    assert clamp_stretch(100) == STRETCH_MAX
    assert stretchable(c) and stretchable(Clip(PulseDataSource(np.zeros((4, 4))), 0, 1))


def test_stretch_survives_save_and_parthwl(tmp_path):
    from stimstudio.io.parthwl import clip_to_part, load_parthwl, part_to_clip, save_parthwl
    c = wave(6.0)
    c.stretch = 1.5
    again = Clip.from_dict(json.loads(json.dumps(c.to_dict())))
    assert again.stretch == pytest.approx(1.5)
    assert "stretch" not in wave().to_dict()            # the default is not written
    save_parthwl(tmp_path / "c.parthwl", clip_to_part(c))
    assert part_to_clip(load_parthwl(tmp_path / "c.parthwl")).stretch == pytest.approx(1.5)


def test_split_keeps_the_source_position(window):
    doc = window.doc
    track = doc.project.tracks[0]
    c = wave(8.0, start=100.0)
    c.stretch = 2.0
    doc.add_clip(track.id, c)
    right = doc.split_clips([c.id], 104.0)[0]
    assert right.stretch == pytest.approx(2.0)
    assert right.trim_s == pytest.approx(c.trim_s + 4.0 / 2.0)


def test_inspector_stretch_spin(window, qapp):
    doc = window.doc
    track = doc.project.tracks[0]
    c = wave(4.0, start=120.0)
    doc.add_clip(track.id, c)
    window.editor.select_clips([c.id])
    qapp.processEvents()
    spin = window.inspector.stretch
    assert spin.isEnabled()
    spin.setValue(200)
    qapp.processEvents()
    clip = doc.project.find_clip(c.id)[1]
    assert clip.stretch == pytest.approx(2.0)
    assert clip.length_s == pytest.approx(8.0)


# ── standard ↔ triphase ─────────────────────────────────────────────────────
def test_convert_track_roundtrip_keeps_the_levels():
    from stimstudio.core.track_convert import convert_track
    t = Track(name="T", clips=[wave(4.0)])
    n = n_pulses(4.0)
    tri, scale = convert_track(t, "triphase")
    back, _ = convert_track(tri, "standard")
    a = render_track(t, n).pulses
    b = render_track(back, n).pulses
    assert tri.type == "triphase" and back.type == "standard"
    assert np.allclose(a[:, :2] * scale, b[:, :2], atol=1e-3)


def test_convert_track_scales_when_both_channels_are_full():
    from stimstudio.core.track_convert import convert_track
    full = Clip(PulseDataSource(np.tile(np.array([1.0, 1.0, 0.5, 0.5], np.float32),
                                        (FS * 2, 1))), 0.0, 2.0)
    _, scale = convert_track(Track(name="F", clips=[full]), "triphase")
    assert 0 < scale < 1


def test_convert_track_command_mutes_the_original(window, qapp):
    doc = window.doc
    src = doc.project.tracks[0]
    count = len(doc.project.tracks)
    new = window.convert_track(src.id, mode="levels")
    assert new is not None
    assert len(doc.project.tracks) == count + 1
    assert doc.project.track_by_id(src.id).muted
    assert doc.project.tracks[1].type == "triphase"
    doc.undo.undo()
    assert len(doc.project.tracks) == count and not doc.project.track_by_id(src.id).muted


# ── hold to pause and the watchdog ──────────────────────────────────────────
def test_controls_hold_fades_down_and_back():
    from stimstudio.outputs.base import Controls
    c = Controls(power_a=100, power_b=100)
    assert c.effective_a == 100
    held = c.with_hold(True, now=10.0)
    assert held.level(10.0) == pytest.approx(1.0)
    assert held.level(10.0 + held.hold_down_s) == pytest.approx(0.0)
    released = held.with_hold(False, now=20.0)
    assert released.level(20.0) == pytest.approx(0.0)
    assert released.level(20.0 + released.hold_up_s / 2) == pytest.approx(0.5, abs=0.01)
    assert released.level(20.0 + released.hold_up_s) == pytest.approx(1.0)
    assert Controls(power_a=100, frozen=True).effective_a == 0


def test_watchdog_freezes_a_stalled_output(window, qapp):
    from stimstudio.gui.watchdog import Watchdog
    pb = window.playback

    class Fake:                                   # a playing output, without a device
        playing = True
        source = pb.source

        def __init__(self):
            self.panicked = False

        def panic(self):
            self.panicked = True

    fake = Fake()
    dog = Watchdog(fake, timeout_s=3.0)
    try:
        tripped = []
        dog.tripped.connect(tripped.append)
        now = time.monotonic()
        assert not dog.check(now + 1.0)            # still in time
        assert dog.check(now + 5.0)                # stalled → frozen
        assert pb.source.controls.frozen
        dog._heartbeat()                           # the GUI is back
        assert fake.panicked and not pb.source.controls.frozen
        assert tripped and tripped[0] > 3.0
    finally:
        dog.shutdown()
        pb.source.set_controls(frozen=False)


def test_hold_key_and_button(window, qapp):
    keys = window.power_keys
    keys.set_hold(True)
    assert window.playback.source.controls.hold
    assert window.hold_button.isDown()
    keys.set_hold(False)
    assert not window.playback.source.controls.hold


# ── PDF report ──────────────────────────────────────────────────────────────
def test_report_stats_and_pdf(window, qapp, tmp_path):
    from stimstudio.core.render import render_project
    from stimstudio.io.report_pdf import project_stats
    doc = window.doc
    stats = project_stats(doc.project, render_project(doc.project, doc.cache))
    assert stats.duration_s > 0 and stats.tracks
    pdf = tmp_path / "report.pdf"
    assert window.export_report(str(pdf)) == str(pdf)
    for _ in range(200):
        qapp.processEvents()
        if pdf.exists():
            break
        time.sleep(0.05)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 5000
    assert not (tmp_path / "report.pdf.part").exists()


# ── shortcuts ───────────────────────────────────────────────────────────────
def test_shortcuts_set_reset_and_conflicts(window, qapp):
    from stimstudio.gui import shortcuts as sc
    cmds = {c.id: c for c in sc.commands(window)}
    play = next(c for c in cmds.values() if c.action is window.a_play)
    old = sc.keys_of(play.action)
    sc.set_keys(play, ["Ctrl+Shift+P"])
    assert play.action.shortcut() == QKeySequence("Ctrl+Shift+P")
    sc.apply_saved(window)                         # the saved key comes back
    assert play.action.shortcut() == QKeySequence("Ctrl+Shift+P")
    other = next(c for c in cmds.values() if c.action is window.a_stop)
    sc.set_keys(other, ["Ctrl+Shift+P"])
    assert "Ctrl+Shift+P" in sc.conflicts(list(cmds.values()))
    sc.reset(play)
    sc.reset(other)
    assert sc.keys_of(play.action) == old
    panic = next(c for c in cmds.values() if c.locked)
    assert QKeySequence("Esc") in panic.action.shortcuts()


def test_shortcut_editor_reset_all(window, qapp):
    from stimstudio.gui import shortcuts as sc
    editor = window.show_shortcut_editor()
    play = editor.command(next(c.id for c in editor.commands if c.action is window.a_play))
    default = sc.keys_of(play.action)
    sc.set_keys(play, ["Ctrl+Alt+F12"])
    editor.reset_all()
    assert sc.keys_of(play.action) == default
    editor.close()


# ── tour ────────────────────────────────────────────────────────────────────
def test_tour_walks_every_step(window, qapp):
    from stimstudio.gui import tour as tr
    from stimstudio.gui.settings import app_settings
    app_settings().remove(tr.DONE_KEY)
    assert tr.first_start(window)
    t = window.show_tour()
    for i in range(len(tr.STEPS)):
        t.go(i)
        qapp.processEvents()
        assert t.index == i
        if tr.STEPS[i].target:
            assert t.target_rect(tr.STEPS[i].target) is not None, tr.STEPS[i].target
    assert t.demo_btn.isVisible()
    t.close()
    qapp.processEvents()
    assert not tr.first_start(window)


# ── translations ────────────────────────────────────────────────────────────
@pytest.fixture
def lang():
    from stimstudio import i18n
    yield i18n
    i18n.load("en")


def test_translate_exact_padding_and_patterns(lang):
    lang.use("xx", {"Snap": "Raster", "Track {0}": "Spur {0}",
                    "{0} of {1} clips": "{1} Clips, davon {0}", "Pulse": "Puls"})
    assert lang.translate("Snap") == "Raster"
    assert lang.translate("  Snap ") == "  Raster "
    assert lang.translate("Track 3") == "Spur 3"
    assert lang.translate("2 of 5 clips") == "5 Clips, davon 2"
    assert lang.translate("Track Pulse") == "Spur Puls"        # pieces are translated too
    assert lang.translate("unknown") == "unknown"
    lang.load("en")
    assert lang.translate("Snap") == "Snap"


def test_catalogs_are_complete_and_keep_placeholders(lang):
    import re
    ph = re.compile(r"\{\d+\}")
    for code in ("ru", "de", "es", "zh", "ja"):
        path = lang.CATALOG_DIR / f"{code}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert len(data) > 1500, code
        for src, dst in data.items():
            assert sorted(ph.findall(src)) == sorted(ph.findall(dst)), (code, src)
        assert lang.load(code) == len(data)
    assert lang.translate("&File") == "&Файл" if lang.load("ru") else True


def test_language_menu_saves_the_choice(window, qapp, lang):
    from stimstudio.gui.settings import app_settings
    window._set_language("de")
    assert app_settings().value(lang.SETTING_KEY) == "de"
    window._set_language("")
    assert app_settings().value(lang.SETTING_KEY) == ""
