"""StimVid analysis import: ``.stimvid.json`` → tracks, lanes, markers.

The test files are written by hand (StimStudio never imports StimVid).
"""

import json

import numpy as np
import pytest

from stimstudio.core.automation import evaluate
from stimstudio.core.model import GeneratorSource, PulseDataSource
from stimstudio.core.pulse import FS, LANE_KEYS
from stimstudio.generators import get_generator
from stimstudio.io.stimvid_import import (ACTIONS_TRACK, MOTION_TRACK, StimVidImportOptions,
                                          build_import, find_sibling_stimvid, load_stimvid,
                                          simplify_points)

DURATION = 30.0


def _motion(duration=DURATION, fs=40, n=None):
    """Position: 1 Hz strokes; speed high in 0..10 s, low after; confidence
    1 in 0..20 s, 0 after."""
    n = round(duration * fs) if n is None else n
    t = np.arange(n) / fs
    position = 0.5 + 0.5 * np.sin(2 * np.pi * t)
    speed = np.where(t < 10, 2.0, 0.2)
    confidence = np.where(t < 20, 1.0, 0.0)
    tempo = np.where(t < 20, 1.0, 0.0)
    return {"position": position.tolist(), "speed": speed.tolist(),
            "confidence": confidence.tolist(), "tempo_hz": tempo.tolist()}


def _clip(start, end, type_id, params, tempo=1.3, gain=0.85, seed=123456):
    return {"start_s": start, "end_s": end, "tempo_hz": tempo, "gain": gain,
            "generator": {"type_id": type_id, "params": params, "seed": seed}}


def _segments():
    return [
        {"start_s": 0.0, "end_s": 12.5, "action": "oral", "intensity": 2, "confidence": 0.81,
         "source": "model", "tempo_hz": 1.42,
         "clips": [_clip(0.0, 6.0, "bj_megamix", {"manual": True, "speed": 1.3, "stage": "Suck"}),
                   _clip(6.0, 12.5, "bj_megamix",
                         {"manual": True, "speed": 1.9, "stage": "Suck"}, tempo=1.9, seed=7)]},
        {"start_s": 12.5, "end_s": 15.0, "action": "none", "intensity": None,
         "confidence": 0.5, "source": "model", "tempo_hz": None, "clips": []},
        {"start_s": 15.0, "end_s": 22.013, "action": "penetration", "intensity": 3,
         "confidence": 0.7, "source": "labels", "tempo_hz": None,
         "clips": [_clip(15.0, 22.013, "penetration", {"manual": False, "feel": 0.9},
                         tempo=None, gain=1.0, seed=99)]},
        {"start_s": 22.013, "end_s": 30.0, "action": "climax", "intensity": None,
         "confidence": 0.6, "source": "zeroshot", "tempo_hz": None,
         "clips": [_clip(22.013, 30.0, "relentless", {}, tempo=None, gain=0.75, seed=5)]},
    ]


def _doc(version=2, segments=None, **extra):
    doc = {"format": "stimvid", "version": version, "creator": "StimVid 0.4",
           "video": "Movie.mp4", "duration_s": DURATION, "fs": 40, "motion": _motion(),
           "cuts_s": [4.0, 17.5], "windows": [],
           "segments": _segments() if segments is None else segments}
    if version >= 2:
        doc["mapping"] = {"rules": "default", "rules_version": 1}
    doc.update(extra)
    return doc


def _write(tmp_path, doc, name="Movie.stimvid.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.fixture
def v2(tmp_path):
    return load_stimvid(_write(tmp_path, _doc()))


# ── loading ─────────────────────────────────────────────────────────────────
def test_load_v2(v2, tmp_path):
    assert v2.version == 2 and v2.video == "Movie.mp4" and v2.fs == 40
    assert v2.duration_s == DURATION and v2.n_samples == 1200
    for arr in (v2.position, v2.speed, v2.confidence, v2.tempo_hz):
        assert arr.dtype == np.float64 and len(arr) == 1200
    assert v2.cuts_s == [4.0, 17.5] and v2.mapping["rules"] == "default"
    assert [s.action for s in v2.segments] == ["oral", "none", "penetration", "climax"]
    oral = v2.segments[0]
    assert oral.intensity == 2 and oral.source == "model" and oral.tempo_hz == 1.42
    c = oral.clips[0]
    assert (c.type_id, c.params, c.seed, c.gain, c.tempo_hz) == \
        ("bj_megamix", {"manual": True, "speed": 1.3, "stage": "Suck"}, 123456, 0.85, 1.3)
    assert v2.segments[1].intensity is None and v2.segments[1].clips == []
    assert len(v2.clips()) == 4 and v2.path.endswith("Movie.stimvid.json")
    assert v2.action_seconds()["oral"] == pytest.approx(12.5)
    assert v2.warnings == []


def test_load_v1_and_tolerant(tmp_path):
    doc = {"format": "stimvid", "version": 1, "video": "a.mp4", "duration_s": 2.0, "fs": 40,
           "motion": {"position": [0.5] * 81, "speed": [1.0, float("nan")] + [0.0] * 77,
                      "confidence": [1.0] * 80},       # one too many / one too few / missing
           "segments": []}
    path = tmp_path / "a.stimvid.json"
    path.write_text(json.dumps(doc).replace("NaN", "NaN"), encoding="utf-8")
    a = load_stimvid(path)
    assert a.version == 1 and a.segments == [] and a.cuts_s == []
    assert all(len(x) == 80 for x in (a.position, a.speed, a.confidence, a.tempo_hz))
    assert np.all(np.isfinite(a.speed)) and a.speed[1] == 0.0 and a.speed[-1] == 0.0
    assert np.all(a.tempo_hz == 0.0)
    # no duration: taken from the arrays; no fs: 40
    bare = _write(tmp_path, {"format": "stimvid", "version": 1,
                             "motion": {"position": [0.1] * 40}}, "bare.stimvid.json")
    b = load_stimvid(bare)
    assert b.duration_s == pytest.approx(1.0) and b.fs == 40 and b.video == ""


def test_load_errors(tmp_path):
    bad = [({"format": "stimproj", "version": 1}, "not a StimVid"),
           ({"version": 2}, "not a StimVid"),
           ({"format": "stimvid", "version": 3}, "version 3"),
           ({"format": "stimvid"}, "version"),
           ({"format": "stimvid", "version": 2, "fs": 0}, "fs"),
           ([1, 2], "not a StimVid")]
    for i, (doc, msg) in enumerate(bad):
        with pytest.raises(ValueError, match=msg):
            load_stimvid(_write(tmp_path, doc, f"bad{i}.stimvid.json"))
    junk = tmp_path / "junk.stimvid.json"
    junk.write_text("{ nope", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_stimvid(junk)
    with pytest.raises(OSError):
        load_stimvid(tmp_path / "missing.stimvid.json")


def test_malformed_entries_skipped_with_warning(tmp_path):
    segs = _segments()
    segs[0]["clips"].append({"start_s": 1.0, "end_s": 2.0})          # no generator
    segs.append({"action": "oral"})                                   # no times
    a = load_stimvid(_write(tmp_path, _doc(segments=segs)))
    assert len(a.segments) == 4 and len(a.clips()) == 4 and len(a.warnings) == 2
    assert len(build_import(a).warnings) >= 2


def test_find_sibling_stimvid(tmp_path):
    (tmp_path / "Movie.mp4").write_bytes(b"")
    assert find_sibling_stimvid(tmp_path / "Movie.mp4") is None
    (tmp_path / "Movie.funscript").write_text("{}")
    (tmp_path / "Other.stimvid.json").write_text("{}")
    assert find_sibling_stimvid(tmp_path / "Movie.mp4") is None
    (tmp_path / "movie.stimvid.json").write_text("{}")
    found = find_sibling_stimvid(tmp_path / "Movie.mp4")
    assert found is not None and found.lower().endswith("movie.stimvid.json")


# ── build_import ────────────────────────────────────────────────────────────
def _on_grid(t):
    return abs(t * FS - round(t * FS)) < 1e-6


def test_action_clips_placement(v2):
    imp = build_import(v2, StimVidImportOptions(offset_s=2.5, envelope_depth=0.0))
    assert [t.name for t in imp.tracks] == [ACTIONS_TRACK] and imp.tracks[0].lanes is None
    clips = imp.tracks[0].clips
    assert len(clips) == 4
    starts = [c.start_s for c in clips]
    assert starts[0] == pytest.approx(2.5) and starts[1] == pytest.approx(8.5)
    assert starts[2] == pytest.approx(17.5) and starts[3] == pytest.approx(24.525)  # 24.513 → grid
    for c in clips:
        assert _on_grid(c.start_s) and _on_grid(c.length_s) and c.length_s > 0
        assert isinstance(c.source, GeneratorSource)
    for a, b in zip(clips, clips[1:]):                       # touching stays touching
        if a.end_s > b.start_s - 0.5:
            assert a.end_s == pytest.approx(b.start_s, abs=1e-9)
    assert clips[0].end_s == pytest.approx(8.5)
    oral = clips[0]
    assert oral.source.type_id == "bj_megamix" and oral.source.seed == 123456
    assert oral.source.params == {"manual": True, "speed": 1.3, "stage": "Suck"}
    assert oral.gain == pytest.approx(0.85) and oral.name == "oral 1.30 Hz"
    assert clips[2].name == "penetration" and clips[3].source.type_id == "relentless"
    # the import's params are copies
    oral.source.params["speed"] = 9
    assert v2.segments[0].clips[0].params["speed"] == 1.3
    # markers: cuts only by default
    assert imp.markers == [(6.5, "Cut"), (20.0, "Cut")]
    assert not imp.warnings


def test_grid_rounding_no_overlap_or_gap(tmp_path):
    segs = [{"start_s": 0.0, "end_s": 1.013, "action": "oral", "intensity": 1,
             "clips": [_clip(0.0, 1.012, "bj_megamix", {}),
                       _clip(1.012, 1.013, "bj_megamix", {}),          # under one pulse
                       _clip(1.013, 3.0, "bj_megamix", {})]}]
    a = load_stimvid(_write(tmp_path, _doc(segments=segs)))
    clips = build_import(a, StimVidImportOptions(offset_s=0.011)).tracks[0].clips
    assert len(clips) == 2
    assert clips[0].start_s == 0.0 and clips[0].end_s == pytest.approx(clips[1].start_s)
    assert all(_on_grid(c.start_s) and _on_grid(c.end_s) for c in clips)


def test_unknown_generator_skipped(tmp_path):
    segs = _segments()
    segs[0]["clips"][1]["generator"]["type_id"] = "no_such_generator"
    a = load_stimvid(_write(tmp_path, _doc(segments=segs)))
    imp = build_import(a)
    assert len(imp.tracks[0].clips) == 3
    assert any("no_such_generator" in w for w in imp.warnings)
    segs = [dict(s, clips=[dict(c, generator={"type_id": "nope", "params": {}, "seed": 1})
                           for c in s["clips"]]) for s in _segments()]
    imp = build_import(load_stimvid(_write(tmp_path, _doc(segments=segs), "b.stimvid.json")))
    assert [t.name for t in imp.tracks] == []               # actions track omitted
    assert imp.markers and any("nope" in w for w in imp.warnings)


def test_invalid_params_and_triphase_generator(tmp_path):
    """Bad param values (NaN, wrong type, unknown choice) would make the
    generator raise at render time: dropped with a warning, numbers clamped.
    A triphase generator can't play on a standard track: skipped."""
    segs = _segments()
    segs[0]["clips"][0]["generator"]["params"] = {"manual": True, "speed": float("nan"),
                                                  "stage": "Bogus"}
    segs[0]["clips"][1]["generator"]["params"] = {"manual": 1, "speed": 9.0,
                                                  "stage": "Deepthroat", "extra": "kept"}
    segs[2]["clips"][0]["generator"]["params"] = {"manual": True, "speed": "fast",
                                                  "feel": -2}
    segs[3]["clips"][0]["generator"]["type_id"] = "tri_point"
    a = load_stimvid(_write(tmp_path, _doc(segments=segs)))
    imp = build_import(a)
    clips = imp.tracks[0].clips
    assert [c.source.type_id for c in clips] == ["bj_megamix", "bj_megamix", "penetration"]
    assert clips[0].source.params == {"manual": True}
    assert clips[1].source.params == {"manual": True, "speed": 3.0, "stage": "Deepthroat",
                                      "extra": "kept"}
    assert clips[2].source.params == {"manual": True, "feel": 0.5}
    text = " ".join(imp.warnings)
    assert "'speed'" in text and "'stage'" in text and "tri_point" in text
    for clip in clips:                                   # every one renders
        n = round(clip.length_s * FS)
        src = clip.source
        out = get_generator(src.type_id).render(n, src.params, src.seed).to_array()
        assert out.shape == (n, 4) and np.all(np.isfinite(out))


def test_envelope_negative_offset(v2):
    """A video that starts before the timeline: the envelope starts at 0 with
    the value the video has there, nothing at negative times."""
    imp = build_import(v2, StimVidImportOptions(offset_s=-12.0, envelope_depth=0.6))
    env = imp.tracks[0].lanes["amp_l"].envelope
    ts = [t for t, _v in env.points]
    assert ts[0] == 0.0 and min(ts) >= 0.0 and ts[-1] == pytest.approx(DURATION - 12.0)
    assert float(evaluate(env, np.array([3.0]))[0]) == pytest.approx(1 - 0.6 * 0.9, abs=0.03)
    assert imp.tracks[0].clips[0].start_s == 0.0 and imp.tracks[0].clips[0].trim_s > 0


def test_envelope_lanes(v2):
    depth, offset = 0.6, 5.0
    imp = build_import(v2, StimVidImportOptions(offset_s=offset, envelope_depth=depth))
    lanes = imp.tracks[0].lanes
    assert set(lanes) == set(LANE_KEYS)
    left, right = lanes["amp_l"].envelope, lanes["amp_r"].envelope
    assert left is not right and left.points == right.points
    assert lanes["freq_l"].envelope is None and lanes["freq_r"].envelope is None
    assert left.mode == "multiply" and left.interp == "linear" and left.enabled
    ts = np.array([p[0] for p in left.points])
    vs = np.array([p[1] for p in left.points])
    assert np.all(np.diff(ts) > 0)
    assert ts[0] == pytest.approx(offset) and ts[-1] == pytest.approx(offset + DURATION)
    assert vs.min() >= 1 - depth - 1e-9 and vs.max() <= 1 + 1e-9
    assert len(left.points) < DURATION * 4 / 3                  # simplified from 4 Hz
    at = lambda t: float(evaluate(left, np.array([offset + t]))[0])
    assert at(5.0) == pytest.approx(1.0, abs=0.02)              # fast, confident
    assert at(15.0) == pytest.approx(1 - depth * 0.9, abs=0.03)  # slow (0.1 of p95)
    assert at(25.0) == pytest.approx(1.0, abs=0.02)             # no confidence → full
    assert build_import(v2, StimVidImportOptions(envelope_depth=0)).tracks[0].lanes is None


def test_simplify_points():
    t = np.arange(10.0)
    assert simplify_points(t, np.full(10, 0.5), 0.02) == [0, 9]
    v = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1.0])
    keep = simplify_points(t, v, 0.02)
    assert np.allclose(np.interp(t, t[keep], v[keep]), v, atol=0.02)
    assert len(keep) < 10


def test_motion_track(v2):
    imp = build_import(v2, StimVidImportOptions(offset_s=1.0, actions=False, motion_track=True,
                                                cut_markers=False))
    assert [t.name for t in imp.tracks] == [MOTION_TRACK]
    clip = imp.tracks[0].clips[0]
    assert isinstance(clip.source, PulseDataSource) and "Movie.mp4" in clip.source.origin
    data = clip.source.data
    assert data.shape == (1200, 4) and data.dtype == np.float32
    assert clip.start_s == 1.0 and clip.length_s == pytest.approx(30.0)
    assert np.all(data >= 0) and np.all(data <= 1)
    assert data[:800, 0].max() > 0.95 and np.allclose(data[:, 0], data[:, 1])
    assert np.all(data[820:, :2] == 0.0)                        # faded out without confidence
    np.testing.assert_allclose(data[:, 2], 0.3 + 0.5 * np.clip(v2.position, 0, 1), atol=1e-6)
    assert imp.markers == []


def test_motion_track_resampled(tmp_path):
    doc = _doc(fs=20, motion=_motion(fs=20))
    imp = build_import(load_stimvid(_write(tmp_path, doc)),
                       StimVidImportOptions(actions=False, motion_track=True))
    assert imp.tracks[0].clips[0].source.data.shape == (1200, 4)


def test_markers(v2):
    imp = build_import(v2, StimVidImportOptions(offset_s=1.0, actions=False,
                                                segment_markers=True))
    assert imp.tracks == []
    assert [n for _t, n in imp.markers] == ["oral 2", "Cut", "none", "penetration 3", "Cut",
                                            "climax"]
    np.testing.assert_allclose([t for t, _n in imp.markers],
                               [1.0, 5.0, 13.5, 16.0, 18.5, 23.013])


def test_v1_no_actions(tmp_path):
    a = load_stimvid(_write(tmp_path, _doc(version=1, segments=[])))
    imp = build_import(a)
    assert imp.tracks == [] and len(imp.markers) == 2
    assert any("no action segments" in w for w in imp.warnings)
    imp = build_import(a, StimVidImportOptions(motion_track=True))
    assert [t.name for t in imp.tracks] == [MOTION_TRACK] and imp.tracks[0].lanes is None
    imp = build_import(a, StimVidImportOptions(cut_markers=False))
    assert imp.tracks == [] and imp.markers == []
    assert any("nothing to import" in w for w in imp.warnings)


def test_every_generator_clip_renders(v2):
    for clip in build_import(v2).tracks[0].clips:
        n = round(clip.length_s * FS)
        src = clip.source
        out = get_generator(src.type_id).render(n, src.params, src.seed).to_array()
        assert out.shape == (n, 4) and np.all(np.isfinite(out))


# ── GUI ─────────────────────────────────────────────────────────────────────
def test_window_import_and_undo(window, tmp_path):
    path = _write(tmp_path, _doc())
    doc = window.doc
    n_tracks, n_markers = len(doc.project.tracks), len(doc.project.markers)
    opts = StimVidImportOptions(offset_s=3.0, motion_track=True, segment_markers=True)
    added = window.import_stimvid(str(path), options=opts)
    assert [t.name for t in added] == [ACTIONS_TRACK, MOTION_TRACK]
    assert len(doc.project.tracks) == n_tracks + 2
    actions = doc.project.track_by_id(added[0].id)
    assert actions.type == "standard" and len(actions.clips) == 4
    assert actions.clips[0].start_s == pytest.approx(3.0)
    assert actions.lanes["amp_l"].envelope.mode == "multiply"
    assert actions.lanes["amp_l"].envelope is not actions.lanes["amp_r"].envelope
    assert len(doc.project.markers) == n_markers + 6
    assert any(m.name == "Cut" and m.t_s == pytest.approx(7.0) for m in doc.project.markers)
    assert doc.wait_for_render()
    render = doc.last_render
    assert render is not None and np.all(np.isfinite(render.master))
    assert added[0].id in render.tracks
    doc.undo.undo()                                           # one step removes everything
    assert len(doc.project.tracks) == n_tracks and len(doc.project.markers) == n_markers
    doc.undo.redo()
    assert len(doc.project.tracks) == n_tracks + 2


def test_window_import_errors(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: shown.append(a))
    bad = _write(tmp_path, {"format": "stimvid", "version": 9})
    n = len(window.doc.project.tracks)
    assert window.import_stimvid(str(bad), options=StimVidImportOptions()) is None
    assert shown and len(window.doc.project.tracks) == n
    v1 = _write(tmp_path, _doc(version=1, segments=[], cuts_s=[]), "v1.stimvid.json")
    assert window.import_stimvid(str(v1), options=StimVidImportOptions()) == []
    assert len(window.doc.project.tracks) == n and window.doc.undo.count() == 0


def test_dialog_options(qapp, v2):
    from stimstudio.gui.stimvid_import import StimVidImportDialog, analysis_summary
    dlg = StimVidImportDialog(v2, 4.0)
    o = dlg.options()
    assert o.offset_s == 4.0 and o.actions and not o.motion_track and o.cut_markers
    assert o.envelope_depth == pytest.approx(0.5) and not o.segment_markers
    dlg.actions.setChecked(False)
    dlg.motion.setChecked(True)
    dlg.depth.setValue(0.0)
    o = dlg.options()
    assert not o.actions and o.motion_track and o.envelope_depth == 0.0
    text = analysis_summary(v2)
    assert "Movie.mp4" in text and "4 segment(s)" in text and "oral" in text
    dlg.deleteLater()


def test_default_offset_from_video_clip(window, v2):
    from stimstudio.core.model import Clip, Track, VideoFileSource
    assert window.stimvid_offset(v2) == 0.0
    video = Track(name="Video", type="video")
    video.clips.append(Clip(VideoFileSource("C:/media/Movie.mp4", 30.0), start_s=12.0,
                            length_s=30.0))
    window.doc.project.tracks.insert(0, video)
    assert window.stimvid_offset(v2) == 12.0
    video.clips[0].source = VideoFileSource("C:/media/Other.mp4", 30.0)
    assert window.stimvid_offset(v2) == 0.0
    window.doc.project.tracks.remove(video)


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory):
    try:
        import av
    except ImportError:
        pytest.skip("PyAV not installed")
    path = tmp_path_factory.mktemp("stimvid_video") / "Movie.mp4"
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 64, 36, "yuv420p"
        for i in range(50):
            frame = av.VideoFrame.from_ndarray(np.full((36, 64, 3), i * 4, np.uint8),
                                               format="rgb24")
            for pk in s.encode(frame):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    return path


def test_open_video_offers_stimvid(window, tiny_video, tmp_path):
    import shutil
    asked, imported = [], []
    window.import_stimvid = lambda path, options=None: imported.append((path, options))
    # no sibling analysis: nothing asked
    window.open_video(str(tiny_video), ask_funscripts=lambda p: False,
                      ask_stimvid=lambda p: asked.append(p) or True)
    assert asked == [] and imported == []
    folder = tmp_path / "with_analysis"
    folder.mkdir()
    video = folder / "Movie.mp4"
    shutil.copy(tiny_video, video)
    sv = _write(folder, _doc())
    window.open_video(str(video), ask_funscripts=lambda p: False,
                      ask_stimvid=lambda p: asked.append(p) or False)
    assert asked == [str(sv)] and imported == []                 # declined
    clip = window.open_video(str(video), ask_funscripts=lambda p: False,
                             ask_stimvid=lambda p: True)
    assert len(imported) == 1 and imported[0][0] == str(sv)
    assert imported[0][1].offset_s == clip.start_s


def test_open_video_imports_stimvid(window, tiny_video, tmp_path):
    import shutil
    folder = tmp_path / "real"
    folder.mkdir()
    video = folder / "Movie.mp4"
    shutil.copy(tiny_video, video)
    _write(folder, _doc())
    n = len(window.doc.project.tracks)
    window.open_video(str(video), ask_funscripts=lambda p: False, ask_stimvid=lambda p: True)
    names = [t.name for t in window.doc.project.tracks]
    assert ACTIONS_TRACK in names and len(names) == n + 2        # video track + actions
