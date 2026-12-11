"""Community projects: fingerprint, index, matching, cache, download, install,
publishing and the repository template's validator."""

from __future__ import annotations

import hashlib
import sys
import urllib.parse
import zipfile
from pathlib import Path

import pytest

from stimstudio.core.model import Clip, GeneratorSource, Project, Track, VideoFileSource
from stimstudio.io import community as cm

ROOT = Path(__file__).resolve().parent.parent


def fake_video(path: Path, size: int = 3 * 1024 * 1024 + 17, seed: int = 1) -> Path:
    import numpy as np
    path.write_bytes(np.random.default_rng(seed).integers(0, 256, size, dtype=np.uint8).tobytes())
    return path


def test_fingerprint_reads_three_chunks(tmp_path):
    v = fake_video(tmp_path / "a.mp4")
    fp = cm.fingerprint(v)
    assert len(fp) == 64 and fp == cm.fingerprint(v)
    data = bytearray(v.read_bytes())
    data[len(data) // 2 - 10] ^= 1          # inside the middle chunk
    (tmp_path / "b.mp4").write_bytes(bytes(data))
    assert cm.fingerprint(tmp_path / "b.mp4") != fp
    data = bytearray(v.read_bytes())
    data[1024 * 1024 + 5] ^= 1              # between the chunks: same fingerprint
    (tmp_path / "c.mp4").write_bytes(bytes(data))
    assert cm.fingerprint(tmp_path / "c.mp4") == fp
    small = tmp_path / "s.mp4"
    small.write_bytes(b"tiny")
    assert len(cm.fingerprint(small)) == 64


def entry(**kw):
    base = dict(id="x", title="X", project_url="projects/x.stimzip")
    base.update(kw)
    return cm.Entry(**base)


def test_index_round_trip_and_bad_rows(tmp_path):
    rows = [entry(id="a", tags=["slow", "beat"], rating=4.5, votes=3, video_duration_s=61.0)]
    path = tmp_path / "index.csv"
    cm.write_index(rows, path)
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == ",".join(cm.COLUMNS)
    text += "no-url-row,T\n,missing id,,,,,,projects/y.stimzip\n"
    parsed = cm.parse_index("\ufeff" + text)
    assert [e.id for e in parsed] == ["a"]
    assert parsed[0].tags == ["slow", "beat"] and parsed[0].rating == 4.5


def test_match_exact_then_fuzzy_by_rating(tmp_path):
    v = cm.VideoInfo.of(fake_video(tmp_path / "My Video.mp4"), 120.0)
    entries = [
        entry(id="low", video_fingerprint=v.fingerprint, rating=2.0, votes=50),
        entry(id="high", video_fingerprint=v.fingerprint, rating=4.8, votes=5),
        entry(id="tie", video_fingerprint=v.fingerprint, rating=4.8, votes=9),
        entry(id="fuzzy-name", video_duration_s=120.3, video_name="my_video.mkv", rating=5),
        entry(id="fuzzy-size", video_duration_s=119.6, video_size=v.size, rating=1),
        entry(id="far", video_duration_s=121.0, video_name="My Video.mp4"),
        entry(id="other", video_duration_s=120.0, video_name="else.mp4"),
    ]
    found = cm.match(entries, v)
    assert [e.id for e in found] == ["tie", "high", "low", "fuzzy-name", "fuzzy-size"]
    assert found[0].match == cm.EXACT and found[-1].match == cm.FUZZY


def test_version_check():
    assert cm.needs_newer_app(entry(app_version="1.2.0"), "1.1.1")
    assert not cm.needs_newer_app(entry(app_version="1.1.1"), "1.1.1")
    assert not cm.needs_newer_app(entry(app_version=""), "1.0.0")


class FakeNet:
    def __init__(self, body=b"", etag='"v1"'):
        self.body, self.etag, self.calls = body, etag, []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if headers.get("If-None-Match") == self.etag:
            return 304, {}, b""
        return 200, {"ETag": self.etag}, self.body


def test_index_cache_daily_and_etag(tmp_path):
    now = [1000.0]
    net = FakeNet(b"id,title,project_url\na,A,projects/a.stimzip\n")
    cache = cm.IndexCache(tmp_path, net, lambda: now[0])
    assert "a,A" in cache.text("https://x/index.csv")
    assert "a,A" in cache.text("https://x/index.csv")          # fresh: no request
    assert len(net.calls) == 1
    now[0] += cm.CACHE_MAX_AGE_S + 1
    cache.text("https://x/index.csv")                          # stale: conditional GET
    assert net.calls[-1][1] == {"If-None-Match": '"v1"'} and len(net.calls) == 2

    def offline(url, headers):
        raise OSError("offline")
    cache.getter = offline
    assert "a,A" in cache.text("https://x/index.csv", force=True)   # falls back to the copy
    with pytest.raises(OSError):
        cm.IndexCache(tmp_path / "empty", offline).text("https://x/index.csv")


def test_package_url_rules():
    assert cm.package_url(entry(project_url="projects/a b.stimzip"), "o/r") == \
        "https://raw.githubusercontent.com/o/r/main/projects/a%20b.stimzip"
    assert cm.package_url(entry(project_url="https://h/p.stimzip")) == "https://h/p.stimzip"
    for bad in ("http://h/p.stimzip", "../secret", "file:///c:/x"):
        with pytest.raises(ValueError):
            cm.package_url(entry(project_url=bad))


def make_project(video: Path, with_audio: Path | None = None) -> Project:
    tracks = [Track(name="Video", type="video",
                    clips=[Clip(VideoFileSource(str(video), 30.0), length_s=30.0)]),
              Track(name="Stim", clips=[Clip(GeneratorSource("waveform", {}), length_s=10.0)])]
    if with_audio is not None:
        from stimstudio.core.model import AudioFileSource
        tracks.append(Track(name="Mod", type="audio_mod",
                            clips=[Clip(AudioFileSource(str(with_audio)), length_s=5.0)]))
    p = Project(tracks=tracks)
    p.meta["safety_no_prompt"] = True
    return p


def test_publish_package_has_no_video_and_no_local_paths(tmp_path):
    (tmp_path / "secret folder").mkdir()
    video = fake_video(tmp_path / "secret folder" / "clip.mp4")
    audio = tmp_path / "secret folder" / "song.wav"
    audio.write_bytes(b"RIFF....")
    out = tmp_path / "pub.stimzip"
    result = cm.pack_for_community(make_project(video, audio), out, "pub")
    assert result["files"] == 0 and result["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == ["pub.stimproj"]
        text = zf.read("pub.stimproj").decode("utf-8")
    assert "secret folder" not in text and "clip.mp4" in text and "song.wav" in text


def test_download_verifies_and_install_relinks(tmp_path):
    from stimstudio.io.project_file import load_project
    video = fake_video(tmp_path / "theirs.mp4")
    pkg = tmp_path / "p.stimzip"
    cm.pack_for_community(make_project(video), pkg, "p")
    body = pkg.read_bytes()
    good = entry(id="p1", sha256_package=hashlib.sha256(body).hexdigest())
    net = lambda url, headers: (200, {}, body)  # noqa: E731
    with pytest.raises(ValueError, match="checksum"):
        cm.download_package(entry(id="p1", sha256_package="0" * 64), tmp_path / "d.stimzip", net)
    assert not (tmp_path / "d.stimzip").exists()
    with pytest.raises(ValueError):
        cm.download_package(entry(id="p1", sha256_package=""), tmp_path / "d.stimzip", net)
    got = cm.download_package(good, tmp_path / "dl" / "d.stimzip", net)

    (tmp_path / "videos").mkdir()
    mine = fake_video(tmp_path / "videos" / "my copy.mp4")
    proj_path = cm.install(good, got, mine)
    assert proj_path.parent.parent == mine.parent and "community p1" in proj_path.parent.name
    project = load_project(proj_path)
    assert Path(project.video_track().clips[0].source.path) == mine
    assert "safety_no_prompt" not in project.meta
    again = cm.install(good, got, mine)                 # never overwrites the first
    assert again.parent != proj_path.parent


def test_issue_url_is_prefilled(tmp_path):
    v = cm.VideoInfo.of(fake_video(tmp_path / "v.mp4"), 42.5)
    e = cm.submission_entry("My Great Project", "me", v, "a" * 64, "1.1.1", ["slow"])
    assert e.id == "my-great-project-aaaaaaaa" and e.project_url.endswith(".stimzip")
    url = cm.issue_url(e, "notes here", "o/r")
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert url.startswith("https://github.com/o/r/issues/new?")
    assert q["title"] == ["[project] My Great Project"]
    assert v.fingerprint in q["body"][0] and "notes here" in q["body"][0]


@pytest.fixture
def validator():
    sys.path.insert(0, str(ROOT / "tools" / "community_repo" / "scripts"))
    import validate_package
    yield validate_package
    sys.path.pop(0)


def test_repo_validator(tmp_path, validator):
    video = fake_video(tmp_path / "v.mp4")
    pkg = tmp_path / "ok.stimzip"
    cm.pack_for_community(make_project(video), pkg, "ok")
    v = cm.VideoInfo.of(video, 30.0)
    e = cm.submission_entry("Ok", "me", v, hashlib.sha256(pkg.read_bytes()).hexdigest(), "1.1.1")
    row = cm._csv_line(e.to_row())
    assert validator.main([str(pkg), "--row", row, "--json", str(tmp_path / "r.json")]) == 0
    import json
    result = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert result["ok"] and "high" in result["safety"]

    bad = tmp_path / "bad.stimzip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("x.stimproj", '{"tracks": []}')
        zf.writestr("media/movie.mp4", b"0")
        zf.writestr("../evil.txt", b"0")
    assert validator.main([str(bad)]) == 1
    assert validator.main([str(pkg), "--row", row.replace(e.sha256_package, "b" * 64)]) == 1


def test_community_dialog_and_notice(window, qapp, tmp_path, monkeypatch):
    from stimstudio.gui import community_dialog as cd
    from stimstudio.gui.settings import app_settings
    video = fake_video(tmp_path / "v.mp4")
    info = cm.VideoInfo.of(video, 30.0)
    found = [entry(id="e1", title="Best", author="a", rating=4.0, votes=2,
                   video_fingerprint=info.fingerprint, match=cm.EXACT, app_version="9.0.0")]
    app_settings().setValue(cd.ENABLED_KEY, False)
    assert cd.lookup_on_open(window, str(video), 30.0) is None      # opt-in
    cd.show_notice(window, info, found)
    btn = window._community_notice
    assert btn is not None and "1" in btn.text()
    opened = {}
    monkeypatch.setattr(window, "open_community_project",
                        lambda e, path: opened.setdefault("e", (e.id, path)))
    btn.click()
    qapp.processEvents()
    dlg = window._community_dialog
    assert not dlg.isModal() and dlg.tree.topLevelItemCount() == 1
    assert "⚠" in dlg.tree.topLevelItem(0).text(5)                  # newer app
    monkeypatch.setattr(cd.QMessageBox, "question",
                        lambda *a, **k: cd.QMessageBox.StandardButton.Yes)
    dlg.download_current()
    assert opened["e"] == ("e1", str(video))
    dlg.enable.setChecked(True)
    assert cd.community_enabled()
    dlg.enable.setChecked(False)
    dlg.close()


def test_open_community_project_sets_power_to_zero(window, qapp, tmp_path, monkeypatch):
    from stimstudio.gui import community_dialog as cd
    video = fake_video(tmp_path / "v.mp4")
    pkg = tmp_path / "p.stimzip"
    cm.pack_for_community(make_project(video), pkg, "p")
    body = pkg.read_bytes()
    e = entry(id="z9", title="Z", sha256_package=hashlib.sha256(body).hexdigest())
    monkeypatch.setattr(cd.community, "download_package",
                        lambda entry, dest, repo=None: Path(dest).write_bytes(body) or Path(dest))
    window.device_panel.set_power(5, 5)
    window.doc.undo.setClean()
    path = window.open_community_project(e, str(video))
    assert path and Path(window.doc.path) == Path(path)
    assert window.device_panel.spins["a"].value() == 0
    assert window.device_panel.spins["b"].value() == 0
    window.doc.undo.setClean()
