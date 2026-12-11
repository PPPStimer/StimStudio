"""User generator plugins: trust, loading, isolation, missing generators."""

from __future__ import annotations

import numpy as np
import pytest

from stimstudio.core.model import Clip, GeneratorSource, Project, Track
from stimstudio.core.render import render_clip, render_source
from stimstudio.generators import get_generator, is_registered, list_generators
from stimstudio.generators import plugins

GOOD = '''
import numpy as np
from stimstudio.generators import FS, Generator, ParamSpec, PulseTrack, register

@register
class Ramp(Generator):
    type_id = "test_ramp"
    label = "Test ramp"
    version = "3"

    @classmethod
    def param_specs(cls):
        return [ParamSpec("level", "Level", "float", 0.5, 0.0, 1.0, 0.01)]

    def render(self, n, params, seed=0):
        p = self.merged_params(params)
        a = np.full(n, p["level"], np.float32)
        return PulseTrack(a, a, a, a)
'''


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    m = plugins.PluginManager(tmp_path / "generators", tmp_path / "trust.json")
    m.folder.mkdir()
    monkeypatch.setattr(plugins, "_manager", m)
    yield m
    m.unload()


def write(m, name, code):
    path = m.folder / name
    path.write_text(code, encoding="utf-8")
    return path


def test_untrusted_files_never_run(mgr):
    write(mgr, "evil.py", "raise SystemExit('should not run')\n")
    write(mgr, "ramp.py", GOOD)
    files = {f.name: f for f in mgr.load(True)}
    assert files["ramp.py"].status == plugins.UNTRUSTED
    assert files["evil.py"].status == plugins.UNTRUSTED
    assert not is_registered("test_ramp")
    assert {f.name for f in mgr.pending()} == {"ramp.py", "evil.py"}


def test_trusted_plugin_loads_and_renders(mgr):
    write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    mgr.trust_file("ramp.py")
    files = mgr.load()
    assert files[0].status == plugins.LOADED and files[0].type_ids == ["test_ramp"]
    gen = get_generator("test_ramp")
    assert gen.plugin_file == "ramp.py" and gen.version == "3"
    assert gen.default_params() == {"level": 0.5}
    out = render_source(GeneratorSource("test_ramp", {"level": 0.25}), 40)
    assert out.shape == (40, 4) and np.allclose(out, 0.25)
    assert "test_ramp" in {g.type_id for g in list_generators()}


def test_disabled_plugins_dont_load(mgr):
    write(mgr, "ramp.py", GOOD)
    mgr.load(False)
    mgr.trust_file("ramp.py")
    files = mgr.load(False)
    assert files[0].status == plugins.TRUSTED
    assert not is_registered("test_ramp")


def test_changed_file_must_be_trusted_again(mgr):
    path = write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    mgr.trust_file("ramp.py")
    mgr.load()
    path.write_text(GOOD.replace('"3"', '"4"'), encoding="utf-8")
    files = mgr.load()
    assert files[0].status == plugins.CHANGED
    assert not is_registered("test_ramp")      # the old version is unloaded too


def test_reload_and_revoke_unregister(mgr):
    write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    mgr.trust_file("ramp.py")
    mgr.load()
    assert is_registered("test_ramp")
    mgr.revoke_file("ramp.py")
    mgr.load()
    assert not is_registered("test_ramp")
    assert getattr(get_generator("test_ramp"), "missing", False)


def test_broken_files_are_isolated(mgr):
    write(mgr, "syntax.py", "def broken(:\n")
    write(mgr, "empty.py", "x = 1\n")
    write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    for f in mgr.files:
        mgr.trust_file(f.name)
    files = {f.name: f for f in mgr.load()}
    assert files["syntax.py"].status == plugins.ERROR and "SyntaxError" in files["syntax.py"].error
    assert files["empty.py"].status == plugins.ERROR
    assert files["ramp.py"].status == plugins.LOADED


def test_builtin_type_ids_are_protected(mgr):
    builtin = get_generator("waveform").__class__
    write(mgr, "hijack.py", GOOD.replace("test_ramp", "waveform"))
    mgr.load(True)
    mgr.trust_file("hijack.py")
    files = mgr.load()
    assert files[0].status == plugins.ERROR and "already used" in files[0].error
    assert get_generator("waveform").__class__ is builtin


def test_render_errors_give_silence_and_bad_values_are_fixed(mgr):
    write(mgr, "bad.py", GOOD.replace(
        "        a = np.full(n, p[\"level\"], np.float32)\n",
        "        if p['level'] > 0.9:\n            raise ValueError('boom')\n"
        "        a = np.full(n + 5, p['level'] * 3, np.float32)\n        a[0] = np.nan\n"))
    mgr.load(True)
    mgr.trust_file("bad.py")
    mgr.load()
    out = render_source(GeneratorSource("test_ramp", {"level": 0.5}), 20)
    assert out.shape == (20, 4) and out[0, 0] == 0.0 and np.all(out[1:] == 1.0)
    silent = render_source(GeneratorSource("test_ramp", {"level": 0.95}), 20)
    assert np.all(silent == 0.0)
    assert mgr.errors.count["test_ramp"] == 1 and "boom" in mgr.errors.last["test_ramp"]


def test_template_loads(mgr):
    path = mgr.create_template()
    assert mgr.create_template().name != path.name   # never overwrites
    mgr.load(True)
    mgr.trust_file(path.name)
    files = {f.name: f for f in mgr.load()}
    assert files[path.name].status == plugins.LOADED
    out = render_source(GeneratorSource("my_tidal_wave", {}, 7), 400)
    assert out.shape == (400, 4) and 0.0 <= out.min() and out.max() <= 1.0 and np.ptp(out[:, 0]) > 0.3


def test_missing_generator_plays_saved_render(mgr, tmp_path):
    from stimstudio.io.project_file import load_project, save_project
    write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    mgr.trust_file("ramp.py")
    mgr.load()
    clip = Clip(GeneratorSource("test_ramp", {"level": 0.4}), start_s=0.0, length_s=2.0,
                trim_s=0.5)
    project = Project(tracks=[Track(clips=[clip])])
    path = tmp_path / "p.stimproj"
    save_project(project, path)
    before = render_clip(clip)

    mgr.unload()                                    # a computer without the plugin
    loaded = load_project(path)
    src = loaded.tracks[0].clips[0].source
    assert src.plugin == {"file": "ramp.py", "version": "3"}
    assert src.fallback is not None and len(src.fallback) == 100   # trim + length
    assert np.allclose(render_clip(loaded.tracks[0].clips[0]), before)
    assert get_generator("test_ramp").label == "Missing generator: test_ramp"

    save_project(loaded, path)                      # re-saving keeps the render
    again = load_project(path).tracks[0].clips[0].source
    assert again.fallback is not None and again.params == {"level": 0.4}


def test_missing_generator_without_render_is_silent():
    out = render_source(GeneratorSource("not_installed", {"x": 1}), 30)
    assert out.shape == (30, 4) and not out.any()


def test_preset_of_a_plugin_keeps_its_cache(mgr, tmp_path):
    from stimstudio.io.parthwl import clip_to_part, part_to_clip
    write(mgr, "ramp.py", GOOD)
    mgr.load(True)
    mgr.trust_file("ramp.py")
    mgr.load()
    clip = Clip(GeneratorSource("test_ramp", {"level": 0.7}), length_s=1.0, trim_s=0.25)
    part = clip_to_part(clip, render_source(clip.source, 40, 10))
    assert part["generator"]["plugin"] == {"file": "ramp.py", "version": "3"}
    mgr.unload()
    back = part_to_clip(part)
    assert back.source.plugin["file"] == "ramp.py"
    assert np.allclose(render_clip(back), 0.7)


def test_plugins_dialog(window, qapp, mgr):
    from stimstudio.gui.plugins_dialog import ENABLED_KEY
    from stimstudio.gui.settings import app_settings
    write(mgr, "ramp.py", GOOD)
    app_settings().setValue(ENABLED_KEY, False)
    dlg = window.show_plugins()
    assert not dlg.isModal()
    dlg.reload()
    assert dlg.tree.topLevelItemCount() == 1
    dlg.tree.setCurrentItem(dlg.tree.topLevelItem(0))
    assert dlg.trust_btn.isEnabled()
    mgr.trust_file("ramp.py")
    dlg.enable.setChecked(True)                    # saves the setting and reloads
    try:
        assert app_settings().value(ENABLED_KEY, type=bool)
        assert mgr.files[0].status == plugins.LOADED
        assert window.browser.generators.tree.findItems(
            "Test ramp", pytest.importorskip("PyQt6.QtCore").Qt.MatchFlag.MatchRecursive)
        dlg.create_example()
        assert (mgr.folder / plugins.TEMPLATE_NAME).exists()
    finally:
        dlg.enable.setChecked(False)
        dlg.close()
    assert not is_registered("test_ramp")


def test_inspector_names_a_missing_generator(window, qapp):
    doc = window.doc
    track = next(t for t in doc.project.tracks if t.type == "standard")
    clip = Clip(GeneratorSource("gone_plugin", {"a": 1}, plugin={"file": "gone.py"}),
                start_s=0.0, length_s=1.0)
    track.clips.append(clip)
    doc.notify()
    window.inspector.set_selection([clip.id])
    qapp.processEvents()
    assert "gone_plugin" in window.inspector.gen_combo.currentText()
    assert "gone.py" in window.inspector.no_params.text()
