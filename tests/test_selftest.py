"""The build self-test (``StimStudio --selftest``) and the PyInstaller spec's inputs."""

from pathlib import Path

from stimstudio import selftest

ROOT = Path(__file__).resolve().parent.parent


def test_checks_without_hardware_pass():
    # the checks that need no sound card, GPU or optional package
    for fn in (selftest._check_presets, selftest._check_render,
               selftest._check_soundfile):
        assert fn()


def test_main_reports_to_file(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(selftest, "CHECKS", (
        ("good", lambda: calls.append("good") or "fine"),
        ("bad", lambda: (_ for _ in ()).throw(RuntimeError("broken"))),
    ))
    report = tmp_path / "report.txt"
    assert selftest.main(["StimStudio", "--selftest", str(report)]) == 1
    text = report.read_text(encoding="utf-8")
    assert "ok    good: fine" in text
    assert "FAIL  bad: broken" in text
    assert "1 check(s) failed" in text
    assert calls == ["good"]


def test_spec_inputs_exist():
    spec = (ROOT / "tools" / "StimStudio.spec").read_text(encoding="utf-8")
    assert "console=False" in spec and "exclude_binaries=True" in spec  # onedir, windowed
    for rel in ("StimStudio.pyw", "stimstudio/resources/presets", "stimstudio/resources/qss",
                "stimstudio/gui/ss.svg", "tools/build-requirements.txt", "LICENSE"):
        assert (ROOT / rel).exists(), rel
    reqs = (ROOT / "tools" / "build-requirements.txt").read_text(encoding="ascii")
    pinned = [line for line in reqs.splitlines() if line and not line.startswith("#")]
    assert pinned and all("==" in line for line in pinned)
    assert not any(line.lower().startswith(("scipy", "librosa", "opencv", "pyqt5"))
                   for line in pinned)
