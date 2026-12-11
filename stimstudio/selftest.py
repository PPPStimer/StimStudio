"""``StimStudio --selftest [REPORT.txt]``: check that a build has what it needs.

Used on the frozen (PyInstaller) build by ``tools/build_exe.py``, and works the
same from the sources. Each check prints ``ok`` or ``FAIL`` with a detail; the
exit code is the number of failed checks (0 = all good). Nothing is played, no
window is shown, the network isn't used and no setting is written.
"""

from __future__ import annotations

import io
import os
import sys
import traceback
from pathlib import Path

MIN_PRESETS = 20
_app = None  # the QApplication: a local one would be collected after its check


def _check_presets() -> str:
    from .core.render import RenderCache, render_clip
    from .io.presets import BUNDLED_DIR, list_presets, load_preset

    found = list_presets(BUNDLED_DIR)
    if len(found) < MIN_PRESETS:
        raise RuntimeError(f"{len(found)} built-in presets in {BUNDLED_DIR}")
    pulses = render_clip(load_preset(found[0]), RenderCache())
    if len(pulses) == 0:
        raise RuntimeError(f"{found[0].name} renders nothing")
    return f"{len(found)} built-in presets"


def _check_render() -> str:
    from .core.render import RenderCache, render_master
    from .demo import build_demo_project

    master = render_master(build_demo_project(), RenderCache())
    if len(master) == 0:
        raise RuntimeError("the demo project renders nothing")
    return f"demo project: {len(master)} pulses"


def _check_soundfile() -> str:
    import numpy as np
    import soundfile as sf

    tone = (0.5 * np.sin(np.arange(4800) / 10.0)).astype(np.float32)
    done = []
    for fmt in ("WAV", "FLAC", "OGG", "MP3"):
        buf = io.BytesIO()
        sf.write(buf, tone, 48000, format=fmt)
        buf.seek(0)
        data, rate = sf.read(buf, dtype="float32")
        if rate != 48000 or len(data) == 0:
            raise RuntimeError(f"{fmt} doesn't read back")
        done.append(fmt)
    return f"libsndfile {sf.__libsndfile_version__}: {', '.join(done)}"


def _check_sounddevice() -> str:
    import sounddevice as sd

    devices = sd.query_devices()
    outs = sum(1 for d in devices if d["max_output_channels"] > 0)
    return f"{sd.get_portaudio_version()[1]}; {outs} output device(s)"


def _check_soxr() -> str:
    import numpy as np

    from .audio.loader import resample

    out = resample(np.zeros((4410, 2), np.float32), 44100, 48000)
    if out.shape != (4800, 2):
        raise RuntimeError(f"resample gave {out.shape}")
    import soxr  # noqa: F401  (the fast path above must not be the fallback)
    return "soxr"


def _check_pyav() -> str:
    import av

    missing = [c for c in ("h264", "aac", "mp3") if c not in av.codecs_available]
    if missing:
        raise RuntimeError(f"no decoder for {', '.join(missing)}")
    return f"PyAV {av.__version__}, {len(av.codecs_available)} codecs"


def _check_ssl() -> str:
    import ssl

    n = len(ssl.create_default_context().get_ca_certs())
    if n == 0:
        raise RuntimeError("no CA certificates: the update check can't verify GitHub")
    return f"{n} CA certificates"


def _check_outputs() -> str:
    from .outputs import OUTPUTS

    missing = [i.key for i in OUTPUTS if i.missing]
    if missing:
        raise RuntimeError(f"unavailable outputs: {', '.join(missing)}")
    import importlib
    for i in OUTPUTS:
        getattr(importlib.import_module(f"stimstudio.outputs.{i.module}"), i.attr)
    return ", ".join(i.key for i in OUTPUTS)


def _check_qt() -> str:
    from PyQt6.QtMultimedia import QMediaFormat, QMediaPlayer
    from PyQt6.QtWidgets import QApplication

    from .gui.gl import configure_opengl
    from .gui.theme import app_icon, load_stylesheet

    global _app
    if QApplication.instance() is None:
        configure_opengl()
        _app = QApplication(["stimstudio", "--selftest"])
    app = QApplication.instance()
    app.setApplicationName("StimStudio")
    app.setOrganizationName("StimStudio")
    if app_icon().pixmap(32).isNull():
        raise RuntimeError("the window icon doesn't load (SVG image plugin)")
    if len(load_stylesheet()) < 100:
        raise RuntimeError("the stylesheet is missing")
    formats = QMediaFormat().supportedFileFormats(QMediaFormat.ConversionMode.Decode)
    if not formats:
        raise RuntimeError("Qt Multimedia has no backend (FFmpeg plugin missing)")
    QMediaPlayer()
    return f"platform {app.platformName()}, {len(formats)} media formats"


def _check_opengl() -> str:
    """Informational: the window views use OpenGL when it works (software otherwise)."""
    from .gui import gl

    saved = os.environ.pop("STIMSTUDIO_SOFTWARE_RENDER", None)
    try:
        gl._renderer = None
        name = gl.renderer_name()
    finally:
        if saved is not None:
            os.environ["STIMSTUDIO_SOFTWARE_RENDER"] = saved
        gl._renderer = None
    return name or "no OpenGL context here (the app falls back to software drawing)"


def _check_main_window() -> str:
    from PyQt6.QtWidgets import QApplication

    from .gui.main_window import MainWindow

    app = QApplication.instance()
    window = MainWindow()
    n = len(window.findChildren(object))
    window.deleteLater()
    app.processEvents()
    return f"{n} child objects"


def _check_translations() -> str:
    from PyQt6.QtCore import QLibraryInfo
    from . import i18n

    folder = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath))
    counts, no_qt = [], []
    try:
        for lang in i18n.LANGUAGES:
            if lang == "en":
                continue
            n = i18n.load(lang)
            if n < 1000:
                raise RuntimeError(f"{lang}: {n} strings in {i18n.CATALOG_DIR}")
            counts.append(f"{lang} {n}")
            if not (folder / f"qtbase_{i18n.QT_NAMES.get(lang, lang)}.qm").exists():
                no_qt.append(lang)
    finally:
        i18n.load("en")
    if no_qt:
        raise RuntimeError(f"Qt's own translations missing for {', '.join(no_qt)} in {folder}")
    return ", ".join(counts)


CHECKS = (
    ("presets", _check_presets),
    ("render", _check_render),
    ("soundfile", _check_soundfile),
    ("sounddevice", _check_sounddevice),
    ("resampling", _check_soxr),
    ("video (PyAV)", _check_pyav),
    ("ssl", _check_ssl),
    ("outputs", _check_outputs),
    ("qt", _check_qt),
    ("opengl", _check_opengl),
    ("translations", _check_translations),
    ("main window", _check_main_window),
)


def main(argv: list[str]) -> int:
    """Run every check; *argv* may name a report file after ``--selftest``."""
    args = argv[argv.index("--selftest") + 1:] if "--selftest" in argv else []
    out = open(args[0], "w", encoding="utf-8") if args else (sys.stdout or io.StringIO())
    # no GPU and no visible window are needed for the checks
    os.environ.setdefault("STIMSTUDIO_SOFTWARE_RENDER", "1")
    from . import __version__
    print(f"StimStudio {__version__} self-test; frozen={getattr(sys, 'frozen', False)}; "
          f"{Path(sys.executable).name}", file=out)
    failed = 0
    for name, fn in CHECKS:
        try:
            detail = fn()
            print(f"ok    {name}: {detail}", file=out)
        except Exception as exc:  # noqa: BLE001 — report every failure, keep going
            failed += 1
            print(f"FAIL  {name}: {exc}", file=out)
            traceback.print_exc(file=out)
        out.flush()
    print("all checks passed" if not failed else f"{failed} check(s) failed", file=out)
    if out is not sys.stdout:
        out.close()
    return failed
