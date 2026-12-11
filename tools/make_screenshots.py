"""Screenshots and GIFs of StimStudio for the README, the website and posts.

    python tools/make_screenshots.py OUT_DIR [--video FILE] [--only NAME ...]

Windows are rendered off screen with the native style (``QT_QPA_PLATFORM=windows``
and ``WA_DontShowOnScreen``, then ``widget.grab()``): nothing appears on the
desktop and the desktop is never captured. Settings, autosave, the session log
and plugins go to a temporary folder; the user's own are not touched.

Writes PNG screenshots and GIF animations (GIFs need ``ffmpeg`` on PATH; with
``--video`` an abstract video goes on the video track). English interface.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="stimstudio-shots-"))
os.environ.setdefault("QT_QPA_PLATFORM", "windows" if sys.platform == "win32" else "offscreen")
os.environ["STIMSTUDIO_SOFTWARE_RENDER"] = "1"         # grab() reads raster widgets
os.environ["STIMSTUDIO_LANG"] = "en"
os.environ["STIMSTUDIO_AUTOSAVE_DIR"] = str(TMP / "autosave")
os.environ["STIMSTUDIO_SESSION_LOG"] = str(TMP / "sessions.json")
os.environ["STIMSTUDIO_PLUGIN_DIR"] = str(TMP / "plugins" / "generators")
os.environ["STIMSTUDIO_COMMUNITY_CACHE"] = str(TMP / "community")
sys.path.insert(0, str(ROOT))

from PyQt6.QtCore import QPoint, QRect, QSettings, Qt  # noqa: E402

QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(TMP / "settings"))

from stimstudio.gui.gl import configure_opengl  # noqa: E402

configure_opengl()
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

OFF = Qt.WidgetAttribute.WA_DontShowOnScreen
WIN_W, WIN_H = 1600, 900
GIF_W = 960


# ── helpers ─────────────────────────────────────────────────────────────────
def settle(app, ms: int = 200) -> None:
    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def show_off(widget) -> None:
    """Show *widget* without it appearing on the desktop."""
    widget.setAttribute(OFF)
    widget.show()


def save(pix: QPixmap, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(path))
    print("  wrote", path.name)
    return path


def make_gif(frames_dir: Path, out: Path, fps: int, width: int = GIF_W) -> Path | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("  ffmpeg not found: GIF skipped", out.name)
        return None
    vf = (f"scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff:"
          f"max_colors=200[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(fps),
                    "-i", str(frames_dir / "f%04d.png"), "-vf", vf, "-loop", "0", str(out)],
                   check=True)
    print(f"  wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


class Frames:
    def __init__(self, name: str):
        self.dir = TMP / "frames" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0

    def add(self, pix: QPixmap, repeat: int = 1) -> None:
        for _ in range(repeat):
            pix.save(str(self.dir / f"f{self.n:04d}.png"))
            self.n += 1


# ── the showcase project ────────────────────────────────────────────────────
def showcase_project():
    from stimstudio.core.model import (Clip, Envelope, GeneratorSource, Lane, Marker, Project,
                                       Track)
    from stimstudio.effects import get_effect

    def gen(type_id, start, length, name, seed=0, fade=1.0, **params):
        return Clip(GeneratorSource(type_id, params, seed), start_s=start, length_s=length,
                    fade_in_s=fade, fade_out_s=fade, name=name)

    tease = Track(name="Tease", color="#4ec9b0", gain=0.7, clips=[
        gen("edging", 0.0, 24.0, "Edging", seed=3, fade=2.0),
        gen("stroke", 23.0, 20.0, "Stroke designer", seed=5),
        gen("heartbeat", 43.0, 17.0, "Heartbeat", fade=2.0),
    ])
    tease.lanes["amp_r"] = Lane(envelope=Envelope(points=[(0.0, 0.5), (30.0, 1.0), (60.0, 0.7)]))
    rhythm = Track(name="Rhythm", color="#dcdcaa", gain=0.45, clips=[
        gen("euclid", 6.0, 16.0, "Euclidean rhythm"),
        gen("groove", 22.0, 14.0, "Groove"),
        gen("polyrhythm", 36.0, 18.0, "Polyrhythm"),
    ], effects=[get_effect("gate").make(division="1/8", duty=0.6)])
    texture = Track(name="Texture", color="#c586c0", gain=0.35, clips=[
        gen("colored_noise", 10.0, 22.0, "Colored noise", seed=2, fade=3.0),
        gen("surf", 32.0, 24.0, "Surf", seed=4, fade=3.0),
    ])
    tri = Track(name="Triphase", type="triphase", color="#569cd6", clips=[
        gen("tri_spiral", 4.0, 18.0, "Spiral"),
        gen("tri_lissajous", 22.0, 20.0, "Lissajous / rose"),
        gen("tri_rabbit", 42.0, 16.0, "Saltation"),
    ])
    project = Project(name="Showcase", bpm=110.0, tracks=[tease, rhythm, texture, tri],
                      master_effects=[get_effect("slew_limit").make(rise=4.0)])
    project.markers = [Marker(0.0, "Intro", "#4ec9b0"), Marker(20.0, "Build", "#dcdcaa"),
                       Marker(40.0, "Peak", "#f14c4c"), Marker(52.0, "Cool down", "#569cd6")]
    return project


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--video", type=Path, help="a video for the video track")
    ap.add_argument("--only", nargs="*", default=None, help="names to make (default: all)")
    args = ap.parse_args(argv)
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    want = (lambda name: args.only is None or name in args.only)

    app = QApplication([])
    app.setOrganizationName("StimStudio")
    from stimstudio.gui.theme import app_icon
    from stimstudio.gui.settings import app_settings
    from stimstudio.gui.theme import load_stylesheet
    app.setWindowIcon(app_icon())
    app.setStyleSheet(load_stylesheet())
    settings = app_settings()
    settings.setValue("community/enabled", False)      # no network
    settings.setValue("tour/done", True)
    settings.setValue("ui/language", "en")             # the tour's language box: English

    from stimstudio.gui.document import ProjectDocument
    from stimstudio.gui.main_window import MainWindow
    window = MainWindow(ProjectDocument(showcase_project()), user_preset_dir=TMP / "presets",
                        autosave_dir=TMP / "autosave")
    window.device_panel.device.setCurrentIndex(window.device_panel.device.findData("dryrun"))
    window.resize(WIN_W, WIN_H)
    show_off(window)
    settle(app, 300)
    if args.video and args.video.is_file():
        from stimstudio.gui.video.media import probe_duration
        window.doc.set_video(str(args.video), probe_duration(str(args.video)))
        window.video_dock.show()
    window.doc.undo.setClean()
    window.doc.wait_for_render()
    window.editor.zoom_fit()
    clips = {c.name: c for t in window.doc.project.tracks for c in t.clips}
    window.editor.select_clips([clips["Lissajous / rose"].id])
    window.browser.generators.select("tri_lissajous")
    window.pattern_dock.raise_()
    window.doc.set_cursor(31.0)
    settle(app, 1200)

    # 1. the main window
    if want("main"):
        window.device_panel.set_power(35, 30)
        save(window.grab(), out / "stimstudio-main.png")

    # 2. the video: video dock in front
    if want("video") and args.video:
        window.video_dock.raise_()
        window.resizeDocks([window.video_dock], [560], Qt.Orientation.Horizontal)
        window.editor.select_clips([clips["Stroke designer"].id])
        window.doc.set_cursor(30.0)
        settle(app, 2500)
        save(with_video_frame(window, window.grab(), args.video, 30.0),
             out / "stimstudio-video.png")

    # 3. community projects window
    if want("community"):
        from stimstudio.gui.community_dialog import CommunityDialog
        from stimstudio.io.community import EXACT, FUZZY, Entry
        # illustrative rows (captions say "example"): the real list fills itself
        entries = [
            Entry("a", "Example: slow edging session", "example-author", rating=4.5,
                  votes=12, app_version="1.2.0", tags=["edging", "slow", "triphase"],
                  match=EXACT, project_url="p"),
            Entry("b", "Example: beat-locked groove", "example-author", rating=4.0,
                  votes=7, app_version="1.2.0", tags=["beat", "rhythm"], match=EXACT,
                  project_url="p"),
            Entry("c", "Example: another cut of the video", "example-author", rating=3.5,
                  votes=2, app_version="1.2.0", tags=["short"], match=FUZZY,
                  project_url="p"),
        ]
        settings.setValue("community/enabled", True)       # the box ticked (no lookup runs)
        dlg = CommunityDialog(window, "C:/Videos/Neon Flow.mp4", 60.0, entries)
        dlg.resize(900, 420)
        show_off(dlg)
        settle(app, 300)
        save(dlg.grab(), out / "stimstudio-community.png")
        dlg.close()
        settings.setValue("community/enabled", False)

    # 4. variations of a clip
    if want("variations"):
        from stimstudio.gui.variations_dialog import VariationsDialog
        dlg = VariationsDialog(window, clips["Edging"].id)
        show_off(dlg)
        settle(app, 2500)
        save(dlg.grab(), out / "stimstudio-variations.png")
        dlg.close()

    # 5. plugins window with the example plugin loaded
    if want("plugins"):
        from stimstudio.generators import plugins
        from stimstudio.gui.plugins_dialog import ENABLED_KEY, PluginsDialog
        mgr = plugins.manager()
        path = mgr.create_template()
        mgr.load(True)
        mgr.trust_file(path.name)
        settings.setValue(ENABLED_KEY, True)
        dlg = PluginsDialog(window)
        dlg.reload()
        dlg.resize(820, 360)
        show_off(dlg)
        settle(app, 300)
        dlg.folder.setText(r"%APPDATA%\StimStudio\generators")   # not the temp path with the user name
        save(dlg.grab(), out / "stimstudio-plugins.png")
        dlg.close()

    # 6. GIF: playback
    if want("playback"):
        window.editor.select_clips([clips["Lissajous / rose"].id])
        window.doc.set_cursor(18.0)
        window.device_panel.set_power(40, 35)
        settle(app, 600)
        frames = Frames("playback")
        window.playback.play()
        t_end = time.monotonic() + 8.0
        next_t = time.monotonic()
        while time.monotonic() < t_end:
            app.processEvents()
            if time.monotonic() >= next_t:
                frames.add(window.grab())
                next_t += 0.1
            time.sleep(0.005)
        window.playback.stop()
        settle(app, 300)
        make_gif(frames.dir, out / "stimstudio-playback.gif", 10)

    # 7. GIF: generators — one clip, a new generator every second
    if want("generators"):
        clip = clips["Stroke designer"]
        window.editor.select_clips([clip.id])
        window.doc.set_cursor(clip.start_s + 2.0)
        settle(app, 400)
        frames = Frames("generators")
        from stimstudio.core.model import GeneratorSource
        for type_id in ("stroke", "edging", "bounce", "breath", "phantom", "groove", "risset",
                        "attractor", "touch"):
            window.doc.set_clip_attrs(clip.id, source=GeneratorSource(type_id, {}, 3))
            window.browser.generators.select(type_id)
            window.doc.wait_for_render()
            settle(app, 500)
            frames.add(window.grab(), repeat=12)
        make_gif(frames.dir, out / "stimstudio-generators.gif", 10)
        window.doc.set_clip_attrs(clip.id, source=GeneratorSource("stroke", {}, 5))
        window.doc.wait_for_render()


    # 8. tour: the main window with the tour panel and the highlight
    if want("tour"):
        from stimstudio.gui.tour import STEPS, Tour
        frames = Frames("tour")
        tour = Tour(window)
        tour.setAttribute(OFF)
        tour.spot.setAttribute(OFF)
        tour.start(0)
        for i in range(len(STEPS) - 1):
            tour.go(i)
            settle(app, 500)
            pix = tour_composite(window, tour)
            if i == 0:
                save(pix, out / "stimstudio-tour.png")
            frames.add(pix, repeat=18)
        tour.close()
        make_gif(frames.dir, out / "stimstudio-tour.gif", 10)

    window.doc.undo.setClean()
    window.close()
    settle(app, 200)
    shutil.rmtree(TMP, ignore_errors=True)
    return 0


def with_video_frame(window, pix: QPixmap, video: Path, t: float) -> QPixmap:
    """Qt Multimedia draws the picture through the GPU, so grab() leaves the
    video view empty: paint the frame at *t* (from ffmpeg) into it."""
    view = getattr(window.video, "view", None)
    ffmpeg = shutil.which("ffmpeg")
    if view is None or not view.isVisible() or ffmpeg is None:
        return pix
    frame = TMP / "frame.png"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", str(t),
                    "-i", str(video), "-frames:v", "1", str(frame)], check=True)
    img = QPixmap(str(frame))
    rect = QRect(view.mapTo(window, QPoint(0, 0)), view.size())
    scaled = img.scaled(rect.size(), Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation)
    p = QPainter(pix)
    p.fillRect(rect, QColor("black"))
    p.drawPixmap(rect.x() + (rect.width() - scaled.width()) // 2,
                 rect.y() + (rect.height() - scaled.height()) // 2, scaled)
    p.end()
    return pix


def tour_composite(window, tour) -> QPixmap:
    """The main window with the tour panel and its frame drawn on it."""
    from stimstudio.gui import theme
    pix = window.grab()
    origin = window.mapToGlobal(QPoint(0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if tour.spot.isVisible() or not tour.spot.geometry().isEmpty():
        rect = tour.spot.geometry().translated(-origin)
        if _has_target(tour):
            p.setPen(QPen(QColor(theme.ACCENT), 3))
            p.drawRoundedRect(QRect(rect).adjusted(2, 2, -2, -2), 6, 6)
    panel = tour.grab()
    pos = tour.pos() - origin
    pos.setX(max(0, min(pos.x(), pix.width() - panel.width())))
    pos.setY(max(0, min(pos.y(), pix.height() - panel.height())))
    p.drawPixmap(pos, panel)
    p.end()
    return pix


def _has_target(tour) -> bool:
    from stimstudio.gui.tour import STEPS
    return bool(STEPS[tour.index].target)


if __name__ == "__main__":
    sys.exit(main())
