"""GUI entry point."""

from __future__ import annotations

import sys


def run(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from .metrics import apply_ui_scale

    argv = apply_ui_scale(argv)    # --scale / View → Interface size, before the QApplication
    from .gl import configure_opengl

    configure_opengl()  # before the QApplication: GL surface format, shared contexts
    if sys.platform == "win32":
        # own taskbar button with our icon, instead of grouping under python.exe
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StimStudio.StimStudio")

    from PyQt6.QtWidgets import QApplication

    from .donate_dialog import show_startup_dialog
    from .main_window import MainWindow
    from .theme import app_icon, load_stylesheet

    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("StimStudio")
    app.setOrganizationName("StimStudio")
    from ..i18n import install
    from .settings import app_settings
    install(app, app_settings())     # View → Language; before any window is built
    app.setWindowIcon(app_icon())  # inherited by every window, dialog and floating dock
    app.setStyleSheet(load_stylesheet())        # smaller text below 100 % Interface size
    from .plugins_dialog import load_plugins, plugins_enabled
    plugins = load_plugins()          # before the browser lists the generators
    window = MainWindow()
    paths = [a for a in argv[1:] if not a.startswith("-")]
    window.show()
    if paths:
        window.file_open(paths[0])
    else:
        window.offer_recovery()
    show_startup_dialog(window)  # after the questions above, so as not to stack on them
    if plugins_enabled() and plugins.pending():
        # new or changed plugin files: ask (non-modal) instead of running them
        window.statusBar().showMessage(
            "New or changed generator plugins wait for your trust: Tools → Plugins…", 15000)
        window.show_plugins()
    from .tour import first_start
    if first_start(window) and not paths:
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(1200, window.show_tour)   # the very first start: the tour
    return app.exec()
