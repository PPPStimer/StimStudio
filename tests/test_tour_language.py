"""Language choice in the first-start tour, restart, shortcut editor colours,
community lookup on by default."""

from __future__ import annotations

from PyQt6.QtCore import Qt


def test_tour_offers_the_language_on_the_first_page(window, qapp, monkeypatch):
    from stimstudio import i18n
    from stimstudio.gui import tour as tour_mod
    from stimstudio.gui.settings import app_settings
    app_settings().setValue(i18n.SETTING_KEY, "")
    app_settings().setValue(tour_mod.DONE_KEY, False)
    t = tour_mod.Tour(window)
    t.start(0)
    qapp.processEvents()
    assert t.lang_box.isVisible() and not t.restart_btn.isVisible()
    t.go(1)
    assert not t.lang_box.isVisible()
    t.go(0)
    other = "de" if i18n.current != "de" else "ru"
    t.lang_combo.setCurrentIndex(t.lang_combo.findData(other))
    assert app_settings().value(i18n.SETTING_KEY) == other
    assert t.restart_btn.isVisible()

    calls = []
    monkeypatch.setattr(window, "restart_app", lambda: calls.append(1) or True)
    t.restart_btn.click()
    assert calls == [1]
    t.close()
    qapp.processEvents()
    # closed for a restart: the tour shows again at the next start
    assert tour_mod.first_start(window)
    app_settings().setValue(i18n.SETTING_KEY, "")
    app_settings().setValue(tour_mod.DONE_KEY, True)


def test_restart_app_starts_a_new_process(window, monkeypatch):
    from PyQt6.QtCore import QProcess
    from PyQt6.QtWidgets import QApplication
    started, quit_ = [], []
    monkeypatch.setattr(QProcess, "startDetached",
                        staticmethod(lambda exe, args: started.append((exe, args)) or True))
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quit_.append(1)))
    monkeypatch.setattr("sys.argv", ["StimStudio.pyw", "--scale", "1.5"])
    window.doc.undo.setClean()
    assert window.restart_app()
    exe, args = started[0]
    assert args[-2:] == ["--scale", "1.5"] and args[0].endswith("StimStudio.pyw")
    assert quit_ == [1]


def test_restart_is_cancelled_by_the_save_question(window, monkeypatch):
    from PyQt6.QtCore import QProcess
    started = []
    monkeypatch.setattr(QProcess, "startDetached",
                        staticmethod(lambda exe, args: started.append(1) or True))
    monkeypatch.setattr(window, "maybe_save", lambda: False)
    assert not window.restart_app()
    assert started == []


def test_shortcut_editor_uses_theme_colours(window, qapp):
    from stimstudio.gui import theme
    dlg = window.show_shortcut_editor()
    item = next(iter(dlg.items.values()))
    assert item.data(1, Qt.ItemDataRole.ForegroundRole) is None      # the theme's colour
    assert item.foreground(2).color().name() == theme.TEXT_DIM.lower()
    # the theme gives striped rows and column headers dark colours (Qt's are light)
    import re
    qss = theme.load_stylesheet(1.0)
    alt = re.search(r"alternate-background-color:\s*#([0-9a-f]{6})", qss).group(1)
    assert int(alt[:2], 16) < 0x50 and "QHeaderView::section" in qss
    dlg.close()


def test_community_lookup_is_on_by_default(qapp):
    from stimstudio.gui.community_dialog import ENABLED_KEY, community_enabled
    from stimstudio.gui.settings import app_settings
    app_settings().remove(ENABLED_KEY)
    try:
        assert community_enabled()
    finally:
        app_settings().setValue(ENABLED_KEY, False)    # no network in later tests
