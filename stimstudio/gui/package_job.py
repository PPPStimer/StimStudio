"""Background jobs for .stimzip packing / unpacking (see ``core.package``).

Both run on the thread pool behind ``run_job``'s progress dialog, so a big
video never freezes the window (or PANIC with it)."""

from __future__ import annotations

from PyQt6.QtCore import QRunnable

from ..core import package
from ..core.media import Cancelled
from .media_dialog import _Signals


class _Job(QRunnable):
    def __init__(self):
        super().__init__()
        self.setAutoDelete(False)
        self.signals = _Signals()
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _progress(self, verb):
        return lambda name, f: self.signals.progress.emit(f"{verb} {name}", f)

    def run(self):
        try:
            result = self.work()
        except Cancelled:
            self.signals.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.done.emit(result)


class PackJob(_Job):
    def __init__(self, project, zip_path, name: str):
        super().__init__()
        self.project, self.zip_path, self.name = project, zip_path, name

    def work(self):
        return package.pack_project(self.project, self.zip_path, self.name,
                                    self._progress("Packing"), lambda: self._cancel)


class UnpackJob(_Job):
    def __init__(self, zip_path, dest):
        super().__init__()
        self.zip_path, self.dest = zip_path, dest

    def work(self):
        return str(package.unpack_project(self.zip_path, self.dest,
                                          self._progress("Unpacking"), lambda: self._cancel))


class ReportJob(_Job):
    """File → Export project report (PDF): render, safety check and drawing, all
    off the GUI thread."""

    def __init__(self, project, pdf_path, project_path, rules, ignored):
        super().__init__()
        self.project, self.pdf_path, self.project_path = project, pdf_path, project_path
        self.rules, self.ignored = rules, ignored

    def work(self):
        from ..core import safety as sc
        from ..core.render import RenderCache, render_project
        from ..io.report_pdf import write_report
        self.signals.progress.emit("Rendering the project", 0.0)
        render = render_project(self.project, RenderCache())
        if self._cancel:
            raise Cancelled()
        report = sc.check(render, self.project, self.rules, self.ignored)
        return str(write_report(self.pdf_path, self.project, render, report, self.project_path,
                                self._progress("Report:"), lambda: self._cancel))
