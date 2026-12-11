# PyInstaller spec for the Windows build (onedir, no console).
# Run through tools/build_exe.py, which prepares the icon and version file and
# checks the result; by hand: pyinstaller --noconfirm tools/StimStudio.spec

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve().parent
BUILD = ROOT / "build"

# generators, effects, outputs and tools register themselves on import, and the
# outputs are imported by name: take every module of the package
hidden = collect_submodules("stimstudio")

# not used by the build: optional extras of the sources (the app runs without
# them), other Qt bindings, and Qt modules nothing imports
excludes = [
    "scipy", "librosa", "numba", "llvmlite", "sklearn", "cv2", "audioread",
    "PyQt5", "PySide2", "PySide6", "tkinter", "matplotlib", "IPython", "pytest",
    "pandas", "PIL", "OpenGL",
    "pyqtgraph.opengl", "pyqtgraph.examples", "pyqtgraph.jupyter",
] + [f"PyQt6.{m}" for m in (
    "QAxContainer", "QtBluetooth", "QtDBus", "QtDesigner", "QtHelp", "QtNfc", "QtPdf",
    "QtPdfWidgets", "QtPositioning", "QtQml", "QtQuick", "QtQuick3D", "QtQuickWidgets",
    "QtRemoteObjects", "QtSensors", "QtSerialPort", "QtSpatialAudio", "QtSql",
    "QtStateMachine", "QtTextToSpeech", "QtWebChannel", "QtWebSockets", "QtXml")]

a = Analysis(
    [str(ROOT / "StimStudio.pyw")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "stimstudio" / "resources"), "stimstudio/resources"),
           (str(ROOT / "stimstudio" / "gui" / "ss.svg"), "stimstudio/gui")],
    hiddenimports=hidden,
    excludes=excludes,
    noarchive=False,
)

# Qt's own translations (standard buttons, text field menus): only the languages
# StimStudio has a catalog for (stimstudio/i18n.py QT_NAMES)
QT_LANGS = ("ru", "de", "es", "zh_CN", "ja")
KEEP_QM = {f"qtbase_{c}.qm" for c in QT_LANGS}
a.datas = [d for d in a.datas if "translations" not in Path(d[0]).parts
           or Path(d[0]).name in KEEP_QM]

# Qt plugins nothing uses: PDF images (and Qt6Pdf.dll), Qt's TLS and network
# status (the update check uses Python's ssl), touch input, macOS icons
DROP_BINARIES = ("imageformats/qpdf.dll", "bin/Qt6Pdf.dll", "plugins/tls/",
                 "plugins/networkinformation/", "plugins/generic/", "imageformats/qicns.dll")
a.binaries = [b for b in a.binaries
              if not any(p in Path(b[0]).as_posix() for p in DROP_BINARIES)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="StimStudio",
    icon=str(BUILD / "StimStudio.ico"),
    version=str(BUILD / "version_info.txt"),
    console=False,
    upx=False,          # UPX-packed DLLs trip antivirus heuristics more often
)

coll = COLLECT(exe, a.binaries, a.datas, name="StimStudio", upx=False)
