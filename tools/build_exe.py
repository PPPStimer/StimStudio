r"""Build the Windows program: ``python tools/build_exe.py``.

1. makes ``build\venv`` with the exact versions of ``tools/build-requirements.txt``
   (a clean environment: no PyQt5, scipy, librosa or OpenCV get in by accident);
2. draws ``build\StimStudio.ico`` from ``stimstudio/gui/ss.svg`` and writes the
   exe's version info from ``stimstudio/__init__.py``;
3. runs PyInstaller with ``tools/StimStudio.spec`` -> ``dist\StimStudio\StimStudio.exe``
   (onedir, no console);
4. starts the built exe with ``--selftest`` (report in ``build\selftest.txt``);
5. adds LICENSE and THIRD-PARTY-NOTICES.txt and packs
   ``dist\StimStudio-<version>-win64.zip`` with its ``SHA256SUMS``.

Options: ``--no-zip`` stops after the self-test; ``--clean`` removes the
previous build first. Runs with any Python 3.14; the build itself uses the venv.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DIST = ROOT / "dist"
VENV = BUILD / "venv"
PY = VENV / "Scripts" / "python.exe"
APP = DIST / "StimStudio"
EXE = APP / "StimStudio.exe"
REQUIREMENTS = ROOT / "tools" / "build-requirements.txt"
SPEC = ROOT / "tools" / "StimStudio.spec"
ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
SELFTEST_TIMEOUT_S = 300
# packages that only build the exe: not shipped, not in the notices
BUILD_ONLY = {"pip", "setuptools", "pyinstaller", "pyinstaller-hooks-contrib", "altgraph",
              "pefile", "pywin32-ctypes", "packaging"}
# libraries inside the wheels, which the package metadata doesn't name
BUNDLED_LIBS = """\
Libraries included inside the packages above:
  Qt 6 (in PyQt6-Qt6) .................. LGPL-3.0-only, https://www.qt.io/licensing
  FFmpeg (in Qt Multimedia) ............ LGPL-2.1-or-later, https://ffmpeg.org/legal.html
  FFmpeg with x264, x265 (in PyAV) ..... GPL-2.0-or-later, https://ffmpeg.org/legal.html
  libsndfile (in soundfile) ............ LGPL-2.1-or-later, https://libsndfile.github.io/libsndfile/
  PortAudio (in sounddevice) ........... MIT, https://www.portaudio.com/license.html
  libsoxr (in soxr) .................... LGPL-2.1-or-later, https://sourceforge.net/projects/soxr/
  Python ............................... PSF-2.0, https://docs.python.org/3/license.html
  Mesa llvmpipe (opengl32sw.dll, Qt) ... MIT, https://docs.mesa3d.org/license.html

PyQt6 is GPL-3.0-only: this build as a whole is distributed under the GPL v3
terms; StimStudio's own code stays MIT, and its full source is at
https://github.com/PPPStimer/StimStudio
"""


def run(*cmd, **kw) -> None:
    shown = ["-c <script>" if prev == "-c" else str(c)
             for prev, c in zip([None, *cmd], cmd) if c != "-c"]
    print(">", " ".join(shown), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT, **kw)


def version() -> str:
    text = (ROOT / "stimstudio" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def make_venv() -> None:
    if not PY.exists():
        if sys.version_info[:2] < (3, 14):
            sys.exit("Python 3.14 or newer is needed to make the build environment")
        run(sys.executable, "-m", "venv", VENV)
    run(PY, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", REQUIREMENTS)


ICON_SCRIPT = r"""
import struct, sys
from PyQt6.QtCore import QBuffer, QIODevice
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication
app = QApplication(["icon", "-platform", "offscreen"])
svg, out, sizes = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]]
icon = QIcon(svg)
pngs = []
for s in sizes:
    buf = QBuffer(); buf.open(QIODevice.OpenModeFlag.WriteOnly)
    icon.pixmap(s, s).toImage().save(buf, "PNG")
    pngs.append(bytes(buf.data()))
head = struct.pack("<HHH", 0, 1, len(sizes))
offset = 6 + 16 * len(sizes)
entries = b""
for s, data in zip(sizes, pngs):
    entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
    offset += len(data)
open(out, "wb").write(head + entries + b"".join(pngs))
"""


def make_icon() -> None:
    BUILD.mkdir(exist_ok=True)
    run(PY, "-c", ICON_SCRIPT, ROOT / "stimstudio" / "gui" / "ss.svg",
        BUILD / "StimStudio.ico", *ICON_SIZES)


def make_version_file(ver: str) -> None:
    nums = [int(n) for n in re.findall(r"\d+", ver)[:3]]
    nums += [0] * (4 - len(nums))
    t = tuple(nums)
    strings = {"CompanyName": "StimStudio", "FileDescription": "StimStudio",
               "FileVersion": ver, "InternalName": "StimStudio",
               "LegalCopyright": "MIT License", "OriginalFilename": "StimStudio.exe",
               "ProductName": "StimStudio", "ProductVersion": ver}
    table = ",\n          ".join(f"StringStruct({k!r}, {v!r})" for k, v in strings.items())
    (BUILD / "version_info.txt").write_text(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={t}, prodvers={t}, mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
          {table}])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""", encoding="utf-8")


def build() -> None:
    run(PY, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN",
        "--distpath", DIST, "--workpath", BUILD / "pyinstaller", SPEC)


def selftest() -> None:
    report = BUILD / "selftest.txt"
    report.unlink(missing_ok=True)
    print(">", EXE, "--selftest", flush=True)
    code = subprocess.run([str(EXE), "--selftest", str(report)], cwd=APP,
                          timeout=SELFTEST_TIMEOUT_S).returncode
    text = report.read_text(encoding="utf-8") if report.exists() else "(no report)\n"
    print(text, end="")
    if code != 0:
        sys.exit(f"the self-test of the built program failed (exit code {code})")


NOTICES_SCRIPT = r"""
import importlib.metadata as m, sys
skip = set(sys.argv[1:])
for d in sorted(m.distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = d.metadata["Name"]
    if name.lower() in skip:
        continue
    lic = d.metadata.get("License-Expression") or ""
    if not lic:
        lic = "; ".join(c.split(" :: ")[-1] for c in d.metadata.get_all("Classifier") or []
                        if c.startswith("License ::"))
    if not lic:
        lic = (d.metadata.get("License") or "see the package").splitlines()[0][:60]
    home = d.metadata.get("Home-page") or next(
        (u.split(", ", 1)[-1] for u in d.metadata.get_all("Project-URL") or []), "")
    print(f"  {name} {d.version} ".ljust(36, ".") + f" {lic}  {home}")
"""


def notices(ver: str) -> None:
    out = subprocess.run([str(PY), "-c", NOTICES_SCRIPT, *BUILD_ONLY], check=True,
                         capture_output=True, text=True).stdout
    text = (f"StimStudio {ver} for Windows includes these third-party packages:\n\n"
            f"{out}\n{BUNDLED_LIBS}")
    (APP / "THIRD-PARTY-NOTICES.txt").write_text(text, encoding="utf-8", newline="\r\n")
    shutil.copyfile(ROOT / "LICENSE", APP / "LICENSE.txt")


def pack(ver: str) -> Path:
    zip_path = DIST / f"StimStudio-{ver}-win64.zip"
    zip_path.unlink(missing_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(APP.rglob("*")):
            if f.is_file():
                z.write(f, Path("StimStudio") / f.relative_to(APP))
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (DIST / "SHA256SUMS").write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8",
                                     newline="\n")
    return zip_path


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clean", action="store_true", help="remove the previous build first")
    ap.add_argument("--no-zip", action="store_true", help="stop after the self-test")
    args = ap.parse_args()
    if sys.platform != "win32":
        sys.exit("this script builds the Windows program; run it on Windows")
    ver = version()
    if args.clean:
        shutil.rmtree(BUILD / "pyinstaller", ignore_errors=True)
        shutil.rmtree(APP, ignore_errors=True)
    make_venv()
    make_icon()
    make_version_file(ver)
    build()
    selftest()
    notices(ver)
    print(f"built {EXE} ({folder_size(APP) / 2**20:.0f} MB)")
    if not args.no_zip:
        zip_path = pack(ver)
        print(f"packed {zip_path} ({zip_path.stat().st_size / 2**20:.0f} MB) and SHA256SUMS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
