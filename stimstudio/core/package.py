""".stimzip: a project and its media files in one ZIP archive.

``pack_project`` writes ``<name>.stimproj`` at the archive root and every
media file the project uses (audio, video, WAV-import files) under
``media/``, with the project's paths pointing there (relative). The original
absolute paths are kept as the fallback, as in any saved project.

``unpack_project`` extracts an archive into a folder and returns the project
file to open. Entry names are checked: nothing may land outside the folder
(no absolute names, no ``..``), and only the project file and ``media/`` are
extracted.

Qt-free; *progress(text, fraction)* and *cancel()* callbacks as in
``core.media``.
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path, PurePosixPath

from .media import Cancelled, media_files, norm, store_paths
from .model import Project

EXTENSION = ".stimzip"
MEDIA_DIR = "media"
CHUNK = 4 * 1024 * 1024
#: formats that are compressed already: stored as they are (faster, same size)
STORED_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".mp3", ".ogg", ".opus",
              ".m4a", ".aac", ".flac", ".zip", ".jpg", ".png"}


def _unique_names(paths) -> dict[str, str]:
    """``absolute path → archive name`` (``media/<file name>``, numbered on clashes)."""
    taken: set[str] = set()
    out = {}
    for path in paths:
        stem, ext = Path(path).stem, Path(path).suffix
        n = 1
        while True:
            name = f"{stem}{ext}" if n == 1 else f"{stem} ({n}){ext}"
            if name.lower() not in taken:
                break
            n += 1
        taken.add(name.lower())
        out[path] = f"{MEDIA_DIR}/{name}"
    return out


def plan_pack(project: Project, exclude_kinds=()) -> tuple[dict[str, str], list[str]]:
    """``(absolute path → archive name, missing paths)`` for *project*; media of
    *exclude_kinds* ("video", "audio", "generator") are left out."""
    files = [m for m in media_files(project) if m.kind not in exclude_kinds]
    present = [m.path for m in files if m.exists]
    missing = [m.path for m in files if not m.exists]
    return _unique_names(present), missing


def project_data_for_archive(project: Project, names: dict[str, str],
                             scrub_outside: bool = False) -> dict:
    """The project dict with media paths pointing into the archive (relative)
    and the original absolute paths as the fallback. *scrub_outside* keeps only
    the file name of media left out of the archive (no local folders, no user
    name in a shared package)."""
    from .media import relinked_sources
    root = norm(os.path.join(os.sep, "__stimzip_root__"))
    inside = {path: os.path.join(root, *PurePosixPath(arc).parts) for path, arc in names.items()}
    copy_ = project.clone()
    for clip_id, src in relinked_sources(copy_, inside).items():
        found = copy_.find_clip(clip_id)
        if found:
            found[1].source = src
    data = store_paths(copy_.to_dict(), root)
    back = {os.path.normcase(norm(v)): k for k, v in inside.items()}
    for clip in _all_clip_dicts(data):
        abs_paths = (clip.get("source") or {}).get("abs_paths") or {}
        for key, value in list(abs_paths.items()):
            abs_paths[key] = back.get(os.path.normcase(norm(value)), value)
    if scrub_outside:
        from .media import _dict_refs
        for src, key, holder, fld in _dict_refs(data):
            stored = str(holder[fld]).replace("\\", "/")
            if not stored.startswith(MEDIA_DIR + "/"):
                name = PurePosixPath(stored).name
                holder[fld] = name
                src.setdefault("abs_paths", {})[key] = name
    return data


def _all_clip_dicts(data: dict):
    from .media import _clip_dicts
    yield from _clip_dicts(data)


def pack_project(project: Project, zip_path, name: str = "project", progress=None,
                 cancel=None, exclude_kinds=(), scrub_outside: bool = False) -> dict:
    """Write the archive; returns ``{"files": n, "missing": [paths], "bytes": total}``.
    A cancelled or failed pack leaves no archive behind. *exclude_kinds* and
    *scrub_outside*: see :func:`plan_pack` and :func:`project_data_for_archive`."""
    zip_path = Path(zip_path)
    names, missing = plan_pack(project, exclude_kinds)
    data = project_data_for_archive(project, names, scrub_outside)
    total = sum(os.path.getsize(p) for p in names) or 1
    done = 0
    part = zip_path.with_name(zip_path.name + ".part")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            zf.writestr(f"{name}.stimproj",
                        json.dumps(data, indent=1, ensure_ascii=False).encode("utf-8"))
            for path, arc in names.items():
                method = (zipfile.ZIP_STORED if Path(path).suffix.lower() in STORED_EXT
                          else zipfile.ZIP_DEFLATED)
                info = zipfile.ZipInfo.from_file(path, arc)
                info.compress_type = method
                with open(path, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                    while True:
                        if cancel is not None and cancel():
                            raise Cancelled()
                        chunk = src.read(CHUNK)
                        if not chunk:
                            break
                        dst.write(chunk)
                        done += len(chunk)
                        if progress is not None:
                            progress(Path(path).name, done / total)
        os.replace(part, zip_path)
    except BaseException:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    return {"files": len(names), "missing": missing, "bytes": done}


def _safe_member(name: str) -> str | None:
    """The archive entry as a safe relative POSIX path, or None to skip it."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or not p.parts or ".." in p.parts or ":" in p.parts[0]:
        return None
    if name.endswith("/"):
        return None
    if len(p.parts) == 1 and p.suffix.lower() == ".stimproj":
        return p.as_posix()
    if len(p.parts) >= 2 and p.parts[0] == MEDIA_DIR:
        return p.as_posix()
    return None


def unpack_project(zip_path, dest_dir, progress=None, cancel=None) -> Path:
    """Extract into *dest_dir* (created); returns the ``.stimproj`` path."""
    dest = Path(dest_dir)
    with zipfile.ZipFile(zip_path) as zf:
        members = [(m, _safe_member(m.filename)) for m in zf.infolist()]
        members = [(m, rel) for m, rel in members if rel]
        projects = [rel for _m, rel in members if rel.endswith(".stimproj")]
        if len(projects) != 1:
            raise ValueError("not a StimStudio package: it must hold exactly one .stimproj "
                             "at the top")
        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        total = sum(m.file_size for m, _ in members) or 1
        done = 0
        for m, rel in members:
            target = (dest / rel).resolve()
            if root not in target.parents:          # belt and braces
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                while True:
                    if cancel is not None and cancel():
                        raise Cancelled()
                    chunk = src.read(CHUNK)
                    if not chunk:
                        break
                    dst.write(chunk)
                    done += len(chunk)
                    if progress is not None:
                        progress(Path(rel).name, done / total)
    return dest / projects[0]


def unpack_folder(zip_path) -> Path:
    """Where to unpack: a folder next to the archive named after it (numbered
    if it exists already)."""
    zip_path = Path(zip_path)
    base = zip_path.with_suffix("")
    folder, n = base, 2
    while folder.exists():
        folder = base.with_name(f"{base.name} ({n})")
        n += 1
    return folder
