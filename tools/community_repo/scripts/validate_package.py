"""Check a community submission: a .stimzip package and (optionally) its index row.

    python scripts/validate_package.py package.stimzip [--row "<csv line>"] [--json out.json]

Checks:
* the file is a ZIP of at most 50 MB with exactly one .stimproj at the top and,
  besides it, only files under media/ (no video, no audio, nothing executable);
* the project file is valid JSON that StimStudio loads;
* the row (if given) has a valid id, a 64-hex sha256 that matches the file, a
  fingerprint and a duration;
* StimStudio's safety check on the rendered project (needs ``stimstudio``
  installed; skipped with a note otherwise).

Exit code 0 when the package may be merged (safety issues are reported, not
fatal: the moderator decides), 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

MAX_BYTES = 50 * 1024 * 1024
MAX_MEDIA_BYTES = 20 * 1024 * 1024
BANNED_EXT = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".wmv", ".flv",
              ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac",
              ".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".py", ".pyw", ".js", ".vbs",
              ".lnk", ".scr", ".msi", ".jar", ".html", ".htm"}
COLUMNS = ("id", "title", "author", "video_fingerprint", "video_duration_s", "video_size",
           "video_name", "project_url", "rating", "votes", "app_version", "tags",
           "sha256_package")


def check_zip(path: Path, errors: list, notes: list) -> dict | None:
    size = path.stat().st_size
    if size > MAX_BYTES:
        errors.append(f"package is {size / 1e6:.1f} MB (limit {MAX_BYTES // 1_000_000} MB)")
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        errors.append("not a ZIP file")
        return None
    with zf:
        projects, media_bytes = [], 0
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            p = PurePosixPath(name)
            if name.endswith("/"):
                continue
            if p.is_absolute() or ".." in p.parts or ":" in name:
                errors.append(f"unsafe entry name: {name}")
            elif len(p.parts) == 1 and p.suffix.lower() == ".stimproj":
                projects.append(name)
            elif p.parts[0] == "media" and len(p.parts) >= 2:
                if p.suffix.lower() in BANNED_EXT:
                    errors.append(f"not allowed in a community package: {name}")
                media_bytes += info.file_size
            else:
                errors.append(f"unexpected entry: {name}")
        if media_bytes > MAX_MEDIA_BYTES:
            errors.append(f"media files total {media_bytes / 1e6:.1f} MB (limit 20 MB)")
        if len(projects) != 1:
            errors.append("the package must hold exactly one .stimproj at the top")
            return None
        try:
            data = json.loads(zf.read(projects[0]).decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            errors.append(f"project file is not valid JSON: {exc}")
            return None
    if not isinstance(data, dict) or "tracks" not in data:
        errors.append("the project file has no tracks")
        return None
    notes.append(f"{len(data.get('tracks', []))} track(s), {size / 1e3:.0f} kB")
    return data


def check_row(line: str, path: Path, errors: list, notes: list) -> dict | None:
    rows = list(csv.reader(io.StringIO(line.strip())))
    if not rows or len(rows[0]) != len(COLUMNS):
        errors.append(f"the index row needs {len(COLUMNS)} columns")
        return None
    row = dict(zip(COLUMNS, rows[0]))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,80}", row["id"]):
        errors.append(f"bad id {row['id']!r}: lowercase letters, digits and -")
    if not re.fullmatch(r"[0-9a-f]{64}", row["video_fingerprint"]):
        errors.append("video_fingerprint must be 64 hex digits")
    try:
        if float(row["video_duration_s"]) <= 0:
            raise ValueError
    except ValueError:
        errors.append("video_duration_s must be a positive number")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if row["sha256_package"] != digest:
        errors.append(f"sha256_package doesn't match the file ({digest})")
    if re.search(r"https?://", row["title"] + row["tags"] + row["author"]):
        errors.append("no links in the title, author or tags")
    notes.append(f"row: {row['title']!r} by {row['author'] or '?'}")
    return row


def safety_summary(path: Path, notes: list) -> dict:
    """StimStudio's safety check on the project (skipped without stimstudio)."""
    try:
        from stimstudio.core import safety as sc
        from stimstudio.core.package import unpack_project
        from stimstudio.core.render import render_project
        from stimstudio.io.project_file import load_project
    except ImportError:
        notes.append("safety check skipped: stimstudio is not installed")
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        project = load_project(unpack_project(path, tmp))
        report = sc.check(render_project(project), project)
    issues = [i for i in report.issues]
    high = [i for i in issues if i.severity == sc.HIGH]
    notes.append(f"safety check: {len(high)} serious, {len(issues) - len(high)} other issue(s)")
    for i in high[:10]:
        notes.append(f"  {i.t0:8.1f} s  {i.message}")
    return {"high": len(high), "issues": len(issues),
            "length_s": round(project.n_pulses() / 40.0, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package")
    ap.add_argument("--row", help="the proposed index.csv line")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)
    path = Path(args.package)
    errors: list[str] = []
    notes: list[str] = []
    data = check_zip(path, errors, notes)
    row = check_row(args.row, path, errors, notes) if args.row else None
    safety = {}
    if data is not None and not errors:
        try:
            safety = safety_summary(path, notes)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"StimStudio could not render the project: {exc}")
    result = {"ok": not errors, "errors": errors, "notes": notes, "row": row,
              "safety": safety}
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    for e in errors:
        print("ERROR:", e)
    for n in notes:
        print(n)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
