"""Community projects: ready-made StimStudio projects for a video, shared in a
public GitHub repository (``tools/community_repo`` holds its template).

The repository has an ``index.csv`` (one row per project) and the packages
(``.stimzip`` without the video). Matching is local: the whole index is
downloaded (at most once a day, with an ETag) and compared with the video's
fingerprint on this computer, so no information about the user's videos leaves
the machine.

Fingerprint: sha256 over the file size and three 1 MiB chunks (start, middle,
end). It is fast on any size and stable for the same file. A video with the
same duration (±0.5 s) and the same file name or size is shown as "possibly
the same video" (a re-encode or another download of it).

Qt-free; the GUI runs these functions on the thread pool.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

#: The community repository (owner/name) and its branch.
DEFAULT_REPO = "PPPStimer/StimStudio-CommunityProjects"
BRANCH = "main"
CHUNK = 1024 * 1024
FUZZY_DURATION_S = 0.5
CACHE_MAX_AGE_S = 24 * 3600
#: largest package that is downloaded (projects carry no video)
MAX_PACKAGE_BYTES = 50 * 1024 * 1024
USER_AGENT = "StimStudio"

COLUMNS = ("id", "title", "author", "video_fingerprint", "video_duration_s", "video_size",
           "video_name", "project_url", "rating", "votes", "app_version", "tags",
           "sha256_package")

EXACT, FUZZY = "exact", "fuzzy"


def raw_base(repo: str = DEFAULT_REPO, branch: str = BRANCH) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{branch}/"


def index_url(repo: str = DEFAULT_REPO) -> str:
    return raw_base(repo) + "index.csv"


# ── fingerprint ─────────────────────────────────────────────────────────────
def fingerprint(path, chunk: int = CHUNK) -> str:
    """sha256 hex of ``size`` + the first, middle and last *chunk* bytes."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(f"stimstudio-video-v1:{size}:".encode())
    with open(path, "rb") as f:
        for offset in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(offset)
            h.update(f.read(chunk))
    return h.hexdigest()


@dataclass
class VideoInfo:
    path: str
    fingerprint: str
    size: int
    duration_s: float

    @property
    def name(self) -> str:
        return Path(self.path).name

    @classmethod
    def of(cls, path, duration_s: float) -> "VideoInfo":
        return cls(str(path), fingerprint(path), Path(path).stat().st_size, float(duration_s))


# ── index ───────────────────────────────────────────────────────────────────
def _float(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _int(v, default=0) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


@dataclass
class Entry:
    id: str
    title: str = ""
    author: str = ""
    video_fingerprint: str = ""
    video_duration_s: float = 0.0
    video_size: int = 0
    video_name: str = ""
    project_url: str = ""
    rating: float = 0.0
    votes: int = 0
    app_version: str = ""
    tags: list[str] = field(default_factory=list)
    sha256_package: str = ""
    #: set by :func:`match`: EXACT or FUZZY
    match: str = ""

    @classmethod
    def from_row(cls, row: dict) -> "Entry | None":
        get = lambda k: str(row.get(k) or "").strip()  # noqa: E731
        if not get("id") or not get("project_url"):
            return None
        return cls(id=get("id"), title=get("title") or get("id"), author=get("author"),
                   video_fingerprint=get("video_fingerprint").lower(),
                   video_duration_s=_float(get("video_duration_s")),
                   video_size=_int(get("video_size")), video_name=get("video_name"),
                   project_url=get("project_url"), rating=_float(get("rating")),
                   votes=_int(get("votes")), app_version=get("app_version"),
                   tags=[t.strip() for t in re.split(r"[;,|]", get("tags")) if t.strip()],
                   sha256_package=get("sha256_package").lower())

    def to_row(self) -> dict:
        return {"id": self.id, "title": self.title, "author": self.author,
                "video_fingerprint": self.video_fingerprint,
                "video_duration_s": f"{self.video_duration_s:.3f}",
                "video_size": str(self.video_size), "video_name": self.video_name,
                "project_url": self.project_url, "rating": f"{self.rating:g}",
                "votes": str(self.votes), "app_version": self.app_version,
                "tags": ";".join(self.tags), "sha256_package": self.sha256_package}


def parse_index(text: str) -> list[Entry]:
    """The rows of an ``index.csv`` (bad rows are skipped)."""
    out = []
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        entry = Entry.from_row(row)
        if entry is not None:
            out.append(entry)
    return out


def write_index(entries, path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS), lineterminator="\n")
        w.writeheader()
        for e in entries:
            w.writerow(e.to_row())


def _stem(name: str) -> str:
    return re.sub(r"[\W_]+", "", Path(name).stem.casefold())


def match(entries, video: VideoInfo) -> list[Entry]:
    """Entries for *video*: exact matches first, then fuzzy ones; each group by
    rating, then votes (best first)."""
    out = []
    for e in entries:
        if e.video_fingerprint and e.video_fingerprint == video.fingerprint:
            e.match = EXACT
        elif (e.video_duration_s and video.duration_s
              and abs(e.video_duration_s - video.duration_s) <= FUZZY_DURATION_S
              and ((e.video_name and _stem(e.video_name) == _stem(video.name))
                   or (e.video_size and e.video_size == video.size))):
            e.match = FUZZY
        else:
            continue
        out.append(e)
    out.sort(key=lambda e: (e.match != EXACT, -e.rating, -e.votes, e.title.casefold()))
    return out


def version_tuple(text: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", text or "")[:3])


def needs_newer_app(entry: Entry, app_version: str) -> bool:
    """True if the project was made with a newer StimStudio than this one."""
    return bool(entry.app_version) and version_tuple(entry.app_version) > version_tuple(app_version)


# ── network ─────────────────────────────────────────────────────────────────
def http_get(url: str, headers: dict | None = None, timeout: float = 15.0):
    """``(status, headers, body bytes)``; 304 gives an empty body."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https only
            return resp.status, dict(resp.headers), resp.read(MAX_PACKAGE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return 304, dict(exc.headers or {}), b""
        raise


def default_cache_dir() -> Path:
    env = os.environ.get("STIMSTUDIO_COMMUNITY_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    return Path(base) / "StimStudio" / "community"


class IndexCache:
    """The downloaded ``index.csv`` with its ETag; refreshed at most once a day."""

    def __init__(self, folder: Path | None = None, getter=http_get, clock=time.time):
        self.folder = Path(folder) if folder else default_cache_dir()
        self.getter, self.clock = getter, clock

    @property
    def csv_path(self) -> Path:
        return self.folder / "index.csv"

    @property
    def meta_path(self) -> Path:
        return self.folder / "index.json"

    def _meta(self) -> dict:
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write_meta(self, meta: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def text(self, url: str, force: bool = False) -> str:
        """The index text: from the cache when it's fresh, else from *url*
        (a failed download falls back to an older cached copy)."""
        meta = self._meta()
        cached = self.csv_path.read_text(encoding="utf-8") if self.csv_path.is_file() else None
        same = meta.get("url") == url
        if (cached is not None and same and not force
                and self.clock() - float(meta.get("checked", 0)) < CACHE_MAX_AGE_S):
            return cached
        headers = {"If-None-Match": meta["etag"]} if (cached is not None and same
                                                      and meta.get("etag")) else {}
        try:
            status, resp_headers, body = self.getter(url, headers)
        except Exception:
            if cached is not None and same:
                return cached
            raise
        if status == 304 and cached is not None:
            meta["checked"] = self.clock()
            self._write_meta(meta)
            return cached
        text = body.decode("utf-8-sig")
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.csv_path)
        etag = {k.lower(): v for k, v in resp_headers.items()}.get("etag", "")
        self._write_meta({"url": url, "etag": etag, "checked": self.clock()})
        return text


def find_projects(video: VideoInfo, url: str | None = None, cache: IndexCache | None = None,
                  force: bool = False) -> list[Entry]:
    cache = cache or IndexCache()
    return match(parse_index(cache.text(url or index_url(), force)), video)


def package_url(entry: Entry, repo: str = DEFAULT_REPO) -> str:
    """The package's absolute https URL (relative ``project_url`` values are
    files of the repository)."""
    url = entry.project_url.strip()
    if re.match(r"^[a-z]+://", url, re.I):
        if not url.lower().startswith("https://"):
            raise ValueError(f"only https downloads are allowed: {url}")
        return url
    rel = PurePosixPath(url.lstrip("/"))
    if ".." in rel.parts:
        raise ValueError(f"bad package path: {url}")
    return raw_base(repo) + urllib.parse.quote(rel.as_posix())


def download_package(entry: Entry, dest, getter=http_get, repo: str = DEFAULT_REPO) -> Path:
    """Download and verify the package; returns the file. Raises ``ValueError``
    on a checksum mismatch or an oversized file (nothing is left behind)."""
    if not re.fullmatch(r"[0-9a-f]{64}", entry.sha256_package):
        raise ValueError("the index has no valid checksum for this project")
    status, _headers, body = getter(package_url(entry, repo), {})
    if status != 200:
        raise ValueError(f"download failed (HTTP {status})")
    if len(body) > MAX_PACKAGE_BYTES:
        raise ValueError("the package is too big")
    if hashlib.sha256(body).hexdigest() != entry.sha256_package:
        raise ValueError("the package doesn't match its checksum: not opened")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return dest


def safe_name(text: str, fallback: str = "project") -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text).strip(" .")
    return name[:80] or fallback


def install(entry: Entry, package_path, video_path) -> Path:
    """Unpack a downloaded package into a folder next to the user's video and
    point the project's video clips at that video. Returns the project file."""
    from ..core import package as pkg
    from ..core.model import VideoFileSource
    from .project_file import load_project, save_project
    video_path = Path(video_path)
    folder = pkg.unpack_folder(video_path.with_name(
        safe_name(f"{video_path.stem} - community {entry.id}") + pkg.EXTENSION))
    proj_path = pkg.unpack_project(package_path, folder)
    project = load_project(proj_path)
    # a shared project may not switch off the safety prompt of its new owner
    project.meta.pop("safety_no_prompt", None)
    for track in project.tracks:
        for clip in track.clips:
            if isinstance(clip.source, VideoFileSource):
                clip.source.path = str(video_path)
    save_project(project, proj_path)
    return proj_path


# ── publishing ──────────────────────────────────────────────────────────────
def pack_for_community(project, zip_path, name: str = "project") -> dict:
    """A ``.stimzip`` without the video and audio tracks' files (and with only
    the file names of what was left out). Returns ``pack_project``'s result
    plus ``sha256`` and ``bytes`` of the archive."""
    from ..core.package import pack_project
    result = pack_project(project, zip_path, name, exclude_kinds=("video", "audio"),
                          scrub_outside=True)
    data = Path(zip_path).read_bytes()
    result["sha256"] = hashlib.sha256(data).hexdigest()
    result["size"] = len(data)
    return result


def issue_url(entry: Entry, notes: str = "", repo: str = DEFAULT_REPO) -> str:
    """A prefilled "new project" issue of the community repository: the user
    attaches the ``.stimzip`` there and submits."""
    lines = [
        "<!-- Attach the .stimzip file below (drag it into this box). -->",
        "",
        "```csv",
        ",".join(COLUMNS),
        _csv_line(entry.to_row()),
        "```",
        "",
        "**Notes:**",
        notes or "-",
        "",
        "- [x] The package holds no video and no copyrighted audio.",
        "- [ ] I checked the project's peaks with the safety check.",
    ]
    query = urllib.parse.urlencode({"title": f"[project] {entry.title}", "labels": "submission",
                                    "body": "\n".join(lines)})
    return f"https://github.com/{repo}/issues/new?{query}"


def _csv_line(row: dict) -> str:
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=list(COLUMNS), lineterminator="").writerow(row)
    return buf.getvalue()


def submission_entry(project_title: str, author: str, video: VideoInfo, sha256: str,
                     app_version: str, tags=()) -> Entry:
    """The index row a submission proposes (id and URL are set by the moderator)."""
    slug = safe_name(re.sub(r"\s+", "-", project_title.strip().lower()), "project")
    return Entry(id=f"{slug}-{sha256[:8]}", title=project_title.strip() or "Untitled",
                 author=author.strip(), video_fingerprint=video.fingerprint,
                 video_duration_s=video.duration_s, video_size=video.size,
                 video_name=video.name, project_url=f"projects/{slug}-{sha256[:8]}.stimzip",
                 app_version=app_version, tags=[t for t in tags if t], sha256_package=sha256)
