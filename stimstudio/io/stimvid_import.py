"""StimVid analysis import (no Qt): ``.stimvid.json`` → tracks, lanes, markers.

StimVid (a separate program) analyses a video offline and writes
``<video stem>.stimvid.json``: the motion signal at 40 Hz (position, speed,
confidence, tempo), the scene cuts and — from format version 2 — action
segments already mapped to generator clips (``type_id``, ``params``, seed,
gain). This module reads that file and turns it into StimStudio data:

* an actions track ("StimVid actions") with one generator clip per mapped
  clip, its ``amp_l`` / ``amp_r`` lanes carrying a multiply envelope that
  follows how much is moving (optional depth);
* optionally a motion track ("StimVid motion"): one pulse clip made from the
  motion position, faded out where the analysis has no confidence;
* markers at the scene cuts and (optionally) at the segment starts.

StimStudio never imports StimVid: the file format is the whole contract.
Version 1 files (no segments) import the motion track and markers only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.model import Clip, Envelope, GeneratorSource, Lane, PulseDataSource
from ..core.pulse import FS, LANE_KEYS

#: ``format`` value of a StimVid analysis file
FORMAT_NAME = "stimvid"
#: file versions this importer understands
SUPPORTED_VERSIONS = (1, 2)
#: file name suffix written next to the video
SUFFIX = ".stimvid.json"

ACTIONS_TRACK = "StimVid actions"
MOTION_TRACK = "StimVid motion"

#: confidence from which the speed counts for the envelope's reference level
ENVELOPE_MIN_CONFIDENCE = 0.3
#: moving-average length of the envelope's activity signal (s)
ENVELOPE_SMOOTH_S = 0.5
#: envelope point rate before simplification (points per second)
ENVELOPE_RATE = 4.0
#: largest value error allowed when dropping envelope points
ENVELOPE_TOLERANCE = 0.02
#: confidence range over which the motion clip fades in (smoothstep)
MOTION_FADE = (0.2, 0.5)
#: motion clip frequency columns: ``FREQ_BASE + FREQ_SPAN · position``
FREQ_BASE = 0.3
FREQ_SPAN = 0.5


# ── file model ──────────────────────────────────────────────────────────────
@dataclass
class StimVidClip:
    """One generator clip StimVid mapped a segment (piece) onto. Times are
    seconds in the video."""

    start_s: float
    end_s: float
    tempo_hz: float | None = None
    gain: float = 1.0
    type_id: str = ""
    params: dict = field(default_factory=dict)
    seed: int = 0

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class StimVidSegment:
    """An action segment of the video (``intensity`` 0..3 or None)."""

    start_s: float
    end_s: float
    action: str = "none"
    intensity: int | None = None
    confidence: float | None = None
    source: str = ""
    tempo_hz: float | None = None
    clips: list[StimVidClip] = field(default_factory=list)

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class StimVidAnalysis:
    """A loaded ``.stimvid.json``. The motion arrays are float64 at *fs* Hz,
    all of the same length, non-finite values replaced by 0."""

    video: str = ""
    duration_s: float = 0.0
    fs: float = float(FS)
    position: np.ndarray = field(default_factory=lambda: np.zeros(0))
    speed: np.ndarray = field(default_factory=lambda: np.zeros(0))
    confidence: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tempo_hz: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cuts_s: list[float] = field(default_factory=list)
    segments: list[StimVidSegment] = field(default_factory=list)
    version: int = 1
    path: str = ""
    creator: str = ""
    #: the file's ``mapping`` block (rules used by StimVid), if any
    mapping: dict | None = None
    #: problems met while reading (malformed entries that were skipped)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return int(len(self.position))

    def clips(self) -> list[tuple[StimVidSegment, StimVidClip]]:
        """Every mapped clip with its segment, in time order."""
        return [(seg, c) for seg in self.segments for c in seg.clips]

    def action_seconds(self) -> dict[str, float]:
        """Seconds of video per action (segments' lengths), largest first."""
        out: dict[str, float] = {}
        for seg in self.segments:
            out[seg.action] = out.get(seg.action, 0.0) + max(0.0, seg.length_s)
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _num(value, default=None):
    """A finite float, or *default*."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _array(values, n: int | None) -> np.ndarray:
    """float64 array of *values* (non-finite / non-numeric → 0) cut or padded
    (with its last value) to *n* samples."""
    try:
        arr = np.asarray(values if values is not None else [], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        arr = np.array([_num(v, 0.0) for v in (values or [])], dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    if n is None or len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n].copy()
    pad = arr[-1] if len(arr) else 0.0
    return np.concatenate([arr, np.full(n - len(arr), pad)])


def _parse_clip(d) -> StimVidClip | None:
    if not isinstance(d, dict):
        return None
    start, end = _num(d.get("start_s")), _num(d.get("end_s"))
    gen = d.get("generator")
    if start is None or end is None or not isinstance(gen, dict):
        return None
    type_id = gen.get("type_id")
    if not isinstance(type_id, str) or not type_id:
        return None
    params = gen.get("params")
    seed = _num(gen.get("seed"), 0.0)
    return StimVidClip(start_s=start, end_s=end, tempo_hz=_num(d.get("tempo_hz")),
                       gain=_num(d.get("gain"), 1.0), type_id=type_id,
                       params=dict(params) if isinstance(params, dict) else {},
                       seed=int(seed) & 0x7FFFFFFF)


def _parse_segment(d, warnings: list[str]) -> StimVidSegment | None:
    if not isinstance(d, dict):
        return None
    start, end = _num(d.get("start_s")), _num(d.get("end_s"))
    if start is None or end is None:
        return None
    intensity = _num(d.get("intensity"))
    seg = StimVidSegment(start_s=start, end_s=end, action=str(d.get("action") or "none"),
                         intensity=None if intensity is None else int(round(intensity)),
                         confidence=_num(d.get("confidence")), source=str(d.get("source") or ""),
                         tempo_hz=_num(d.get("tempo_hz")))
    raw = d.get("clips") or []
    for c in raw if isinstance(raw, list) else []:
        clip = _parse_clip(c)
        if clip is None:
            warnings.append(f"{seg.action} at {start:.2f} s: a malformed clip was skipped")
        else:
            seg.clips.append(clip)
    seg.clips.sort(key=lambda c: c.start_s)
    return seg


def analysis_from_dict(doc: dict, path: str = "") -> StimVidAnalysis:
    """Parse the JSON object of a ``.stimvid.json`` (see :func:`load_stimvid`)."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise ValueError("not a StimVid analysis (missing or wrong 'format')")
    version = _num(doc.get("version"))
    if version is None or int(version) != version or int(version) not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported StimVid format version {doc.get('version')!r} "
                         f"(this StimStudio reads versions "
                         f"{', '.join(map(str, SUPPORTED_VERSIONS))})")
    fs = _num(doc.get("fs"), float(FS))
    if fs <= 0:
        raise ValueError(f"invalid sample rate fs={doc.get('fs')!r}")
    motion = doc.get("motion")
    motion = motion if isinstance(motion, dict) else {}
    duration = _num(doc.get("duration_s"))
    if duration is not None and duration > 0:
        n = int(round(duration * fs))
    else:
        lengths = [len(v) for v in motion.values() if isinstance(v, list)]
        n = max(lengths, default=0)
        duration = n / fs
    warnings: list[str] = []
    segments = []
    raw = doc.get("segments") or []
    for d in raw if isinstance(raw, list) else []:
        seg = _parse_segment(d, warnings)
        if seg is None:
            warnings.append("a malformed segment was skipped")
        else:
            segments.append(seg)
    segments.sort(key=lambda s: s.start_s)
    cuts = doc.get("cuts_s") or []
    cuts = sorted(c for c in (_num(v) for v in (cuts if isinstance(cuts, list) else []))
                  if c is not None)
    mapping = doc.get("mapping")
    return StimVidAnalysis(
        video=str(doc.get("video") or ""), duration_s=float(duration), fs=float(fs),
        position=_array(motion.get("position"), n), speed=_array(motion.get("speed"), n),
        confidence=_array(motion.get("confidence"), n),
        tempo_hz=_array(motion.get("tempo_hz"), n), cuts_s=cuts, segments=segments,
        version=int(version), path=str(path), creator=str(doc.get("creator") or ""),
        mapping=dict(mapping) if isinstance(mapping, dict) else None, warnings=warnings)


def load_stimvid(path) -> StimVidAnalysis:
    """Read a ``.stimvid.json`` (format version 1 or 2).

    Raises OSError when the file can't be read and ValueError when it is not a
    StimVid analysis or has an unsupported version. Missing optional keys get
    defaults; motion arrays are cut / padded to ``round(duration_s · fs)``."""
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not a JSON file ({exc})") from None
    except UnicodeDecodeError as exc:
        raise ValueError(f"not a text file ({exc.reason})") from None
    return analysis_from_dict(doc, str(path))


def find_sibling_stimvid(video_path) -> str | None:
    """``<stem>.stimvid.json`` next to the video (any letter case), or None."""
    video = Path(video_path)
    want = (video.stem + SUFFIX).lower()
    exact = video.with_name(video.stem + SUFFIX)
    if exact.is_file():
        return str(exact)
    try:
        entries = sorted(video.parent.iterdir())
    except OSError:
        return None
    for f in entries:
        if f.name.lower() == want and f.is_file():
            return str(f)
    return None


# ── import plan ─────────────────────────────────────────────────────────────
@dataclass
class StimVidImportOptions:
    """What :func:`build_import` makes. *offset_s* is where the video starts
    on the timeline; *envelope_depth* 0 leaves the actions track's lanes empty."""

    offset_s: float = 0.0
    actions: bool = True
    envelope_depth: float = 0.5
    motion_track: bool = False
    cut_markers: bool = True
    segment_markers: bool = False


@dataclass
class ImportTrack:
    """A new standard track: its clips and (optionally) lanes to use instead
    of the default ones."""

    name: str
    clips: list[Clip] = field(default_factory=list)
    lanes: dict[str, Lane] | None = None


@dataclass
class StimVidImport:
    tracks: list[ImportTrack] = field(default_factory=list)
    #: ``(time_s, name)`` on the project timeline
    markers: list[tuple[float, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _grid(t: float) -> int:
    return int(round(t * FS))


def _placed(start_s: float, length_s: float) -> tuple[float, float, float]:
    """``(start_s, length_s, trim_s)`` of a clip that may start before 0."""
    if start_s >= 0:
        return start_s, length_s, 0.0
    return 0.0, length_s + start_s, -start_s


def clean_params(specs, params: dict) -> tuple[dict, list[str]]:
    """*params* checked against a generator's ``param_specs()``: numbers must
    be finite (clamped to the spec's range), bools bools, choices one of the
    choices. Returns the cleaned copy and the keys dropped (the generator then
    uses its default). Keys without a spec are kept as they are."""
    by_key = {spec.key: spec for spec in specs}
    out: dict = {}
    dropped: list[str] = []
    for key, value in params.items():
        spec = by_key.get(key)
        if spec is None:
            out[key] = value
        elif spec.kind in ("float", "int"):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                dropped.append(key)
                continue
            v = value
            if spec.min is not None and v < spec.min:
                v = spec.min
            if spec.max is not None and v > spec.max:
                v = spec.max
            out[key] = int(round(v)) if spec.kind == "int" else v
        elif spec.kind == "bool":
            if isinstance(value, bool):
                out[key] = value
            elif isinstance(value, (int, float)) and value in (0, 1):
                out[key] = bool(value)
            else:
                dropped.append(key)
        elif spec.kind == "choice" and spec.choices and value not in spec.choices:
            dropped.append(key)
        else:
            out[key] = value
    return out, dropped


def action_clips(analysis: StimVidAnalysis, offset_s: float = 0.0
                 ) -> tuple[list[Clip], list[str]]:
    """Generator clips for every mapped clip (unknown generators skipped with
    a warning, params checked with :func:`clean_params`). Edges land on the
    pulse grid; clips that touched in the file still touch, none overlap."""
    from ..generators import get_generator
    warnings: list[str] = []
    unknown: dict[str, int] = {}
    known: dict[str, object] = {}   # type_id → param specs, or None (unusable)
    bad_params: dict[tuple[str, str], int] = {}
    clips: list[Clip] = []
    prev_end_raw = None   # file end time of the previous clip
    prev_end = None       # its grid index
    for seg, c in sorted(analysis.clips(), key=lambda sc: sc[1].start_s):
        if c.type_id not in known:
            gen = get_generator(c.type_id)
            if getattr(gen, "missing", False):     # not installed (e.g. a plugin)
                known[c.type_id] = None
            else:
                # triphase generators only play on triphase tracks
                known[c.type_id] = (gen.param_specs()
                                    if getattr(gen, "domain", "pulse") == "pulse" else None)
        specs = known[c.type_id]
        if specs is None:
            unknown[c.type_id] = unknown.get(c.type_id, 0) + 1
            continue
        s = _grid(offset_s + c.start_s)
        e = _grid(offset_s + c.end_s)
        if prev_end is not None:
            touching = abs(c.start_s - prev_end_raw) < 1.0 / FS
            if s < prev_end or touching:
                s = prev_end            # no overlap, no hairline gap
        if e - s < 1:
            continue                     # shorter than one pulse
        prev_end_raw, prev_end = c.end_s, e
        start, length, trim = _placed(s / FS, (e - s) / FS)
        if length * FS < 1:
            continue
        name = f"{seg.action} {c.tempo_hz:.2f} Hz" if c.tempo_hz is not None else seg.action
        params, dropped = clean_params(specs, c.params)
        for key in dropped:
            bad_params[(c.type_id, key)] = bad_params.get((c.type_id, key), 0) + 1
        clips.append(Clip(GeneratorSource(c.type_id, params, int(c.seed)),
                          start_s=start, length_s=length, trim_s=trim,
                          gain=max(0.0, float(c.gain)), name=name))
    for type_id, n in unknown.items():
        warnings.append(f"unknown generator '{type_id}': {n} clip(s) skipped")
    for (type_id, key), n in bad_params.items():
        warnings.append(f"{type_id}: invalid value of '{key}' in {n} clip(s) "
                        f"replaced by the default")
    return clips, warnings


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < 2:
        return x.copy()
    n = min(n | 1, len(x) if len(x) % 2 else len(x) - 1)
    if n <= 1:
        return x.copy()
    pad = n // 2
    padded = np.pad(x, pad, mode="edge")
    kernel = np.full(n, 1.0 / n)
    return np.convolve(padded, kernel, mode="valid")


def activity_signal(analysis: StimVidAnalysis) -> np.ndarray:
    """How much is moving, 0..1 at the file's rate: ``c·s + (1 − c)`` with the
    confidence *c* and the speed *s* relative to its 95th percentile (where
    the confidence is ≥ 0.3), smoothed over ~0.5 s. Low confidence counts as
    full activity, so an unsure analysis never mutes the clips."""
    c = np.clip(analysis.confidence, 0.0, 1.0)
    speed = np.abs(analysis.speed)
    sure = speed[c >= ENVELOPE_MIN_CONFIDENCE]
    ref = float(np.percentile(sure, 95)) if len(sure) else 0.0
    s = np.clip(speed / max(ref, 1e-6), 0.0, 1.0)
    activity = c * s + (1.0 - c)
    return np.clip(_moving_average(activity, int(round(ENVELOPE_SMOOTH_S * analysis.fs))),
                   0.0, 1.0)


def simplify_points(t: np.ndarray, v: np.ndarray, tolerance: float) -> list[int]:
    """Indices of the points to keep so that linear interpolation between them
    stays within *tolerance* of every dropped value (Ramer–Douglas–Peucker on
    the value axis). The first and last point are always kept."""
    n = len(t)
    if n <= 2:
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        inner = slice(a + 1, b)
        line = v[a] + (v[b] - v[a]) * (t[inner] - t[a]) / max(t[b] - t[a], 1e-12)
        err = np.abs(v[inner] - line)
        k = int(np.argmax(err))
        if err[k] > tolerance:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return [int(i) for i in np.flatnonzero(keep)]


def activity_envelope(analysis: StimVidAnalysis, depth: float,
                      offset_s: float = 0.0) -> Envelope | None:
    """Multiply envelope ``1 − depth·(1 − activity)`` at ~4 Hz, simplified,
    on project time (video time + *offset_s*). None for depth 0 / no motion."""
    depth = float(min(max(depth, 0.0), 1.0))
    if depth <= 0 or analysis.n_samples == 0:
        return None
    activity = activity_signal(analysis)
    value = 1.0 - depth * (1.0 - activity)
    src_t = np.arange(len(value), dtype=np.float64) / analysis.fs
    end = max(analysis.duration_s, src_t[-1])
    t = np.arange(0.0, end, 1.0 / ENVELOPE_RATE)
    if len(t) and t[-1] > end - 1e-3:
        t[-1] = end                       # no near-duplicate last point
    elif len(t) == 0 or t[-1] < end:
        t = np.append(t, end)
    if offset_s < 0:                      # video starts before the timeline
        first = -offset_s
        if first >= t[-1]:
            return None
        t = np.concatenate([[first], t[t > first + 1e-3]])
    v = np.interp(t, src_t, value)
    keep = simplify_points(t, v, ENVELOPE_TOLERANCE)
    points = [(max(0.0, round(float(t[i]) + offset_s, 4)), round(float(v[i]), 4)) for i in keep]
    return Envelope(points=points, mode="multiply", interp="linear")


def envelope_lanes(envelope: Envelope) -> dict[str, Lane]:
    """Default lanes with *envelope* on both amplitude lanes (separate copies)."""
    lanes = {key: Lane() for key in LANE_KEYS}
    lanes["amp_l"] = Lane(envelope=envelope.clone())
    lanes["amp_r"] = Lane(envelope=envelope.clone())
    return lanes


def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def motion_pulses(analysis: StimVidAnalysis) -> np.ndarray:
    """(n, 4) float32 pulses at FS from the motion position: amplitude
    ``position·g`` (g fades in over confidence 0.2..0.5), frequency
    ``0.3 + 0.5·position``."""
    pos = np.clip(analysis.position, 0.0, 1.0)
    conf = np.clip(analysis.confidence, 0.0, 1.0)
    if analysis.fs != FS and len(pos):
        n = int(round(len(pos) / analysis.fs * FS))
        src_t = np.arange(len(pos)) / analysis.fs
        t = np.arange(n) / FS
        pos, conf = np.interp(t, src_t, pos), np.interp(t, src_t, conf)
    amp = pos * _smoothstep(conf, *MOTION_FADE)
    freq = FREQ_BASE + FREQ_SPAN * pos
    return np.ascontiguousarray(np.stack([amp, amp, freq, freq], axis=1), dtype=np.float32)


def build_import(analysis: StimVidAnalysis,
                 options: StimVidImportOptions | None = None) -> StimVidImport:
    """The tracks and markers an analysis imports as (see the module doc)."""
    opts = options or StimVidImportOptions()
    offset = float(opts.offset_s)
    out = StimVidImport(warnings=list(analysis.warnings))
    if opts.actions:
        clips, warnings = action_clips(analysis, offset)
        out.warnings.extend(warnings)
        if not analysis.clips():
            out.warnings.append("no action segments — analyse the video with --segments "
                                "(StimVid) to get generator clips")
        if clips:
            env = activity_envelope(analysis, opts.envelope_depth, offset)
            out.tracks.append(ImportTrack(ACTIONS_TRACK, clips,
                                          envelope_lanes(env) if env is not None else None))
    if opts.motion_track:
        data = motion_pulses(analysis)
        if len(data):
            start, length, trim = _placed(round(offset * FS) / FS, len(data) / FS)
            if length * FS >= 1:
                name = analysis.video or Path(analysis.path).name or "video"
                clip = Clip(PulseDataSource(data, origin=f"{name} (StimVid motion)"),
                            start_s=start, length_s=length, trim_s=trim,
                            name=f"{Path(name).stem} motion")
                out.tracks.append(ImportTrack(MOTION_TRACK, [clip]))
        else:
            out.warnings.append("the analysis has no motion signal")
    if opts.cut_markers:
        out.markers.extend((offset + t, "Cut") for t in analysis.cuts_s if offset + t >= 0)
    if opts.segment_markers:
        for seg in analysis.segments:
            if offset + seg.start_s >= 0:
                name = (seg.action if seg.intensity is None
                        else f"{seg.action} {seg.intensity}")
                out.markers.append((offset + seg.start_s, name))
    out.markers.sort(key=lambda m: m[0])
    if not out.tracks and not out.markers:
        out.warnings.append("nothing to import with these options")
    return out
