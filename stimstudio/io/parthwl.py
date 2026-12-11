"""``.parthwl`` segment files ↔ clips.

A ``.parthwl`` is JSON: a generator definition plus an optional base64 cache of
rendered pulses (see ``docs/PARTHWL_FORMAT.md``). Two producers exist
and they use it differently:

* **WaveHowl** — the generator definition is the source of truth; effects are
  WaveHowl-style (no ``channels`` key, fixed canonical order, ``feel`` means
  exponent ``1/feel``).
* **HWL Viewer** — the cache holds the real (un-effected) pulses and the
  generator is a placeholder ``waveform`` with empty params; effects are
  HWL-Viewer-style (with ``channels``), which is also StimStudio's format.

Both import as clips; the export side writes the HWL Viewer convention for
pulse clips and a real generator for generator clips, always with a cache.

File parameters of the generator (WAV import) are stored relative to the
file's folder, with the absolute path under ``abs_paths`` as the fallback
(like media paths in a project); loading turns them absolute again. A preset
folder can therefore be moved together with its sound files.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from ..core.model import Clip, GeneratorSource, PulseDataSource
from ..core.pulse import FS, array_from_bytes, array_to_bytes

FORMAT = "parthwl"
VERSION = 1
CACHE_ENCODING = "base64-f32le"

#: WaveHowl's fixed effect order (its effects ignore list order).
WAVEHOWL_ORDER = (
    "channel_swap", "invert_frequencies", "frequency_adjust",
    "random_amplitude_noise", "random_frequency_noise",
    "amplitude_feel", "frequency_feel", "scale_frequency", "scale_amplitude",
)


def _path_params(part: dict) -> list[str]:
    from ..core.media import path_params
    gen = part.get("generator") or {}
    params = gen.get("params") or {}
    return [k for k in path_params(str(gen.get("type", ""))) if str(params.get(k) or "").strip()]


def store_part_paths(part: dict, base_dir) -> dict:
    """A copy of *part* whose file parameters are relative to *base_dir*."""
    from ..core.media import norm, relative_path
    keys = _path_params(part)
    if not keys:
        return part
    part = json.loads(json.dumps(part))
    params = part["generator"]["params"]
    abs_paths = part.setdefault("abs_paths", {})
    for key in keys:
        absolute = norm(params[key])
        abs_paths[key] = absolute
        rel = relative_path(absolute, base_dir)
        params[key] = rel if rel is not None else absolute
    return part


def resolve_part_paths(part: dict, base_dir) -> dict:
    """In place: file parameters absolute again (relative tried first, then the
    stored absolute path; the absolute one is kept when neither exists)."""
    import os
    from ..core.media import norm
    abs_paths = part.pop("abs_paths", None) or {}
    params = (part.get("generator") or {}).get("params") or {}
    for key in _path_params(part):
        stored = str(params[key])
        candidates = [stored] if os.path.isabs(stored) else [os.path.join(os.fspath(base_dir),
                                                                          stored)]
        if abs_paths.get(key):
            candidates.append(abs_paths[key])
        found = next((c for c in candidates if os.path.isfile(c)), None)
        params[key] = norm(found or abs_paths.get(key) or candidates[0])
    return part


def load_parthwl(path) -> dict:
    part = json.loads(Path(path).read_text(encoding="utf-8"))
    if part.get("format") != FORMAT:
        raise ValueError("not a .parthwl file (wrong or missing 'format')")
    return resolve_part_paths(part, Path(path).resolve().parent)


def decode_cache(part: dict):
    cache = part.get("cache")
    if not cache:
        return None
    return array_from_bytes(base64.b64decode(cache["data"]))


def _is_placeholder_generator(part: dict) -> bool:
    gen = part.get("generator") or {}
    return gen.get("type") in (None, "waveform") and not gen.get("params")


def convert_wavehowl_effects(effects: list[dict], seed: int = 0) -> list[dict]:
    """Translate a WaveHowl effect list into StimStudio's ordered chain."""
    order = {t: i for i, t in enumerate(WAVEHOWL_ORDER)}
    out = []
    for fx in sorted((e for e in effects if e.get("type") in order),
                     key=lambda e: order[e["type"]]):
        fx = dict(fx)
        if fx["type"] in ("amplitude_feel", "frequency_feel"):
            feel = float(fx.get("feel", 1.0))
            fx["feel"] = 1.0 / feel if feel > 0 else 1.0
        if fx["type"] in ("random_amplitude_noise", "random_frequency_noise"):
            fx.setdefault("seed", int(seed))
        fx.setdefault("channels", ["A", "B"])
        out.append(fx)
    return out


def part_to_clip(part: dict, start_s: float = 0.0) -> Clip:
    """Build a clip from a loaded part."""
    gen = part.get("generator") or {}
    effects = list(part.get("effects") or [])
    hwl_viewer_style = any("channels" in e for e in effects)
    cached = decode_cache(part)
    duration = float(part.get("duration_s", 0.0))

    # StimStudio writes an explicit "source"; files without it (HWL Viewer) store
    # their real pulses in the cache under a placeholder generator
    explicit = part.get("source")
    is_pulses = explicit == "pulses" if explicit else _is_placeholder_generator(part)
    if cached is not None and is_pulses:
        source = PulseDataSource(cached, origin=f"parthwl:{part.get('name', '')}")
        trim_s = 0.0
        duration = duration or len(cached) / FS
    else:
        source = GeneratorSource(gen.get("type", "waveform"), dict(gen.get("params", {})),
                                 int(gen.get("seed", 0)))
        trim_s = float(part.get("trim_start_s", 0.0))
        if isinstance(gen.get("plugin"), dict):
            source.plugin = dict(gen["plugin"])
        if cached is not None:
            from ..generators import is_registered
            if not is_registered(source.type_id):
                # a plugin the user doesn't have: play the stored render
                pad = np.zeros((round(trim_s * FS), cached.shape[1]), np.float32)
                source.fallback = np.concatenate([pad, cached]).astype(np.float32)
    if not hwl_viewer_style:
        effects = convert_wavehowl_effects(effects, int(gen.get("seed", 0)))

    stretch = float(part.get("stretch", 1.0) or 1.0)
    if cached is not None and is_pulses and "duration_s" not in part:
        duration *= stretch
    return Clip(
        stretch=min(10.0, max(0.1, stretch)),
        source=source, start_s=start_s, length_s=duration, trim_s=trim_s,
        fade_in_s=float(part.get("fade_in_seconds", 0.3)) if part.get("start_at_zero") else 0.0,
        fade_out_s=float(part.get("fade_seconds", 0.3)) if part.get("end_at_zero") else 0.0,
        effects=effects, name=part.get("name", ""),
    )


def clip_to_part(clip: Clip, rendered=None) -> dict:
    """A .parthwl dict for *clip*. *rendered* is the clip's source render to
    embed as cache (pass ``render_source`` output; fades are stored as flags)."""
    if clip.source.kind == "audio":
        raise ValueError("audio modulator clips cannot be saved as .parthwl")
    if isinstance(clip.source, GeneratorSource):
        generator = {"type": clip.source.type_id, "seed": int(clip.source.seed),
                     "params": dict(clip.source.params)}
        from ..generators import get_generator
        gen = get_generator(clip.source.type_id)
        if gen.plugin_file:
            generator["plugin"] = {"file": gen.plugin_file, "version": str(gen.version or "")}
        elif clip.source.plugin:
            generator["plugin"] = dict(clip.source.plugin)
        source = "generator"
    else:
        generator = {"type": "waveform", "seed": 0, "params": {}}
        source = "pulses"
    part = {
        "format": FORMAT, "version": VERSION, "fs": FS,
        "name": clip.name, "duration_s": float(clip.length_s),
        "trim_start_s": float(clip.trim_s) if source == "generator" else 0.0,
        "end_at_zero": clip.fade_out_s > 0, "fade_seconds": float(clip.fade_out_s or 0.3),
        "start_at_zero": clip.fade_in_s > 0, "fade_in_seconds": float(clip.fade_in_s or 0.3),
        "generator": generator, "source": source,
        "effects": [dict(e) for e in clip.effects],
        "channel_map": {"left": "A", "right": "B"},
    }
    if clip.stretch != 1.0:
        part["stretch"] = float(clip.stretch)
    if rendered is not None:
        part["cache"] = {"encoding": CACHE_ENCODING, "n": int(len(rendered)), "fs": FS,
                         "data": base64.b64encode(array_to_bytes(rendered)).decode("ascii")}
    return part


def save_parthwl(path, part: dict) -> None:
    path = Path(path)
    part = store_part_paths(part, path.resolve().parent)
    path.write_text(json.dumps(part, indent=2, ensure_ascii=False), encoding="utf-8")
