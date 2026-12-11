"""User generator plugins: ``*.py`` files in the plugin folder.

A plugin file defines :class:`Generator` subclasses exactly like the built-in
ones (``type_id``, ``label``, ``category``, ``param_specs``, ``render``). The
inspector, presets, variations and automation work from the ``ParamSpec`` list,
so a plugin needs no UI code. See ``PLUGIN_TEMPLATE`` for a commented example.

Safety rules:

* plugins load only when the user enabled them (the caller decides);
* a file loads only if the user trusted it: its sha256 is remembered in a small
  JSON trust store, and a changed file has to be trusted again;
* a plugin may not replace a built-in generator type;
* each file loads in its own ``try``: a broken file is reported, never fatal;
* ``render`` runs through a guard: an exception gives silence, and the output
  is checked (length, NaN / inf, range 0..1) before it reaches the mixer.

No Qt here: the GUI and the tests drive this module.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.pulse import PulseTrack
from .base import _REGISTRY, Generator, MissingGenerator, register, unregister

log = logging.getLogger(__name__)

#: File status values.
LOADED, ERROR, UNTRUSTED, CHANGED, TRUSTED = "loaded", "error", "untrusted", "changed", "trusted"

TEMPLATE_NAME = "my_generator.py"


def default_folder() -> Path:
    """``%APPDATA%\\StimStudio\\generators`` (``~/.config/StimStudio/generators``
    elsewhere); ``STIMSTUDIO_PLUGIN_DIR`` overrides it."""
    env = os.environ.get("STIMSTUDIO_PLUGIN_DIR")
    if env:
        return Path(env)
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "StimStudio" / "generators"


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class PluginFile:
    """What happened to one plugin file."""

    path: Path
    sha256: str = ""
    status: str = UNTRUSTED
    error: str = ""
    #: type ids this file registered
    type_ids: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.path.name


class RenderErrors:
    """Thread-safe count of plugin render failures, per type id."""

    def __init__(self):
        self._lock = threading.Lock()
        self.count: dict[str, int] = {}
        self.last: dict[str, str] = {}

    def add(self, type_id: str, message: str) -> None:
        with self._lock:
            self.count[type_id] = self.count.get(type_id, 0) + 1
            self.last[type_id] = message

    def clear(self) -> None:
        with self._lock:
            self.count.clear()
            self.last.clear()


def _as_pulse_track(out, n: int) -> PulseTrack:
    """*out* (a PulseTrack or an ``(m, 4)`` array) checked and fixed to *n*
    pulses in 0..1. Raises ``TypeError`` / ``ValueError`` for unusable output."""
    if isinstance(out, PulseTrack):
        arr = out.to_array()
    else:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"render() returned shape {arr.shape}, expected ({n}, 4)")
    arr = np.array(arr, dtype=np.float32)
    if len(arr) != n:
        fixed = np.zeros((n, 4), np.float32)
        fixed[:min(n, len(arr))] = arr[:n]
        arr = fixed
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(arr, 0.0, 1.0, out=arr)
    return PulseTrack.from_array(arr)


def _guarded(cls: type[Generator], file_name: str, errors: RenderErrors) -> type[Generator]:
    """A subclass of *cls* whose ``render`` can't crash or emit bad values."""
    original = cls.render

    def render(self, n, params, seed=0):
        try:
            return _as_pulse_track(original(self, n, params, seed), n)
        except Exception as exc:  # noqa: BLE001 - plugin code: anything can happen
            errors.add(cls.type_id, f"{type(exc).__name__}: {exc}")
            log.warning("plugin generator %r failed: %s", cls.type_id, exc)
            return PulseTrack.zeros(n)

    attrs = {"render": render, "plugin_file": file_name,
             "version": str(getattr(cls, "version", "") or "1"),
             "__module__": cls.__module__, "__qualname__": cls.__qualname__,
             "__doc__": cls.__doc__}
    return type(cls.__name__, (cls,), attrs)


class TrustStore:
    """``{file name: sha256}`` of the plugin files the user trusted (JSON)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.hashes = {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except (OSError, ValueError):
            self.hashes = {}

    def is_trusted(self, name: str, sha256: str) -> bool:
        return self.hashes.get(name) == sha256

    def known(self, name: str) -> bool:
        return name in self.hashes

    def trust(self, name: str, sha256: str) -> None:
        self.hashes[name] = sha256
        self._save()

    def revoke(self, name: str) -> None:
        if self.hashes.pop(name, None) is not None:
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.hashes, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)


class PluginManager:
    """Finds, loads and reloads the plugin files of one folder."""

    def __init__(self, folder: Path | None = None, trust_path: Path | None = None):
        self.folder = Path(folder) if folder else default_folder()
        self.trust = TrustStore(trust_path or self.folder.parent / "plugin_trust.json")
        self.files: list[PluginFile] = []
        self.errors = RenderErrors()
        self.enabled = False
        self._loaded_ids: list[str] = []
        self._modules: list[str] = []

    # ── discovery ───────────────────────────────────────────────────────────
    def scan(self) -> list[PluginFile]:
        """The ``*.py`` files of the folder with their trust status (nothing runs)."""
        out = []
        if self.folder.is_dir():
            for path in sorted(self.folder.glob("*.py"), key=lambda p: p.name.lower()):
                if path.name.startswith("_"):
                    continue
                try:
                    digest = file_hash(path)
                except OSError as exc:
                    out.append(PluginFile(path, status=ERROR, error=str(exc)))
                    continue
                if self.trust.is_trusted(path.name, digest):
                    status = TRUSTED
                elif self.trust.known(path.name):
                    status = CHANGED
                else:
                    status = UNTRUSTED
                out.append(PluginFile(path, digest, status))
        return out

    def pending(self) -> list[PluginFile]:
        """Files that are new or changed since the user trusted them."""
        return [f for f in self.files if f.status in (UNTRUSTED, CHANGED)]

    # ── loading ─────────────────────────────────────────────────────────────
    def unload(self) -> None:
        for type_id in self._loaded_ids:
            unregister(type_id)
        for name in self._modules:
            sys.modules.pop(name, None)
        self._loaded_ids, self._modules = [], []
        self.errors.clear()

    def load(self, enabled: bool | None = None) -> list[PluginFile]:
        """(Re)load: unregister the old plugin types, then import every trusted
        file when plugins are enabled. Returns the file list."""
        if enabled is not None:
            self.enabled = bool(enabled)
        self.unload()
        self.files = self.scan()
        if not self.enabled:
            return self.files
        for pf in self.files:
            if pf.status == TRUSTED:   # trusted, not yet loaded
                self._load_file(pf)
        return self.files

    def _load_file(self, pf: PluginFile) -> None:
        builtins = dict(_REGISTRY)
        mod_name = f"stimstudio_plugin_{hashlib.sha1(str(pf.path).encode()).hexdigest()[:12]}"
        try:
            # run exactly the bytes that were trusted (no swap between hash and import)
            code = pf.path.read_bytes()
            if hashlib.sha256(code).hexdigest() != pf.sha256:
                raise RuntimeError("the file changed while loading")
            spec = importlib.util.spec_from_file_location(mod_name, pf.path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            self._modules.append(mod_name)
            exec(compile(code, str(pf.path), "exec"), module.__dict__)  # noqa: S102 - trusted plugin
        except BaseException as exc:  # noqa: BLE001 - SystemExit etc. too
            self._restore(builtins)
            pf.status, pf.error = ERROR, f"{type(exc).__name__}: {exc}"
            log.warning("plugin %s: %s", pf.name, pf.error)
            return

        # classes the file defines (registered with @register or not)
        found = {}
        for obj in vars(module).values():
            if (inspect.isclass(obj) and issubclass(obj, Generator)
                    and obj.__module__ == mod_name and not inspect.isabstract(obj)
                    and obj is not MissingGenerator):
                found[obj.type_id] = obj
        for type_id, cls in list(_REGISTRY.items()):
            if type_id not in builtins and cls.__module__ == mod_name:
                found.setdefault(type_id, cls)
        self._restore(builtins)

        problems = []
        for type_id, cls in found.items():
            if not type_id or type_id == "base":
                problems.append(f"{cls.__name__}: no type_id")
            elif type_id in builtins:
                problems.append(f"{type_id}: the type id is already used")
            else:
                register(_guarded(cls, pf.name, self.errors))
                self._loaded_ids.append(type_id)
                pf.type_ids.append(type_id)
        if not pf.type_ids:
            pf.status = ERROR
            pf.error = "; ".join(problems) or "no Generator subclass found"
        else:
            pf.status = LOADED
            pf.error = "; ".join(problems)

    @staticmethod
    def _restore(builtins: dict) -> None:
        """Undo whatever the plugin did to the registry while it ran."""
        # key by key, never empty: a render thread may be reading it
        for type_id in [k for k in _REGISTRY if k not in builtins]:
            _REGISTRY.pop(type_id, None)
        for type_id, cls in builtins.items():
            if _REGISTRY.get(type_id) is not cls:
                _REGISTRY[type_id] = cls

    # ── trust ───────────────────────────────────────────────────────────────
    def trust_file(self, name: str) -> None:
        for pf in self.files:
            if pf.name == name and pf.sha256:
                self.trust.trust(name, pf.sha256)

    def revoke_file(self, name: str) -> None:
        self.trust.revoke(name)

    # ── template ────────────────────────────────────────────────────────────
    def create_template(self) -> Path:
        """Write the example plugin (never overwrites: a free name is chosen)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / TEMPLATE_NAME
        i = 2
        while path.exists():
            path = self.folder / f"my_generator_{i}.py"
            i += 1
        path.write_text(PLUGIN_TEMPLATE, encoding="utf-8")
        return path


def is_plugin(type_id: str) -> bool:
    cls = _REGISTRY.get(type_id)
    return bool(cls is not None and cls.plugin_file)


_manager: PluginManager | None = None


def manager() -> PluginManager:
    """The app-wide plugin manager (created on first use)."""
    global _manager
    if _manager is None:
        _manager = PluginManager()
    return _manager


PLUGIN_TEMPLATE = '''"""Example StimStudio generator plugin.

Put .py files like this one in the plugin folder, enable plugins in
Tools > Plugins, trust the file and press Reload. Every Generator subclass in
the file becomes a generator in the browser; its parameters get the usual
inspector controls, presets, variations and automation for free.

Rules
* type_id must be unique: it is stored in projects and presets. Never change
  it after you used the generator, or old projects won't find it.
* render(n, params, seed) returns exactly n pulses (40 per second) as a
  PulseTrack: four arrays in 0..1 (amplitude L/R, frequency L/R).
* Be deterministic for a given seed: the same input must give the same output.
* Errors are caught: a failing render plays silence and shows in the Plugins
  window. Values outside 0..1 are clipped, NaN becomes 0.
* Projects save the rendered pulses of plugin clips, so they still play on a
  computer without the plugin (but can't be edited there).
"""

import numpy as np

from stimstudio.generators import FS, Generator, ParamSpec, PulseTrack, register


@register
class TidalWave(Generator):
    type_id = "my_tidal_wave"        # unique, never change it
    label = "Tidal wave (plugin)"    # name in the browser
    category = "shape"               # browser group: activity, shape, rhythm, ...
    version = "1"                    # stored with clips; raise it when render changes
    stochastic = True                # True: output depends on the seed

    @classmethod
    def param_specs(cls):
        # ParamSpec(key, label, kind, default, min, max, step)
        # kinds: "float", "int", "bool", "choice" (choices=(...)), "str"
        return [
            ParamSpec("period", "Wave period (s)", "float", 8.0, 1.0, 60.0, 0.5),
            ParamSpec("low", "Amp low", "float", 0.2, 0.0, 1.0, 0.01),
            ParamSpec("high", "Amp high", "float", 0.9, 0.0, 1.0, 0.01),
            ParamSpec("ripple", "Ripple", "float", 0.1, 0.0, 0.5, 0.01),
            ParamSpec("freq", "Frequency", "float", 0.5, 0.0, 1.0, 0.01),
        ]

    def render(self, n, params, seed=0):
        p = self.merged_params(params)          # defaults + the clip's values
        t = np.arange(n, dtype=np.float32) / FS  # time of each pulse in seconds
        rng = np.random.default_rng(seed)
        wave = 0.5 - 0.5 * np.cos(2 * np.pi * t / p["period"])
        ripple = p["ripple"] * np.sin(2 * np.pi * t * rng.uniform(1.5, 3.0))
        amp = p["low"] + (p["high"] - p["low"]) * wave + ripple
        freq = np.full(n, p["freq"], dtype=np.float32)
        return PulseTrack(amp, amp, freq, freq)
'''
