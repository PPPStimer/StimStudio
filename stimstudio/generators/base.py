"""Generator base class, parameter specs, and a small registry.

A Generator turns parameters + a pulse count into a :class:`PulseTrack`.
Stochastic generators must be deterministic for a given ``seed`` so that a
cached render matches a later re-render by the sequencer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.params import ParamSpec
from ..core.pulse import PulseTrack


class Generator(ABC):
    type_id: str = "base"
    label: str = "Base"
    #: True if output depends on ``seed`` (enables the "new seed" button).
    stochastic: bool = False

    #: Short category for the browser ("activity", "shape", "rhythm", "manual", "import").
    category: str = "shape"
    #: "pulse" (amp/freq L/R) or "triphase" (volume, x, y, freq — triphase tracks only).
    domain: str = "pulse"
    #: True if the generator follows the project tempo. The renderer then passes
    #: the project BPM in ``params["_bpm"]`` (and re-renders when it changes).
    tempo_synced: bool = False
    #: Plugin generators: the source file name ("" for built-ins) and the
    #: plugin's own version string (stored in projects next to the type id).
    plugin_file: str = ""
    version: str = ""

    @classmethod
    def param_specs(cls) -> list[ParamSpec]:
        return []

    @classmethod
    def default_params(cls) -> dict:
        return {spec.key: spec.default for spec in cls.param_specs()}

    def merged_params(self, params: dict | None) -> dict:
        merged = self.default_params()
        if params:
            merged.update(params)
        return merged

    @abstractmethod
    def render(self, n: int, params: dict, seed: int = 0) -> PulseTrack:
        """Return a PulseTrack of exactly *n* pulses."""

    def segment_boundaries(self, n: int, params: dict, seed: int = 0) -> list[float]:
        """Times (s) where an internal segment/stage changes. Empty by default."""
        return []

    def stage_plan(self, n: int, params: dict, seed: int = 0) -> list[tuple[float, object]]:
        """``(start_s, kind)`` of each stage, the first at 0. Empty by default."""
        return []

    @classmethod
    def supports_stage_edit(cls) -> bool:
        """True if the stage lengths can be edited (``params["stage_lengths"]``)."""
        return False

    def manual_params_at(self, n: int, params: dict, seed: int = 0) -> dict:
        """Controllable parameter values after simulating *n* pulses. Empty by default."""
        return {}


# -- registry -------------------------------------------------------------
_REGISTRY: dict[str, type[Generator]] = {}


def register(cls: type[Generator]) -> type[Generator]:
    _REGISTRY[cls.type_id] = cls
    return cls


def unregister(type_id: str) -> None:
    """Remove a generator type (plugins being reloaded). Unknown ids are ignored."""
    _REGISTRY.pop(type_id, None)


def is_registered(type_id: str) -> bool:
    return type_id in _REGISTRY


class MissingGenerator(Generator):
    """Stands in for a generator type that isn't installed (a plugin the user
    doesn't have): renders silence, keeps the clip's params untouched."""

    category = "missing"
    missing = True

    def __init__(self, type_id: str = "missing"):
        self.type_id = type_id
        self.label = f"Missing generator: {type_id}"

    def merged_params(self, params: dict | None) -> dict:
        return dict(params or {})

    def render(self, n: int, params: dict, seed: int = 0) -> PulseTrack:
        return PulseTrack.zeros(n)


def get_generator(type_id: str) -> Generator:
    """An instance of *type_id*; a :class:`MissingGenerator` if it isn't installed."""
    cls = _REGISTRY.get(type_id)
    return cls() if cls is not None else MissingGenerator(type_id)


def list_generators() -> list[type[Generator]]:
    return list(_REGISTRY.values())
