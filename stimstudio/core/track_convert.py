"""Convert a standard track to a triphase one and back (Qt-free).

Each clip is rendered as it sounds on its track (source, clip effects, gain,
fades, stretch) and becomes a pulse-data clip of the other kind at the same
place. Beat-marks clips are silent and copied as they are. Track effects,
lanes and modulation routes stay with the original track: the converted track
starts with none.

Standard → triphase, two ways (``MODES``):

* ``levels`` — the same channel levels: channel A drives electrode L and B
  drives R (as the triphase outputs do), so the converted track gives the device
  the same A/B amplitudes (exact inverse of :func:`core.triphase.to_ab` for
  in-phase channels); the position follows from the levels.
* ``balance`` — volume = the louder channel, position = the A/B balance along
  the L–R axis through the centre (A alone → towards L, B alone → towards R),
  *width* 0..1 scales how far it goes.

Triphase → standard: the A/B amplitudes the pulse outputs make of it
(:func:`core.triphase.tri_to_pulses` with the project's calibration), both
frequencies = the pulse frequency.
"""

from __future__ import annotations

import numpy as np

from .model import BeatMarksSource, Clip, PulseDataSource, Track, regroup
from .pulse import FS
from .render import RenderCache, render_clip
from .triphase import (_UNIT, Calibration, phasors_to_tri, to_ab, tri_to_pulses,
                       xy_to_unit)

MODES = ("levels", "balance")
CONVERTIBLE = ("standard", "triphase")


def pulses_to_tri(pulses: np.ndarray, mode: str = "levels", width: float = 1.0,
                  cal: Calibration | None = None) -> np.ndarray:
    """(n, 4) A/B pulses → (n, 4) triphase data (volume, x, y, freq; 0..1)."""
    cal = cal or Calibration()
    p = np.asarray(pulses, dtype=np.float64)
    out = np.zeros((len(p), 4), dtype=np.float32)
    if not len(p):
        return out
    la, ra, lf, rf = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    total = la + ra
    # frequency: the louder side counts more; silence keeps the plain average
    freq = np.where(total > 1e-9, (la * lf + ra * rf) / np.maximum(total, 1e-9), (lf + rf) / 2)
    if mode == "balance":
        vol = np.maximum(la, ra)
        bal = np.where(total > 1e-9, (ra - la) / np.maximum(total, 1e-9), 0.0)
        half = (np.array(_UNIT["R"]) - np.array(_UNIT["L"])) / 2.0    # centre → R direction
        k = float(min(1.0, max(0.0, width)))
        x = bal * half[0] * k / max(1e-9, np.hypot(*half))
        y = np.zeros_like(x)
    elif mode == "levels":
        vol, x, y = _levels_to_tri(la, ra, cal)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    out[:, 0] = np.clip(vol, 0.0, 1.0)
    out[:, 1] = np.clip(xy_to_unit(x), 0.0, 1.0)
    out[:, 2] = np.clip(xy_to_unit(y), 0.0, 1.0)
    out[:, 3] = np.clip(freq, 0.0, 1.0)
    return out


#: phase differences of channel B tried per pulse (12 always found an exact one
#: in tests: in-phase channels alone often fall outside the disk)
PHASES = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)


def _levels_to_tri(la, ra, cal: Calibration):
    """(vol, x, y) whose A/B amplitudes are *la*, *ra*: of the phase differences
    that reproduce them, the one with the point nearest the centre."""
    best = None
    for ph in PHASES:
        vol, x, y = phasors_to_tri(la, ra * np.exp(1j * ph), cal)
        a, b = to_ab(vol, x, y, cal)
        score = (np.abs(a - la) + np.abs(b - ra)) * 1000.0 + np.hypot(x - cal.center_x,
                                                                       y - cal.center_y)
        if best is None:
            best = [score, vol, x, y]
        else:
            take = score < best[0]
            for i, v in enumerate((score, vol, x, y)):
                best[i] = np.where(take, v, best[i])
    return best[1], best[2], best[3]


def _converted_data(clip: Clip, to_type: str, cache, bpm, mode, width, cal) -> np.ndarray:
    from_domain = "pulse" if to_type == "triphase" else "triphase"
    data = render_clip(clip, cache, bpm, from_domain)
    if to_type == "triphase":
        if mode == "levels":
            return _levels_data(data, cal)
        return pulses_to_tri(data, mode, width, cal)
    return tri_to_pulses(data, cal or Calibration())


def _levels_data(pulses: np.ndarray, cal) -> np.ndarray:
    """``levels`` conversion with the volume left unclipped (may exceed 1)."""
    cal = cal or Calibration()
    p = np.asarray(pulses, dtype=np.float64)
    out = np.zeros((len(p), 4), dtype=np.float64)
    if not len(p):
        return out
    la, ra = p[:, 0], p[:, 1]
    total = la + ra
    vol, x, y = _levels_to_tri(la, ra, cal)
    out[:, 0] = vol
    out[:, 1] = np.clip(xy_to_unit(x), 0.0, 1.0)
    out[:, 2] = np.clip(xy_to_unit(y), 0.0, 1.0)
    out[:, 3] = np.where(total > 1e-9, (la * p[:, 2] + ra * p[:, 3]) / np.maximum(total, 1e-9),
                         (p[:, 2] + p[:, 3]) / 2)
    return out


def _clip_from(clip: Clip, data: np.ndarray) -> Clip:
    return Clip(PulseDataSource(np.ascontiguousarray(np.clip(data, 0.0, 1.0), np.float32),
                                origin=f"converted: {clip.name}"),
                start_s=clip.start_s, length_s=len(data) / FS, name=clip.name,
                muted=clip.muted, group=clip.group)


def convert_track(track: Track, to_type: str, cache: RenderCache | None = None,
                  bpm: float = 120.0, mode: str = "levels", width: float = 1.0,
                  cal: Calibration | None = None) -> tuple[Track, float]:
    """A new track of *to_type* with every clip of *track* converted, and the
    volume scale applied (1.0, or less when the channel levels need more than the
    triphase volume can give: both channels near full; the whole track is then
    scaled down evenly, so the relations stay)."""
    if track.type not in CONVERTIBLE or to_type not in CONVERTIBLE or to_type == track.type:
        raise ValueError(f"cannot convert a {track.type} track to {to_type}")
    parts = []
    for c in track.clips:
        if isinstance(c.source, BeatMarksSource):
            parts.append((c, None))
        else:
            parts.append((c, _converted_data(c, to_type, cache, bpm, mode, width, cal)))
    scale = 1.0
    if to_type == "triphase":
        peak = max((float(d[:, 0].max()) for _c, d in parts if d is not None and len(d)),
                   default=0.0)
        if peak > 1.0:
            scale = 1.0 / peak
            for _c, d in parts:
                if d is not None:
                    d[:, 0] *= scale
    clips = [c.clone(fresh_id=True) if d is None else _clip_from(c, d) for c, d in parts]
    regroup(clips)
    suffix = "triphase" if to_type == "triphase" else "standard"
    out = Track(name=f"{track.name} ({suffix})", type=to_type, clips=clips,
                gain=track.gain, color=track.color, overlap=track.overlap,
                join_s=track.join_s, smooth_joins=track.smooth_joins)
    return out, scale
