"""Where the satellites are and what their clocks show: the truth of a simulation.

The sources are those of pygnsslab: broadcast ephemerides (:class:`pygnsslab.orbits.broadcast.BroadcastEphemeris`) and precise
orbits with clocks (:class:`pygnsslab.orbits.precise.PreciseEphemeris`).  Any object with the same method can take their place::

    state(satellites, t0, dt=0.0, velocity=False) -> positions, clock offsets[, velocities]

with Earth-fixed positions [m] at ``t0 + dt`` and clocks [s] that contain the periodic relativistic term, and the attribute
``reference_point``: ``"APC"`` if the positions are those of the antenna phase centre, ``"COM"`` for the centre of mass.

References
----------
* IS-GPS-200N (2022), Galileo OS SIS ICD (2023): the user algorithms of the broadcast ephemerides
* Hilla (2016): SP3-d

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from pygnsslab.orbits.precise import PreciseEphemeris


def broadcast(nav) -> BroadcastEphemeris:
    """Broadcast ephemerides from a RINEX navigation file (or several), or from ``NavData``."""
    if isinstance(nav, (str, Path)):
        nav = io.read_rinex_nav(nav)
    elif isinstance(nav, (list, tuple)):
        nav = io.read_rinex_nav(*nav)
    return BroadcastEphemeris(nav)


def precise(sp3, clk=None) -> PreciseEphemeris:
    """Precise orbits (SP3 files) and clocks (RINEX clock files; default: those of the SP3 file)."""
    paths = [sp3] if isinstance(sp3, (str, Path)) else list(sp3)
    clocks = [clk] if isinstance(clk, (str, Path)) else list(clk or ())
    return PreciseEphemeris(io.read_sp3(*paths), io.read_rinex_clk(*clocks) if clocks else None)


def satellites_of(orbits) -> list[str]:
    """Names of all satellites of an orbit source."""
    if hasattr(type(orbits), "satellites") or "satellites" in vars(orbits):
        value = orbits.satellites
        return sorted(value() if callable(value) else value)
    if hasattr(orbits, "source"):
        return satellites_of(orbits.source)
    if hasattr(orbits, "nav"):
        return sorted(s for s in orbits.nav.satellites if orbits.has(s))
    return sorted(str(s) for s in orbits.sp3.sats if orbits.has(str(s)))


def covers(orbits, epochs: np.ndarray) -> bool:
    """Whether at least one satellite has a position at the first and at the last epoch."""
    names = satellites_of(orbits)
    return all(np.isfinite(orbits.state(names, t)[0]).any() for t in (epochs[0], epochs[-1]))
