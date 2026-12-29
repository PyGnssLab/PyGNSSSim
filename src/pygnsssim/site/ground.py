"""Movements of the ground that do not come from the tides: earthquakes, landslides, or a table of the user.

These are shapes of signals for testing methods that look for them, not models of an earthquake.  A step has the smooth form of a finite rise time; a wave
is a harmonic oscillation that begins and decays; creep is a constant velocity.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.coords import ecef_to_geodetic

from ..effects import Effect, register


class _Ground(Effect):
    stage = "site"

    def prepare(self, world, receiver) -> None:
        self._start = world.scenario.start

    def enu(self, seconds: np.ndarray) -> np.ndarray:
        """Movement to the east, north and up [m] (n, 3)."""
        raise NotImplementedError

    def displacement(self, epochs, xyz) -> np.ndarray:
        e, n, u = self.enu((epochs - self._start).astype("timedelta64[ns]").astype(np.int64) / 1e9).T
        lat, lon, _ = ecef_to_geodetic(xyz)
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
        return np.column_stack([-so * e - sl * co * n + cl * co * u, co * e - sl * so * n + cl * so * u, cl * n + sl * u])


@register("own-displacement")
class OwnDisplacement(_Ground):
    """A movement of the station from a table: ``table`` has rows [seconds, east, north, up] [s, m], linear in between."""

    def __init__(self, table: list | None = None):
        self.table = np.array(table if table is not None else [[0.0, 0.0, 0.0, 0.0]], dtype=float)
        if self.table.ndim != 2 or self.table.shape[1] != 4 or np.any(np.diff(self.table[:, 0]) < 0):
            raise ValueError("own-displacement: rows [seconds, east, north, up] with ascending times are needed")

    def enu(self, seconds) -> np.ndarray:
        return np.column_stack([np.interp(seconds, self.table[:, 0], self.table[:, i]) for i in (1, 2, 3)])


@register("ground-motion")
class GroundMotion(_Ground):
    """Earthquake or landslide.

    ``steps``: rows [seconds, east, north, up, rise time], permanent offsets [m]; ``waves``: rows [seconds, east, north, up, period, decay], oscillations
    with these amplitudes [m] that fall to 1/e within ``decay`` [s]; ``creep``: [seconds, east, north, up], velocity [m per day] from this time on.
    """

    def __init__(self, steps: list | None = None, waves: list | None = None, creep: list | None = None):
        def rows(value, number, name):
            table = np.array(value or np.zeros((0, number)), dtype=float).reshape(-1, number) if np.size(value or []) % number == 0 else None
            if table is None:
                raise ValueError(f"ground-motion: {name} needs rows of {number} numbers")
            return table

        self.steps, self.waves, self.creep = rows(steps, 5, "steps"), rows(waves, 6, "waves"), rows(creep, 4, "creep")

    def enu(self, seconds) -> np.ndarray:
        out = np.zeros((seconds.size, 3))
        for t0, e, n, u, rise in self.steps:
            x = np.clip((seconds - t0) / rise, 0.0, 1.0) if rise > 0 else (seconds >= t0).astype(float)
            out += (x - np.sin(2.0 * np.pi * x) / (2.0 * np.pi))[:, None] * [e, n, u]                  # velocity and acceleration begin and end with zero
        for t0, e, n, u, period, decay in self.waves:
            s = np.maximum(seconds - t0, 0.0)
            out += ((1.0 - np.exp(-((s / period) ** 2))) * np.exp(-s / decay) * np.sin(2.0 * np.pi * s / period))[:, None] * [e, n, u]
        for t0, e, n, u in self.creep:
            out += (np.maximum(seconds - t0, 0.0) / 86400.0)[:, None] * [e, n, u]
        return out
