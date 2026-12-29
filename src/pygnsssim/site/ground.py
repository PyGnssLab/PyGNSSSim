"""Movements of the ground that do not come from the tides: motion over the years, earthquakes, landslides, or a table of the user.

``ground-motion`` has shapes of signals for testing methods that look for them, not models of an earthquake.  A step has the smooth form of a finite rise time; a
wave is a harmonic oscillation that begins and decays; creep is a constant velocity.

``station-motion`` makes simulations of different days belong together: the station moves with its velocity and the seasons.  Loading by the atmosphere, the
ocean or water on land is published as tables of displacements by several services; ``own-displacement`` reads such a table.
"""

from __future__ import annotations

import csv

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
    """A movement of the station from a table, linear between the rows.

    ``table``: rows [seconds, east, north, up] [s, m]; or ``file``: a CSV file with a header line and the columns ``time`` (ISO format, GPS time) or ``mjd``, ``east``,
    ``north``, ``up`` [m], for example the loading by atmosphere and water.
    """

    def __init__(self, table: list | None = None, file: str = ""):
        self.file = file
        self.table = np.array(table if table is not None else [[0.0, 0.0, 0.0, 0.0]], dtype=float)
        if self.table.ndim != 2 or self.table.shape[1] != 4 or np.any(np.diff(self.table[:, 0]) < 0):
            raise ValueError("own-displacement: rows [seconds, east, north, up] with ascending times are needed")

    def prepare(self, world, receiver) -> None:
        super().prepare(world, receiver)
        if not self.file:
            return
        with open(world.scenario.path(self.file), newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(line for line in fh if line.strip() and not line.startswith("#")))
        columns = {k.strip().lower(): [r[k] for r in rows] for k in rows[0]} if rows else {}
        if not {"east", "north", "up"} <= set(columns) or not {"time", "mjd"} & set(columns):
            raise ValueError(f"own-displacement: {self.file} needs the columns time or mjd, east, north, up")
        if "time" in columns:
            when = np.array([v.strip().rstrip("Z") for v in columns["time"]], dtype="datetime64[ns]")
        else:
            when = np.datetime64("1858-11-17", "ns") + np.round(np.array(columns["mjd"], dtype=float) * 86400e9).astype("timedelta64[ns]")
        seconds = (when - self._start).astype(np.int64) / 1e9
        last = world.scenario.duration
        if seconds[0] > 0 or seconds[-1] < last:
            raise ValueError(f"own-displacement: {self.file} does not cover the time of the scenario")
        self.table = np.column_stack([seconds, *(np.array(columns[c], dtype=float) for c in ("east", "north", "up"))])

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


@register("station-motion")
class StationMotion(_Ground):
    """Motion of the station over the years: ``velocity`` [mm/year], amplitudes of the ``annual`` and ``semiannual`` oscillation [mm], all east, north, up.

    ``reference``: date to which the position of the receiver refers; ``annual_maximum``: time of the maximum, as a fraction of the year.
    """

    def __init__(self, velocity=(0.0, 0.0, 0.0), reference: str = "2020-01-01", annual=(0.0, 0.0, 0.0), semiannual=(0.0, 0.0, 0.0), annual_maximum: float = 0.0):
        self.velocity, self.annual, self.semiannual = (np.array(v, dtype=float) for v in (velocity, annual, semiannual))
        self.reference, self.annual_maximum = np.datetime64(str(reference), "ns"), float(annual_maximum)

    def enu(self, seconds) -> np.ndarray:
        year = 365.25 * 86400.0
        t = ((self._start - self.reference).astype("timedelta64[ns]").astype(np.int64) / 1e9 + seconds) / year
        begin = self._start.astype("datetime64[Y]").astype("datetime64[ns]")
        season = 2.0 * np.pi * (((self._start - begin).astype(np.int64) / 1e9 + seconds) / year - self.annual_maximum)
        return 1e-3 * (np.outer(t, self.velocity) + np.outer(np.cos(season), self.annual) + np.outer(np.cos(2.0 * season), self.semiannual))
