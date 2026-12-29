"""Movements of the station with the tides.

The Earth yields to the attraction of Moon and Sun (solid Earth tide, some decimetres), to the changing centrifugal force of the polar motion
(pole tide, some millimetres) and to the weight of the ocean tides (ocean loading, up to some centimetres at the coast).  Coordinates of
reference frames do not contain these movements; the antenna makes them.

References
----------
* Petit and Luzum (2010), IERS Conventions, sections 7.1.1 (solid Earth tide), 7.1.2 (ocean loading), 7.1.4 (pole tide)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.coords import ecef_to_geodetic, enu_to_ecef
from pygnsslab.models import tides
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from ..effects import Effect, register


class _Tide(Effect):
    stage = "site"

    def prepare(self, world, receiver) -> None:
        self._world = world

    def _at(self, t, xyz) -> np.ndarray:
        raise NotImplementedError

    def displacement(self, epochs, xyz) -> np.ndarray:
        """The movement is slow (below 0.1 mm per second), so the engine may ask for it a moment before and after the epochs."""
        return np.array([self._at(t, x) for t, x in zip(epochs, xyz, strict=True)]).reshape(-1, 3)


@register("solid-earth-tide")
class SolidEarthTide(_Tide):
    """Solid Earth tide of the IERS Conventions, with the permanent part (conventional tide-free coordinates)."""

    def _at(self, t, xyz) -> np.ndarray:
        ut1 = self._world.erp.at(t)[2] if self._world.erp is not None else 0.0
        sun, moon = sun_moon_ecef(t, ut1)
        return tides.solid_earth_tide(xyz, sun, moon, float(gtime.gmst(t, ut1)), t=t)


@register("pole-tide")
class PoleTide(_Tide):
    """Solid Earth pole tide; needs Earth rotation parameters."""

    def _at(self, t, xyz) -> np.ndarray:
        if self._world.erp is None:
            return np.zeros(3)
        xp, yp, _, _ = self._world.erp.at(t)
        return tides.pole_tide(xyz, t, xp, yp)


@register("ocean-loading")
class OceanLoading(_Tide):
    """Ocean tide loading, 11 main tides.

    ``file``: a BLQ file with the station; ``station``: its name there (default: name of the receiver).
    """

    def __init__(self, file: str = "", station: str = ""):
        self.file, self.station = file, station

    def prepare(self, world, receiver) -> None:
        from pygnsslab.io.blq import read_blq

        path = world.scenario.path(self.file) if self.file else world.downloader.ocean_loading()
        name = (self.station or receiver.name).upper()[:4]
        table = read_blq(path)
        if name not in table:
            raise ValueError(f"ocean-loading: {path} has no station {name}")
        self._amplitude, self._phase = table[name]["amplitude"], table[name]["phase"]

    def _at(self, t, xyz) -> np.ndarray:
        return tides.ocean_loading(xyz, t, self._amplitude, self._phase)


@register("own-displacement")
class OwnDisplacement(Effect):
    """A movement of the station from a table: ``table`` has rows [seconds, east, north, up] [s, m], linear in between."""

    stage = "site"

    def __init__(self, table: list | None = None):
        self.table = np.array(table if table is not None else [[0.0, 0.0, 0.0, 0.0]], dtype=float)
        if self.table.ndim != 2 or self.table.shape[1] != 4 or np.any(np.diff(self.table[:, 0]) < 0):
            raise ValueError("own-displacement: rows [seconds, east, north, up] with ascending times are needed")

    def prepare(self, world, receiver) -> None:
        self._start = world.scenario.start

    def displacement(self, epochs, xyz) -> np.ndarray:
        s = (epochs - self._start).astype("timedelta64[ns]").astype(np.int64) / 1e9
        enu = np.column_stack([np.interp(s, self.table[:, 0], self.table[:, i]) for i in (1, 2, 3)])
        out = np.empty_like(enu)
        for k, x in enumerate(xyz):
            lat, lon, _ = ecef_to_geodetic(x)
            out[k] = enu_to_ecef(enu[k], float(lat), float(lon))
        return out
