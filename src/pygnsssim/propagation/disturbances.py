"""Disturbances of the atmosphere that move over a region.

They are functions of the place and the time, so receivers of a network see them one after another, and a difference between two stations contains what
lies between them.

``travelling-ionosphere``
    A plane wave of the vertical electron content, ``A sin(2 pi (x / L - t / T))`` along its direction, at the points where the signals pass a thin
    layer (single-layer mapping).  Medium-scale disturbances have periods below 20 minutes and move with 100 to 400 m/s (Hernández-Pajares et al.).

``ionosphere-front``
    The threat of a storm for differential positioning: the slant delay rises linearly by ``gradient`` over the ``width`` of a front that moves
    with constant speed.  Up to 425 mm/km were observed over the United States (Pullen et al.).

``troposphere-front``
    A weather front: the zenith wet delay changes by ``amplitude`` within a zone that passes the stations.  It is evaluated where the signal passes the
    middle of the wet layer, so the delays have gradients while the front is near.  This is a table of a smooth step, not a model of the weather.

References
----------
* Hernández-Pajares et al. (2006): properties of travelling disturbances
* Pullen et al. (2009): gradients during storms
* Schaer et al. (1998): single-layer mapping

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import K_IONO
from pygnsslab.coords import ecef_to_geodetic
from pygnsslab.models.ionosphere import pierce_point, slm_mapping
from pygnsslab.models.troposphere import niell_mapping

from ..effects import Contribution, Effect, register

EARTH = 6371e3


class _Moving(Effect):
    """Something that moves over the surface with a constant velocity, in coordinates relative to the first receiver."""

    speed: float
    azimuth: float

    def prepare(self, world, receiver) -> None:
        marker = world.scenario.receivers[0].marker()
        self._origin = None if marker is None else [float(v) for v in ecef_to_geodetic(marker)[:2]]

    def _place(self, links, height: float) -> np.ndarray:
        """Coordinate along the direction of motion [m] of the points where the signals reach ``height`` (n,)."""
        lat, lon, _ = links.geodetic
        if self._origin is None:
            self._origin = [float(lat[0]), float(lon[0])]
        k = links.epoch_index
        plat, plon = pierce_point(lat[k], lon[k], links.azimuth, links.elevation, height)
        north = (plat - self._origin[0]) * EARTH
        east = ((plon - self._origin[1] + np.pi) % (2.0 * np.pi) - np.pi) * EARTH * np.cos(self._origin[0])
        return east * np.sin(self.azimuth) + north * np.cos(self.azimuth)


@register("travelling-ionosphere")
class TravellingIonosphere(_Moving):
    """A wave in the electron content: ``amplitude`` [TECU], ``period`` [s], ``speed`` [m/s], ``azimuth`` [deg] to which it moves.

    ``start``, ``end`` [s] of the disturbance, which grows and fades within one period; ``height`` of the layer [m]; ``phase`` [deg].
    """

    def __init__(self, amplitude: float = 0.5, period: float = 900.0, speed: float = 200.0, azimuth: float = 180.0, start: float | None = None,
                 end: float | None = None, height: float = 300e3, phase: float = 0.0):
        self.amplitude, self.period, self.speed, self.height = float(amplitude), float(period), float(speed), float(height)
        self.azimuth, self.phase = np.radians(float(azimuth)), np.radians(float(phase))
        self.start, self.end = start, end
        if self.period <= 0 or self.speed <= 0:
            raise ValueError("travelling-ionosphere: period and speed must be positive")

    def __call__(self, links, random) -> Contribution:
        t = links.seconds[links.epoch_index] + links.shift
        wave = np.sin(2.0 * np.pi * (self._place(links, self.height) / (self.speed * self.period) - t / self.period) + self.phase)
        size = np.ones(len(links))
        if self.start is not None:
            size *= _step((t - float(self.start)) / self.period)
        if self.end is not None:
            size *= _step((float(self.end) - t) / self.period)
        tec = self.amplitude * size * wave * slm_mapping(links.elevation, self.height)
        delay = K_IONO * 1e16 * tec[:, None] / links.frequency**2
        return Contribution(code=delay, phase=-delay)


def _step(x) -> np.ndarray:
    """0 below zero, 1 above one, smooth in between."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@register("ionosphere-front")
class IonosphereFront(_Moving):
    """A steep front in the ionosphere: slant delay on L1 rising by ``gradient`` [mm/km] over ``width`` [km].

    It moves with ``speed`` [m/s] to the ``azimuth`` [deg]; its beginning reaches the zenith of the first receiver at ``arrival`` [s].
    """

    def __init__(self, gradient: float = 100.0, width: float = 50.0, speed: float = 200.0, azimuth: float = 180.0, arrival: float = 0.0,
                 height: float = 350e3):
        self.gradient, self.width, self.speed = float(gradient) * 1e-6, float(width) * 1e3, float(speed)
        self.azimuth, self.arrival, self.height = np.radians(float(azimuth)), float(arrival), float(height)

    def __call__(self, links, random) -> Contribution:
        t = links.seconds[links.epoch_index] + links.shift
        behind = self.speed * (t - self.arrival) - self._place(links, self.height)
        delay = self.gradient * np.clip(behind, 0.0, self.width)[:, None] * (1575.42e6 / links.frequency) ** 2
        return Contribution(code=delay, phase=-delay)


@register("troposphere-front")
class TroposphereFront(_Moving):
    """A weather front: the zenith wet delay changes by ``amplitude`` [m] within ``width`` [km].

    It moves with ``speed`` [m/s] to the ``azimuth`` [deg]; its middle passes the first receiver at ``arrival`` [s]; ``height`` [m]: middle of the wet layer.
    """

    def __init__(self, amplitude: float = 0.05, width: float = 60.0, speed: float = 12.0, azimuth: float = 90.0, arrival: float = 1800.0,
                 height: float = 2000.0):
        self.amplitude, self.width, self.speed = float(amplitude), float(width) * 1e3, float(speed)
        self.azimuth, self.arrival, self.height = np.radians(float(azimuth)), float(arrival), float(height)

    def __call__(self, links, random) -> Contribution:
        t = links.seconds[links.epoch_index] + links.shift
        behind = self.speed * (t - self.arrival) - self._place(links, self.height)
        zenith = self.amplitude * _step(behind / self.width + 0.5)
        lat, _, h = links.geodetic
        out = np.empty(len(links))
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start < rows.stop:
                day = float(gtime.year_doy(links.epochs[k])[1])
                out[rows] = zenith[rows] * niell_mapping(links.elevation[rows], float(lat[k]), float(h[k]), day)[1]
        return Contribution(code=out, phase=out)
