"""Coordinate series: daily positions of a station over years, without simulating observations.

    x(t) = v (t - t0) + annual and semi-annual oscillation + steps + decay after an earthquake + noise

The noise of real series is a mixture of white noise and power-law noise whose spectrum rises towards long periods as ``f^k``: flicker noise (k = -1) and random walk
(k = -2).  It is made by a fractional integration of white noise (Kasdin): the filter has the coefficients ``h_0 = 1, h_i = h_(i-1) (i - 1 - k / 2) / i``.  The
amplitude A has the unit mm/year^(-k/4); the innovations of a series with the interval dt [years] have the standard deviation ``A dt^(-k/4)`` (Williams).  The noise
began long before the series.

References
----------
* Kasdin (1995): power-law noise by fractional integration
* Williams (2003): amplitude of coloured noise in coordinate series
* Mao et al. (1999): noise of real coordinate series

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab.coords import enu_to_ecef
from pygnsslab.timeseries import CoordinateSeries, decimal_years

from ..randomness import RandomStreams


@dataclass
class CoordinateNoise:
    """Noise of the components east, north, up: white [mm], flicker [mm/year^0.25], random walk [mm/year^0.5]."""

    white: tuple = (1.0, 1.0, 3.0)
    flicker: tuple = (3.0, 3.0, 9.0)
    random_walk: tuple = (0.0, 0.0, 0.0)


def power_law_noise(rng: np.random.Generator, number: int, index: float, past: int = 0) -> np.ndarray:
    """``number`` values of noise with the spectrum f^``index`` (0 to -2) and innovations of the variance one; ``past`` values before them are left out."""
    n = number + past
    i = np.arange(1, n)
    h = np.concatenate([[1.0], np.cumprod((i - 1.0 - 0.5 * index) / i)])
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    return np.fft.irfft(np.fft.rfft(h, size) * np.fft.rfft(rng.normal(size=n), size), size)[past:n]


def coordinate_series(xyz, start, years: float, velocity=(0.0, 0.0, 0.0), annual=(0.0, 0.0, 0.0), semiannual=(0.0, 0.0, 0.0), annual_maximum: float = 0.0,
                      steps: list | None = None, decays: list | None = None, noise: CoordinateNoise | None = None, missing: float = 0.0, interval: float = 1.0,
                      seed: int = 1, station: str = "SIMU") -> tuple[CoordinateSeries, np.ndarray]:
    """Series of positions, and the true motion without noise (east, north, up [m]).

    Parameters
    ----------
    xyz : position at the start [m]
    start, years : first day, length
    velocity : east, north, up [mm/year]
    annual, semiannual : amplitudes [mm]; ``annual_maximum``: time of the maximum, as a fraction of the year
    steps : rows [date, east, north, up] [mm]
    decays : rows [date, east, north, up, time] : after this date the motion ``a ln(1 + t / time)`` [mm, days]
    noise : see :class:`CoordinateNoise`
    missing : share of days without a position
    interval : [days]

    The result has the form of pygnsslab, whose methods fit the motion.
    """
    noise = noise or CoordinateNoise()
    rng = RandomStreams(seed).child("coordinates", station)
    n = int(round(years * 365.25 / interval))
    epochs = np.datetime64(start, "D").astype("datetime64[ns]") + np.timedelta64(12, "h") + np.round(np.arange(n) * interval * 86400e9).astype("timedelta64[ns]")
    t = decimal_years(epochs)
    angle = 2.0 * np.pi * (t - t[0] + float(decimal_years(epochs[:1])[0] % 1.0) - annual_maximum)
    motion = np.outer(t - t[0], velocity) + np.outer(np.cos(angle), annual) + np.outer(np.cos(2.0 * angle), semiannual)
    for date, *size in steps or []:
        motion += (epochs >= np.datetime64(date, "ns"))[:, None] * np.asarray(size, dtype=float)
    for date, *size, time in decays or []:
        days = np.maximum((epochs - np.datetime64(date, "ns")).astype(np.int64) / 86400e9, 0.0)
        motion += np.log1p(days / float(time))[:, None] * np.asarray(size, dtype=float)
    dt = interval / 365.25
    error = np.zeros((n, 3))
    for i, name in enumerate(("east", "north", "up")):
        error[:, i] = noise.white[i] * rng("white", name).normal(size=n)
        for index, size in ((-1.0, noise.flicker[i]), (-2.0, noise.random_walk[i])):
            if size > 0.0:
                past = 20 * n if index > -2.0 else 0                                                 # an offset is estimated: the past of a random walk is not seen
                error[:, i] += size * dt ** (-index / 4.0) * power_law_noise(rng("power", name, index), n, index, past)
    keep = rng("missing").uniform(size=n) >= missing
    from pygnsslab.coords import ecef_to_geodetic

    lat, lon, _ = ecef_to_geodetic(np.asarray(xyz, dtype=float))
    enu = 1e-3 * (motion + error)[keep]
    place = np.asarray(xyz, dtype=float) + np.array([enu_to_ecef(v, float(lat), float(lon)) for v in enu])
    sigma = np.tile(1e-3 * np.sqrt(np.mean(np.square(noise.white))) * np.ones(3), (keep.sum(), 1))
    text = np.full(keep.sum(), "SIMULATED")
    series = CoordinateSeries(station, epochs[keep], place, sigma, np.ones(keep.sum(), dtype=bool), text, text, np.asarray(xyz, dtype=float))
    return series, 1e-3 * motion[keep]
