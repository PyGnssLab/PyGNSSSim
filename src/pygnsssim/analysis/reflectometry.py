"""Height of the antenna above a reflecting surface from the strength of the signals: the usual method of ground-based reflectometry.

For every rising or setting satellite the strength is converted to a linear scale (volts), a polynomial removes the gain of the antenna, and the strongest
frequency of a Lomb-Scargle periodogram over the sine of the elevation gives the height ``f lambda / 2``.  This is the closure test of the effect
``ground-reflection``; an independent program for the same purpose is gnssrefl (``validation/reflectometry.py``).

References
----------
* Roesler and Larson (2018): method, chapter "Reflector height estimation"
* Bennett (1982): bending of the waves

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab.constants import C

from ..environment.ground_reflection import bending


@dataclass
class Arc:
    """Result of one rising or setting satellite and one signal."""

    satellite: str
    signal: str
    #: mean time, and azimuth [deg]
    time: np.datetime64
    azimuth: float
    #: height of the antenna above the surface [m]
    height: float
    #: strongest amplitude divided by the mean amplitude of the periodogram
    peak: float
    #: rate of the tangent of the elevation divided by the rate of the elevation, for heights that change: mean of tan e / (de/dt) [s]
    lag: float


def reflector_heights(truth, elevation: tuple[float, float] = (5.0, 25.0), heights: tuple[float, float] = (0.5, 10.0), order: int = 4,
                      air: tuple[float, float] | None = (1010.0, 10.0), shortest: int = 20, reported: bool = False) -> list[Arc]:
    """All arcs of one receiver between two elevations [deg].

    ``heights``: search range [m]; ``order`` of the polynomial; ``air``: pressure [hPa] and temperature [deg C] for the bending, or None; ``shortest``: least number
    of epochs of an arc; ``reported``: the strength as the receiver writes it, with its steps and errors.
    """
    k, out = truth.links, []
    strength = truth.reported_strength if reported else k.cn0
    e = k.elevation + (bending(k.elevation, *air) if air is not None else 0.0)
    grid = np.arange(heights[0], heights[1], 0.005)
    for sat, signal, i, ok in _arcs(truth, e, elevation, shortest):
        x, y = np.sin(e[ok]), 10.0 ** (strength[ok, i] / 20.0)
        y = y - np.polyval(np.polyfit(x - x.mean(), y, order), x - x.mean())
        spectrum = _periodogram(x, y, 2.0 * grid * k.frequency[ok[0], i] / C)
        best = int(np.argmax(spectrum))
        if 0 < best < grid.size - 1:
            t = k.seconds[k.epoch_index[ok]]
            lag = float(np.mean(np.tan(e[ok]) / np.gradient(e[ok], t)))
            middle = ok[ok.size // 2]
            out.append(Arc(sat, signal, k.epochs[k.epoch_index[middle]], float(np.degrees(k.azimuth[middle])), float(grid[best]),
                           float(spectrum[best] / spectrum.mean()), lag))
    return out


@dataclass
class Phase:
    """Oscillation ``amplitude * sin(4 pi H / lambda sin e + phase)`` of the strength of one arc for a given height H."""

    satellite: str
    signal: str
    time: np.datetime64
    azimuth: float
    amplitude: float
    #: [deg], between -180 and 180
    phase: float


def reflection_phases(truth, height: float, elevation: tuple[float, float] = (5.0, 30.0), order: int = 4, air: tuple[float, float] | None = (1010.0, 10.0),
                      shortest: int = 20, reported: bool = False) -> list[Phase]:
    """Amplitude and phase of the oscillation for a fixed ``height`` [m] of the antenna: they change with the moisture of the soil.

    The strength is used on a linear scale (volts) as for :func:`reflector_heights`.  With more water in the soil the phase grows; the usual relation for bare soil
    is 1.48 % of the volume for one degree (gnssrefl).  ``reported``: the strength as the receiver writes it.
    """
    k, out = truth.links, []
    strength = truth.reported_strength if reported else k.cn0
    e = k.elevation + (bending(k.elevation, *air) if air is not None else 0.0)
    for sat, signal, i, ok in _arcs(truth, e, elevation, shortest):
        x, y = np.sin(e[ok]), 10.0 ** (strength[ok, i] / 20.0)
        y = y - np.polyval(np.polyfit(x - x.mean(), y, order), x - x.mean())
        w = 4.0 * np.pi * height * k.frequency[ok[0], i] / C
        # the polynomial has taken a part of the oscillation away; the same is done with sine and cosine
        waves = np.column_stack([f - np.polyval(np.polyfit(x - x.mean(), f, order), x - x.mean()) for f in (np.sin(w * x), np.cos(w * x))])
        a, b = np.linalg.lstsq(waves, y, rcond=None)[0]
        middle = ok[ok.size // 2]
        out.append(Phase(sat, signal, k.epochs[k.epoch_index[middle]], float(np.degrees(k.azimuth[middle])), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))))
    return out


def _arcs(truth, e, elevation, shortest):
    """(satellite, signal, column, rows) of all rising and setting arcs between two elevations [deg]."""
    k = truth.links
    for j, sat in enumerate(k.satellites):
        rows = k.rows_of_satellite(j)
        rows = rows[(np.degrees(k.elevation[rows]) >= elevation[0]) & (np.degrees(k.elevation[rows]) <= elevation[1])]
        if rows.size < shortest:
            continue
        rising = np.gradient(e[rows]) > 0
        cut = np.flatnonzero((np.diff(k.epoch_index[rows]) > 10) | (np.diff(rising.astype(int)) != 0)) + 1
        for arc in np.split(rows, cut):
            if arc.size < shortest or np.ptp(np.degrees(e[arc])) < 0.5 * (elevation[1] - elevation[0]):
                continue
            for i, signal in enumerate(k.signals[sat[0]]):
                ok = arc[np.isfinite(k.frequency[arc, i]) & ~truth.lost[arc, i]]
                if ok.size >= shortest:
                    yield sat, signal, i, ok


def _periodogram(x: np.ndarray, y: np.ndarray, frequency: np.ndarray) -> np.ndarray:
    """Amplitudes of the least-squares fits of sine and cosine with every ``frequency`` [cycles per unit of x]."""
    a = 2.0 * np.pi * frequency[:, None] * x
    c, s = np.cos(a), np.sin(a)
    cc, ss, cs, yc, ys = np.sum(c * c, axis=1), np.sum(s * s, axis=1), np.sum(c * s, axis=1), c @ y, s @ y
    det = cc * ss - cs**2
    p, q = (yc * ss - ys * cs) / det, (ys * cc - yc * cs) / det
    return np.hypot(p, q)
