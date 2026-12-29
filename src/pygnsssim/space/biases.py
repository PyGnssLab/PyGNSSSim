"""Biases of the satellites, and the offsets between the time scales of the constellations.

Every signal has its own delay in the satellite, for the code (some nanoseconds) and for the phase (a fraction of a cycle).  Analysis centres
publish them as observable-specific biases (OSB) that belong to their clocks.  If precise products are the truth, the simulated observations contain
exactly these biases, so that a user who subtracts them gets integer ambiguities.

The code of the BeiDou-2 satellites has an error that depends on the elevation and reaches one metre; it arises in the satellite and is the same for
all receivers (Wanninger and Beer).

References
----------
* Schaer (2018): SINEX-BIAS, sign of the biases
* Schaer et al. (2021): code and phase biases that keep the ambiguities integers
* Romero (2020): RINEX 3, header record ``TIME SYSTEM CORR``
* Wanninger and Beer (2015): code of BeiDou-2

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C
from pygnsslab.models.beidou import classify, code_variation_correction

from ..effects import Contribution, Effect, register


@register("satellite-bias")
class SatelliteBias(Effect):
    """Code and phase biases of the satellites from a SINEX-BIAS file; only with precise orbits and clocks.

    ``matching``: ``"lenient"`` takes the bias of another tracking mode of the same signal if the file has none for the simulated one.
    """

    stage = "space"

    def __init__(self, code: bool = True, phase: bool = True, matching: str = "lenient"):
        self.code, self.phase, self.matching = bool(code), bool(phase), matching

    def prepare(self, world, receiver) -> None:
        self._data = world.bias
        self._warn = world.warn

    def _values(self, sat: str, name: str, t: np.ndarray) -> np.ndarray:
        """Bias [m] at the epochs ``t``; zero if the file has none."""
        find = self._data.find_code_osb if name[0] == "C" else self._data.find_phase_osb
        value, used = find(sat, name, t[t.size // 2], self.matching)
        if value is None:
            self._warn(f"no bias of {sat} {name}: zero is used")
            return np.zeros(t.size)
        entries = self._data.osb.get((sat, used), ())
        if len(entries) < 2:
            return np.full(t.size, value)
        hours, index = np.unique(t.astype("datetime64[m]"), return_inverse=True)              # biases that change during the day
        return np.array([find(sat, name, h, self.matching)[0] for h in hours])[index]

    def __call__(self, links, random) -> Contribution:
        if self._data is None:
            return Contribution()
        if links.shift == 0.0:
            self._table = np.zeros((2, *links.shape))
            for j, sat in enumerate(links.satellites):
                rows = links.rows_of_satellite(j)
                if not rows.size:
                    continue
                t = links.epochs[links.epoch_index[rows]]
                for i, signal in enumerate(links.signals[sat[0]]):
                    if self.code:
                        self._table[0, rows, i] = self._values(sat, "C" + signal, t)
                    if self.phase:
                        self._table[1, rows, i] = self._values(sat, "L" + signal, t)
        return Contribution(code=self._table[0], phase=self._table[1])


@register("system-time-offset")
class SystemTimeOffset(Effect):
    """Differences between the time scales of the constellations, which look like one receiver clock per constellation.

    ``offsets``: time of the constellation minus GPS time [s], e.g. ``{"E": 3e-9}``; default: the values of the navigation file.
    """

    stage = "space"

    #: header records of RINEX with the time of the constellation minus GPS time (RINEX 3.05, table A5); there is none for BeiDou
    _RECORDS = {"E": "GAGP", "R": "GLGP", "J": "QZGP", "I": "IRGP"}

    def __init__(self, offsets: dict | None = None):
        self.offsets = dict(offsets) if offsets is not None else None

    def prepare(self, world, receiver) -> None:
        self._records = {} if self.offsets is not None else world.nav.header.time_corr

    def _offset(self, letter: str, epochs: np.ndarray) -> np.ndarray:
        if self.offsets is not None:
            return np.full(epochs.size, float(self.offsets.get(letter, 0.0)))
        name = self._RECORDS.get(letter)
        if name not in self._records:
            return np.zeros(epochs.size)
        a0, a1, sow, week = (float(v) for v in tuple(self._records[name])[:4])
        t0 = gtime.from_gps_week(int(week), sow)
        dt = (epochs - np.datetime64(t0, "ns")).astype(np.int64) / 1e9
        return a0 + a1 * dt

    def __call__(self, links, random) -> Contribution:
        out = np.zeros(len(links))
        for letter in links.signals:
            rows = links.system == letter
            if letter != "G" and rows.any():
                out[rows] = -C * self._offset(letter, links.epochs)[links.epoch_index[rows]]
        return Contribution(code=out, phase=out)


@register("beidou2-code-variation")
class BeiDou2CodeVariation(Effect):
    """Code error of the BeiDou-2 satellites in inclined and medium orbits that depends on the elevation (0.3 to 1 m)."""

    stage = "space"

    def prepare(self, world, receiver) -> None:
        self._antex = world.antex

    def __call__(self, links, random) -> Contribution:
        code = np.zeros(links.shape)
        for j, sat in enumerate(links.satellites):
            kind = classify(sat, self._antex, links.epochs[0])
            if kind is None or kind.generation != 2:
                continue
            rows = links.rows_of_satellite(j)
            for i, signal in enumerate(links.signals["C"]):
                code[rows, i] = -code_variation_correction(kind.orbit, signal[0], links.elevation[rows])          # the paper gives the correction
        return Contribution(code=code)
