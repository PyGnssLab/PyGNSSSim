"""Phase centres of the antennas of satellites and receivers.

The signal seems to leave from, and to arrive at, a point that is not the reference point of the antenna and that moves with the
direction and the frequency.  The IGS publishes the mean offset (PCO) and its variation (PCV) for all types.  The distance changes by ::

    satellite:  + u . PCO_s + PCV_s(nadir)            u: unit vector from the receiver to the satellite
    receiver:   - u . PCO_r + PCV_r(zenith, azimuth)

The same value is applied to the code, as the analysis centres and all positioning programs do.  The group delay has variations of its own, which are
not in ANTEX files; for most antennas they are not known.  ``antenna-deviation`` stands for them, and for the difference between a single antenna and the
mean of its type, or for an antenna without any calibration.

References
----------
* Rothacher and Schmid (2010): ANTEX format, meaning of PCO and PCV
* Schmid et al. (2016): the IGS model of satellite and receiver antennas
* Kouba (2015): use of the offsets
* Kersten and Schön (2017), Wanninger et al. (2017): variations of the group delay

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..effects import Contribution, Effect, register
from ..space.attitude import satellite_axes


def _frequency_codes(links, letter: str) -> list[str]:
    """ANTEX names of the frequencies, e.g. ``"G01"``."""
    return [f"{letter}{int(s[0]):02d}" for s in links.signals[letter]]


@register("satellite-antenna")
class SatelliteAntenna(Effect):
    """Phase centre offsets and variations of the satellites (ANTEX); not for broadcast orbits, which refer to the phase centre."""

    stage = "antenna"

    def __init__(self, offset: bool = True, variation: bool = True):
        self.offset, self.variation = bool(offset), bool(variation)

    def prepare(self, world, receiver) -> None:
        self._world = world
        self._needed = getattr(world.orbits, "reference_point", "COM") != "APC"

    def __call__(self, links, random) -> Contribution:
        if not self._needed or not len(links):
            return Contribution()
        ex, ey, ez = satellite_axes(links, self._world)
        out = np.zeros(links.shape)
        r = np.linalg.norm(links.sat_xyz, axis=1)
        nadir = np.arccos(np.clip(np.sum(links.sat_xyz * links.direction, axis=1) / r, -1.0, 1.0))
        project = np.stack([np.sum(links.direction * a, axis=1) for a in (ex, ey, ez)], axis=1)               # u in the body frame
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            if any(sat[0] in c.system for c in self._world.scenario.constellations):                   # the table of own satellites is that of the phase centre
                continue
            antenna = self._world.antex.satellite(sat, links.epochs[0])
            if antenna is None:
                self._world.warn(f"no antenna calibration of {sat}: its phase centre offset is zero")
                continue
            for i, code in enumerate(_frequency_codes(links, sat[0])):
                if self.offset:
                    out[rows, i] += project[rows] @ antenna.pco(code)
                if self.variation:
                    out[rows, i] += antenna.pcv(code, nadir[rows])
        return Contribution(code=out, phase=out)


@register("receiver-antenna")
class ReceiverAntenna(Effect):
    """Phase centre offset and variations of the antenna type of the receiver (ANTEX)."""

    stage = "antenna"

    def __init__(self, offset: bool = True, variation: bool = True):
        self.offset, self.variation = bool(offset), bool(variation)

    def prepare(self, world, receiver) -> None:
        self._antenna = None
        if receiver.antenna:
            self._antenna = world.antex.receiver(receiver.antenna)
            if self._antenna is None:
                raise ValueError(f"receiver {receiver.name!r}: the antenna file has no type {receiver.antenna!r}")

    def __call__(self, links, random) -> Contribution:
        if self._antenna is None or not len(links):
            return Contribution()
        out = np.zeros(links.shape)
        east, north, up = links.antenna_enu.T
        for letter in links.signals:
            rows = np.flatnonzero(links.system == letter)
            if not rows.size:
                continue
            for i, code in enumerate(_frequency_codes(links, letter)):
                if self.offset:
                    n, e, u = self._antenna.pco(code)
                    out[rows, i] -= north[rows] * n + east[rows] * e + up[rows] * u
                if self.variation:
                    out[rows, i] += self._antenna.pcv(code, np.pi / 2.0 - links.antenna_elevation[rows], links.antenna_azimuth[rows])
        return Contribution(code=out, phase=out)


@register("antenna-deviation")
class AntennaDeviation(Effect):
    """What an antenna does differently from the values of the antenna file.

    ``phase``, ``code``: size [m, RMS over the hemisphere] of random smooth patterns, one for each frequency band (phase) and signal (code), made of
    spherical harmonics up to the degree four.  ``tables``: given patterns ``{"GC1C": [[elevation, metres], ...]}`` for observation codes with the
    letter of the constellation, which are added.
    """

    stage = "antenna"

    def __init__(self, phase: float = 0.0, code: float = 0.0, tables: dict | None = None):
        self.phase, self.code = float(phase), float(code)
        self.tables = {k: np.array(v, dtype=float) for k, v in (tables or {}).items()}
        for name, v in self.tables.items():
            if len(name) != 4 or name[1] not in "CL" or v.ndim != 2 or v.shape[1] != 2:
                raise ValueError(f"antenna-deviation: {name!r} must be an observation code like 'GC1C' with rows [elevation, metres]")

    @staticmethod
    def _harmonics(enu: np.ndarray) -> np.ndarray:
        """Polynomials of the direction (n, 22) of the degrees one to four: together they span the spherical harmonics up to the degree four."""
        e, n, u = enu.T
        out = [e, n, u]
        for degree in (2, 3, 4):
            horizontal = np.stack([np.real((n + 1j * e) ** m) if real else np.imag((n + 1j * e) ** m)
                                   for m in range(degree + 1) for real in ((True, False) if m else (True,))], axis=1)
            orders = [m for m in range(degree + 1) for _ in range(2 if m else 1)]
            out += [horizontal[:, k] * u ** (degree - m) for k, m in enumerate(orders)]
        return np.stack(out, axis=1)

    def _pattern(self, rng, size: float, shape: np.ndarray) -> np.ndarray:
        """A random pattern with the given RMS over the hemisphere and the mean zero, in the directions of ``shape``."""
        weight = rng.normal(size=shape.shape[1])
        z = (np.arange(400) + 0.5) / 400.0                                                       # evenly spread directions
        a = np.arange(400) * np.pi * (3.0 - np.sqrt(5.0))
        s = np.sqrt(1.0 - z**2)
        reference = self._harmonics(np.stack([s * np.cos(a), s * np.sin(a), z], axis=1)) @ weight
        return size * (shape @ weight - reference.mean()) / reference.std()

    def __call__(self, links, random) -> Contribution:
        code, phase = np.zeros(links.shape), np.zeros(links.shape)
        shape = self._harmonics(links.antenna_enu) if self.phase or self.code else None
        degrees = np.degrees(links.antenna_elevation)
        for letter, signals in links.signals.items():
            rows = np.flatnonzero(links.system == letter)
            for i, signal in enumerate(signals):
                if self.phase and rows.size:
                    phase[rows, i] += self._pattern(random("phase", letter, signal[0]), self.phase, shape[rows])
                if self.code and rows.size:
                    code[rows, i] += self._pattern(random("code", letter, signal), self.code, shape[rows])
                for kind, target in (("C", code), ("L", phase)):
                    table = self.tables.get(f"{letter}{kind}{signal}")
                    if table is not None:
                        target[rows, i] += np.interp(degrees[rows], table[:, 0], table[:, 1])
        return Contribution(code=code + phase, phase=phase)


def check_antenna(name: str) -> None:
    """Warn if the name has no radome in the columns 17 to 20, a frequent mistake."""
    if name and len(name.rstrip()) <= 16:
        warnings.warn(f"antenna {name!r}: no radome in the columns 17 to 20, NONE is assumed", stacklevel=2)
