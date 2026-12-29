"""Phase centres of the antennas of satellites and receivers.

The signal seems to leave from, and to arrive at, a point that is not the reference point of the antenna and that moves with the
direction and the frequency.  The IGS publishes the mean offset (PCO) and its variation (PCV) for all types.  The distance changes by ::

    satellite:  + u . PCO_s + PCV_s(nadir)            u: unit vector from the receiver to the satellite
    receiver:   - u . PCO_r + PCV_r(zenith, azimuth)

The same value is applied to the code, as the analysis centres and all positioning programs do; variations of the group delay are not known
for most antennas.

References
----------
* Rothacher and Schmid (2010): ANTEX format, meaning of PCO and PCV
* Schmid et al. (2016): the IGS model of satellite and receiver antennas
* Kouba (2015): use of the offsets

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
        east, north, up = links.enu.T
        for letter in links.signals:
            rows = np.flatnonzero(links.system == letter)
            if not rows.size:
                continue
            for i, code in enumerate(_frequency_codes(links, letter)):
                if self.offset:
                    n, e, u = self._antenna.pco(code)
                    out[rows, i] -= north[rows] * n + east[rows] * e + up[rows] * u
                if self.variation:
                    out[rows, i] += self._antenna.pcv(code, np.pi / 2.0 - links.elevation[rows], links.azimuth[rows])
        return Contribution(code=out, phase=out)


def check_antenna(name: str) -> None:
    """Warn if the name has no radome in the columns 17 to 20, a frequent mistake."""
    if name and len(name.rstrip()) <= 16:
        warnings.warn(f"antenna {name!r}: no radome in the columns 17 to 20, NONE is assumed", stacklevel=2)
