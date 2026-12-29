"""From the celestial to the Earth-fixed frame.

Orbits are computed in the geocentric celestial frame (GCRF), which does not rotate.  The Earth-fixed frame follows from it by precession and nutation (motion of
the axis among the stars), the rotation of the Earth, and polar motion: ``x_itrf = W R Q x_gcrf``, with the models IAU 2006/2000A in the official routines (ERFA).

References
----------
* Petit and Luzum (2010), IERS Conventions, chapter 5

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import erfa
import numpy as np
from pygnsslab import gtime

#: 1858-11-17, and the Julian date of it
_MJD0 = np.datetime64("1858-11-17", "ns")
_JD0 = 2400000.5
_DAY = 86400_000_000_000
_NODE = 21600.0


class EarthRotation:
    """Matrices from the celestial to the Earth-fixed frame after the epoch ``start`` (GPS time), for ``duration`` seconds.

    ``erp``: Earth rotation parameters of pygnsslab; without them UT1 is UTC, and there is no polar motion.  Precession and nutation are computed every six hours and
    interpolated with cubic polynomials.
    """

    def __init__(self, start, duration: float, erp=None):
        self.start, self.erp = np.datetime64(start, "ns"), erp
        self._first = -2.0 * _NODE
        nodes = np.arange(self._first, float(duration) + 3.0 * _NODE, _NODE)
        self._pole = np.array([erfa.xys06a(_JD0, self._dates(s)[2]) for s in nodes])                # X, Y of the celestial pole, and s

    def _dates(self, seconds: float) -> tuple[int, float, float]:
        """Day and fraction of the day in UT1, and the modified Julian date in TT."""
        t = self.start + np.timedelta64(round(float(seconds) * 1e9), "ns")
        utc = int((gtime.gpst_to_utc(t) - _MJD0).astype(np.int64))
        ut1 = float(self.erp.at(t)[2]) if self.erp is not None else 0.0
        return utc // _DAY, (utc % _DAY) / _DAY + ut1 / 86400.0, int((t - _MJD0).astype(np.int64)) / _DAY + 51.184 / 86400.0

    def matrices(self, seconds) -> np.ndarray:
        """Matrices (n, 3, 3) at the times ``seconds`` after the start: ``x_itrf = M x_gcrf``."""
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        k = np.clip(np.floor((s - self._first) / _NODE).astype(int), 1, len(self._pole) - 3)
        u = (s - self._first) / _NODE - k
        weights = (-u * (u - 1) * (u - 2) / 6, (u + 1) * (u - 1) * (u - 2) / 2, -(u + 1) * u * (u - 2) / 2, (u + 1) * u * (u - 1) / 6)
        x, y, cio = (sum(w * self._pole[k + j - 1, i] for j, w in enumerate(weights)) for i in range(3))
        dates = [self._dates(v) for v in s]
        era = np.array([erfa.era00(_JD0 + d[0], d[1]) for d in dates])
        turned = erfa.rz(era, erfa.c2ixys(x, y, cio))
        if self.erp is None:
            return turned
        pole = np.array([self.erp.at(self.start + np.timedelta64(round(float(v) * 1e9), "ns"))[:2] for v in s])
        return erfa.pom00(pole[:, 0], pole[:, 1], np.array([erfa.sp00(_JD0, d[2]) for d in dates])) @ turned

    def rates(self, seconds) -> np.ndarray:
        """Derivatives of the matrices [1/s] (n, 3, 3).

        The Earth turns about the celestial pole, not about the z axis of the Earth-fixed frame: the difference, polar motion, makes 2 mm/s in the velocity of a
        GNSS satellite.
        """
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        return self.matrices(s + 0.5) - self.matrices(s - 0.5)

    def to_fixed(self, seconds, position: np.ndarray, velocity: np.ndarray | None = None):
        """Earth-fixed positions (n, 3), and velocities if they are given."""
        x = np.einsum("nij,nj->ni", self.matrices(seconds), position)
        if velocity is None:
            return x
        return x, np.einsum("nij,nj->ni", self.matrices(seconds), velocity) + np.einsum("nij,nj->ni", self.rates(seconds), position)

    def to_celestial(self, seconds, position: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The inverse of :meth:`to_fixed`."""
        m = self.matrices(seconds)
        x = np.einsum("nji,nj->ni", m, position)
        return x, np.einsum("nji,nj->ni", m, velocity - np.einsum("nij,nj->ni", self.rates(seconds), x))
