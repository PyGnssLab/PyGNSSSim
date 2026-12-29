"""How well a constellation covers the Earth: visible satellites and DOP values on a grid of places.

References
----------
* Odijk (2017): DOP values

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab.coords import geodetic_to_ecef


@dataclass
class Coverage:
    """Numbers by epoch, latitude and longitude (E, A, B)."""

    latitudes: np.ndarray
    longitudes: np.ndarray
    count: np.ndarray
    pdop: np.ndarray

    def share(self, satellites: int = 4) -> np.ndarray:
        """Share of the time with at least so many satellites (A, B)."""
        return np.mean(self.count >= satellites, axis=0)

    def summary(self) -> str:
        """Table by latitude: the lowest, the mean number of satellites, the share of the time with a PDOP below 6, the median PDOP."""
        lines = ["latitude   satellites: min  mean   time with PDOP < 6   median PDOP"]
        for i, lat in enumerate(self.latitudes):
            n, p = self.count[:, i], self.pdop[:, i]
            known = p[np.isfinite(p)]
            lines.append(f"{lat:7.1f}            {n.min():5d} {n.mean():5.1f}            {100 * np.mean(np.nan_to_num(p, nan=np.inf) < 6):5.1f} %          "
                         f"{np.median(known) if known.size else np.nan:6.2f}")
        weight = np.cos(np.radians(self.latitudes))
        good = np.mean(np.nan_to_num(self.pdop, nan=np.inf) < 6, axis=(0, 2))
        lines.append(f"whole Earth, by area: PDOP < 6 in {100 * np.sum(good * weight) / weight.sum():.1f} % of the time")
        return "\n".join(lines)


def coverage(orbits, satellites: list[str], epochs: np.ndarray, step: float = 15.0, mask: float = 10.0, height: float = 0.0) -> Coverage:
    """Satellites above the elevation ``mask`` [deg] on a grid with the ``step`` [deg]; one receiver clock for all constellations."""
    lats, lons = np.arange(-90.0 + step / 2.0, 90.0, step), np.arange(-180.0 + step / 2.0, 180.0, step)
    la, lo = (np.radians(v).ravel() for v in np.meshgrid(lats, lons, indexing="ij"))
    place = geodetic_to_ecef(la, lo, np.full(la.size, height))
    up = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    limit = np.sin(np.radians(mask))
    count, pdop = np.zeros((len(epochs), la.size), dtype=int), np.full((len(epochs), la.size), np.nan)
    for k, t in enumerate(epochs):
        xyz = orbits.state(satellites, t)[0]
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        d = xyz[None, :, :] - place[:, None, :]
        u = d / np.linalg.norm(d, axis=2)[:, :, None]
        seen = np.einsum("psi,pi->ps", u, up) >= limit
        count[k] = seen.sum(axis=1)
        a = np.concatenate([u, np.ones((*u.shape[:2], 1))], axis=2) * seen[:, :, None]
        normal = np.einsum("psi,psj->pij", a, a)
        ok = (count[k] >= 4) & (np.linalg.cond(normal) < 1e10)
        if ok.any():
            q = np.linalg.inv(normal[ok])
            pdop[k, ok] = np.sqrt(np.einsum("pii->p", q[:, :3, :3]))
    shape = (len(epochs), lats.size, lons.size)
    return Coverage(lats, lons, count.reshape(shape), pdop.reshape(shape))
