"""Orientation of the satellites.

The satellite points its antenna (body z axis) to the Earth and its solar panels (y axis) at right angles to the Sun.  This
nominal yaw steering is used unless attitude quaternions of a product are given.  Satellites deviate from it while they pass the
shadow of the Earth or turn quickly at noon and midnight; the quaternions of the analysis centres contain these manoeuvres.

References
----------
* Montenbruck et al. (2015): body axes and nominal attitude of all constellations
* Loyer et al. (2021): attitude quaternions (ORBEX)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.models.satellite import nominal_attitude
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from ..links import Links


def sun_positions(links: Links, erp=None) -> np.ndarray:
    """Earth-fixed positions of the Sun at all epochs (E, 3) [m]."""
    out = np.empty((links.epochs.size, 3))
    for k, t in enumerate(links.epochs):
        ut1 = erp.at(t)[2] if erp is not None else 0.0
        out[k] = sun_moon_ecef(t, ut1)[0]
    return out


def satellite_axes(links: Links, world) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors of the body axes x, y, z of the satellite of every link, Earth-fixed (n, 3).

    The result is kept in the table, because several effects need it.
    """
    if "satellite-axes" not in links.notes:
        sun = world.sun(links)[links.epoch_index]
        ex, ey, ez = np.empty((len(links), 3)), np.empty((len(links), 3)), np.empty((len(links), 3))
        for rows in links.rows_of_epoch:                                    # the model takes one position of the Sun at a time
            if rows.start < rows.stop:
                ex[rows], ey[rows], ez[rows] = nominal_attitude(links.sat_xyz[rows], sun[rows.start])
        if world.attitude is not None:
            for k, rows in enumerate(links.rows_of_epoch):
                if rows.start < rows.stop:
                    axes = world.attitude.axes([str(s) for s in links.names[rows]], links.time_of(k))
                    ok = np.isfinite(axes[0]).all(axis=1) & np.isfinite(axes[2]).all(axis=1)
                    for mine, given in zip((ex, ey, ez), axes, strict=True):
                        mine[rows][ok] = given[ok]
        links.notes["satellite-axes"] = ex, ey, ez
    return links.notes["satellite-axes"]
