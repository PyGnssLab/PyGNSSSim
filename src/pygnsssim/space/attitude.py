"""Orientation of the satellites.

The satellite points its antenna (body z axis) to the Earth and its solar panels (y axis) at right angles to the Sun.  This nominal yaw steering is
used unless attitude quaternions of a product are given.  When the Sun is close to the orbital plane, it would demand a fast turn at noon and at
midnight.  The operator of Galileo has published how its satellites turn then, and these laws are applied.  The satellites of other systems keep the
nominal attitude here; the quaternions of the analysis centres contain their manoeuvres.

References
----------
* Montenbruck et al. (2015): body axes and nominal attitude of all constellations
* Loyer et al. (2021): attitude quaternions (ORBEX)
* EUSPA (2026): Galileo satellite metadata, section 3, attitude law

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import OMEGA_EARTH
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from ..links import Links

#: revolution of the Galileo satellites: 17 in 10 sidereal days [s]
GALILEO_PERIOD = 10.0 * 86164.0905 / 17.0
#: length of the year [s] and angle between equator and ecliptic [rad]
YEAR = 365.2422 * 86400.0
OBLIQUITY = np.radians(23.44)


def sun_positions(links: Links, erp=None) -> np.ndarray:
    """Earth-fixed positions of the Sun at all epochs (E, 3) [m]."""
    out = np.empty((links.epochs.size, 3))
    for k, t in enumerate(links.epochs):
        ut1 = erp.at(t)[2] if erp is not None else 0.0
        out[k] = sun_moon_ecef(t, ut1)[0]
    return out


def sun_motion(times: np.ndarray) -> np.ndarray:
    """Apparent motion of the Sun among the stars as a vector of rotation [rad/s] in Earth-fixed axes, (n, 3): the pole of the ecliptic."""
    unique, index = np.unique(np.atleast_1d(times), return_inverse=True)
    angle = np.array([float(gtime.gmst(t)) for t in unique])
    s, c = np.sin(OBLIQUITY), np.cos(OBLIQUITY)
    return (2.0 * np.pi / YEAR * np.column_stack([-s * np.sin(angle), -s * np.cos(angle), np.full(angle.size, c)]))[index]


def galileo_axes(xyz: np.ndarray, velocity: np.ndarray, sun: np.ndarray, first_generation: bool,
                 motion: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body axes of Galileo satellites (ANTEX convention) with the modified yaw law near noon and midnight.

    ``xyz``, ``velocity`` (n, 3): Earth-fixed position and velocity; ``sun`` (n, 3).  ``first_generation``: law of the IOV satellites, otherwise FOC.
    ``motion`` (n, 3): result of :func:`sun_motion`; a satellite keeps the side to which it turns, also if the Sun crosses the orbital plane meanwhile.
    """
    r = xyz / np.linalg.norm(xyz, axis=1)[:, None]
    inertial = velocity + np.cross([0.0, 0.0, OMEGA_EARTH], xyz)
    n = np.cross(r, inertial)
    n /= np.linalg.norm(n, axis=1)[:, None]
    s = sun - xyz
    s /= np.linalg.norm(s, axis=1)[:, None]
    along = np.cross(n, r)
    sx, sy, sz = np.sum(s * along, axis=1), -np.sum(s * n, axis=1), -np.sum(s * r, axis=1)            # Sun in the orbital frame
    moved = np.zeros(len(xyz)) if motion is None else np.sum(np.cross(motion, s) * n, axis=1)

    def at_start(angle):
        """Component ``sy`` at the time when the satellite was ``angle`` further back on its orbit."""
        return sy + angle / (2.0 * np.pi / GALILEO_PERIOD) * moved

    if first_generation:
        bx, by = np.sin(np.radians(15.0)), np.sin(np.radians(2.0))
        near = (np.abs(sx) < bx) & (np.abs(sy) < by)
        g = by * np.where(at_start(np.arcsin(np.clip(sx * np.sign(sz), -bx, bx)) + np.arcsin(bx)) >= 0.0, 1.0, -1.0)
        sy = np.where(near, 0.5 * (g + sy) + 0.5 * (g - sy) * np.cos(np.pi * np.abs(sx) / bx), sy)
        yaw = np.arctan2(sy, sx)
    else:
        yaw = np.arctan2(sy, sx)
        beta = np.arcsin(np.clip(-sy, -1.0, 1.0))
        # angle in the orbital plane after the point nearest to noon (r towards the Sun) or midnight
        after_noon = np.arctan2(-sx, -sz)                                                            # zero at noon, grows with the motion
        mu = np.where(np.abs(after_noon) <= np.pi / 2.0, after_noon, np.mod(after_noon, 2.0 * np.pi) - np.pi)
        limit = np.radians(10.0)
        near = (np.abs(beta) < np.radians(4.1)) & (np.abs(mu) < limit)
        # yaw at the beginning of the modified law, ten degrees before the turn: the Sun seen from there
        back = mu + limit
        c, d = np.cos(back), np.sin(back)
        start = np.arctan2(at_start(back), sx * c - sz * d)
        elapsed = back / (2.0 * np.pi / GALILEO_PERIOD)
        side = np.where(start >= 0.0, 0.5 * np.pi, -0.5 * np.pi)
        yaw = np.where(near, side + (start - side) * np.cos(2.0 * np.pi / 5656.0 * elapsed), yaw)
    ex = np.cos(yaw)[:, None] * along - np.sin(yaw)[:, None] * n
    return ex, np.cross(-r, ex), -r


def nominal_axes(world, names, xyz: np.ndarray, velocity: np.ndarray, sun: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body axes x, y, z (n, 3) without a product: yaw steering, for Galileo with the modified laws.

    ``names`` of the satellites, Earth-fixed positions and velocities and positions of the Sun (n, 3), ``times`` (n,).
    """
    ez = -xyz / np.linalg.norm(xyz, axis=1)[:, None]
    es = sun - xyz
    ey = np.cross(ez, es / np.linalg.norm(es, axis=1)[:, None])
    ey /= np.maximum(np.linalg.norm(ey, axis=1), 1e-12)[:, None]
    ex = np.cross(ey, ez)
    names = np.asarray(names).astype(str)
    if np.any(np.char.startswith(names, "E")):
        first = np.array([s for s in np.unique(names) if s[0] == "E" and world.satellite_type(s).startswith("GALILEO-1")])
        for generation in (True, False):
            rows = np.flatnonzero(np.char.startswith(names, "E") & (np.isin(names, first) == generation))
            if rows.size:
                ex[rows], ey[rows], ez[rows] = galileo_axes(xyz[rows], velocity[rows], sun[rows], generation, sun_motion(times[rows]))
    return ex, ey, ez


def satellite_axes(links: Links, world) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors of the body axes x, y, z of the satellite of every link, Earth-fixed (n, 3).

    The result is kept in the table, because several effects need it.
    """
    if "satellite-axes" not in links.notes:
        ex, ey, ez = nominal_axes(world, links.names, links.sat_xyz, links.sat_velocity, world.sun(links)[links.epoch_index], links.epochs[links.epoch_index])
        if world.attitude is not None:
            for k, rows in enumerate(links.rows_of_epoch):
                if rows.start < rows.stop:
                    axes = world.attitude.axes([str(s) for s in links.names[rows]], links.time_of(k))
                    ok = np.isfinite(axes[0]).all(axis=1) & np.isfinite(axes[2]).all(axis=1)
                    for mine, given in zip((ex, ey, ez), axes, strict=True):
                        mine[rows][ok] = given[ok]
        links.notes["satellite-axes"] = ex, ey, ez
    return links.notes["satellite-axes"]
