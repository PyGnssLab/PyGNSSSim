"""Distance between satellites and receiver at the times of transmission and reception.

The signal that the receiver measures at the time t left the satellite at t - tau, where c tau is the distance between the
satellite at t - tau and the antenna at t, both in one frame.  The Earth-fixed frame turns by omega tau while the signal
travels; satellite positions are rotated accordingly (IS-GPS-200N, section 20.3.3.4.3.3).

The travel time is that of the geometry.  The additional delay of the atmosphere (up to some 1e-7 s) moves the time of
transmission as well; the distance changes by the range rate times this delay, less than 0.1 mm, which is neglected.

References
----------
* IS-GPS-200N (2022), sections 20.3.3.4.3.3 (coordinate systems) and 20.3.3.3.3.1 (relativistic part of the satellite clock)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import OMEGA_EARTH, WGS84_A, C
from pygnsslab.gnss import frequency as carrier_frequency

from .links import Links

#: half of the time over which the rates are formed [s]: short enough for vehicles, long enough for the resolution of numbers
RATE_STEP = 5e-3
#: height below which signals between satellites are taken as hidden by the Earth and its atmosphere [m]
GRAZE = 60e3
#: first guess of the travel time [s]
_TAU = 0.075


def _rotate(xyz: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Vectors of a frame that turned by ``angle`` about the z axis meanwhile."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * xyz[:, 0] + s * xyz[:, 1], -s * xyz[:, 0] + c * xyz[:, 1], xyz[:, 2]], axis=1)


def _travel_time(pos, vel, receiver) -> np.ndarray:
    """Travel time [s] from positions and velocities at the reception time minus the first guess."""
    tau = np.full(len(pos), _TAU)
    for _ in range(5):
        there = _rotate(pos + vel * (_TAU - tau)[:, None], OMEGA_EARTH * tau)
        tau = np.linalg.norm(there - receiver, axis=1) / C
    return tau


def observe(orbits, satellites: list[str], signals: dict[str, list[str]], epochs: np.ndarray, clock_offset: np.ndarray,
            position, receiver: str = "", mask: float = 0.0, channels: dict[str, int] | None = None) -> tuple[Links, Links, Links]:
    """Tables of all satellites above the elevation ``mask`` [rad].  From a receiver in orbit satellites below its horizon can be seen (negative mask); those
    whose signal passes the Earth below the height :data:`GRAZE` are hidden.

    Parameters
    ----------
    orbits : object with ``state(satellites, t0, dt, velocity)``, see :mod:`pygnsssim.space.orbits`
    satellites, signals : names of the satellites; signals by constellation
    epochs : time that the receiver writes, GPS time (E,)
    clock_offset : offset of the receiver clock from GPS time [s] (E,)
    position : function (shift) -> positions and velocities of the antenna (E, 3), at the true time of the epochs plus ``shift`` [s]
    channels : frequency channels of the GLONASS satellites

    Returns the tables at the epochs, and :data:`RATE_STEP` before and after them, with the same rows.
    """
    epochs = np.asarray(epochs).astype("datetime64[ns]")
    offset = -np.asarray(clock_offset, dtype=float)
    shifts = np.array([0.0, -RATE_STEP, RATE_STEP])
    where = [position(s) for s in shifts]
    ear = [np.asarray(w[0], dtype=float) for w in where]
    parts: list[list] = [[], [], []]
    index: list[tuple[np.ndarray, np.ndarray]] = []
    for k, t in enumerate(epochs):
        p0, c0, v0 = orbits.state(satellites, t, offset[k] - _TAU, velocity=True)
        use = np.flatnonzero(np.isfinite(p0).all(axis=1) & np.isfinite(c0))
        if use.size:
            up = _up(ear[0][k])
            d = p0[use] - ear[0][k]
            # the exact mask follows below; one degree of reserve for the first guess of the travel time
            use = use[np.arcsin(d @ up / np.linalg.norm(d, axis=1)) > mask - 0.0175]
        if not use.size:
            continue
        names = [satellites[i] for i in use]
        tau = np.concatenate([_travel_time(p0[use] + v0[use] * s, v0[use], ear[i][k]) for i, s in enumerate(shifts)])
        ahead = np.repeat(shifts, use.size)
        for _ in range(3):
            pos, clk, vel = orbits.state(names * 3, t, offset[k] + ahead - tau, velocity=True)
            pos, vel = _rotate(pos, OMEGA_EARTH * tau), _rotate(vel, OMEGA_EARTH * tau)
            distance = np.linalg.norm(pos - np.repeat([e[k] for e in ear], use.size, axis=0), axis=1)
            change = np.abs(distance / C - tau)
            tau = distance / C
            if np.nanmax(change) < 1e-10:                     # the satellite moves by less than a micrometre
                break
        good = np.isfinite(distance + clk).reshape(3, -1).all(axis=0)
        d = pos[: use.size] - ear[0][k]
        good &= np.arcsin(d @ up / distance[: use.size]) >= mask
        if mask < 0.0:
            u = d / distance[: use.size][:, None]
            along = u @ ear[0][k]
            nearest = np.linalg.norm(ear[0][k] - along[:, None] * u, axis=1)                               # of the line of sight to the centre of the Earth
            good &= (along > 0.0) | (nearest > WGS84_A + GRAZE)
        for i in range(3):
            s = slice(i * use.size, (i + 1) * use.size)
            parts[i].append((pos[s][good], vel[s][good], clk[s][good], distance[s][good]))
        index.append((np.full(good.sum(), k), use[good]))
    m = max((len(v) for v in signals.values()), default=0)
    if index:
        ie, js = (np.concatenate(x) for x in zip(*index, strict=True))
    else:
        ie, js = np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    table = np.full((len(satellites), m), np.nan)
    for j, sat in enumerate(satellites):
        for i, name in enumerate(signals.get(sat[0], ())):
            table[j, i] = carrier_frequency(sat[0], name[0], (channels or {}).get(sat))
    out = []
    for i in range(3):
        if index:
            pos, vel, clk, distance = (np.concatenate(x) for x in zip(*parts[i], strict=True))
        else:
            pos, vel, clk, distance = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        out.append(Links(receiver, epochs, offset, list(satellites), signals, ie, js, pos, vel, *_split_clock(pos, vel, clk),
                         ear[i], np.asarray(where[i][1], dtype=float), distance, table[js], float(shifts[i])))
    return out[0], out[1], out[2]


def _up(xyz: np.ndarray) -> np.ndarray:
    from pygnsslab.coords import ecef_to_geodetic

    lat, lon, _ = ecef_to_geodetic(xyz)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _split_clock(pos: np.ndarray, vel: np.ndarray, clk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clock offset without the periodic relativistic term -2 r.v / c^2 (IS-GPS-200N, section 20.3.3.3.3.1), and this term.

    The velocity is Earth-fixed; the part of the rotation of the Earth is perpendicular to the position and drops out of
    the product, so it need not be added.
    """
    periodic = -2.0 * np.sum(pos * vel, axis=1) / C**2
    return clk - periodic, periodic
