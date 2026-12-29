"""Rigid bodies that carry antennas and inertial sensors.

A platform has a reference point that moves, and an attitude: roll, pitch and heading turn the axes north, east, down into the body axes forward, right,
down.  A sensor at the lever arm l (forward, right, down) from the reference point is at ``x + R l`` with the matrix R from the body axes to the
Earth-fixed ones.

References
----------
* Groves (2013): attitude, lever arm

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from pygnsslab.coords import ecef_to_geodetic
from pygnsslab.inertial.strapdown import euler_to_matrix

from .trajectory import CubicSpline

#: half of the time over which the velocity of the lever arm is formed [s]
STEP = 5e-3


def ned_axes(xyz: np.ndarray) -> np.ndarray:
    """Matrices (n, 3, 3) from north, east, down to Earth-fixed axes."""
    lat, lon, _ = ecef_to_geodetic(np.atleast_2d(xyz))
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    zero = np.zeros_like(sl)
    return np.moveaxis(np.array([[-sl * co, -so, -cl * co], [-sl * so, co, -cl * so], [cl, zero, -sl]]), 2, 0)


class AttitudeTable:
    """Attitude from rows [seconds, roll, pitch, heading] in degrees; a smooth curve runs through them, a single row is a constant attitude."""

    def __init__(self, rows):
        table = np.atleast_2d(np.asarray(rows, dtype=float))
        if table.shape[1] == 3:
            table = np.column_stack([np.zeros(len(table)), table])
        if table.shape[1] != 4:
            raise ValueError("an attitude needs rows [seconds, roll, pitch, heading], or one row [roll, pitch, heading]")
        angles = np.unwrap(np.radians(table[:, 1:]), axis=0)
        self._constant = angles[0] if len(table) == 1 else None
        self._spline = None if len(table) == 1 else CubicSpline(table[:, 0], angles)

    def __call__(self, seconds) -> np.ndarray:
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        if self._spline is None:
            return np.tile(self._constant, (s.size, 1))
        return self._spline(np.clip(s, self._spline.x[0], self._spline.x[-1]))[0]


class AttitudeFromMotion:
    """Heading and pitch in the direction of the velocity, roll zero; the last direction is kept while the body stands."""

    def __init__(self, path, first: float, last: float, slowest: float = 0.2):
        t = np.arange(first, last + 0.05, 0.1)
        xyz, velocity = path.state(t)
        ned = np.einsum("nji,nj->ni", ned_axes(xyz), velocity)
        speed = np.hypot(ned[:, 0], ned[:, 1])
        moving = speed > slowest
        heading, pitch = np.arctan2(ned[:, 1], ned[:, 0]), np.arctan2(-ned[:, 2], np.maximum(speed, slowest))
        if moving.any():
            k = np.maximum.accumulate(np.where(moving, np.arange(t.size), -1))
            k[k < 0] = np.flatnonzero(moving)[0]
            heading, pitch = np.unwrap(heading[k]), pitch[k]
        else:
            heading[:] = pitch[:] = 0.0
        self._spline = CubicSpline(t, np.column_stack([np.zeros(t.size), pitch, heading]))

    def __call__(self, seconds) -> np.ndarray:
        return self._spline(seconds)[0]


class Platform:
    """A moving body: ``path`` with ``state(seconds)``, and ``attitude(seconds)`` -> roll, pitch, heading [rad] (n, 3)."""

    def __init__(self, path, attitude):
        self.path, self._angles = path, attitude

    def state(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity of the reference point."""
        return self.path.state(seconds)

    def attitude(self, seconds) -> np.ndarray:
        """Roll, pitch, heading [rad] (n, 3)."""
        return self._angles(np.atleast_1d(np.asarray(seconds, dtype=float)))

    def axes(self, seconds, xyz=None) -> np.ndarray:
        """Matrices (n, 3, 3) from the body axes forward, right, down to Earth-fixed axes."""
        angles = self.attitude(seconds)
        where = self.state(seconds)[0] if xyz is None else xyz
        return ned_axes(where) @ np.moveaxis(euler_to_matrix(*angles.T), 2, 0)

    def point(self, seconds, lever) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity of a point at the ``lever`` arm [forward, right, down] [m]."""
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        xyz, velocity = self.state(s)
        lever = np.asarray(lever, dtype=float)
        if not lever.any():
            return xyz, velocity
        before, after = (self.axes(s + d) @ lever for d in (-STEP, STEP))
        return xyz + self.axes(s, xyz) @ lever, velocity + (after - before) / (2.0 * STEP)


def read_attitude(path, start) -> AttitudeTable | None:
    """Attitude from the columns ``roll``, ``pitch``, ``heading`` [deg] of a CSV file with a column ``time`` or ``seconds``; None if there are none."""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(line for line in fh if line.strip() and not line.startswith("#")))
    table = {k.strip().lower(): [r[k] for r in rows] for k in rows[0]} if rows else {}
    if not {"heading"} <= set(table):
        return None
    if "seconds" in table:
        t = np.array(table["seconds"], dtype=float)
    else:
        t = (np.array([v.strip().rstrip("Z") for v in table["time"]], dtype="datetime64[ns]") - np.datetime64(start, "ns")).astype(np.int64) / 1e9
    zero = ["0"] * len(rows)
    return AttitudeTable(np.column_stack([t, *(np.array(table.get(k, zero), dtype=float) for k in ("roll", "pitch", "heading"))]))
