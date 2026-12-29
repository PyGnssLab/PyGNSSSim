"""Position and velocity of the receiver as functions of time.

A trajectory answers ``state(seconds)`` with Earth-fixed positions [m] and velocities [m/s] at any time, counted in seconds from
the start of the scenario.  Between given points a cubic spline runs through latitude, longitude and height, so that position,
velocity and acceleration are continuous, as those of a real vehicle.

References
----------
* de Boor (1978): cubic splines
* Groves (2013): velocity from the rates of the geodetic coordinates

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import OMEGA_EARTH, WGS84_A, WGS84_E2
from pygnsslab.coords import ecef_to_geodetic, geodetic_to_ecef


class Static:
    """A receiver at rest.  ``xyz``: Earth-fixed position [m]."""

    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, dtype=float).reshape(3)

    def state(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        n = np.atleast_1d(seconds).size
        return np.tile(self.xyz, (n, 1)), np.zeros((n, 3))


class OrbitPath:
    """The path of a satellite that carries a receiver; the antenna looks away from the Earth, its mark points in the direction of motion."""

    def __init__(self, table, start):
        self._table, self._start = table, np.datetime64(start, "ns")

    def state(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        xyz, _, velocity = self._table.state(self._table.satellites[:1] * s.size, self._start, s, velocity=True)
        if not np.isfinite(xyz).all():
            raise ValueError("the orbit of the receiver does not cover the scenario")
        return xyz, velocity

    def axes(self, seconds) -> np.ndarray:
        """Forward, right, down (towards the Earth) as columns, Earth-fixed (n, 3, 3)."""
        xyz, velocity = self.state(seconds)
        down = -xyz / np.linalg.norm(xyz, axis=1)[:, None]
        inertial = velocity + np.cross([0.0, 0.0, OMEGA_EARTH], xyz)
        right = np.cross(down, inertial)
        right /= np.linalg.norm(right, axis=1)[:, None]
        return np.stack([np.cross(right, down), right, down], axis=2)


class CubicSpline:
    """Natural cubic spline through ``y`` (n, k) at the nodes ``x`` (ascending)."""

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        n = self.x.size
        if n < 2 or np.any(np.diff(self.x) <= 0):
            raise ValueError("a trajectory needs at least two points with ascending times")
        h = np.diff(self.x)[:, None]
        slope = np.diff(self.y, axis=0) / h
        # tridiagonal system for the second derivatives, solved by elimination (Thomas algorithm)
        m = np.zeros_like(self.y)
        if n > 2:
            diag = 2.0 * (h[:-1] + h[1:])[:, 0].copy()
            rhs = 6.0 * np.diff(slope, axis=0)
            off = h[1:-1, 0]
            for i in range(1, n - 2):
                w = off[i - 1] / diag[i - 1]
                diag[i] -= w * off[i - 1]
                rhs[i] -= w * rhs[i - 1]
            m[n - 2] = rhs[-1] / diag[-1]
            for i in range(n - 4, -1, -1):
                m[i + 1] = (rhs[i] - off[i] * m[i + 2]) / diag[i]
        self.second = m

    def __call__(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Values and first derivatives; outside the nodes the curve continues as a straight line."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        inside = np.clip(x, self.x[0], self.x[-1])
        k = np.clip(np.searchsorted(self.x, inside, side="right") - 1, 0, self.x.size - 2)
        h = (self.x[k + 1] - self.x[k])[:, None]
        a, b = (self.x[k + 1] - inside)[:, None] / h, (inside - self.x[k])[:, None] / h
        y0, y1, m0, m1 = self.y[k], self.y[k + 1], self.second[k], self.second[k + 1]
        value = a * y0 + b * y1 + ((a**3 - a) * m0 + (b**3 - b) * m1) * h**2 / 6.0
        rate = (y1 - y0) / h + ((3.0 * b**2 - 1.0) * m1 - (3.0 * a**2 - 1.0) * m0) * h / 6.0
        return value + rate * (x - inside)[:, None], rate


class Waypoints:
    """A path through given points.

    ``seconds`` (n,): times since the start of the scenario; ``lat``, ``lon`` [rad], ``height`` [m] (n,).  The points must cover the
    whole time; at the ends the path may be continued for :attr:`margin` seconds, because the receiver clock is not exact.
    """

    margin = 1.0

    def __init__(self, seconds, lat, lon, height):
        self._spline = CubicSpline(seconds, np.column_stack([lat, np.unwrap(np.asarray(lon, dtype=float)), height]))

    def state(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        first, last = self._spline.x[[0, -1]]
        if s.size and (s.min() < first - self.margin or s.max() > last + self.margin):
            raise ValueError(f"the trajectory covers {first:g} to {last:g} s of the scenario, not {s.min():g} to {s.max():g} s")
        value, rate = self._spline(s)
        lat, lon, h = value.T
        return geodetic_to_ecef(lat, lon, h), _velocity(lat, lon, h, rate)


def _velocity(lat, lon, h, rate) -> np.ndarray:
    """Earth-fixed velocity from the rates of latitude, longitude [rad/s] and height [m/s]."""
    s2 = 1.0 - WGS84_E2 * np.sin(lat) ** 2
    meridian = WGS84_A * (1.0 - WGS84_E2) / s2**1.5
    normal = WGS84_A / np.sqrt(s2)
    north, east, up = (meridian + h) * rate[:, 0], (normal + h) * np.cos(lat) * rate[:, 1], rate[:, 2]
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.column_stack([-so * east - sl * co * north + cl * co * up,
                            co * east - sl * so * north + cl * so * up,
                            cl * north + sl * up])


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def read_trajectory(path, start) -> Waypoints:
    """A path from a file.

    ``.csv``: a header line with ``time`` (ISO format, GPS time) or ``seconds``, and either ``lat, lon, height`` [deg, m] or
    ``x, y, z`` [m].  ``.nmea``, ``.txt``: GGA sentences (UTC; the date is that of the scenario).  ``.gpx``, ``.kml`` (gx:Track): points
    with times in UTC.  ``start`` is the start of the scenario, GPS time.
    """
    path = Path(path)
    start = np.datetime64(start, "ns")
    kind = path.suffix.lower()
    if kind == ".csv":
        return _read_csv(path, start)
    if kind in (".nmea", ".txt"):
        return _read_nmea(path, start)
    if kind in (".gpx", ".kml"):
        return _read_xml(path, start)
    raise ValueError(f"{path.name}: unknown kind of trajectory file; .csv, .nmea, .txt, .gpx or .kml")


def _seconds(times, start) -> np.ndarray:
    return (np.asarray(times, dtype="datetime64[ns]") - start).astype(np.int64) / 1e9


def _read_csv(path: Path, start) -> Waypoints:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(line for line in fh if line.strip() and not line.startswith("#"))]
    if not rows:
        raise ValueError(f"{path.name}: no points")
    table = {k.strip().lower(): [r[k] for r in rows] for k in rows[0]}
    if "seconds" in table:
        t = np.array(table["seconds"], dtype=float)
    elif "time" in table:
        t = _seconds([v.strip().rstrip("Z") for v in table["time"]], start)
    else:
        raise ValueError(f"{path.name}: a column 'time' or 'seconds' is needed")
    if {"lat", "lon", "height"} <= set(table):
        lat, lon, h = (np.array(table[k], dtype=float) for k in ("lat", "lon", "height"))
        return Waypoints(t, np.radians(lat), np.radians(lon), h)
    if {"x", "y", "z"} <= set(table):
        lat, lon, h = ecef_to_geodetic(np.column_stack([np.array(table[k], dtype=float) for k in "xyz"]))
        return Waypoints(t, lat, lon, h)
    raise ValueError(f"{path.name}: columns lat, lon, height or x, y, z are needed")


def _read_nmea(path: Path, start) -> Waypoints:
    day = gtime.gpst_to_utc(start).astype("datetime64[D]")
    out, last, days = [], -1.0, 0
    for line in path.read_text(encoding="ascii", errors="ignore").splitlines():
        f = line.split("*")[0].split(",")
        if not re.fullmatch(r"\$..GGA", f[0]) or len(f) < 12 or not f[2] or f[6] in ("", "0"):
            continue
        clock = int(f[1][:2]) * 3600 + int(f[1][2:4]) * 60 + float(f[1][4:])
        if clock < last - 43200:                                                 # midnight
            days += 1
        last = clock
        lat = (int(f[2][:2]) + float(f[2][2:]) / 60) * (1 if f[3] == "N" else -1)
        lon = (int(f[4][:3]) + float(f[4][3:]) / 60) * (1 if f[5] == "E" else -1)
        utc = day + np.timedelta64(days, "D") + np.timedelta64(round(clock * 1e9), "ns")
        out.append((gtime.utc_to_gpst(utc), lat, lon, float(f[9]) + float(f[11] or 0.0)))         # height plus geoid height
    if not out:
        raise ValueError(f"{path.name}: no GGA sentences with a position")
    t, lat, lon, h = zip(*out, strict=True)
    return Waypoints(_seconds([np.datetime64(v, "ns") for v in t], start), np.radians(lat), np.radians(lon), h)


def _read_xml(path: Path, start) -> Waypoints:
    root = ElementTree.parse(path).getroot()

    def local(e):
        return e.tag.rsplit("}", 1)[-1]

    times, points = [], []
    if path.suffix.lower() == ".gpx":
        for e in root.iter():
            if local(e) in ("trkpt", "rtept"):
                child = {local(c): (c.text or "").strip() for c in e}
                if "time" in child:
                    times.append(child["time"])
                    points.append((float(e.get("lat")), float(e.get("lon")), float(child.get("ele", 0.0))))
    else:
        for e in root.iter():
            if local(e) == "Track":
                times += [(c.text or "").strip() for c in e if local(c) == "when"]
                points += [tuple(float(v) for v in (c.text or "").split()) for c in e if local(c) == "coord"]
        points = [(p[1], p[0], p[2]) for p in points]
    if not times or len(times) != len(points):
        raise ValueError(f"{path.name}: no points with times")
    utc = [np.datetime64(t.rstrip("Z"), "ns") for t in times]
    lat, lon, h = np.array(points, dtype=float).T
    return Waypoints(_seconds([np.datetime64(gtime.utc_to_gpst(t), "ns") for t in utc], start), np.radians(lat), np.radians(lon), h)
