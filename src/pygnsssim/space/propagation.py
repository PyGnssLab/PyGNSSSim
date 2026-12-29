"""Propagation of orbits by numerical integration, and simple analytical orbits.

Forces: gravity field of the Earth (EGM2008), Sun and Moon as points, pressure of the sunlight on a sphere with the shadow of the Earth, drag of the atmosphere,
and the relativistic correction of the Earth's attraction.  Tides of the solid Earth and the oceans, sunlight reflected by the Earth, and the shape of the
satellites are left out.

The equations of motion are integrated in the celestial frame with a predictor-corrector method of Adams of the order ten with constant steps; the first steps
are made by extrapolation of the modified midpoint rule (Montenbruck and Gill, chapter 4).

References
----------
* Montenbruck and Gill (2000): forces, shadow, methods of integration
* Pavlis et al. (2012): gravity field EGM2008
* Petit and Luzum (2010), IERS Conventions, 6.1 (zero-tide C20), 10.3 (relativistic acceleration)
* Picone et al. (2002): density of the atmosphere, model NRLMSISE-00

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from pygnsslab.constants import OMEGA_EARTH, WGS84_A, C
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from .frames import EarthRotation

#: EGM2008: gravitational constant [m^3/s^2], reference radius [m]
GM, RADIUS = 3.986004415e14, 6378136.3
J2 = 0.48416948e-3 * np.sqrt(5.0)
GM_SUN, GM_MOON = 1.32712440018e20, 4.902800e12
AU, RADIUS_SUN, SUNLIGHT = 1.495978707e11, 6.957e8, 4.56e-6

#: height [km], density [kg/m^3] of the atmosphere: averages of NRLMSISE-00 over places, times of the day and seasons for mean solar activity (F10.7 = 150, Ap = 4)
DENSITY = np.array([
    (100.0, 5.575e-07), (120.0, 1.984e-08), (150.0, 1.892e-09), (200.0, 2.792e-10), (250.0, 7.391e-11), (300.0, 2.457e-11), (350.0, 9.295e-12), (400.0, 3.822e-12),
    (450.0, 1.666e-12), (500.0, 7.588e-13), (600.0, 1.761e-13), (700.0, 4.798e-14), (800.0, 1.613e-14), (900.0, 6.976e-15), (1000.0, 3.779e-15), (1200.0, 1.622e-15),
    (1500.0, 6.308e-16), (2000.0, 1.775e-16)]).T


@dataclass
class Forces:
    """Force model."""

    #: degree and order of the gravity field, at most 50; 0: point mass
    degree: int = 20
    sun: bool = True
    moon: bool = True
    #: coefficient times area by mass [m^2/kg] for the pressure of the sunlight (1 to 2 times A/m), and for the drag (about 2.2 A/m)
    radiation: float = 0.0
    drag: float = 0.0
    #: factor of the density: about 0.3 at low and 3 at high solar activity
    density: float = 1.0
    relativity: bool = True


@lru_cache(maxsize=4)
def _field(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Matrices with which the harmonics V, W of degree n + 1 give the acceleration, see :func:`gravity`."""
    table = np.loadtxt(Path(__file__).parent / "egm2008.txt")
    size = degree + 2
    v, w = np.zeros((3, size, size)), np.zeros((3, size, size))

    def add(n, m, c, s):
        k = n + 1
        if m == 0:
            v[0, k, 1] -= c
            w[1, k, 1] -= c
        else:
            up = 0.5 * (n - m + 2) * (n - m + 1)
            v[0, k, m + 1] -= 0.5 * c
            w[0, k, m + 1] -= 0.5 * s
            v[0, k, m - 1] += up * c
            w[0, k, m - 1] += up * s
            w[1, k, m + 1] -= 0.5 * c
            v[1, k, m + 1] += 0.5 * s
            w[1, k, m - 1] -= up * c
            v[1, k, m - 1] += up * s
        v[2, k, m] -= (n - m + 1) * c
        w[2, k, m] -= (n - m + 1) * s

    from math import factorial

    add(0, 0, 1.0, 0.0)
    for n, m, c, s in table:
        n, m = int(n), int(m)
        if n <= degree:
            scale = np.sqrt((1.0 if m == 0 else 2.0) * (2 * n + 1) * factorial(n - m) / factorial(n + m))
            add(n, m, scale * c, scale * s)
    return v, w


def gravity(xyz: np.ndarray, degree: int = 20) -> np.ndarray:
    """Attraction of the Earth [m/s^2] at Earth-fixed positions (n, 3) [m], with the recursion of Cunningham for the spherical harmonics."""
    r2 = np.sum(xyz**2, axis=1)
    if degree < 2:
        return -GM * xyz / r2[:, None] ** 1.5
    if not degree <= 50:
        raise ValueError("the gravity field has the degrees up to 50")
    fv, fw = _field(degree)
    x, y, z = (xyz * (RADIUS / r2)[:, None]).T
    q = RADIUS**2 / r2
    size = degree + 2
    v, w = np.zeros((size, size, len(xyz))), np.zeros((size, size, len(xyz)))
    v[0, 0] = np.sqrt(q)
    for n in range(1, size):
        m = np.arange(n)[:, None]
        v[n, :n] = (2 * n - 1) * z * v[n - 1, :n] / (n - m)
        w[n, :n] = (2 * n - 1) * z * w[n - 1, :n] / (n - m)
        if n > 1:
            v[n, :n] -= (n + m - 1) * q * v[n - 2, :n] / (n - m)
            w[n, :n] -= (n + m - 1) * q * w[n - 2, :n] / (n - m)
        v[n, n] = (2 * n - 1) * (x * v[n - 1, n - 1] - y * w[n - 1, n - 1])
        w[n, n] = (2 * n - 1) * (x * w[n - 1, n - 1] + y * v[n - 1, n - 1])
    return GM / RADIUS**2 * (np.tensordot(fv, v, axes=((1, 2), (0, 1))) + np.tensordot(fw, w, axes=((1, 2), (0, 1)))).T


def sunlit(position: np.ndarray, sun: np.ndarray) -> np.ndarray:
    """Visible share of the disc of the Sun (n,): 0 in the shadow of the Earth, 1 in the light."""
    d = sun - position
    distance, r = np.linalg.norm(d, axis=1), np.linalg.norm(position, axis=1)
    a, b = np.arcsin(RADIUS_SUN / distance), np.arcsin(np.minimum(WGS84_A / r, 1.0))
    c = np.arccos(np.clip(-np.sum(position * d, axis=1) / (r * distance), -1.0, 1.0))
    out = np.ones(len(position))
    out[c <= np.abs(b - a)] = 0.0                                                                  # the Earth is always larger than the Sun from here
    part = (c > np.abs(b - a)) & (c < a + b)
    if part.any():
        a, b, c = a[part], b[part], c[part]
        x = (c**2 + a**2 - b**2) / (2.0 * c)
        y = np.sqrt(np.maximum(a**2 - x**2, 0.0))
        hidden = a**2 * np.arccos(np.clip(x / a, -1, 1)) + b**2 * np.arccos(np.clip((c - x) / b, -1, 1)) - c * y
        out[part] = 1.0 - hidden / (np.pi * a**2)
    return out


class _Acceleration:
    """The right side of the equations of motion in the celestial frame."""

    def __init__(self, forces: Forces, rotation: EarthRotation, step: float = 600.0):
        self.f, self.rotation, self.step = forces, rotation, step
        self._cache: dict[int, tuple] = {}

    def _node(self, k: int) -> tuple:
        if k not in self._cache:
            t = k * self.step
            m = self.rotation.matrices([t])[0]
            when = self.rotation.start + np.timedelta64(round(t * 1e9), "ns")
            sun, moon = sun_moon_ecef(when)
            self._cache[k] = m, m.T @ sun, m.T @ moon
        return self._cache[k]

    def __call__(self, t: float, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        k = int(np.floor(t / self.step))
        (m, sun, moon), (_, sun1, moon1) = self._node(k), self._node(k + 1)
        u = t - k * self.step
        # within ten minutes only the rotation about the axis changes noticeably
        c, s = np.cos(OMEGA_EARTH * u), np.sin(OMEGA_EARTH * u)
        m = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ m
        sun, moon = sun + (sun1 - sun) * u / self.step, moon + (moon1 - moon) * u / self.step
        fixed = x @ m.T
        a = gravity(fixed, self.f.degree)
        if self.f.drag > 0.0:
            speed = v @ m.T - np.cross([0.0, 0.0, OMEGA_EARTH], fixed)
            r = np.linalg.norm(fixed, axis=1)
            height = r - WGS84_A * (1.0 - (fixed[:, 2] / r) ** 2 / 298.257)
            density = self.f.density * np.exp(np.interp(height / 1e3, DENSITY[0], np.log(DENSITY[1])))
            a = a - 0.5 * self.f.drag * (density * np.linalg.norm(speed, axis=1))[:, None] * speed
        a = a @ m
        for use, body, gm in ((self.f.sun, sun, GM_SUN), (self.f.moon, moon, GM_MOON)):
            if use:
                d = body - x
                a = a + gm * (d / np.linalg.norm(d, axis=1)[:, None] ** 3 - body / np.linalg.norm(body) ** 3)
        if self.f.radiation > 0.0:
            d = x - sun
            r = np.linalg.norm(d, axis=1)
            a = a + (SUNLIGHT * self.f.radiation * AU**2 * sunlit(x, sun) / r**3)[:, None] * d
        if self.f.relativity:
            r = np.linalg.norm(x, axis=1)[:, None]
            a = a + GM / (C**2 * r**3) * ((4.0 * GM / r - np.sum(v * v, axis=1)[:, None]) * x + 4.0 * np.sum(x * v, axis=1)[:, None] * v)
        return a


@lru_cache(maxsize=8)
def _adams(order: int, first: int) -> np.ndarray:
    """Weights of the values at the nodes ``first``, ``first - 1``, ... for the integral from 0 to 1 of the polynomial through them."""
    nodes = [Fraction(first - j) for j in range(order)]
    out = []
    for j, a in enumerate(nodes):
        poly, scale = [Fraction(1)], Fraction(1)
        for i, b in enumerate(nodes):
            if i != j:
                poly = [(poly[k - 1] if k else 0) - (b * poly[k] if k < len(poly) else 0) for k in range(len(poly) + 1)]
                scale *= a - b
        out.append(float(sum(c / (k + 1) for k, c in enumerate(poly)) / scale))
    return np.array(out)


def _extrapolate(f, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """One step of the modified midpoint rule with 2, 4, ... 12 substeps, extrapolated to the substep zero."""
    table = []
    for i, n in enumerate((2, 4, 6, 8, 10, 12)):
        s = h / n
        a, b = y, y + s * f(t, y)
        for k in range(1, n):
            a, b = b, a + 2.0 * s * f(t + k * s, b)
        row = [0.5 * (a + b + s * f(t + h, b))]
        for j in range(1, i + 1):
            row.append(row[j - 1] + (row[j - 1] - table[i - 1][j - 1]) / ((n / (n - 2 * j)) ** 2 - 1.0))
        table.append(row)
    return table[-1][-1]


def propagate(position: np.ndarray, velocity: np.ndarray, rotation: EarthRotation, last: float, step: float = 60.0, forces: Forces | None = None,
              first: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the orbits of n satellites from ``first`` to ``last`` [s after the start of ``rotation``].

    ``position``, ``velocity`` (n, 3): celestial frame [m, m/s]; ``step`` [s]: 60 for low, 300 for medium orbits; a negative direction is allowed (``last < first``).

    Returns times (k,), positions and velocities (k, n, 3) at every step; the last time is ``last`` or up to one step beyond.
    """
    acceleration = _Acceleration(forces or Forces(), rotation)
    n = len(position)

    def f(t, y):
        return np.concatenate([y[n:], acceleration(t, y[:n], y[n:])])

    h = float(np.copysign(step, last - first)) if last != first else float(step)
    number = int(np.ceil(abs(last - first) / step - 1e-9)) + 1
    order = 10
    y = np.empty((max(number, order), 2 * n, 3))
    y[0] = np.concatenate([position, velocity])
    slope = [f(first, y[0])]
    for k in range(1, order):
        y[k] = _extrapolate(f, first + (k - 1) * h, y[k - 1], h)
        slope.append(f(first + k * h, y[k]))
    past = np.array(slope[::-1])                                                                     # newest first
    predict, correct = _adams(order, 0), _adams(order, 1)
    for k in range(order, number):
        t = first + k * h
        guess = y[k - 1] + h * np.tensordot(predict, past, axes=1)
        new = f(t, guess)
        y[k] = y[k - 1] + h * (correct[0] * new + np.tensordot(correct[1:], past[:-1], axes=1))
        past = np.concatenate([f(t, y[k])[None], past[:-1]])
    y = y[:number]
    return first + h * np.arange(number), y[:, :n], y[:, n:]


# ---------------------------------------------------------------------------
# elements
# ---------------------------------------------------------------------------
def kepler_state(elements: np.ndarray, seconds=0.0) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity in the frame of the elements.

    ``elements`` (n, 6): semi-major axis [m], eccentricity, inclination, right ascension of the ascending node, argument of the perigee, mean anomaly [rad]
    at the time zero; ``seconds``: time of motion on the unperturbed ellipse, one number or (n,).
    """
    a, e, i, node, perigee, mean = np.atleast_2d(np.asarray(elements, dtype=float)).T
    m = np.mod(mean + np.sqrt(GM / a**3) * seconds, 2.0 * np.pi)
    u = m + e * np.sin(m)
    for _ in range(30):
        d = (u - e * np.sin(u) - m) / (1.0 - e * np.cos(u))
        u = u - d
        if np.abs(d).max() < 1e-14:
            break
    r = a * (1.0 - e * np.cos(u))
    p = np.stack([a * (np.cos(u) - e), a * np.sqrt(1.0 - e**2) * np.sin(u)])
    v = np.stack([-np.sin(u), np.sqrt(1.0 - e**2) * np.cos(u)]) * np.sqrt(GM * a) / r
    co, so, ci, si, cw, sw = np.cos(node), np.sin(node), np.cos(i), np.sin(i), np.cos(perigee), np.sin(perigee)
    one = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], axis=1)
    two = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], axis=1)
    return p[0][:, None] * one + p[1][:, None] * two, v[0][:, None] * one + v[1][:, None] * two


def elements_of(position: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Osculating elements (n, 6), the inverse of :func:`kepler_state`."""
    x, v = np.atleast_2d(position), np.atleast_2d(velocity)
    r, h = np.linalg.norm(x, axis=1), np.cross(x, v)
    size = np.linalg.norm(h, axis=1)
    i = np.arccos(np.clip(h[:, 2] / size, -1.0, 1.0))
    node = np.arctan2(h[:, 0], -h[:, 1])
    a = 1.0 / (2.0 / r - np.sum(v * v, axis=1) / GM)
    ecc, esu = 1.0 - r / a, np.sum(x * v, axis=1) / np.sqrt(GM * a)                                     # e cos E, e sin E
    e, u = np.hypot(ecc, esu), np.arctan2(esu, ecc)
    argument = np.arctan2(x[:, 2] / np.sin(np.maximum(i, 1e-12)), x[:, 0] * np.cos(node) + x[:, 1] * np.sin(node))
    true = np.arctan2(np.sqrt(np.maximum(1.0 - e**2, 0.0)) * esu, ecc - e**2)
    return np.column_stack([a, e, i, np.mod(node, 2 * np.pi), np.mod(argument - true, 2 * np.pi), np.mod(u - e * np.sin(u), 2 * np.pi)])


def secular_rates(elements: np.ndarray) -> np.ndarray:
    """Mean rates [rad/s] of node, perigee and mean anomaly that the flattening of the Earth (J2) causes, the mean anomaly without its unperturbed motion (n, 3)."""
    a, e, i = np.atleast_2d(np.asarray(elements, dtype=float)).T[:3]
    n = np.sqrt(GM / a**3)
    k = 0.75 * J2 * (RADIUS / (a * (1.0 - e**2))) ** 2 * n
    return np.column_stack([-2.0 * k * np.cos(i), k * (5.0 * np.cos(i) ** 2 - 1.0), k * np.sqrt(1.0 - e**2) * (3.0 * np.cos(i) ** 2 - 1.0)])
