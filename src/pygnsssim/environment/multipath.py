"""Multipath: signals that reach the antenna by a second way.

Two levels:

``multipath-random``
    The error is a random process whose size falls with the elevation.  It needs no knowledge of the surroundings.  Size and correlation in time were
    found at real stations (``validation/receiver_statistics.py``, ``validation/phase_residuals.py``).

``multipath``
    Reflection at planes: the ground, a wall, water.  The detour is ``2 d (u . n)`` for a plane at the distance d with the normal n and the direction
    u to the satellite.  The strength of the reflection follows from the equations of Fresnel for both polarisations, the roughness of the plane, and
    the gain of the antenna in the direction of the reflected wave.  Direct and reflected waves add up as complex numbers; the error of the phase is
    the angle of the sum, that of the code the point where early and late correlator are equal.  Reflections near the horizon keep most of the
    polarisation, steep ones reverse it.

    The antenna is a turnstile (two crossed dipoles in the horizontal plane): its gain for the wanted right-handed waves is (1 + cos z) / 2 at the
    angle z from the zenith, that for left-handed waves (1 - cos z) / 2.  Its response is computed with the vectors of the fields, because their
    signs decide whether the right- and the left-handed part of a reflection add up or cancel.  A real antenna has a ground plane or choke rings that
    keep off left-handed waves and waves from below: ``shielding``.

References
----------
* Georgiadou and Kleusberg (1988): error of the phase
* Braasch (2017): error of the code, polarisation, surfaces
* Nievinski and Larson (2014a, 2014b): forward model of ground reflections

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..randomness import correlated_noise
from ..signals.catalog import modulation
from .surfaces import permittivity


def fresnel(sine, permittivity) -> tuple[np.ndarray, np.ndarray]:
    """Reflection coefficients of horizontally and vertically polarised waves for the grazing angle with this ``sine``.

    ``permittivity``: complex relative permittivity, see :mod:`pygnsssim.environment.surfaces`.  The vertical one refers to the magnetic field, so that
    both are -1 at grazing incidence and opposite to each other at normal incidence.
    """
    s = np.asarray(sine, dtype=float)
    root = np.sqrt(permittivity - (1.0 - s**2) + 0j)
    return (s - root) / (s + root), (permittivity * s - root) / (permittivity * s + root)


#: polarisation of the antenna, east and north: a turnstile that receives right-handed waves from the zenith fully and left-handed ones not at all
_ANTENNA = np.array([1j, 1.0, 0.0]) / np.sqrt(2.0)


def circular(across: np.ndarray, travel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of right- and left-handed waves (n, 3) that travel in the direction ``travel``; ``across``: a direction normal to it.

    The fields vary with exp(+i omega t); the right-handed one turns clockwise as seen from the source.
    """
    other = np.cross(travel, across)
    return (across - 1j * other) / np.sqrt(2.0), (across + 1j * other) / np.sqrt(2.0)


@lru_cache(maxsize=32)
def _correlation(spectrum, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Correlation function between 0 and 2.5 microseconds."""
    grid = np.linspace(0.0, 2.5e-6, 5001)
    return grid, spectrum.correlation(grid, bandwidth)


def combine(detour: np.ndarray, amplitude: np.ndarray, wavelength: np.ndarray, spectrum, spacing: float, bandwidth: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Effect of reflected waves on code [m], phase [m] and strength [dB].

    ``detour`` (n, r) [m] and complex ``amplitude`` (n, r) relative to the direct wave for r reflections; ``spectrum``: modulation of the signal.
    """
    delay = detour / C
    grid, table = _correlation(spectrum, bandwidth)

    def r(x):
        return np.interp(np.abs(x), grid, table, right=0.0)

    wave = amplitude * np.exp(-2j * np.pi * detour / wavelength[:, None])

    def correlator(t):
        """Complex correlation at the delay ``t`` (n,) after the direct signal."""
        return r(t) + np.sum(wave * r(t[:, None] - delay), axis=1)

    # early minus late power; the zero nearest to the direct signal, by bisection
    def discriminator(t):
        return np.abs(correlator(t - 0.5 * spacing)) ** 2 - np.abs(correlator(t + 0.5 * spacing)) ** 2

    n = len(detour)
    span = max(spacing, 1.0 / bandwidth)
    low, high = np.full(n, -span), np.full(n, span)
    a = discriminator(low)
    for _ in range(40):
        middle = 0.5 * (low + high)
        v = discriminator(middle)
        same = np.sign(v) == np.sign(a)
        low, high = np.where(same, middle, low), np.where(same, high, middle)
    code = 0.5 * (low + high)
    total = correlator(code)
    return C * code, -wavelength / (2.0 * np.pi) * np.angle(total), 20.0 * np.log10(np.maximum(np.abs(total), 1e-6))


@register("multipath")
class Multipath(Effect):
    """Reflections at planes: the ground below the antenna and walls.

    ``planes``: list of tables with ``kind`` ``"ground"`` (``height`` [m] of the antenna above it) or ``"wall"`` (``distance`` [m], ``azimuth`` [deg]
    in which it stands), ``surface`` (see :func:`pygnsssim.environment.surfaces.permittivity`), and ``roughness`` [m, standard deviation of the
    height]. ``pattern``: exponent p of the gain; ``shielding`` [dB] of the antenna against left-handed waves and waves from below; ``spacing`` [s]
    and ``bandwidth`` [Hz] as in ``tracking-noise``.
    """

    stage = "environment"

    def __init__(self, planes: list | None = None, pattern: float = 1.0, shielding: float = 10.0, spacing: float = 5e-8, bandwidth: float = 4e7):
        self.planes = planes if planes is not None else [{"kind": "ground", "height": 1.5, "surface": "concrete"}]
        self.pattern, self.shielding, self.spacing, self.bandwidth = float(pattern), float(shielding), float(spacing), float(bandwidth)
        for p in self.planes:
            if p.get("kind") not in ("ground", "wall"):
                raise ValueError(f"multipath: kind {p.get('kind')!r} of a plane; 'ground' or 'wall'")
            if ("height" if p["kind"] == "ground" else "distance") not in p:
                raise ValueError(f"multipath: a {p['kind']} needs {'height' if p['kind'] == 'ground' else 'distance'}")
            permittivity(p.get("surface", "concrete"), 1.5e9)                                    # explains mistakes at once

    def _response(self, across: np.ndarray, travel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Complex response of the antenna to right- and left-handed waves of unit strength that travel in the direction ``travel``."""
        right, left = (wave @ _ANTENNA for wave in circular(across, travel))
        up = -travel[:, 2]
        shield = 10.0 ** (-self.shielding / 20.0)
        shape = np.maximum((1.0 + up) / 2.0, 1e-9) ** (self.pattern - 1.0)
        return right * shape * np.where(up >= 0.0, 1.0, shield), left * shield

    def reflections(self, enu: np.ndarray, wavelength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Detour [m] and complex amplitude relative to the direct wave, (n, planes)."""
        detour, amplitude = np.zeros((len(enu), len(self.planes))), np.zeros((len(enu), len(self.planes)), dtype=complex)
        travel = -enu
        for i, p in enumerate(self.planes):
            if p["kind"] == "ground":
                normal, distance = np.array([0.0, 0.0, 1.0]), float(p["height"])
            else:
                a = np.radians(float(p.get("azimuth", 0.0)))
                normal, distance = -np.array([np.sin(a), np.cos(a), 0.0]), float(p["distance"])
            s = enu @ normal
            seen = s > 1e-3                                                                       # the satellite is on the side of the antenna
            sine = np.where(seen, s, 0.5)
            # across: normal to the plane of incidence; any direction in the plane if the wave falls straight on it
            across = np.cross(travel, normal)
            size = np.linalg.norm(across, axis=1)
            other = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [0.0, 1.0, 0.0])
            across = np.where((size > 1e-9)[:, None], across / np.maximum(size, 1e-9)[:, None], other / np.linalg.norm(other))
            back = travel + 2.0 * s[:, None] * normal                                             # direction of the reflected wave
            direct, _ = self._response(across, travel)
            horizontal, vertical = fresnel(sine, permittivity(p.get("surface", "concrete"), C / wavelength))
            # a right-handed wave is (across + i across x travel) / sqrt(2); both parts get their coefficient, and the sum is split into circular waves
            right, left = self._response(across, back)
            total = 0.5 * (horizontal + vertical) * right + 0.5 * (horizontal - vertical) * left
            rough = np.exp(-0.5 * (4.0 * np.pi * float(p.get("roughness", 0.0)) * sine / wavelength) ** 2)
            detour[:, i] = np.where(seen, 2.0 * distance * s, 0.0)
            amplitude[:, i] = np.where(seen, rough * total / direct, 0.0)
        return detour, amplitude

    def __call__(self, links, random) -> Contribution:
        code, phase, cn0 = (np.zeros(links.shape) for _ in range(3))
        for letter, signals in links.signals.items():
            rows = np.flatnonzero(links.system == letter)
            if not rows.size:
                continue
            for i, signal in enumerate(signals):
                f = links.frequency[rows, i]
                ok = rows[np.isfinite(f)]
                if not ok.size:
                    continue
                wavelength = C / links.frequency[ok, i]
                detour, amplitude = self.reflections(links.enu[ok], wavelength)
                code[ok, i], phase[ok, i], cn0[ok, i] = combine(detour, amplitude, wavelength, modulation(letter, signal), self.spacing, self.bandwidth)
        return Contribution(code=code, phase=phase, cn0=cn0)


@register("multipath-random")
class RandomMultipath(Effect):
    """Multipath as a random process that is larger at low elevations.

    Standard deviation ``floor + size exp(-E / decay)`` with the elevation E, ``size`` and ``floor`` [m] for the code (``code``, ``code_floor``) and
    the phase (``phase``, ``phase_floor``), ``decay`` and ``phase_decay`` [deg].  ``time`` [s]: correlation time.  The defaults describe stations of
    permanent networks.
    """

    stage = "environment"
    deterministic = False

    def __init__(self, code: float = 0.25, code_floor: float = 0.05, decay: float = 25.0, phase: float = 0.003, phase_floor: float = 0.0005, phase_decay: float = 15.0,
                 time: float = 75.0):
        self.code, self.code_floor, self.decay = float(code), float(code_floor), float(decay)
        self.phase, self.phase_floor, self.phase_decay, self.time = float(phase), float(phase_floor), float(phase_decay), float(time)

    def __call__(self, links, random) -> Contribution:
        code, phase = np.zeros(links.shape), np.zeros(links.shape)
        e = np.degrees(links.elevation)
        code_size = self.code_floor + self.code * np.exp(-e / self.decay)
        phase_size = self.phase_floor + self.phase * np.exp(-e / self.phase_decay)
        t = links.seconds
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            k = links.epoch_index[rows]
            for i, signal in enumerate(links.signals[sat[0]]):
                rng = random(sat, signal)
                code[rows, i] = code_size[rows] * correlated_noise(rng, t, 1.0, self.time)[k]
                phase[rows, i] = phase_size[rows] * correlated_noise(rng, t, 1.0, self.time)[k]
        return Contribution(code=code, phase=phase)
