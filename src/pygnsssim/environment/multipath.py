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

    The antenna ``"turnstile"`` consists of two crossed dipoles in the horizontal plane: its gain for the wanted right-handed waves is (1 + cos z) / 2 at the
    angle z from the zenith, that for left-handed waves (1 - cos z) / 2.  Its response is computed with the vectors of the fields, because their
    signs decide whether the right- and the left-handed part of a reflection add up or cancel.  A real antenna has a ground plane or choke rings that
    keep off left-handed waves and waves from below: ``shielding``.

    The antennas ``"geodetic"``, ``"patch-10"``, ``"patch-15"`` and ``"patch-20"`` were computed from their construction
    (``validation/antennas.py``): patches on a ground plane of finite size, whose resistance grows to the edge (Trimble Zephyr
    Geodetic), or on metal plates with these diameters [cm].  Below the horizon their responses to right- and left-handed waves
    have nearly the same size, but turn against each other by about half a cycle and change with the elevation.

References
----------
* Georgiadou and Kleusberg (1988): error of the phase
* Braasch (2017): error of the code, polarisation, surfaces
* Nievinski and Larson (2014a, 2014b): forward model of ground reflections
* Rao et al. (1982): method of moments; International GNSS Service (2024), Westfall (1997), Westfall and Stephenson (1999): construction of the antenna

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..randomness import correlated_noise
from ..signals.catalog import modulation, of_signal
from .surfaces import permittivity


def fresnel(sine, permittivity) -> tuple[np.ndarray, np.ndarray]:
    """Reflection coefficients of horizontally and vertically polarised waves for the grazing angle with this ``sine``.

    ``permittivity``: complex relative permittivity, see :mod:`pygnsssim.environment.surfaces`.  The vertical one refers to the magnetic field, so that
    both are -1 at grazing incidence and opposite to each other at normal incidence.
    """
    s = np.asarray(sine, dtype=float)
    root = np.sqrt(permittivity - (1.0 - s**2) + 0j)
    return (s - root) / (s + root), (permittivity * s - root) / (permittivity * s + root)


def circular(across: np.ndarray, travel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors of right- and left-handed waves (n, 3) that travel in the direction ``travel``; ``across``: a direction normal to it.

    The fields vary with exp(+i omega t); the right-handed one turns clockwise as seen from the source.
    """
    other = np.cross(travel, across)
    return (across - 1j * other) / np.sqrt(2.0), (across + 1j * other) / np.sqrt(2.0)


def _normal_to(direction: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Unit vectors normal to ``direction`` and ``other`` (n, 3); any normal of ``direction`` if both are parallel."""
    out = np.cross(direction, other)
    size = np.linalg.norm(out, axis=1)
    small = size < 1e-9
    if small.any():
        helper = np.where(np.abs(direction[small, 2:]) < 0.9, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0])
        out[small] = np.cross(direction[small], helper)
        size[small] = np.linalg.norm(out[small], axis=1)
    return out / size[:, None]


@dataclass(frozen=True)
class Antenna:
    """Response of an antenna to waves of both polarisations.

    ``kind``: a name of :func:`computed` such as ``"geodetic"``, computed responses by elevation and frequency; the other settings belong to ``"turnstile"``: it
    receives right-handed waves from its zenith fully and left-handed ones not at all; ``pattern``: exponent of the gain, ``shielding`` [dB].

    ``transition`` [deg]: the shielding against waves from below begins gradually between this angle above and below the horizon of the antenna.  ``table``: measured
    gains in place of all this, rows (elevation [deg], gain for right-handed, for left-handed waves [dB]) with ascending elevations from -90 to 90; only differences
    count.  Two more columns are the phases of both responses [deg] against those of an ideal turnstile.
    """

    pattern: float = 1.0
    shielding: float = 10.0
    transition: float = 0.0
    table: tuple | None = None
    #: phase [deg] of the response to left-handed waves against that of an ideal turnstile
    turn: float = 0.0
    kind: str = "turnstile"

    def __post_init__(self):
        if self.kind != "turnstile" and self.kind not in computed():
            raise ValueError(f"unknown antenna {self.kind!r}; available: turnstile, {', '.join(computed())}")
        if self.table is not None and len({len(row) for row in self.table} - {3, 5}) + (len({len(row) for row in self.table}) != 1):
            raise ValueError("the gains of an antenna need rows with 3 numbers (elevation, both gains [dB]) or 5 (and both phases [deg])")

    def response(self, field: np.ndarray, travel: np.ndarray, frame: np.ndarray | None = None, wavelength=0.19) -> np.ndarray:
        """Complex response (n,) to waves with the ``field`` (n, 3) that travel in the direction ``travel`` (n, 3), both in east, north, up.

        ``frame``: axes of the antenna (mark, right, down) as columns (n, 3, 3); default: mark to the north, level.
        """
        across = _normal_to(travel, np.broadcast_to([0.0, 0.0, 1.0], travel.shape))
        if frame is None:
            polarisation, up = np.broadcast_to(np.array([1j, 1.0, 0.0]) / np.sqrt(2.0), travel.shape), -travel[:, 2]
        else:
            polarisation, up = (frame[:, :, 0] + 1j * frame[:, :, 1]) / np.sqrt(2.0), np.sum(travel * frame[:, :, 2], axis=1)
        total = np.zeros(len(travel), dtype=complex)
        right, left = self._gains(up, wavelength)
        if self.turn != 0.0:
            left = left * np.exp(1j * np.radians(self.turn))
        for wave, gain in zip(circular(across, travel), (right, left), strict=True):
            total += np.sum(field * np.conj(wave), axis=1) * np.sum(wave * polarisation, axis=1) * gain
        return total

    def _gains(self, up: np.ndarray, wavelength=0.19) -> tuple:
        """Factors for right- and left-handed waves from the elevation with the sine ``up``, besides the polarisation of a turnstile."""
        if self.table is not None or self.kind != "turnstile":
            e = np.degrees(np.arcsin(np.clip(up, -1.0, 1.0)))
            if self.table is not None:
                rows = np.asarray(self.table, dtype=float)
                right, left = (10.0 ** (np.interp(e, rows[:, 0], rows[:, i]) / 20.0) for i in (1, 2))
                if rows.shape[1] == 5:
                    right, left = (v * np.exp(1j * np.interp(e, rows[:, 0], np.unwrap(np.radians(rows[:, i])))) for v, i in ((right, 3), (left, 4)))
            else:
                right, left = self._computed(e, np.broadcast_to(np.asarray(wavelength, dtype=float), e.shape))
            return right / np.maximum((1.0 + up) / 2.0, 1e-3), left / np.maximum((1.0 - up) / 2.0, 1e-3)
        shield = 10.0 ** (-self.shielding / 20.0)
        shape = np.maximum((1.0 + up) / 2.0, 1e-9) ** (self.pattern - 1.0)
        if self.transition <= 0.0:
            return shape * np.where(up >= 0.0, 1.0, shield), shield
        x = np.clip(0.5 + 0.5 * np.degrees(np.arcsin(np.clip(up, -1.0, 1.0))) / self.transition, 0.0, 1.0)
        return shape * (shield + (1.0 - shield) * x * x * (3.0 - 2.0 * x)), shield


    def _computed(self, elevation: np.ndarray, wavelength: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Responses from the tables, linear between elevations [deg] and frequencies, the nearest one outside of the table."""
        frequencies, elevations, table = computed()[self.kind]
        out = np.empty((2, elevation.size), dtype=complex)
        for w in np.unique(wavelength):
            use = wavelength == w
            f = np.clip(C / w, frequencies[0], frequencies[-1])
            i = int(np.clip(np.searchsorted(frequencies, f) - 1, 0, frequencies.size - 2))
            share = (f - frequencies[i]) / (frequencies[i + 1] - frequencies[i])
            for n in range(2):
                v = (1.0 - share) * table[i, :, n] + share * table[i + 1, :, n]
                out[n, use] = np.interp(elevation[use], elevations, v.real) + 1j * np.interp(elevation[use], elevations, v.imag)
        return out[0], out[1]


@lru_cache(maxsize=1)
def computed() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Antennas that ``validation/antennas.py`` computed: frequencies [Hz] (f,), elevations [deg] (e,), responses to right- and left-handed waves (f, e, 2)."""
    rows: dict[str, list] = {}
    for line in resources.files("pygnsssim.environment").joinpath("antennas.txt").read_text(encoding="ascii").splitlines():
        if line and not line.startswith("#"):
            name, *numbers = line.split()
            rows.setdefault(name, []).append([float(v) for v in numbers])
    out = {}
    for name, values in rows.items():
        v = np.array(values)
        frequencies, elevations = np.unique(v[:, 0]), np.unique(v[:, 1])
        v = v.reshape(frequencies.size, elevations.size, 6)
        out[name] = 1e6 * frequencies, elevations, np.stack([v[..., 2] + 1j * v[..., 3], v[..., 4] + 1j * v[..., 5]], axis=-1)
    return out


def antenna_of(kind: str | None, usual: str, pattern=None, shielding=None, transition=None, turn=None, gain=None) -> Antenna:
    """Antenna from the options of an effect; settings of the turnstile (None: not given) select it, a table ``gain`` replaces every antenna."""
    own = {k: float(v) for k, v in (("pattern", pattern), ("shielding", shielding), ("transition", transition), ("turn", turn)) if v is not None}
    if gain is not None:
        return Antenna(table=tuple(tuple(float(v) for v in row) for row in gain))
    if own and kind not in (None, "turnstile"):
        raise ValueError(f"{next(iter(own))!r} belongs to antenna = 'turnstile', not to {kind!r}")
    kind = "turnstile" if own else (kind or usual)
    return Antenna(**{"pattern": 1.0, "shielding": 10.0, "transition": 0.0, "turn": 0.0, **own}) if kind == "turnstile" else Antenna(kind=kind)


def reflect(direction: np.ndarray, faces: list[tuple], wavelength: np.ndarray, antenna: Antenna, frame: np.ndarray | None = None) -> np.ndarray:
    """Amplitudes (n,) of waves that were reflected at one or more ``faces``, relative to the direct wave.

    ``direction`` (n, 3): unit vectors to the satellites; ``faces``: (normals (n, 3) or (3,), surface) in the order in which the wave meets them, with
    the name of a surface, or a function of the sine of the grazing angle that returns the coefficients of both polarisations.  At every face the field is
    split into the parts across the plane of incidence and within it, and both get their coefficient.
    """
    travel = -direction
    field = circular(_normal_to(travel, np.broadcast_to([0.0, 0.0, 1.0], travel.shape)), travel)[0]
    straight = antenna.response(field, travel, frame, wavelength)
    for normal, surface in faces:
        normal = np.broadcast_to(normal, travel.shape)
        sine = -np.sum(travel * normal, axis=1)
        across = _normal_to(travel, normal)
        horizontal, vertical = surface(sine) if callable(surface) else fresnel(sine, permittivity(surface, C / wavelength))
        back = travel + 2.0 * sine[:, None] * normal
        one, two = horizontal * np.sum(field * across, axis=1), vertical * np.sum(field * np.cross(across, travel), axis=1)
        field = one[:, None] * across + two[:, None] * np.cross(across, back)
        travel = back
    return antenna.response(field, travel, frame, wavelength) / straight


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

    ``planes``: list of tables with ``kind`` ``"ground"`` (``height`` [m] of the antenna above it) or ``"wall"`` (``distance`` [m], ``azimuth`` [deg] in
    which it stands), ``surface`` (see :func:`pygnsssim.environment.surfaces.permittivity`), and ``roughness`` [m, standard deviation of the height].
    ``antenna``: ``"geodetic"``, ``"patch-10"``, ``"patch-15"``, ``"patch-20"`` or ``"turnstile"`` (default) with ``pattern``, exponent p of the gain, and
    ``shielding`` [dB] against left-handed waves and waves from below; ``spacing`` [s] and ``bandwidth`` [Hz] as in ``tracking-noise``.
    """

    stage = "environment"

    def __init__(self, planes: list | None = None, pattern: float | None = None, shielding: float | None = None, spacing: float = 5e-8, bandwidth: float = 4e7,
                 antenna: str | None = None):
        self.planes = planes if planes is not None else [{"kind": "ground", "height": 1.5, "surface": "concrete"}]
        self.antenna, self.spacing, self.bandwidth = antenna_of(antenna, "turnstile", pattern, shielding), float(spacing), float(bandwidth)
        for p in self.planes:
            if p.get("kind") not in ("ground", "wall"):
                raise ValueError(f"multipath: kind {p.get('kind')!r} of a plane; 'ground' or 'wall'")
            if ("height" if p["kind"] == "ground" else "distance") not in p:
                raise ValueError(f"multipath: a {p['kind']} needs {'height' if p['kind'] == 'ground' else 'distance'}")
            permittivity(p.get("surface", "concrete"), 1.5e9)                                    # explains mistakes at once

    def reflections(self, enu: np.ndarray, wavelength: np.ndarray, frame: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Detour [m] and complex amplitude relative to the direct wave, (n, planes), for the directions ``enu`` (n, 3)."""
        detour, amplitude = np.zeros((len(enu), len(self.planes))), np.zeros((len(enu), len(self.planes)), dtype=complex)
        for i, p in enumerate(self.planes):
            if p["kind"] == "ground":
                normal, distance = np.array([0.0, 0.0, 1.0]), p["height"]
            else:
                a = np.radians(float(p.get("azimuth", 0.0)))
                normal, distance = -np.array([np.sin(a), np.cos(a), 0.0]), p["distance"]
            s = enu @ normal
            seen = np.flatnonzero(s > 1e-3)                                 # the satellite is on the side of the antenna
            if not seen.size:
                continue
            surface = p.get("surface", "concrete")
            wave = reflect(enu[seen], [(normal, surface)], wavelength[seen], self.antenna, None if frame is None else frame[seen])
            rough = np.exp(-0.5 * (4.0 * np.pi * float(p.get("roughness", 0.0)) * s[seen] / wavelength[seen]) ** 2)
            detour[seen, i], amplitude[seen, i] = 2.0 * distance * s[seen], rough * wave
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
                frame = None if links.antenna_frame is None else links.antenna_frame[ok]
                detour, amplitude = self.reflections(links.enu[ok], wavelength, frame)
                code[ok, i], phase[ok, i], cn0[ok, i] = combine(detour, amplitude, wavelength, modulation(letter, signal), self.spacing, self.bandwidth)
        return Contribution(code=code, phase=phase, cn0=cn0)


@register("multipath-random")
class RandomMultipath(Effect):
    """Multipath as a random process that is larger at low elevations.

    Standard deviation ``floor + size exp(-E / decay)`` with the elevation E, ``size`` and ``floor`` [m] for the code (``code``, ``code_floor``) and
    the phase (``phase``, ``phase_floor``), ``decay`` and ``phase_decay`` [deg].  ``time`` [s]: correlation time.  The defaults describe stations of
    permanent networks.  ``signals``: tables for single signals, ``{G1C = {elevation = [...], code = [...], phase = [...], time = 60}}``, elevation [deg] and
    standard deviations [m]; what is missing follows from the other options.
    """

    stage = "environment"
    deterministic = False

    def __init__(self, code: float = 0.25, code_floor: float = 0.05, decay: float = 25.0, phase: float = 0.003, phase_floor: float = 0.0005, phase_decay: float = 15.0,
                 time: float = 75.0, signals: dict | None = None):
        self.code, self.code_floor, self.decay = float(code), float(code_floor), float(decay)
        self.phase, self.phase_floor, self.phase_decay, self.time = float(phase), float(phase_floor), float(phase_decay), float(time)
        self.signals = {}
        for name, v in (signals or {}).items():
            wrong = set(v) - {"elevation", "code", "phase", "time"}
            if wrong or "elevation" not in v:
                raise ValueError(f"multipath-random: {name} needs 'elevation' and may have 'code', 'phase' and 'time'" + (f", not {wrong.pop()!r}" if wrong else ""))
            table = {k: np.asarray(x, dtype=float) if k != "time" else float(x) for k, x in v.items()}
            if any(table[k].shape != table["elevation"].shape for k in ("code", "phase") if k in table) or np.any(np.diff(table["elevation"]) <= 0):
                raise ValueError(f"multipath-random: the lists of {name} need the same length and ascending elevations")
            self.signals[name] = table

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
                own = of_signal(self.signals, sat[0] + signal)
                time = own.get("time", self.time)
                a, b = (np.interp(e[rows], own["elevation"], own[name]) if name in own else size[rows] for name, size in (("code", code_size), ("phase", phase_size)))
                code[rows, i] = a * correlated_noise(rng, t, 1.0, time)[k]
                phase[rows, i] = b * correlated_noise(rng, t, 1.0, time)[k]
        return Contribution(code=code, phase=phase)
