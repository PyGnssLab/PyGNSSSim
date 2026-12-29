"""Statistical channel of a vehicle or a pedestrian between buildings and trees.

In place of a scene with known buildings, the channel of a kind of surroundings is drawn at random after ITU-R P.681, section 6.2:

states
    Along the way the signal of a satellite changes between a good state (line of sight or little shadow) and a bad one.  Their lengths follow lognormal
    distributions; between them is a transition of the length ``f1 |M1 - M2| + f2``.
direct signal
    In every state its amplitude in dB follows a normal distribution with the mean ``M_A``, drawn for each event, and the standard deviation
    ``g1 M_A + g2``; it is correlated over some metres of the way.
diffuse waves
    Their mean power is ``h1 M_A + h2`` dB.  They come from all horizontal directions, which gives the Doppler spectrum of Jakes.  Here they are a sum of
    waves with random directions and phases.

All parameters were measured at 2.2 GHz and are recommended for 1.5 to 3 GHz; the lower band of GNSS (1.2 GHz) is outside of this range and uses them as an
approximation.  Shadow and states are the same for all signals of a satellite, and independent between satellites; the phases of the diffuse waves are
independent between frequencies.  The channel is frozen while the receiver stands still.

The recommendation is a narrow-band model without delays.  With ``delay`` the diffuse waves get exponentially distributed detours, from which errors of the code
follow; it has no default value, because the recommendation gives none for this model.

References
----------
* ITU-R P.681 (2019): model and parameters, annex 1, 6.2, annex 2, 2
* Loo (1985): distribution of the amplitude
* Prieto-Cerdeira et al. (2010): origin of the model with two states

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from .multipath import combine

ENVIRONMENTS = ("urban", "suburban", "village", "wooded", "residential")


@lru_cache(maxsize=1)
def parameters() -> dict[str, dict[int, tuple[dict, dict, float, float]]]:
    """Environment -> elevation [deg] -> parameters of the good and of the bad state, f1, f2."""
    out: dict = {}
    names = ("mu", "sigma", "shortest", "mean", "spread", "h1", "h2", "g1", "g2", "length")
    for line in resources.files("pygnsssim.environment").joinpath("p681.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        name, elevation, *numbers = line.split()
        v = [float(x) for x in numbers]
        out.setdefault(name, {})[int(elevation)] = dict(zip(names, v[:10], strict=True)), dict(zip(names, v[10:20], strict=True)), v[20], v[21]
    return out


def _truncated(rng: np.random.Generator, mean: float, spread: float, limit: float) -> float:
    """A normally distributed number within ``limit`` standard deviations."""
    while True:
        z = rng.normal()
        if abs(z) <= limit:
            return mean + spread * z


#: range of M_A in standard deviations: 1.645 for good states, probabilities 0.1 to 0.9 for bad ones
LIMITS = (1.645, 1.2815515655446004)


def states(rng: np.random.Generator, environment: str, way: np.ndarray, elevation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parameters of the channel at the points ``way`` [m] (ascending) with the ``elevation`` [deg].

    Returns mean and standard deviation of the direct signal [dB], power of the diffuse waves [dB], correlation length [m], and whether the state is bad.
    """
    table = parameters()[environment]
    angles = np.array(sorted(table))

    def event(s: float, bad: int):
        now = table[int(angles[np.argmin(np.abs(angles - np.interp(s, way, elevation)))])]
        p = now[bad]
        while True:
            size = float(np.exp(p["mu"] + p["sigma"] * rng.normal()))
            if size >= p["shortest"]:
                break
        mean = _truncated(rng, p["mean"], p["spread"], LIMITS[bad])
        return size, (mean, max(p["g1"] * mean + p["g2"], 0.0), p["h1"] * mean + p["h2"], p["length"]), now[2], now[3]

    # the first state is drawn with its share of the way
    begin = table[int(angles[np.argmin(np.abs(angles - elevation[0]))])]
    good, bad = (_mean_length(p) for p in begin[:2])
    kind = int(rng.random() < bad / (good + bad))
    at, knots, values, kinds = float(way[0]), [], [], []
    size, now, _, _ = event(at, kind)
    at -= rng.random() * size
    while True:
        knots += [at, at + size]
        values += [now, now]
        kinds.append((at, at + size, kind))
        at += size
        if at > way[-1]:
            break
        kind = 1 - kind
        size, following, f1, f2 = event(min(at, float(way[-1])), kind)
        at += max(f1 * abs(now[0] - following[0]) + f2, 0.0)
        now = following
    v = np.array(values)
    columns = [np.interp(way, knots, v[:, i]) for i in range(4)]
    middle = np.array([0.5 * (a[1] + b[0]) for a, b in zip(kinds[:-1], kinds[1:], strict=True)])
    which = np.searchsorted(middle, way)
    return (*columns, np.array([k[2] for k in kinds])[which] == 1)


def _mean_length(p: dict) -> float:
    """Mean of a lognormal distribution above its shortest length: equation (17a)."""
    from math import erf

    a = (np.log(p["shortest"]) - p["mu"]) / (p["sigma"] * np.sqrt(2.0))
    return float(np.exp(p["mu"] + 0.5 * p["sigma"] ** 2) * (1.0 - erf(a - p["sigma"] / np.sqrt(2.0))) / (1.0 - erf(a)))


def _correlated(rng: np.random.Generator, way: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Gaussian process with the variance one along the way, with a correlation ``length`` that may change."""
    w, out = rng.normal(size=way.size), np.empty(way.size)
    keep = np.exp(-np.diff(way) / np.maximum(length[1:], 1e-6))
    out[0] = w[0]
    for k in range(1, way.size):
        out[k] = keep[k - 1] * out[k - 1] + np.sqrt(1.0 - keep[k - 1] ** 2) * w[k]
    return out


@register("land-mobile")
class LandMobile(Effect):
    """Random blockage and fading of the signals along the way of a vehicle (ITU-R P.681).

    ``environment``: ``"urban"``, ``"suburban"``, ``"village"``, ``"wooded"`` or ``"residential"``; ``delay`` [m]: mean detour of the diffuse waves for errors
    of the code; ``waves``: number of diffuse waves; ``average`` [s]: time over which the receiver averages the strength; ``least`` [dB]: signals weakened
    below it are lost; ``spacing``, ``bandwidth``: as for the effect ``multipath``.
    """

    stage = "environment"

    def __init__(self, environment: str = "urban", delay: float = 0.0, waves: int = 16, average: float = 1.0, least: float = -30.0, spacing: float = 5e-8,
                 bandwidth: float = 4e7):
        if environment not in ENVIRONMENTS:
            raise ValueError(f"land-mobile: unknown environment {environment!r}; available: {', '.join(ENVIRONMENTS)}")
        self.environment, self.delay, self.waves, self.average = environment, float(delay), int(waves), float(average)
        self.least, self.spacing, self.bandwidth = float(least), float(spacing), float(bandwidth)

    def __call__(self, links, random) -> Contribution:
        n, m = links.shape
        speed = np.linalg.norm(links.receiver_velocity, axis=1)
        if links.shift == 0.0:
            t = links.seconds
            self._way = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
            self._channel = np.zeros((n, 2))
            hidden = np.zeros(n, dtype=bool)
            for j, sat in enumerate(links.satellites):
                rows = links.rows_of_satellite(j)
                if rows.size:
                    way = self._way[links.epoch_index[rows]]
                    mean, spread, power, length, bad = states(random(sat, "states"), self.environment, way, np.degrees(links.elevation[rows]))
                    self._channel[rows, 0] = mean + spread * _correlated(random(sat, "shadow"), way, length)
                    self._channel[rows, 1] = power
                    hidden[rows] = bad
            links.notes["nlos"] = hidden | links.notes.get("nlos", False)
        way = (self._way + speed * links.shift)[links.epoch_index]
        length = np.maximum(speed * self.average, 1e-9)[links.epoch_index]
        direct = 10.0 ** (self._channel[:, 0] / 20.0)
        size = 10.0 ** (self._channel[:, 1] / 20.0) / np.sqrt(self.waves)
        # direction of the direct signal against that of the movement
        towards = np.sum(links.direction * links.receiver_velocity[links.epoch_index], axis=1) / np.maximum(speed[links.epoch_index], 1e-6)
        code, phase, cn0 = (np.zeros((n, m)) for _ in range(3))
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            rng = random(sat, "waves")
            cosine = np.cos(2.0 * np.pi * (np.arange(self.waves) + rng.random(self.waves)) / self.waves)
            detour = rng.exponential(1.0, self.waves) * self.delay
            for i, signal in enumerate(links.signals[sat[0]]):
                f = links.frequency[rows, i]
                if not np.isfinite(f).any():
                    continue
                wavelength = C / f[np.isfinite(f)][0]
                start = random(sat, "phase", f"{f[np.isfinite(f)][0]:.0f}").uniform(0.0, 2.0 * np.pi, self.waves)
                turns = (cosine - towards[rows, None]) / wavelength                                                # cycles per metre against the direct wave
                wave = (size[rows] / direct[rows])[:, None] * np.exp(1j * (2.0 * np.pi * turns * way[rows, None] + start))
                # with the phases taken as given, ``combine`` must not turn them again
                turned = wave * np.exp(2j * np.pi * detour / wavelength)
                code[rows, i], phase[rows, i], _ = combine(np.broadcast_to(detour, wave.shape), turned, np.full(rows.size, wavelength),
                                                           modulation(sat[0], signal), self.spacing, self.bandwidth)
                cn0[rows, i] = 20.0 * np.log10(direct[rows]) + 10.0 * np.log10(np.maximum(_mean_power(wave, turns, length[rows]), 1e-9))
        if links.shift != 0.0:
            return Contribution(code=code, phase=phase)
        return Contribution(code=code, phase=phase, cn0=cn0, lost=cn0 < self.least)


def _mean_power(wave: np.ndarray, turns: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Mean of |1 + sum of waves|^2 over the ``length`` [m] of the way around each point; ``turns``: cycles per metre of every wave."""
    waves = np.column_stack([np.ones(len(wave)), wave])
    rate = np.column_stack([np.zeros(len(wave)), turns])
    difference = (rate[:, :, None] - rate[:, None, :]) * length[:, None, None]
    return np.real(np.sum(waves[:, :, None] * np.conj(waves[:, None, :]) * np.sinc(difference), axis=(1, 2)))
