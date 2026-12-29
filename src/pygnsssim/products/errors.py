"""Errors of orbits, clocks and biases: the difference between the truth and what a product says.

Orbit errors have a radial, an along-track and a cross-track part, clock errors one value.  All are first-order Gauss-Markov processes,
independent for every satellite, computed at nodes and interpolated smoothly (orbits) or linearly (clocks) in between.  The profiles have the
accuracies that the IGS states for its products; how fast the errors change is a choice (hours for orbits, one hour for clocks).

The IGS states RMS and standard deviation of the clocks: the RMS contains an offset of each satellite, the standard deviation is what remains
without it.  An offset of the clock cannot be told from a code bias of the satellite.

References
----------
* Griffiths and Choi (2012): accuracy of the IGS products
* Gelb (1974): Gauss-Markov processes

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..motion.trajectory import CubicSpline
from ..randomness import RandomStreams, correlated_noise


@dataclass(frozen=True)
class Accuracy:
    """Size of the errors: orbit per coordinate [m], clock offset and variation [s], biases of code and phase [m]."""

    orbit: float = 0.0
    clock_offset: float = 0.0
    clock_variation: float = 0.0
    #: time in which the errors change [s]
    orbit_time: float = 6 * 3600.0
    clock_time: float = 3600.0
    code_bias: float = 0.0
    phase_bias: float = 0.0


def _igs(orbit_cm: float, rms_ps: float, sdev_ps: float) -> Accuracy:
    return Accuracy(orbit_cm / 100, np.sqrt(rms_ps**2 - sdev_ps**2) * 1e-12, sdev_ps * 1e-12)


#: accuracy by the name of the product line (GPS)
PROFILES = {
    "exact": Accuracy(),
    "final": _igs(2.5, 75, 20),
    "rapid": _igs(2.5, 75, 25),
    "ultra-observed": _igs(3, 150, 50),
    "ultra-predicted": _igs(5, 3000, 1500),
}


class ProductOrbits:
    """Orbits and clocks of the truth with errors; same interface as the truth.

    Parameters
    ----------
    truth : orbit source
    accuracy : name of :data:`PROFILES`, or :class:`Accuracy`
    epochs : time span of the scenario
    """

    name = "precise"
    reference_point = "COM"

    def __init__(self, truth, accuracy, epochs: np.ndarray, streams: RandomStreams):
        if isinstance(accuracy, str):
            if accuracy not in PROFILES:
                raise ValueError(f"unknown accuracy {accuracy!r} of the products; available: {', '.join(PROFILES)}")
            accuracy = PROFILES[accuracy]
        elif isinstance(accuracy, dict):
            accuracy = Accuracy(**accuracy)
        self.truth, self.accuracy = truth, accuracy
        self.reference_point = getattr(truth, "reference_point", "COM")
        self._streams = streams
        margin = np.timedelta64(7200, "s")
        self._start = np.datetime64(epochs[0] - margin, "ns")
        span = float((epochs[-1] + margin - self._start).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        self._nodes = np.arange(0.0, span + 900.0, 900.0)
        self._clock_nodes = np.arange(0.0, span + 30.0, 30.0)
        self._cache: dict[str, tuple] = {}

    @property
    def satellites(self) -> list[str]:
        from ..space.orbits import satellites_of

        return satellites_of(self.truth)

    def has(self, sat: str) -> bool:
        return self.truth.has(sat)

    def _errors(self, sat: str):
        if sat not in self._cache:
            a = self.accuracy
            rac = np.column_stack([correlated_noise(self._streams("orbit", sat, part), self._nodes, a.orbit, a.orbit_time)
                                   for part in ("radial", "along", "cross")])
            rng = self._streams("clock", sat)
            clock = a.clock_offset * rng.normal() + correlated_noise(rng, self._clock_nodes, a.clock_variation, a.clock_time)
            self._cache[sat] = CubicSpline(self._nodes, rac), clock
        return self._cache[sat]

    def error(self, sat: str, t0, dt: float = 0.0) -> tuple[np.ndarray, float]:
        """Radial, along-track and cross-track error [m] and clock error [s]."""
        s = float((np.datetime64(t0, "ns") - self._start).astype(np.int64)) / 1e9 + dt
        spline, clock = self._errors(sat)
        return spline(s)[0][0], float(np.interp(s, self._clock_nodes, clock))

    def state(self, sats, t0, dt=0.0, velocity: bool = False):
        pos, clk, vel = self.truth.state(sats, t0, dt, velocity=True)
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (len(sats),))
        if self.accuracy.orbit or self.accuracy.clock_offset or self.accuracy.clock_variation:
            omega = np.array([0.0, 0.0, 7.2921151467e-5])
            radial = pos / np.linalg.norm(pos, axis=1)[:, None]
            cross = np.cross(pos, vel + np.cross(omega, pos))                                       # normal of the orbital plane
            cross /= np.linalg.norm(cross, axis=1)[:, None]
            along = np.cross(cross, radial)
            pos, clk = pos.copy(), clk.copy()
            for i, sat in enumerate(sats):
                rac, dc = self.error(str(sat), t0, float(dt[i]))
                pos[i] += rac[0] * radial[i] + rac[1] * along[i] + rac[2] * cross[i]
                clk[i] += dc
        return (pos, clk, vel) if velocity else (pos, clk)


def biased(bias, accuracy: Accuracy, streams: RandomStreams):
    """A copy of the biases with errors."""
    from pygnsslab.io.bias import BiasData

    out = BiasData()
    out.agency = "SIM"
    ns = 0.299792458
    for (sat, code), entries in bias.osb.items():
        sigma = accuracy.code_bias if code[0] == "C" else accuracy.phase_bias
        error = sigma / ns * streams("bias", sat, code).normal() if sigma else 0.0
        out.osb[sat, code] = [(a, b, v + error if unit == "ns" else v, unit) for a, b, v, unit in entries]
    return out
