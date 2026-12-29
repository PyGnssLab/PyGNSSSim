"""Scintillation: rapid fading and phase changes by small irregularities of the ionosphere.

The received signal is multiplied by a complex process ``z(t) = z0 + xi(t)``, the model of Humphreys et al. for the equatorial ionosphere: the
amplitude follows the distribution of Rice, and xi is complex white noise after a Butterworth filter of second order.  Two numbers describe it:

* ``s4``: standard deviation of the intensity divided by its mean.  It fixes the ratio K between the constant and the random part,
  ``S4^2 = (1 + 2 K) / (1 + K)^2``;
* ``tau0`` [s]: time after which the correlation of xi has fallen to 1/e.

S4 decreases with the frequency, ``f^(-1.5)`` for weak scintillation.  Deep fades come with half a turn of the phase in a short time; there the
tracking loop slips.  Following Humphreys et al. (2010) the mean time between slips is taken as T / P, with the probability P that a differential
detector with the integration time T makes an error on this channel.

References
----------
* Humphreys et al. (2009): the model of the signal
* Humphreys et al. (2010): slips of the phase tracking under scintillation

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register

#: solution of exp(-b) (cos b + sin b) = 1 / e: the correlation of the filter falls to 1/e at tau0
_BETA = 1.2396464


def rice_factor(s4) -> np.ndarray:
    """Ratio K of the constant to the random power for an index ``s4`` between 0 and 1."""
    root = np.sqrt(np.maximum(1.0 - np.asarray(s4, dtype=float) ** 2, 0.0))
    return root / np.maximum(1.0 - root, 1e-12)


def correlation(tau, tau0: float) -> np.ndarray:
    """Correlation of the random part after the time ``tau``."""
    x = _BETA * np.abs(np.asarray(tau, dtype=float)) / tau0
    return np.exp(-x) * (np.cos(x) + np.sin(x))


def fading(seconds: np.ndarray, s4: float, tau0: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The complex factor z(t) with the mean power one at the times ``seconds`` (ascending), and its derivative.

    The filter is a second-order system with the state (xi, xi'); its exact transition over any interval is used, so the statistics do not depend on
    the sampling.
    """
    t = np.asarray(seconds, dtype=float)
    k = rice_factor(s4)
    constant, power = np.sqrt(k / (1.0 + k)), 1.0 / (1.0 + k)
    b = _BETA / tau0                                                      # xi'' + 2 b xi' + 2 b^2 xi = white noise: Butterworth, poles at -b +- i b
    stationary = np.diag([0.5 * power, 0.5 * power * 2.0 * b**2])         # covariance of (xi, xi') for the real and the imaginary part
    out = np.empty((t.size, 2, 2))
    w = rng.normal(size=(t.size, 2, 2))
    last_step, transition, noise = None, None, None
    state = np.sqrt(stationary) @ w[0]
    for i in range(t.size):
        if i:
            dt = t[i] - t[i - 1]
            if dt != last_step:
                x, e = b * dt, np.exp(-b * dt)
                transition = e * np.array([[np.cos(x) + np.sin(x), np.sin(x) / b], [-2.0 * b * np.sin(x), np.cos(x) - np.sin(x)]])
                rest = stationary - transition @ stationary @ transition.T
                values, vectors = np.linalg.eigh(0.5 * (rest + rest.T))
                noise = vectors * np.sqrt(np.maximum(values, 0.0))
                last_step = dt
            state = transition @ state + noise @ w[i]
        out[i] = state
    return constant + out[:, 0, 0] + 1j * out[:, 0, 1], out[:, 1, 0] + 1j * out[:, 1, 1]


def detection_error(cn0, s4, tau0: float, interval: float = 0.01) -> np.ndarray:
    """Probability that differential detection with the integration time ``interval`` [s] decides wrongly.

    For a channel with the distribution of Rice, a mean signal-to-noise ratio g = C/N0 T and the correlation r of the random part after T:
    ``(1 + K + g (1 - r)) / (2 (1 + K + g)) exp(-K g / (1 + K + g))``.
    """
    k, g = rice_factor(s4), 10.0 ** (np.asarray(cn0, dtype=float) / 10.0) * interval
    r = correlation(interval, tau0)
    return 0.5 * (1.0 + k + g * (1.0 - r)) / (1.0 + k + g) * np.exp(-k * g / (1.0 + k + g))


@register("scintillation")
class Scintillation(Effect):
    """Fading, phase scintillation and cycle slips, for all satellites or those that ``satellites`` names.

    ``s4``: index on L1; ``tau0`` [s]; ``start``, ``end`` [s] of the disturbance (default: always); ``exponent``: change of S4 with the frequency;
    ``correlated``: the same pattern on all frequencies (otherwise independent ones); ``slips``: simulate cycle slips.
    """

    stage = "receiver"                                                                          # the strength of the signals must be known
    deterministic = False

    def __init__(self, s4: float = 0.5, tau0: float = 0.5, satellites: list | None = None, start: float = 0.0, end: float = float("inf"),
                 exponent: float = 1.5, correlated: bool = True, slips: bool = True):
        if not 0.0 <= s4 <= 1.0 or tau0 <= 0:
            raise ValueError("scintillation: s4 must be between 0 and 1 and tau0 positive")
        self.s4, self.tau0, self.satellites = float(s4), float(tau0), satellites
        self.start, self.end, self.exponent = float(start), float(end), float(exponent)
        self.correlated, self.slips = bool(correlated), bool(slips)

    def __call__(self, links, random) -> Contribution:
        phase, rate, cn0, slip = (np.zeros(links.shape) for _ in range(4))
        t = links.seconds
        active = (t >= self.start) & (t <= self.end)
        step = float(np.median(np.diff(t))) if t.size > 1 else 1.0
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            rows = rows[active[links.epoch_index[rows]]]
            if not rows.size or (self.satellites is not None and sat not in self.satellites):
                continue
            k = links.epoch_index[rows]
            for i, signal in enumerate(links.signals[sat[0]]):
                f = links.frequency[rows[0], i]
                s4 = min(self.s4 * (1575.42e6 / f) ** self.exponent, 1.0)
                if s4 <= 0.0 or not np.isfinite(f):
                    continue
                z, dz = fading(t, s4, self.tau0, random(sat, "all" if self.correlated else signal))
                angle = np.unwrap(np.angle(z))
                wavelength = C / f
                phase[rows, i] = angle[k] * wavelength / (2.0 * np.pi)
                rate[rows, i] = np.imag(dz[k] * np.conj(z[k])) / np.abs(z[k]) ** 2 * wavelength / (2.0 * np.pi)
                cn0[rows, i] = 20.0 * np.log10(np.maximum(np.abs(z[k]), 1e-6))
                if self.slips:
                    mean = links.cn0[rows, i] if links.cn0 is not None and links.cn0.any() else np.full(rows.size, 45.0)
                    error = detection_error(mean, s4, self.tau0)
                    rng = random(sat, signal, "slips")
                    happens, sign = rng.uniform(size=(2, t.size))
                    probability = 1.0 - np.exp(-step / 0.01 * error)
                    slip[rows, i] = np.where(happens[k] < probability, np.where(sign[k] < 0.5, -1.0, 1.0), 0.0)
        return Contribution(phase=phase, rate=rate, cn0=cn0, slip=slip)
