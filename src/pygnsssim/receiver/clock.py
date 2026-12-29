"""The clock of the receiver.

The offset x from GPS time and the fractional frequency offset y follow the two-state model: y is driven by white noise
(random walk of the frequency), x by y and by white noise (white frequency noise).  Over a step dt

    x(t + dt) = x + y dt + w1,    y(t + dt) = y + w2,

with the covariance ``[[q1 dt + q2 dt^3 / 3, q2 dt^2 / 2], [q2 dt^2 / 2, q2 dt]]`` of (w1, w2).  This form is exact, the
statistics do not depend on the interval.  The diffusion coefficients follow from the noise levels of the oscillator,
q1 = h0 / 2 and q2 = 2 pi^2 h-2, and the Allan variance is q1 / tau + q2 tau / 3.

References
----------
* Zucca and Tavella (2005): the model, its exact solution and the Allan variance
* Carpenter and D'Souza (2025), section 6.3.1: the same model in navigation filters
* Wang et al. (2020): levels of quartz oscillators, those of the low-quality one after a textbook (Brown and Hwang, 1997)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Oscillator:
    """Noise levels of an oscillator."""

    #: white frequency noise h0 [s]
    h0: float
    #: random walk of the frequency h-2 [1/s]
    h2: float
    #: where the numbers come from
    source: str = ""

    @property
    def diffusion(self) -> tuple[float, float]:
        """q1 [s] and q2 [1/s]."""
        return 0.5 * self.h0, 2.0 * np.pi**2 * self.h2

    def allan_deviation(self, tau) -> np.ndarray:
        """Allan deviation at the averaging times ``tau`` [s]."""
        q1, q2 = self.diffusion
        tau = np.asarray(tau, dtype=float)
        return np.sqrt(q1 / tau + q2 * tau / 3.0)


OSCILLATORS = {
    "tcxo-low": Oscillator(2e-19, 2e-20, "low-quality TCXO, Brown and Hwang (1997) as quoted by Wang et al. (2020)"),
    "tcxo": Oscillator(2e-20, 2e-22, "better TCXO, Wang et al. (2020)"),
}


@dataclass
class ReceiverClock:
    """Offset of the receiver clock as a function of time.

    ``oscillator``: a name of :data:`OSCILLATORS`, an :class:`Oscillator`, or ``None`` for no noise.  ``offset`` [s], ``drift``
    [s/s] and ``aging`` [1/s] are the deterministic part.  ``table``: known offsets, rows [seconds, offset in s], linear in between, instead of
    a simulated clock.
    """

    oscillator: str | Oscillator | None = "tcxo"
    offset: float = 0.0
    drift: float = 0.0
    aging: float = 0.0
    table: list | None = None

    def __post_init__(self):
        if isinstance(self.oscillator, str):
            if self.oscillator in ("none", "perfect"):
                self.oscillator = None
            elif self.oscillator not in OSCILLATORS:
                raise ValueError(f"unknown oscillator {self.oscillator!r}; available: none, {', '.join(OSCILLATORS)}")
            else:
                self.oscillator = OSCILLATORS[self.oscillator]
        elif isinstance(self.oscillator, dict):
            self.oscillator = Oscillator(**self.oscillator)

    def simulate(self, seconds: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Offsets [s] and fractional frequency offsets at the times ``seconds`` (ascending)."""
        t = np.asarray(seconds, dtype=float)
        if self.table is not None:
            node, value = np.asarray(self.table, dtype=float).T
            rate = np.diff(value) / np.diff(node)
            return np.interp(t, node, value), rate[np.clip(np.searchsorted(node, t, side="right") - 1, 0, rate.size - 1)]
        x = self.offset + self.drift * t + 0.5 * self.aging * t**2
        y = self.drift + self.aging * t
        if self.oscillator is None or t.size < 2:
            return x, y
        nx, ny = two_state_noise(t, self.oscillator, rng)
        return x + nx, y + ny


def two_state_noise(t: np.ndarray, oscillator: Oscillator, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Random part of offset and frequency, zero at the first epoch."""
    q1, q2 = oscillator.diffusion
    dt = np.diff(t)
    w = rng.normal(size=(2, dt.size))
    # Cholesky factor of the covariance of a step
    step_y = np.sqrt(q2 * dt) * w[0]
    step_x = 0.5 * dt * step_y + np.sqrt(q1 * dt + q2 * dt**3 / 12.0) * w[1]
    y = np.concatenate([[0.0], np.cumsum(step_y)])
    x = np.concatenate([[0.0], np.cumsum(step_x + y[:-1] * dt)])
    return x, y
