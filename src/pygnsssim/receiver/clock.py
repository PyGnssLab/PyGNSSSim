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

    ``steering``: what the receiver does against the growing offset.  ``"millisecond"``: a jump of one millisecond whenever the offset exceeds half of
    it, as many geodetic receivers do; code and phase jump together.  ``"continuous"``: the frequency is controlled, and the offset returns to zero
    with the time constant ``steering_time`` [s].
    """

    oscillator: str | Oscillator | None = "tcxo"
    offset: float = 0.0
    drift: float = 0.0
    aging: float = 0.0
    table: list | None = None
    steering: str = "none"
    steering_time: float = 100.0

    def __post_init__(self):
        if self.steering not in ("none", "millisecond", "continuous"):
            raise ValueError(f"unknown steering {self.steering!r} of the clock; 'none', 'millisecond' or 'continuous'")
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
        if self.oscillator is not None and t.size > 1:
            nx, ny = two_state_noise(t, self.oscillator, rng)
            x, y = x + nx, y + ny
        return self._steered(t, x, y)

    def _steered(self, t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.steering == "millisecond":
            jump = 0.0
            out = np.empty_like(x)
            for k in range(x.size):
                while abs(x[k] - jump) > 0.5e-3:
                    jump += np.copysign(1e-3, x[k] - jump)
                out[k] = x[k] - jump
            return out, y
        if self.steering == "continuous" and t.size > 1:
            keep = np.exp(-np.diff(t) / self.steering_time)
            gain = np.where(np.diff(t) > 0, (1.0 - keep) * self.steering_time / np.maximum(np.diff(t), 1e-9), 1.0)
            out = np.empty_like(x)
            out[0] = 0.0
            for k in range(1, x.size):
                out[k] = keep[k - 1] * out[k - 1] + gain[k - 1] * (x[k] - x[k - 1])                  # x' = y_free - x / T, exact for a constant y_free
            return out, y - out / self.steering_time
        return x, y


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
