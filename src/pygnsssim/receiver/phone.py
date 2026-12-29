"""Observations of a telephone.

A telephone has an antenna for all directions, which receives reflections nearly as well as the direct signals.  The error of its code depends on the strength of
the signal, not on the elevation, and changes within some seconds; its phase is interrupted often.  The sizes are medians over the telephones that give phases (three
on L1, two on L5) under the open sky, measured with ``validation/smartphones.py``:

* code: a smooth random process with the covariance ``(1 + x) exp(-x)``, x = |dt| / 4.35 s, plus white noise that explains the change from second to second;
* phase and range rate: white noise;
* phase missing in some percent of the time, and slips which the telephone reports, some hundred per hour.

Many telephones save energy: they switch the receiver off for most of every second.  The phase then has a new ambiguity at every epoch (``duty_cycle``).

References
----------
* Grenier et al. (2023): the data

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register
from ..randomness import smooth_noise

#: strength [dB-Hz]; for the upper and the lower band: code [m], change of the code in one second / sqrt(2) [m], range rate [m/s], phase [m]
STRENGTH = (18.0, 22.0, 26.0, 30.0, 34.0, 38.0, 42.0, 46.0)
UPPER = ((33.0, 23.0, 19.0, 10.6, 6.4, 3.9, 2.3, 2.0), (1.3, 1.2, 1.3, 1.3, 1.0, 0.73, 0.59, 0.55),
         (0.93, 0.36, 0.155, 0.062, 0.040, 0.035, 0.032, 0.025), (0.017, 0.0135, 0.0102, 0.0080, 0.0053, 0.0035, 0.0029, 0.0026))
LOWER = ((4.8, 2.9, 1.8, 1.65, 1.5, 1.5, 1.5, 1.5), (0.85, 0.50, 0.45, 0.44, 0.41, 0.42, 0.43, 0.43),
         (0.54, 0.36, 0.28, 0.26, 0.24, 0.23, 0.23, 0.23), (0.030, 0.025, 0.0116, 0.0067, 0.0041, 0.0030, 0.0030, 0.0030))


@register("phone-tracking")
class PhoneTracking(Effect):
    """Errors of a telephone by the strength of the signal.

    ``scale``: factor for the error of the code (1: open sky, more between houses); ``time`` [s] in which it changes; ``valid``: share of the time with a phase, and
    ``gap`` [s], mean length of the interruptions; ``slips`` per hour; all as [upper band, lower band]; ``duty_cycle``: no continuous phase.
    """

    stage = "receiver"
    deterministic = False

    def __init__(self, scale: float = 1.0, time: float = 4.35, valid: tuple = (0.94, 0.87), gap: float = 5.0, slips: tuple = (156.0, 560.0), duty_cycle: bool = False):
        self.scale, self.time, self.gap, self.duty_cycle = float(scale), float(time), float(gap), bool(duty_cycle)
        self.valid, self.slips = tuple(float(v) for v in np.broadcast_to(valid, 2)), tuple(float(v) for v in np.broadcast_to(slips, 2))
        if not all(0.0 <= v <= 1.0 for v in self.valid):
            raise ValueError("phone-tracking: valid is a share between 0 and 1")

    def __call__(self, links, random) -> Contribution:
        code, phase, rate, slip = (np.zeros(links.shape) for _ in range(4))
        silent = np.zeros(links.shape, dtype=bool)
        t = links.seconds
        step = float(np.median(np.diff(t))) if t.size > 1 else 1.0
        near = 1.0 - (1.0 + 1.0 / self.time) * np.exp(-1.0 / self.time)                                  # one minus the correlation after one second
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            k, names = links.epoch_index[rows], links.signals[sat[0]]
            rng = random(sat)
            slow = smooth_noise(rng, t, self.time, len(names))
            white = rng.normal(size=(3, t.size, len(names)))
            u = rng.uniform(size=(3, t.size, len(names)))
            for i in range(len(names)):
                f = links.frequency[rows[0], i]
                if not np.isfinite(f):
                    continue
                band = 0 if f > 1.4e9 else 1
                table = (UPPER, LOWER)[band]
                size, change, speed, fine = (np.interp(links.cn0[rows, i], STRENGTH, v) for v in table)
                rest = np.sqrt(np.maximum(change**2 - near * size**2, 0.0))
                code[rows, i] = self.scale * (size * slow[k, i] + rest * white[0, k, i])
                phase[rows, i], rate[rows, i] = fine * white[1, k, i], speed * white[2, k, i]
                silent[rows, i] = self._interruptions(u[:2, :, i], step, self.valid[band])[k]
                jump = u[2, k, i] < 1.0 - np.exp(-self.slips[band] * step / 3600.0)
                size = np.round(200.0 * white[1, k, i])
                slip[rows, i] = np.where(jump | self.duty_cycle, np.where(size == 0.0, 1.0, size), 0.0)
        return Contribution(code=code, phase=phase, rate=rate, slip=slip, phase_lost=silent)

    def _interruptions(self, u: np.ndarray, step: float, valid: float) -> np.ndarray:
        """A random sequence of epochs without phase: share 1 - valid, exponential lengths."""
        if valid >= 1.0:
            return np.zeros(u.shape[1], dtype=bool)
        if valid <= 0.0:
            return np.ones(u.shape[1], dtype=bool)
        begin = 1.0 - np.exp(-step * (1.0 - valid) / (valid * self.gap))
        end = 1.0 - np.exp(-step / self.gap)
        out = np.empty(u.shape[1], dtype=bool)
        now = u[1, 0] > valid
        for n in range(out.size):
            out[n] = now
            now = u[0, n] > end if now else u[0, n] < begin
        return out
