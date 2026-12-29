"""Noise of the tracking loops, loss of lock, cycle slips and gaps.

Noise
    Thermal noise disturbs the loops that follow code and carrier; how much depends on the signal strength and on the bandwidths of the loops::

        phase    lambda / (2 pi) sqrt(B_P / (C/N0) (1 + 1 / (2 T C/N0)))
        Doppler  lambda / (2 pi T) sqrt(4 B_F / (C/N0) (1 + 1 / (T C/N0)))
        code     see :mod:`pygnsssim.signals.modulation`

    with the bandwidth of the phase lock loop B_P, of the frequency lock loop B_F and the integration time T.  The output of a loop of the first order
    with the bandwidth B is correlated, exp(-4 B |t|); this matters if there is more than one observation per second.

    Real receivers follow every signal with other settings.  With ``calibrated`` the formulas are therefore corrected for every signal with a factor
    and a slope that were found on a zero baseline (two receivers at one antenna), see :data:`pygnsssim.signals.catalog.NOISE` and
    ``validation/zero_baseline.py``.

Motion
    A phase lock loop of the third order follows a constant acceleration without error, but lags behind if the acceleration changes: by ``J / w^3`` for
    the rate J of the acceleration along the line of sight and the natural frequency w = B_P / 0.7845 of the loop.

Loss of lock
    A signal below ``threshold`` is not tracked, and needs some time to be acquired again.  The loop also loses the phase if its lag and three standard
    deviations of the noise exceed 45 degrees; a lag below 15 degrees is always tolerated.

References
----------
* Kaplan and Hegarty (2017): noise of phase and frequency lock loops
* Betz and Kolodziejski (2009a, 2009b): noise of the code
* Eissfeller and Won (2017): receiver architecture and loops

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..randomness import correlated_noise
from ..signals.catalog import modulation, noise_correction


def phase_noise(cn0, wavelength, bandwidth: float, integration: float) -> np.ndarray:
    """Standard deviation of the carrier phase [m] for a carrier-to-noise density ``cn0`` [dB-Hz]."""
    power = 10.0 ** (np.asarray(cn0, dtype=float) / 10.0)
    return wavelength / (2.0 * np.pi) * np.sqrt(bandwidth / power * (1.0 + 1.0 / (2.0 * integration * power)))


def rate_noise(cn0, wavelength, bandwidth: float, integration: float) -> np.ndarray:
    """Standard deviation of the range rate from the Doppler [m/s]."""
    power = 10.0 ** (np.asarray(cn0, dtype=float) / 10.0)
    return wavelength / (2.0 * np.pi * integration) * np.sqrt(4.0 * bandwidth / power * (1.0 + 1.0 / (integration * power)))


@register("tracking-noise")
class TrackingNoise(Effect):
    """Noise of code, phase and Doppler from the signal strength and the settings of the loops; signals below the threshold are lost.

    ``pll``, ``fll``, ``dll``: bandwidths [Hz]; ``spacing`` [s] between early and late correlator; ``bandwidth`` [Hz] of the receiver; ``integration``
    [s]; ``calibrated``: correct the formulas with the measurements at real receivers; ``threshold`` [dB-Hz]; ``reacquisition`` [s]; ``common``: part
    (0 to 1) of the variance of the noise that all signals of a satellite share, as in receivers whose loops help each other; ``stress``: influence of
    the motion.
    """

    stage = "receiver"
    deterministic = False

    def __init__(self, pll: float = 15.0, fll: float = 1.0, dll: float = 0.25, spacing: float = 5e-8, bandwidth: float = 4e7, integration: float = 0.02,
                 calibrated: bool = True, threshold: float = 15.0, reacquisition: float = 5.0, common: float = 0.0,
                 stress: bool = True):
        self.pll, self.fll, self.dll = float(pll), float(fll), float(dll)
        self.spacing, self.bandwidth, self.integration = float(spacing), float(bandwidth), float(integration)
        self.calibrated, self.threshold, self.reacquisition = bool(calibrated), float(threshold), float(reacquisition)
        self.common, self.stress = float(common), bool(stress)
        if not 0.0 <= self.common <= 1.0:
            raise ValueError("tracking-noise: common must be between 0 and 1")

    def formula(self, system: str, signal: str, wavelength: float, cn0) -> tuple[np.ndarray, np.ndarray]:
        """Standard deviations of code and phase [m] after the formulas."""
        return (modulation(system, signal).code_noise(cn0, self.dll, self.spacing, self.integration, self.bandwidth),
                phase_noise(cn0, wavelength, self.pll, self.integration))

    def sigma(self, system: str, signal: str, wavelength: float, cn0) -> tuple[np.ndarray, np.ndarray]:
        """Standard deviations of code and phase [m] for a strength ``cn0`` [dB-Hz]."""
        cn0 = np.asarray(cn0, dtype=float)
        if not self.calibrated:
            return self.formula(system, signal, wavelength, cn0)
        code, phase = self.formula(system, signal, wavelength, 45.0)
        a, b, c, d = noise_correction(system, signal)
        x = (cn0 - 45.0) / 20.0
        return code * a * 10.0 ** (-b * x), phase * c * 10.0 ** (-d * x)

    def __call__(self, links, random) -> Contribution:
        code, phase, rate = (np.zeros(links.shape) for _ in range(3))
        cn0 = np.maximum(links.cn0, 5.0)
        lost = links.cn0 < self.threshold
        lag = np.zeros(len(links))
        if self.stress and links.jerk is not None:
            lag = np.sum(links.jerk[links.epoch_index] * links.direction, axis=1) / (self.pll / 0.7845) ** 3       # the range gets shorter: the phase is behind
        t = links.seconds
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            k = links.epoch_index[rows]
            loops = [1.0 / (4.0 * b) for b in (self.dll, self.pll, self.fll)]
            if self.common > 0.0:
                rng = random(sat, "common")
                shared = [correlated_noise(rng, t, 1.0, v) for v in loops]
            for i, signal in enumerate(links.signals[sat[0]]):
                f = links.frequency[rows[0], i]
                if not np.isfinite(f):
                    continue
                wavelength, s = C / f, cn0[rows, i]
                rng = random(sat, signal)
                # numbers for all epochs, so that they do not depend on when the satellite is visible
                w = [correlated_noise(rng, t, 1.0, v) for v in loops]
                if self.common > 0.0:
                    w = [np.sqrt(1.0 - self.common) * a + np.sqrt(self.common) * b for a, b in zip(w, shared, strict=True)]
                sigma = self.sigma(sat[0], signal, wavelength, s)
                code[rows, i], phase[rows, i] = w[0][k] * sigma[0], w[1][k] * sigma[1] + lag[rows]
                if lag.any():
                    lost[rows, i] |= np.abs(lag[rows]) > np.maximum(wavelength / 8.0 - 3.0 * sigma[1], wavelength / 24.0)
                rate[rows, i] = w[2][k] * rate_noise(s, wavelength, self.fll, self.integration)
                if lost[rows, i].any() and self.reacquisition > 0:
                    last = np.maximum.accumulate(np.where(lost[rows, i], t[k], -np.inf))
                    lost[rows, i] = t[k] - last < self.reacquisition
        return Contribution(code=code, phase=phase, rate=rate, lost=lost)


@register("cycle-slips")
class CycleSlips(Effect):
    """Cycle slips at given or random times.

    ``events``: rows [satellite, signal, seconds, cycles], signal ``"*"`` for all; ``rate``: random slips per satellite and hour; ``together``: share
    of the random slips that happen on all signals at once; ``half``: random slips of half cycles; ``flagged``: share of the slips that the receiver
    reports with the loss-of-lock indicator.
    """

    stage = "receiver"
    deterministic = False

    def __init__(self, events: list | None = None, rate: float = 0.0, together: float = 0.5, half: bool = False, flagged: float = 1.0):
        self.events, self.rate, self.together = list(events or []), float(rate), float(together)
        self.half, self.flagged = bool(half), float(flagged)

    def __call__(self, links, random) -> Contribution:
        slip = np.zeros(links.shape)
        flag = np.zeros(links.shape, dtype=bool)
        t = links.seconds
        step = float(np.median(np.diff(t))) if t.size > 1 else 0.0
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            names = links.signals[sat[0]]
            if self.rate > 0.0:
                rng = random(sat)
                u, everywhere, which, tell = rng.uniform(size=(4, t.size))
                size = rng.geometric(0.5, size=(t.size, len(names))) * rng.choice((-1, 1), size=(t.size, len(names))) * (0.5 if self.half else 1.0)
                hit = np.flatnonzero(u[links.epoch_index[rows]] < 1.0 - np.exp(-self.rate * step / 3600.0))
                for r in hit:
                    k = links.epoch_index[rows[r]]
                    columns = range(len(names)) if everywhere[k] < self.together else [int(which[k] * len(names))]
                    for i in columns:
                        slip[rows[r], i] += size[k, i]
                        flag[rows[r], i] |= tell[k] < self.flagged
        for sat, signal, seconds, cycles in self.events:
            if sat not in links.satellites:
                continue
            rows = links.rows_of_satellite(links.satellites.index(sat))
            later = rows[t[links.epoch_index[rows]] >= float(seconds) - 1e-6]
            for i, name in enumerate(links.signals[sat[0]]):
                if later.size and signal in ("*", name):
                    slip[later[0], i] += float(cycles)
                    flag[later[0], i] |= random("events", sat, name, seconds).uniform() < self.flagged
        return Contribution(slip=slip, flag=flag)


@register("data-gaps")
class DataGaps(Effect):
    """Interruptions.

    ``events``: rows [satellite or "*", start, end] in seconds; ``rate``: random gaps per satellite and hour with the mean ``length`` [s].
    """

    stage = "receiver"
    deterministic = False

    def __init__(self, events: list | None = None, rate: float = 0.0, length: float = 60.0):
        self.events, self.rate, self.length = list(events or []), float(rate), float(length)

    def __call__(self, links, random) -> Contribution:
        t = links.seconds
        time = t[links.epoch_index]
        lost = np.zeros(len(links), dtype=bool)
        for sat, a, b in self.events:
            lost |= (time >= float(a)) & (time <= float(b)) & ((links.names == sat) | (sat == "*"))
        if self.rate > 0.0:
            for j, sat in enumerate(links.satellites):
                rows, rng = links.rows_of_satellite(j), random(sat)
                for start, length in zip(rng.uniform(t[0], t[-1], rng.poisson(self.rate * (t[-1] - t[0]) / 3600.0)), rng.exponential(self.length, 10000), strict=False):
                    lost[rows] |= (time[rows] >= start) & (time[rows] <= start + length)
        return Contribution(lost=lost)


@register("channels")
class Channels(Effect):
    """A receiver with a limited number of channels: it follows the ``satellites`` highest ones of every epoch."""

    stage = "receiver"

    def __init__(self, satellites: int = 12):
        self.satellites = int(satellites)
        if self.satellites < 1:
            raise ValueError("channels: at least one satellite is needed")

    def __call__(self, links, random) -> Contribution:
        lost = np.zeros(len(links), dtype=bool)
        for rows in links.rows_of_epoch:
            order = np.argsort(-links.elevation[rows], kind="stable")
            lost[np.arange(rows.start, rows.stop)[order[self.satellites:]]] = True
        return Contribution(lost=lost)
