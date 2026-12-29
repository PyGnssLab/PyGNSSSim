"""Modulation of the ranging codes: spectrum, correlation function, and the noise of code tracking.

The spectrum says how the power of a signal is spread over the frequencies.  From it follow the correlation function, which decides about the
influence of reflected signals, and the noise of a delay lock loop.  All functions describe a receiver that passes the band ``bandwidth`` around the
carrier.

The noise of an early-late loop with the bandwidth B_L, the integration time T and the spacing D between its correlators is (coherent processing) ::

    var = B_L (1 - B_L T / 2) I1 / ((2 pi)^2 C/N0 I2^2)                                         [s^2]

    I1 = int S(f) sin^2(pi f D) df,   I2 = int f S(f) sin(pi f D) df

and for the usual non-coherent discriminator (early minus late power) this times ``1 + I3 / (T C/N0 I4^2)`` with the integrals of S cos^2 and S cos.
For a rectangular code of the chip length Tc, unlimited bandwidth and D = d Tc it becomes the formula of Van Dierendonck et al., ``B_L d / (2 C/N0) (1
+ 2 / ((2 - d) T C/N0))`` in chips squared.

References
----------
* Betz and Kolodziejski (2009a, 2009b): noise of early-late tracking for any modulation
* Van Dierendonck et al. (1992): the same for the C/A code
* Meurer and Antreich (2017): signals, spectra and correlation functions

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

F0 = 1.023e6
C = 299792458.0


@dataclass(frozen=True)
class Modulation:
    """A sum of rectangular (BPSK) and sine-phased BOC components.

    ``parts``: (share of the power, subcarrier frequency, chip rate, offset from the carrier), the frequencies in units of 1.023 MHz; a subcarrier
    of 0 stands for BPSK.
    """

    name: str
    parts: tuple[tuple[float, float, float, float], ...]

    def spectrum(self, f) -> np.ndarray:
        """Power spectral density [1/Hz] at the distance ``f`` [Hz] from the carrier, normalised to one."""
        f = np.asarray(f, dtype=float)
        out = np.zeros_like(f)
        for share, sub, rate, offset in self.parts:
            x = f - offset * F0
            fc, fs = rate * F0, sub * F0
            if sub == 0:
                out += share * np.sinc(x / fc) ** 2 / fc
                continue
            x = np.where(np.abs(x) < 1e-3, 1e-3, x)
            x = np.where(np.abs(np.cos(np.pi * x / (2.0 * fs))) < 1e-7, x + 1.0, x)               # poles of the tangent and zeros of the other factor cancel
            half = np.pi * x / (2.0 * fs)
            wave = np.sin(np.pi * x / fc) if round(2 * sub / rate) % 2 == 0 else np.cos(np.pi * x / fc)
            out += share * fc * (np.tan(half) * wave / (np.pi * x)) ** 2
        return out

    @property
    def chip(self) -> float:
        """Length of a chip of the main component [s]."""
        return 1.0 / (max(self.parts)[2] * F0)

    @lru_cache(maxsize=64)  # noqa: B019  (the objects are constants)
    def _grid(self, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
        n = 20000
        step = bandwidth / n
        f = -0.5 * bandwidth + step * (np.arange(n) + 0.5)
        return f, self.spectrum(f) * step

    def correlation(self, delay, bandwidth: float = 40e6) -> np.ndarray:
        """Correlation function at ``delay`` [s], one at zero delay."""
        f, s = self._grid(bandwidth)
        delay = np.atleast_1d(np.asarray(delay, dtype=float))
        out = np.array([np.sum(s * np.cos(2.0 * np.pi * f * d)) for d in delay.ravel()]).reshape(delay.shape)
        return out / s.sum()

    @lru_cache(maxsize=64)  # noqa: B019
    def _integrals(self, spacing: float, bandwidth: float) -> tuple[float, float, float, float]:
        f, s = self._grid(bandwidth)
        a = np.pi * f * spacing
        return (float(np.sum(s * np.sin(a) ** 2)), float(np.sum(s * f * np.sin(a))), float(np.sum(s * np.cos(a) ** 2)), float(np.sum(s * np.cos(a))))

    def code_noise(self, cn0, loop: float, spacing: float, integration: float, bandwidth: float = 40e6) -> np.ndarray:
        """Standard deviation of the pseudorange [m].

        ``cn0`` [dB-Hz], ``loop``: bandwidth of the loop [Hz], ``spacing`` between early and late correlator [s], ``integration`` [s].
        """
        power = 10.0 ** (np.asarray(cn0, dtype=float) / 10.0)
        i1, i2, i3, i4 = self._integrals(spacing, bandwidth)
        variance = loop * (1.0 - 0.5 * loop * integration) * i1 / ((2.0 * np.pi) ** 2 * power * i2**2) * (1.0 + i3 / (integration * power * i4**2))
        return C * np.sqrt(variance)


def bpsk(rate: float) -> Modulation:
    """Rectangular chips, ``rate`` in units of 1.023 Mcps."""
    return Modulation(f"BPSK({rate:g})", ((1.0, 0.0, rate, 0.0),))


def boc(sub: float, rate: float) -> Modulation:
    """Sine-phased binary offset carrier."""
    return Modulation(f"BOC({sub:g},{rate:g})", ((1.0, sub, rate, 0.0),))


#: 10/11 BOC(1,1) and 1/11 BOC(6,1): GPS L1C, Galileo E1, BeiDou B1C on average over time and components
MBOC = Modulation("MBOC(6,1,1/11)", ((10.0 / 11.0, 1.0, 1.0, 0.0), (1.0 / 11.0, 6.0, 1.0, 0.0)))
#: both side lobes of Galileo E5 and BeiDou B2 tracked as one signal; their small modulation of constant envelope is neglected
ALTBOC = Modulation("AltBOC(15,10)", ((0.5, 0.0, 10.0, -15.0), (0.5, 0.0, 10.0, 15.0)))
