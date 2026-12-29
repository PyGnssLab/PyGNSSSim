"""Transmitters that disturb the reception: what is left of the signal strength.

The power J [W] of a transmitter that reaches the receiver raises its noise.  After the correlator the noise density is ``N0 + J k`` with the spectral separation
coefficient (all spectra normalised to one)::

    k = integral of H(f) Sx(f) Si(f) df / integral of H(f) Sx(f) df                         [1/Hz]

of the wanted signal x and the disturbing signal i in the band H of the receiver.  The carrier-to-noise density falls by ``10 lg(1 + J k / N0)``; the effect on
the noise of the observations and on the loss of signals follows in the effect ``tracking-noise``.  J follows from the power of the transmitter, the free-space loss,
and the gain of the antenna of the receiver.

Spectra of transmitters: ``noise`` of a certain bandwidth, ``chirp`` that sweeps over a bandwidth (much faster than the receiver integrates, so that its mean
spectrum counts), ``cw`` (a single line), and ``signal`` with the modulation of a GNSS signal.  A single line meets the lines of the spectrum of short codes such as
C/A, which are not modelled here; the mean spectrum is used.  Pulses that the receiver blanks take away a part of the time: the strength falls by the share of the time.

The receiver sees the total power in its band as well; automatic gain controls react to it.  ``jam_to_noise`` in the truth is the power of all transmitters in the band
relative to the thermal noise [dB].

This describes observations and is made for tests of receivers, detectors and positioning methods with data files.  Nothing here is suited to generate a transmission.

References
----------
* ITU-R M.1831 (2015): effective carrier-to-noise density, equations (1) and (2); typical noise density, table 2
* Kaplan and Hegarty (2017): interference, free-space loss

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from pygnsslab.constants import C
from pygnsslab.coords import geodetic_to_ecef

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from ..signals.custom import GAIN, parse_modulation

KINDS = ("noise", "chirp", "cw", "signal")


@dataclass
class Transmitter:
    """A disturbing transmitter: ``power`` [dBm, EIRP], centre ``frequency`` and ``bandwidth`` [Hz], and its place.

    ``position``: latitude, longitude [deg], height [m], or ``trajectory``: rows [seconds, latitude, longitude, height]; ``on``: list of [from, to] [s];
    ``loss`` [dB]: more loss than in free space, for example by walls; ``duty``: share of the time for pulses that the receiver blanks.
    """

    power: float
    kind: str = "noise"
    frequency: float = 1575.42e6
    bandwidth: float = 20e6
    position: list | None = None
    trajectory: list | None = None
    modulation: str = "BPSK(1)"
    on: list = field(default_factory=list)
    loss: float = 0.0
    duty: float = 1.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"interference: unknown kind {self.kind!r}; available: {', '.join(KINDS)}")
        if (self.position is None) == (self.trajectory is None):
            raise ValueError("interference: a transmitter needs either a position or a trajectory")
        if self.kind in ("noise", "chirp") and self.bandwidth <= 0:
            raise ValueError("interference: the bandwidth must be positive")
        if not 0.0 < self.duty <= 1.0:
            raise ValueError("interference: duty is a share of the time between 0 and 1")
        if self.kind == "signal":
            parse_modulation(self.modulation)

    def places(self, seconds: np.ndarray) -> np.ndarray:
        """Earth-fixed positions (n, 3)."""
        if self.position is not None:
            lat, lon, h = self.position
            return np.broadcast_to(geodetic_to_ecef(np.radians(lat), np.radians(lon), h), (len(seconds), 3))
        t, lat, lon, h = np.array(self.trajectory, dtype=float).T
        lat, lon, h = (np.interp(seconds, t, v) for v in (lat, lon, h))
        return geodetic_to_ecef(np.radians(lat), np.radians(lon), h)

    def active(self, seconds: np.ndarray) -> np.ndarray:
        s = np.asarray(seconds, dtype=float)
        if not self.on:
            return np.ones(s.shape, dtype=bool)
        return np.any([(s >= a) & (s <= b) for a, b in self.on], axis=0)

    def received(self, distance, gain) -> np.ndarray:
        """Power at the receiver [dBW] at the ``distance`` [m] with the ``gain`` [dBi] of its antenna."""
        return self.power - 30.0 - 20.0 * np.log10(4.0 * np.pi * np.maximum(distance, 0.1) * self.frequency / C) - self.loss + gain


@lru_cache(maxsize=256)
def separation(wanted, carrier: float, kind: str, frequency: float, width: float, disturbing, receiver_band: float) -> tuple[float, float]:
    """Spectral separation coefficient [1/Hz], and share of the power of the transmitter in the band of the receiver.

    ``wanted``: modulation at the ``carrier`` [Hz]; the transmitter has the ``kind``, the centre ``frequency``, and the bandwidth ``width`` or the
    modulation ``disturbing``.
    """
    f, own = wanted._grid(receiver_band)                                                          # own spectrum times the step
    step, total, offset = f[1] - f[0], float(own.sum()), frequency - carrier
    half = 0.5 * receiver_band
    if kind == "cw":
        inside = abs(offset) <= half
        return (float(wanted.spectrum(offset)) / total if inside else 0.0), float(inside)
    if kind == "signal":
        other = disturbing.spectrum(f - offset)
        return float(np.sum(own * other)) / total, float(np.sum(other) * step)
    a, b = max(offset - 0.5 * width, -half), min(offset + 0.5 * width, half)
    if b <= a:
        return 0.0, 0.0
    x = a + (b - a) * (np.arange(2000) + 0.5) / 2000
    return float(np.mean(wanted.spectrum(x)) * (b - a)) / (width * total), (b - a) / width


@register("interference")
class Interference(Effect):
    """Disturbing transmitters lower the carrier-to-noise density of the signals in their band.

    ``transmitters``: list of tables, see :class:`Transmitter`; ``bandwidth`` [Hz] of the receiver; ``noise_density`` [dBW/Hz] of the receiver; ``gain`` [dBi] of its
    antenna towards the transmitters: a number, or by default a typical patch antenna; ``threshold`` [dB-Hz]: weaker signals are lost.
    """

    #: after the strength of the signals and before their noise
    stage = "receiver"

    def __init__(self, transmitters: list | None = None, bandwidth: float = 20.46e6, noise_density: float = -201.5, gain: float | None = None, threshold: float = 20.0):
        self.transmitters = [Transmitter(**t) for t in transmitters or []]
        self.bandwidth, self.noise_density, self.gain, self.threshold = float(bandwidth), float(noise_density), gain, float(threshold)

    def _power(self, transmitter: Transmitter, links) -> np.ndarray:
        """Received power by epoch [W]."""
        way = transmitter.places(links.seconds) - links.receiver_xyz
        distance = np.linalg.norm(way, axis=1)
        if self.gain is not None:
            gain = float(self.gain)
        else:
            lat, lon, _ = links.geodetic
            up = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) if links.antenna_axes is None else -links.antenna_axes[:, :, 2]
            gain = np.interp(np.sum(way * up, axis=1) / np.maximum(distance, 0.1), *GAIN)
        return 10.0 ** (transmitter.received(distance, gain) / 10.0) * transmitter.active(links.seconds)

    def __call__(self, links, random) -> Contribution:
        change, inside = np.zeros(links.shape), np.zeros(links.shape)
        noise = 10.0 ** (self.noise_density / 10.0)
        raised, kept = np.zeros(links.shape), np.ones(links.shape)
        for t in self.transmitters:
            power = self._power(t, links)[links.epoch_index]
            for letter, signals in links.signals.items():
                rows = np.flatnonzero(links.system == letter)
                for i, signal in enumerate(signals):
                    f = links.frequency[rows, i]
                    ok = np.isfinite(f)
                    if not ok.any():
                        continue
                    k, share = separation(modulation(letter, signal), float(f[ok][0]), t.kind, t.frequency, t.bandwidth, parse_modulation(t.modulation), self.bandwidth)
                    if t.duty < 1.0:
                        kept[rows, i] *= np.where(power[rows] * share > 0.0, 1.0 - t.duty, 1.0)
                    else:
                        raised[rows, i] += power[rows] * k / noise
                    inside[rows, i] += power[rows] * share * t.duty
        change = 10.0 * np.log10(kept) - 10.0 * np.log10(1.0 + raised)
        with np.errstate(divide="ignore"):
            links.notes["jam-to-noise"] = np.maximum(10.0 * np.log10(inside / (noise * self.bandwidth)), -60.0)
        return Contribution(cn0=change, lost=(links.cn0 + change < self.threshold) & (change < -0.1))


def degradation(transmitter: Transmitter, positions, system: str = "G", signal: str = "1C", bandwidth: float = 20.46e6, noise_density: float = -201.5,
                gain: float = -4.0) -> np.ndarray:
    """Loss of carrier-to-noise density [dB] at places (n, 3) [latitude, longitude, height]: a map of the reach of a transmitter."""
    from pygnsslab import gnss

    lat, lon, h = np.array(positions, dtype=float).reshape(-1, 3).T
    places = geodetic_to_ecef(np.radians(lat), np.radians(lon), h)
    distance = np.linalg.norm(places - transmitter.places(np.zeros(1))[0], axis=1)
    k, _ = separation(modulation(system, signal), gnss.frequency(system, signal[0]), transmitter.kind, transmitter.frequency, transmitter.bandwidth,
                      parse_modulation(transmitter.modulation), bandwidth)
    return 10.0 * np.log10(1.0 + 10.0 ** ((transmitter.received(distance, gain) - noise_density) / 10.0) * k)
