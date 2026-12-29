"""Simulated satellite clocks: white noise and random walk of the frequency, as in the receiver clock.

The noise levels are fitted to the Allan deviations (30 s to 3 h) of the real clocks in the products of CODE of one day, see
``validation/satellite_clocks.py``.  The model follows them within about 20 %, those of GPS IIR within a factor of two: their Allan
deviation does not fall like white noise below some minutes.

References
----------
* Zucca and Tavella (2005): the model
* Dach et al. (2026): products of CODE, from which the noise levels were computed

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np

from ..randomness import RandomStreams
from ..receiver.clock import Oscillator, two_state_noise

_SOURCE = "CODE MGEX clocks of 2026-10-13, validation/satellite_clocks.py"

#: antenna type of the satellite in ANTEX -> noise levels
SATELLITE_OSCILLATORS = {
    "BLOCK IIR-A": Oscillator(1.7e-22, 0.0, _SOURCE),
    "BLOCK IIR-B": Oscillator(1.3e-22, 0.0, _SOURCE),
    "BLOCK IIR-M": Oscillator(1.7e-22, 0.0, _SOURCE),
    "BLOCK IIF": Oscillator(3.2e-24, 1.6e-32, _SOURCE),
    "BLOCK IIIA": Oscillator(3.2e-24, 2.8e-33, _SOURCE),
    "GALILEO-1": Oscillator(2.8e-23, 8.9e-32, _SOURCE),
    "GALILEO-2": Oscillator(1.9e-24, 1.4e-33, _SOURCE),
    "BEIDOU-3M-CAST": Oscillator(2.1e-24, 8.9e-33, _SOURCE),
    "BEIDOU-3M-SECM": Oscillator(2.1e-24, 3.2e-33, _SOURCE),
    "BEIDOU-3I": Oscillator(1.3e-24, 4.5e-33, _SOURCE),
    "GLONASS-M": Oscillator(3.5e-22, 5.0e-32, _SOURCE),
    "GLONASS-K1": Oscillator(1.6e-22, 6.3e-32, _SOURCE),
    "GLONASS-K2": Oscillator(1.6e-22, 7.9e-32, _SOURCE),
    "QZSS-2A": Oscillator(4.0e-24, 1.8e-33, _SOURCE),
    "QZSS-2I": Oscillator(6.3e-24, 3.2e-33, _SOURCE),
}

#: for types that were not measured (BeiDou-2, NavIC, SBAS): a middle value of the list
OTHER = Oscillator(6.3e-24, 3.2e-33, "choice")


class SimulatedClocks:
    """An orbit source whose clocks are simulated.

    The offset at the start and the mean rate are those of ``orbits``, so the size of the offsets stays realistic; the changes in between are
    simulated on a grid of 30 seconds.  ``types``: satellite -> name in :data:`SATELLITE_OSCILLATORS`, or an :class:`Oscillator`.
    """

    def __init__(self, orbits, epochs: np.ndarray, streams: RandomStreams, types: dict | None = None):
        self.source, self._streams, self._types = orbits, streams, types or {}
        margin = np.timedelta64(7200, "s")
        self._first, self._last = np.datetime64(epochs[0], "ns"), np.datetime64(epochs[-1], "ns")
        self._start = self._first - margin
        span = float((self._last + margin - self._start).astype(np.int64)) / 1e9
        self._nodes = np.arange(0.0, span + 30.0, 30.0)
        self._cache: dict[str, np.ndarray] = {}

    def __getattr__(self, name):
        # reference point, satellites, navigation data, ... are those of the source
        if name.startswith("__") or "source" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.source, name)

    def oscillator(self, sat: str) -> Oscillator:
        kind = self._types.get(sat)
        return kind if isinstance(kind, Oscillator) else SATELLITE_OSCILLATORS.get(str(kind), OTHER)

    def _clock(self, sat: str) -> np.ndarray:
        if sat not in self._cache:
            t = [self._first, self._last]
            known = []
            for x in t:
                pos, clk, vel = self.source.state([sat], x, 0.0, velocity=True)
                known.append(clk[0] + 2.0 * float(pos[0] @ vel[0]) / 299792458.0**2)
            known = np.where(np.isfinite(known), known, np.nanmean(known) if np.isfinite(known).any() else 0.0)
            seconds = (np.array(t) - self._start).astype(np.int64) / 1e9
            rate = (known[1] - known[0]) / (seconds[1] - seconds[0]) if seconds[1] > seconds[0] else 0.0
            noise, _ = two_state_noise(self._nodes, self.oscillator(sat), self._streams(sat))
            noise -= np.interp(seconds[0], self._nodes, noise)
            self._cache[sat] = known[0] + rate * (self._nodes - seconds[0]) + noise
        return self._cache[sat]

    def state(self, sats, t0, dt=0.0, velocity: bool = False):
        pos, clk, vel = self.source.state(sats, t0, dt, velocity=True)
        s = float((np.datetime64(t0, "ns") - self._start).astype(np.int64)) / 1e9 + np.broadcast_to(np.asarray(dt, dtype=float), (len(sats),))
        new = np.array([np.interp(x, self._nodes, self._clock(str(sat))) for sat, x in zip(sats, s, strict=True)])
        clk = np.where(np.isfinite(clk), new - 2.0 * np.sum(pos * vel, axis=1) / 299792458.0**2, np.nan)
        return (pos, clk, vel) if velocity else (pos, clk)
