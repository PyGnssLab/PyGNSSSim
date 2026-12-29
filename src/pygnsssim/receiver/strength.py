"""Signal strength as a function of the elevation above the plane of the antenna.

``model = "simple"``
    C/N0 = horizon + (zenith - horizon) sin(elevation), the same for all signals.

``model = "geodetic"``
    The median strength of every signal at ten stations with geodetic receivers and antennas, see :mod:`pygnsssim.signals.catalog`.

``model = "phone"``
    The median of four telephones under the open sky: hardly any dependence on the elevation above 20 degrees, because their antennas have no preferred
    direction.

Signals of own constellations have a link budget instead, see :mod:`pygnsssim.signals.custom`.  Single signals can have a table of their own, as
:mod:`pygnsssim.receiver.fit` finds it for a real receiver.

The first two rest on own measurements at real stations, ``validation/signal_strength.py``, the last one on ``validation/smartphones.py``.  ``offset`` [dB] is
added, for example -8 for a simple antenna, but not to tables of single signals; ``satellite_sigma`` [dB] makes some satellites stronger than others;
``fluctuation`` [dB] with the correlation time ``fluctuation_time`` [s] stands for the interference with reflections.

Receivers write the strength in steps, often of 0.25 or 1 dB (``resolution``), and their estimate has an error of its own (``noise``).  Both change only what is
reported, not the noise of the observations.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register
from ..randomness import correlated_noise
from ..signals.catalog import LINKS, of_signal, strength

#: telephones: elevation [deg], strength of the lower (L5, E5, L2) and of the upper band (L1, E1) [dB-Hz]
PHONE = ((10.0, 22.0, 40.0, 70.0), (27.8, 33.8, 32.8, 31.6), (32.3, 38.8, 40.0, 37.2))


@register("signal-strength")
class SignalStrength(Effect):
    """Carrier-to-noise density from the elevation [dB-Hz].

    ``signals``: other values for single signals, ``{G2W = [55.0, 20.0]}``, zenith and horizon, or ``{G2W = {elevation = [...], strength = [...]}}``, a table by
    elevation [deg], with ``slow`` [dB], size of slow changes at the same elevations, their correlation ``time`` [s], and ``noise`` [dB], error of the reported strength;
    ``resolution`` [dB]: steps in which the receiver writes the strength.  A name without the last letter (``G2``) stands for all signals of the band.
    ``slow = false`` leaves out the slow changes of the tables, which come from reflections, for simulations that compute the reflections themselves.
    """

    stage = "antenna"

    def __init__(self, model: str = "simple", zenith: float = 52.0, horizon: float = 34.0, signals: dict | None = None, offset: float = 0.0,
                 satellite_sigma: float = 0.0, fluctuation: float = 0.0, fluctuation_time: float = 14.0, resolution: float = 0.0, noise: float = 0.0, slow: bool = True):
        if model not in ("simple", "geodetic", "phone"):
            raise ValueError(f"signal-strength: unknown model {model!r}; 'simple', 'geodetic' or 'phone'")
        self.model, self.zenith, self.horizon = model, float(zenith), float(horizon)
        self.signals = {k: _table(k, v) for k, v in (signals or {}).items()}
        self.resolution, self.noise, self.slow = float(resolution), float(noise), bool(slow)
        self.offset, self.satellite_sigma = float(offset), float(satellite_sigma)
        self.fluctuation, self.fluctuation_time = float(fluctuation), float(fluctuation_time)

    def __call__(self, links, random) -> Contribution:
        s = np.sin(links.antenna_elevation)                                              # mostly the pattern of the antenna
        degrees = np.degrees(links.antenna_elevation)
        value = np.full(links.shape, np.nan)
        for letter, names in links.signals.items():
            rows = links.system == letter
            for i, signal in enumerate(names):
                own = of_signal(self.signals, letter + signal)
                if own:
                    if isinstance(own, dict):                                             # measured values of a receiver stay as they are: no offset
                        value[rows, i] = np.interp(degrees[rows], own["elevation"], own["strength"]) - self.offset
                    else:
                        value[rows, i] = own[1] + (own[0] - own[1]) * s[rows]
                elif letter + signal in LINKS:
                    value[rows, i] = LINKS[letter + signal].strength(links.distance[rows], links.frequency[rows, i], s[rows])
                elif self.model == "simple":
                    value[rows, i] = self.horizon + (self.zenith - self.horizon) * s[rows]
                elif self.model == "phone":
                    upper = links.frequency[rows, i] > 1.4e9
                    e = np.degrees(links.antenna_elevation[rows])
                    value[rows, i] = np.where(upper, np.interp(e, PHONE[0], PHONE[2]), np.interp(e, PHONE[0], PHONE[1]))
                else:
                    a, b, c = strength(letter, signal)
                    value[rows, i] = a + b * s[rows] + c * s[rows] ** 2
        value += self.offset
        if self.satellite_sigma > 0.0:
            for j, sat in enumerate(links.satellites):
                value[links.rows_of_satellite(j)] += self.satellite_sigma * random.lasting(sat).normal()
        error = np.zeros(links.shape)
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            for i, signal in enumerate(links.signals[sat[0]]):
                own = of_signal(self.signals, sat[0] + signal)
                own = own if isinstance(own, dict) else {}
                if own.get("slow") is not None and self.slow:
                    wave = correlated_noise(random(sat, signal), links.seconds, 1.0, own.get("time", self.fluctuation_time))
                    value[rows, i] += wave[links.epoch_index[rows]] * np.interp(degrees[rows], own["elevation"], own["slow"])
                elif self.fluctuation > 0.0:
                    wave = correlated_noise(random(sat, signal), links.seconds, self.fluctuation, self.fluctuation_time)
                    value[rows, i] += wave[links.epoch_index[rows]]
                size = own.get("noise", self.noise)
                if size > 0.0:
                    error[rows, i] = size * random(sat, signal, "report").normal(size=links.epochs.size)[links.epoch_index[rows]]
        if links.shift == 0.0:
            links.notes["strength-error"], links.notes["strength-resolution"] = error, self.resolution
        return Contribution(cn0=np.nan_to_num(value))


def _table(name: str, value) -> tuple | dict:
    """Checked settings of a single signal."""
    if not isinstance(value, dict):
        return float(value[0]), float(value[1])
    wrong = set(value) - {"elevation", "strength", "slow", "time", "noise"}
    if wrong or "elevation" not in value or "strength" not in value:
        raise ValueError(f"signal-strength: {name} needs 'elevation' and 'strength' and may have 'slow', 'time' and 'noise', but it has {', '.join(sorted(value))}")
    out = {k: np.asarray(v, dtype=float) if k in ("elevation", "strength", "slow") else float(v) for k, v in value.items()}
    if any(out[k].shape != out["elevation"].shape for k in ("strength", "slow") if k in out) or np.any(np.diff(out["elevation"]) <= 0):
        raise ValueError(f"signal-strength: the lists of {name} need the same length and ascending elevations")
    return out
