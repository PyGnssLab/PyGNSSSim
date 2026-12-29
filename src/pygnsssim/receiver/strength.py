"""Signal strength as a function of the elevation above the plane of the antenna.

``model = "simple"``
    C/N0 = horizon + (zenith - horizon) sin(elevation), the same for all signals.

``model = "geodetic"``
    The median strength of every signal at ten stations with geodetic receivers and antennas, see :mod:`pygnsssim.signals.catalog`.

``model = "phone"``
    The median of four telephones under the open sky: hardly any dependence on the elevation above 20 degrees, because their antennas have no preferred
    direction.

Signals of own constellations have a link budget instead, see :mod:`pygnsssim.signals.custom`.

The first two rest on own measurements at real stations, ``validation/signal_strength.py``, the last one on ``validation/smartphones.py``.  ``offset`` [dB] is
added, for example -8 for a simple antenna; ``satellite_sigma`` [dB] makes some satellites stronger than others; ``fluctuation`` [dB] with the correlation time
``fluctuation_time`` [s] stands for the interference with reflections.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register
from ..randomness import correlated_noise
from ..signals.catalog import LINKS, strength

#: telephones: elevation [deg], strength of the lower (L5, E5, L2) and of the upper band (L1, E1) [dB-Hz]
PHONE = ((10.0, 22.0, 40.0, 70.0), (27.8, 33.8, 32.8, 31.6), (32.3, 38.8, 40.0, 37.2))


@register("signal-strength")
class SignalStrength(Effect):
    """Carrier-to-noise density from the elevation [dB-Hz]."""

    stage = "antenna"

    def __init__(self, model: str = "simple", zenith: float = 52.0, horizon: float = 34.0, signals: dict | None = None, offset: float = 0.0,
                 satellite_sigma: float = 0.0, fluctuation: float = 0.0, fluctuation_time: float = 14.0):
        if model not in ("simple", "geodetic", "phone"):
            raise ValueError(f"signal-strength: unknown model {model!r}; 'simple', 'geodetic' or 'phone'")
        self.model, self.zenith, self.horizon = model, float(zenith), float(horizon)
        #: e.g. ``{"G2W": [55.0, 20.0]}``: zenith and horizon of single signals
        self.signals = {k: (float(v[0]), float(v[1])) for k, v in (signals or {}).items()}
        self.offset, self.satellite_sigma = float(offset), float(satellite_sigma)
        self.fluctuation, self.fluctuation_time = float(fluctuation), float(fluctuation_time)

    def __call__(self, links, random) -> Contribution:
        s = np.sin(links.antenna_elevation)                                              # mostly the pattern of the antenna
        value = np.full(links.shape, np.nan)
        for letter, names in links.signals.items():
            rows = links.system == letter
            for i, signal in enumerate(names):
                if letter + signal in self.signals:
                    zenith, horizon = self.signals[letter + signal]
                    value[rows, i] = horizon + (zenith - horizon) * s[rows]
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
                value[links.rows_of_satellite(j)] += self.satellite_sigma * random(sat).normal()
        if self.fluctuation > 0.0:
            for j, sat in enumerate(links.satellites):
                rows = links.rows_of_satellite(j)
                for i, signal in enumerate(links.signals[sat[0]]):
                    if rows.size:
                        wave = correlated_noise(random(sat, signal), links.seconds, self.fluctuation, self.fluctuation_time)
                        value[rows, i] += wave[links.epoch_index[rows]]
        return Contribution(cn0=np.nan_to_num(value))
