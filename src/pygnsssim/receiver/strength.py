"""Signal strength as a function of the elevation above the plane of the antenna.

``model = "simple"``
    C/N0 = horizon + (zenith - horizon) sin(elevation), the same for all signals.

``model = "geodetic"``
    The median strength of every signal at ten stations with geodetic receivers and antennas, see :mod:`pygnsssim.signals.catalog`.

Both rest on own measurements at real stations, ``validation/signal_strength.py``.  ``offset`` [dB] is added, for example -8 for a simple antenna;
``satellite_sigma`` [dB] makes some satellites stronger than others.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register
from ..signals.catalog import strength


@register("signal-strength")
class SignalStrength(Effect):
    """Carrier-to-noise density from the elevation [dB-Hz]."""

    stage = "antenna"

    def __init__(self, model: str = "simple", zenith: float = 52.0, horizon: float = 34.0, signals: dict | None = None, offset: float = 0.0,
                 satellite_sigma: float = 0.0):
        if model not in ("simple", "geodetic"):
            raise ValueError(f"signal-strength: unknown model {model!r}; 'simple' or 'geodetic'")
        self.model, self.zenith, self.horizon = model, float(zenith), float(horizon)
        #: e.g. ``{"G2W": [55.0, 20.0]}``: zenith and horizon of single signals
        self.signals = {k: (float(v[0]), float(v[1])) for k, v in (signals or {}).items()}
        self.offset, self.satellite_sigma = float(offset), float(satellite_sigma)

    def __call__(self, links, random) -> Contribution:
        s = np.sin(links.antenna_elevation)                                              # mostly the pattern of the antenna
        value = np.full(links.shape, np.nan)
        for letter, names in links.signals.items():
            rows = links.system == letter
            for i, signal in enumerate(names):
                if letter + signal in self.signals:
                    zenith, horizon = self.signals[letter + signal]
                    value[rows, i] = horizon + (zenith - horizon) * s[rows]
                elif self.model == "simple":
                    value[rows, i] = self.horizon + (self.zenith - self.horizon) * s[rows]
                else:
                    a, b, c = strength(letter, signal)
                    value[rows, i] = a + b * s[rows] + c * s[rows] ** 2
        value += self.offset
        if self.satellite_sigma > 0.0:
            for j, sat in enumerate(links.satellites):
                value[links.rows_of_satellite(j)] += self.satellite_sigma * random(sat).normal()
        return Contribution(cn0=np.nan_to_num(value))
