"""Signal strength as a function of the elevation.

This is the simple version: C/N0 = horizon + (zenith - horizon) sin(elevation), the same for all signals unless the scenario
names others.  The default was fitted to the L1 C/A observations of the stations ZIMM and ZIM2 (Zimmerwald, Trimble NetR9) of
2024-04-09, see ``validation/signal_strength.py``.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register


@register("signal-strength")
class SignalStrength(Effect):
    """Carrier-to-noise density from the elevation [dB-Hz]."""

    stage = "antenna"

    def __init__(self, zenith: float = 52.0, horizon: float = 34.0, signals: dict | None = None):
        self.zenith, self.horizon = float(zenith), float(horizon)
        #: e.g. ``{"G2W": [55.0, 20.0]}``: zenith and horizon of single signals
        self.signals = {k: (float(v[0]), float(v[1])) for k, v in (signals or {}).items()}

    def __call__(self, links, random) -> Contribution:
        s = np.sin(links.elevation)[:, None]
        value = np.broadcast_to(self.horizon + (self.zenith - self.horizon) * s, links.shape).copy()
        for name, (zenith, horizon) in self.signals.items():
            for i, signal in enumerate(links.signals.get(name[0], ())):
                if signal == name[1:]:
                    rows = links.system == name[0]
                    value[rows, i] = horizon + (zenith - horizon) * s[rows, 0]
        return Contribution(cn0=value)
