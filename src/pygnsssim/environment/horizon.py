"""Horizon of the site, and stretches without sight of the sky.

A mountain, a forest or a house hides the satellites below a line that depends on the azimuth; a tunnel or a bridge hides all of them for some time.
Leaves and thin roofs only weaken the signals.  This is a table, not a physical model.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register


@register("horizon")
class Horizon(Effect):
    """Satellites below a line are hidden or weakened.

    ``profile``: rows [azimuth, elevation] in degrees, with straight lines in between; ``tunnels``: rows [start, end] in seconds without any satellite;
    ``attenuation`` [dB]: loss of signals behind the line; default: they are blocked.
    """

    stage = "environment"

    def __init__(self, profile: list | None = None, tunnels: list | None = None, attenuation: float | None = None):
        table = np.array(sorted(profile or [[0.0, -90.0]]), dtype=float)
        if table.ndim != 2 or table.shape[1] != 2:
            raise ValueError("horizon: the profile needs rows [azimuth, elevation]")
        self.azimuth, self.height = table.T
        self.tunnels = [(float(a), float(b)) for a, b in (tunnels or [])]
        self.attenuation = None if attenuation is None else float(attenuation)

    def __call__(self, links, random) -> Contribution:
        line = np.interp(np.degrees(links.azimuth) % 360.0, self.azimuth, self.height, period=360.0)
        behind = np.degrees(links.elevation) < line
        time = links.seconds[links.epoch_index]
        lost = np.zeros(len(links), dtype=bool)
        for a, b in self.tunnels:
            lost |= (time >= a) & (time <= b)
        links.notes["nlos"] = behind | links.notes.get("nlos", False)
        if self.attenuation is None:
            return Contribution(lost=lost | behind)
        return Contribution(cn0=np.where(behind, -self.attenuation, 0.0)[:, None] * np.ones(links.shape), lost=lost)
