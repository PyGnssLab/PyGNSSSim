"""Measurement noise of code, phase and Doppler, simple version: white, depending on the elevation.

    sigma^2 = a^2 + (b / sin(elevation))^2

is the error model that RTKLIB uses for baselines (function ``varerr`` of ``rtkpos.c``).  Its default numbers are taken as well: 3 mm
for a and b of the phase and one hundred times this for the code.  They are the weights of a program that has to work with many
receivers, not the noise of a particular one.

References
----------
* Takasu (2013), RTKLIB ver. 2.4.2 manual: options ``stats-eratio1``, ``stats-errphase`` and ``stats-errphaseel``

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np

from ..effects import Contribution, Effect, register


@register("noise")
class Noise(Effect):
    """White noise of all observations: ``code`` and ``phase`` are a = b [m], ``doppler`` the same for the range rate [m/s]."""

    stage = "receiver"
    deterministic = False

    def __init__(self, code: float = 0.3, phase: float = 0.003, doppler: float = 0.03):
        self.code, self.phase, self.doppler = float(code), float(phase), float(doppler)

    def __call__(self, links, random) -> Contribution:
        scale = np.sqrt(1.0 + 1.0 / np.sin(np.maximum(links.elevation, np.radians(1.0))) ** 2)
        out = np.zeros((3, *links.shape))
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            if not rows.size:
                continue
            for i, signal in enumerate(links.signals[sat[0]]):
                # numbers for all epochs: the noise of an epoch does not depend on when the satellite rises
                w = random(sat, signal).normal(size=(3, links.epochs.size))
                out[:, rows, i] = w[:, links.epoch_index[rows]]
        out *= scale[:, None]
        return Contribution(code=self.code * out[0], phase=self.phase * out[1], rate=self.doppler * out[2])
