"""Relativistic delay of the signal in the gravity field of the Earth.

References
----------
* Petit and Luzum (2010), IERS Conventions, equation (11.17)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import GM_EARTH, C

from ..effects import Contribution, Effect, register


@register("shapiro")
class Shapiro(Effect):
    """Gravitational delay 2 GM / c^2 ln((r_s + r_r + rho) / (r_s + r_r - rho)), up to about 2 cm."""

    def __call__(self, links, random) -> Contribution:
        near = np.linalg.norm(links.receiver_xyz, axis=1)[links.epoch_index]
        far = np.linalg.norm(links.sat_xyz, axis=1)
        rho = links.distance
        delay = 2.0 * GM_EARTH / C**2 * np.log((far + near + rho) / (far + near - rho))
        return Contribution(code=delay, phase=delay)
