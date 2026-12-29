"""Relativistic delay of the signal in the gravity field of the Earth, and the clock of a receiver in orbit.

References
----------
* Petit and Luzum (2010), IERS Conventions, equation (11.17); table 1.1 (potential of the geoid)
* Ashby (2003): clocks in orbit

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import GM_EARTH, OMEGA_EARTH, C

from ..effects import Contribution, Effect, register

#: potential of the geoid, gravity and rotation [m^2/s^2]
W0 = 62636856.0

@register("shapiro")
class Shapiro(Effect):
    """Gravitational delay 2 GM / c^2 ln((r_s + r_r + rho) / (r_s + r_r - rho)), up to about 2 cm."""

    def __call__(self, links, random) -> Contribution:
        near = np.linalg.norm(links.receiver_xyz, axis=1)[links.epoch_index]
        far = np.linalg.norm(links.sat_xyz, axis=1)
        rho = links.distance
        delay = 2.0 * GM_EARTH / C**2 * np.log((far + near + rho) / (far + near - rho))
        return Contribution(code=delay, phase=delay)


@register("receiver-relativity")
class ReceiverRelativity(Effect):
    """Clock of a receiver in orbit against a clock on the geoid: its velocity makes it slower, the weaker gravity faster.

    The rate is ``(W0 - GM / r - v^2 / 2) / c^2`` with the inertial velocity v and the potential W0 of the geoid (Ashby, 2003); the attraction of the flattened
    Earth is not taken into account.  It changes along an eccentric orbit, and is about -2.8e-10 at 500 km, 8.5 cm per second.  All signals have it in common.
    """

    def prepare(self, world, receiver) -> None:
        self._table = None

    def __call__(self, links, random) -> Contribution:
        inertial = links.receiver_velocity + np.cross([0.0, 0.0, OMEGA_EARTH], links.receiver_xyz)
        rate = (W0 - GM_EARTH / np.linalg.norm(links.receiver_xyz, axis=1) - 0.5 * np.sum(inertial**2, axis=1)) / C**2
        if links.shift == 0.0:
            t = links.seconds
            steps = 0.5 * (rate[1:] + rate[:-1]) * np.diff(t)
            self._table = np.concatenate([[0.0], np.cumsum(steps)])
        offset = C * (self._table + rate * links.shift)[links.epoch_index]
        return Contribution(code=offset, phase=offset)
