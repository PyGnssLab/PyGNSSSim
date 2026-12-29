"""Phase wind-up: a turn of an antenna about the line of sight looks like a change of the distance.

The signals are circularly polarised.  If the antenna of the satellite turns by one turn relative to that of the receiver, the phase changes
by one cycle, on every frequency.  Satellites turn slowly to keep their panels towards the Sun, so the effect grows during a pass.

References
----------
* Wu et al. (1993): the correction, effective dipoles of the two antennas

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..space.attitude import satellite_axes


def windup(direction: np.ndarray, sat_x: np.ndarray, sat_y: np.ndarray, rcv_x: np.ndarray, rcv_y: np.ndarray) -> np.ndarray:
    """Wind-up [cycles] in -0.5 ... 0.5.

    ``direction``: unit vectors from the receiver to the satellite; axes of the dipoles of the satellite and of the receiver (n, 3), for a
    receiver at rest its x axis points to the north and its y axis to the west.
    """
    k = -direction                                                       # from the satellite to the receiver
    ds = sat_x - k * np.sum(k * sat_x, axis=1)[:, None] - np.cross(k, sat_y)
    dr = rcv_x - k * np.sum(k * rcv_x, axis=1)[:, None] + np.cross(k, rcv_y)
    cosine = np.sum(ds * dr, axis=1) / (np.linalg.norm(ds, axis=1) * np.linalg.norm(dr, axis=1))
    sign = np.sign(np.sum(k * np.cross(ds, dr), axis=1))
    return np.where(sign < 0.0, -1.0, 1.0) * np.arccos(np.clip(cosine, -1.0, 1.0)) / (2.0 * np.pi)


@register("phase-windup")
class PhaseWindup(Effect):
    """Rotation of the satellite antenna relative to that of the receiver, on the phase only."""

    stage = "antenna"

    def prepare(self, world, receiver) -> None:
        self._world = world
        self._cycles: np.ndarray | None = None

    def __call__(self, links, random) -> Contribution:
        if not len(links):
            return Contribution()
        ex, ey, _ = satellite_axes(links, self._world)
        north, west = links.receiver_axes
        w = windup(links.direction, ex, ey, north[links.epoch_index], west[links.epoch_index])
        if links.shift == 0.0:
            for j in range(len(links.satellites)):                                       # whole turns are counted along the pass
                rows = links.rows_of_satellite(j)
                w[rows] = np.unwrap(w[rows], period=1.0)
            self._cycles = w
        else:
            w = w + np.round(self._cycles - w)
        return Contribution(phase=w[:, None] * C / links.frequency)
