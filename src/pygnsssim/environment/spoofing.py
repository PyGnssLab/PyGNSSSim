"""Observations of a receiver that follows false signals: data for tests of detection methods.

From a moment on, the receiver follows signals that belong to another position and time than its own.  All of them come from one antenna, so the ranges of all
satellites are those of the false place, and what else changes is common to all of them::

    P = P(true) + |x_s - x_false| - |x_s - x_true| + b(t)

with the shift b of the clock that the receiver will see.  Position and time may move away slowly (``path``, ``clock``), as an attack without a visible jump does.
The signals of all satellites are equally strong, because they come from one transmitter, and they do not depend on the place of the antenna: two antennas of a vehicle
measure the same differences between satellites, and a heading from them is lost.  These properties are what detection methods look for.

The errors of the atmosphere, of the satellites and of the surroundings stay those of the true signals.  This describes observations in files; signals are not
generated here.

References
----------
* Psiaki and Humphreys (2016): kinds of attacks and of defences

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.coords import ecef_to_geodetic, enu_rotation, geodetic_to_ecef

from ..effects import Contribution, Effect, register


@register("spoofing")
class Spoofing(Effect):
    """The receiver follows false signals of another position or time.

    ``start``, ``end`` [s]; ``path``: rows [seconds, east, north, up] [m], movement of the false place away from the true one of the first receiver, or ``position``
    [latitude, longitude, height], a fixed false place; ``clock``: rows [seconds, metres], shift of the time; ``satellites``: names or letters of constellations that are
    replaced; ``strength`` [dB-Hz] of the false signals, or none to leave the strength unchanged; ``slip``: the phase starts anew when the false signals take over.
    """

    stage = "receiver"

    def __init__(self, start: float = 0.0, end: float = np.inf, path: list | None = None, position: list | None = None, clock: list | None = None,
                 satellites: list | None = None, strength: float | None = 48.0, slip: bool = True):
        if path is not None and position is not None:
            raise ValueError("spoofing: either a path or a position")
        self.start, self.end, self.path, self.position, self.clock = float(start), float(end), path, position, clock
        self.satellites, self.strength, self.slip = list(satellites or ["*"]), strength, bool(slip)

    def prepare(self, world, receiver) -> None:
        # the false place moves relative to the first receiver, so that several antennas see one place
        from ..engine import _trajectory

        first = world.scenario.receivers[0]
        self._reference = None if first.platform is not None else _trajectory(world.scenario, world, first)

    def _place(self, links) -> np.ndarray:
        """False position by epoch (E, 3)."""
        seconds = links.seconds + links.shift
        if self.position is not None:
            lat, lon, h = self.position
            return np.broadcast_to(geodetic_to_ecef(np.radians(lat), np.radians(lon), h), (seconds.size, 3))
        base = links.receiver_xyz if self._reference is None else self._reference.state(seconds)[0]
        if self.path is None:
            return base
        t, *enu = np.array(self.path, dtype=float).T
        move = np.column_stack([np.interp(seconds, t, v) for v in enu])
        lat, lon, _ = ecef_to_geodetic(base)
        return base + np.array([enu_rotation(float(a), float(b)).T @ m for a, b, m in zip(np.atleast_1d(lat), np.atleast_1d(lon), move, strict=True)])

    def __call__(self, links, random) -> Contribution:
        begun = links.seconds[links.epoch_index]
        hit = (begun >= self.start) & (begun <= self.end)
        hit &= np.array([any(s in ("*", x, x[0]) for s in self.satellites) for x in links.satellites])[links.sat_index]
        place = self._place(links)[links.epoch_index]
        change = np.linalg.norm(links.sat_xyz - place, axis=1) - links.distance
        if self.clock is not None:
            t, v = np.array(self.clock, dtype=float).T
            change = change + np.interp(links.seconds + links.shift, t, v)[links.epoch_index]
        change = np.where(hit, change, 0.0)
        if links.shift != 0.0:
            return Contribution(code=change, phase=change)
        links.notes["spoofed"] = hit
        slip = np.zeros(links.shape)
        if self.slip:
            for j in range(len(links.satellites)):
                rows = links.rows_of_satellite(j)
                if rows.size:
                    slip[rows[1:]] = (np.diff(hit[rows].astype(int)) != 0)[:, None] * (3.0 + j % 5)
        cn0 = None if self.strength is None else np.where(hit[:, None], self.strength - links.cn0, 0.0)
        return Contribution(code=change, phase=change, cn0=cn0, slip=slip)
