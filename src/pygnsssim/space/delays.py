"""Delays of the signals inside the satellite.

The clock of the broadcast message belongs to one signal or one combination of signals; all others leave the antenna a little
earlier or later.  If the broadcast ephemerides are the truth, these group delays (TGD, BGD, ISC) are part of it: a receiver
that corrects them as the interface documents say gets the right pseudorange.

References
----------
* IS-GPS-200N (2022), sections 20.3.3.3.3.2 (L1 or L2 correction) and 30.3.3.3.1.1 (inter-signal corrections)
* Galileo OS SIS ICD (2023), section "Broadcast Group Delay"

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register


@register("group-delay")
class GroupDelay(Effect):
    """Code delays of the satellites from the broadcast message; only if the broadcast ephemerides are the truth."""

    stage = "space"

    def prepare(self, world, receiver) -> None:
        self._orbits = world.orbits if hasattr(world.orbits, "group_delays") else None
        self._table: dict[tuple, np.ndarray] = {}

    def __call__(self, links, random) -> Contribution:
        if self._orbits is None:
            return Contribution()
        out = np.zeros(links.shape)
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start == rows.stop:
                continue
            for letter in np.unique(links.system[rows]):
                here = np.flatnonzero(links.system[rows] == letter) + rows.start
                names = [str(s) for s in links.names[here]]
                if not any(self._orbits.has(s) for s in names):                                        # own satellites have no message
                    continue
                for i, signal in enumerate(links.signals[letter]):
                    key = (k, letter, i)                      # the delays are the same a moment before and after the epoch
                    if key not in self._table or self._table[key].size != here.size:
                        self._table[key] = C * self._orbits.group_delays(names, links.epochs[k], links.frequency[here, i], "C" + signal)
                    out[here, i] = self._table[key]
        # a delay that the message does not contain is unknown to the user as well
        return Contribution(code=np.nan_to_num(out))
