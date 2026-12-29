"""Biases of the receiver.

Every signal is delayed by its own amount in the antenna cable and the receiver.  What all satellites have in common goes into the clock; the
rest are differences between signals (code) and constant fractions of a cycle (phase), and an offset between the constellations.  GLONASS satellites
send on different frequencies, so the delays also depend on the channel; between receivers of different makes the phase bias changes by up to about
5 cm from one channel to the next (Wanninger, 2012).

The sizes of the random biases are choices, not measurements: programs estimate or cancel these biases, their size does not matter.

References
----------
* Hauschild (2017a): biases in the observation equations
* Wanninger (2012): GLONASS inter-frequency biases of the phase

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register


@register("receiver-bias")
class ReceiverBias(Effect):
    """Constant biases of the receiver, random or given.

    ``code_sigma`` [m]: standard deviation of the code bias of each signal; ``phase``: a random fraction of a cycle for each signal;
    ``system_sigma`` [m]: of the offset of each constellation from GPS.  ``values``: given biases that replace the random ones, code in metres and
    phase in cycles, e.g. ``{"GC1C": 0.5, "GL1C": 0.25}``.  ``glonass_code``, ``glonass_phase`` [m per channel]: change with the frequency channel.
    """

    stage = "receiver"

    def __init__(self, code_sigma: float = 1.0, phase: bool = True, system_sigma: float = 5.0, values: dict | None = None,
                 glonass_code: float = 0.0, glonass_phase: float = 0.0):
        self.code_sigma, self.phase, self.system_sigma = float(code_sigma), bool(phase), float(system_sigma)
        self.values = dict(values or {})
        self.glonass_code, self.glonass_phase = float(glonass_code), float(glonass_phase)

    def prepare(self, world, receiver) -> None:
        self._channels = world.channels
        for name in self.values:
            if len(name) != 4 or name[1] not in "CL":
                raise ValueError(f"receiver-bias: {name!r} is not a constellation with an observation code, such as 'GC1C'")

    def __call__(self, links, random) -> Contribution:
        code, phase = np.zeros(links.shape), np.zeros(links.shape)
        for letter, signals in links.signals.items():
            rows = links.system == letter
            shift = 0.0 if letter == "G" else self.system_sigma * random.lasting(letter, "system").normal()
            for i, signal in enumerate(signals):
                rng = random.lasting(letter, signal)                                             # the same on all days of a campaign
                drawn = self.code_sigma * rng.normal(), rng.uniform(-0.5, 0.5) if self.phase else 0.0
                code[rows, i] = shift + self.values.get(f"{letter}C{signal}", drawn[0])
                cycles = self.values.get(f"{letter}L{signal}", drawn[1])
                phase[rows, i] = shift + cycles * C / links.frequency[rows, i]
        if self.glonass_code or self.glonass_phase:
            channel = np.array([self._channels.get(s, 0) for s in links.satellites], dtype=float)[links.sat_index]
            columns = np.zeros(links.shape[1], dtype=bool)
            for i, signal in enumerate(links.signals.get("R", ())):
                columns[i] = signal[0] in "12"                                                   # G3 has the same frequency for all satellites
            fdma = (links.system == "R")[:, None] & columns
            code += fdma * self.glonass_code * channel[:, None]
            phase += fdma * self.glonass_phase * channel[:, None]
        return Contribution(code=code, phase=phase)
