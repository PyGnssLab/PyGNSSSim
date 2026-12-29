"""Signals of own constellations.

A signal is described by its band (a digit) and tracking mode (a letter), as in RINEX, its carrier frequency, its modulation and its power::

    signals = [{band = "1", mode = "C", frequency = 1575.42e6, modulation = "BPSK(1)", power = 10.0}]

``power`` is the equivalent isotropically radiated power (EIRP) in dBW, the same in all directions.  The strength at the receiver follows from the link budget ::

    C/N0 = EIRP - 20 log10(4 pi d / lambda) + G(elevation) - loss - 10 log10(k T)

with the distance d, the gain G of the antenna of the receiver, Boltzmann's constant k and the noise temperature T of the receiver.

References
----------
* Meurer and Antreich (2017): modulations
* Kaplan and Hegarty (2017): link budget

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from pygnsslab import gnss

from . import catalog
from .modulation import ALTBOC, MBOC, Modulation, boc, bpsk

SPEED = 299792458.0
#: gain of the antenna of the receiver [dBi] by the sine of the elevation above its plane, a typical patch antenna: a choice
GAIN = ((-1.0, 0.0, 0.17, 0.5, 1.0), (-15.0, -8.0, -4.0, 1.0, 4.0))
BOLTZMANN = -228.599


@dataclass(frozen=True)
class Link:
    """Link budget of a signal."""

    power: float
    loss: float = 1.0
    temperature: float = 400.0

    def strength(self, distance, frequency, sine) -> np.ndarray:
        """Carrier-to-noise density [dB-Hz]; ``sine`` of the elevation above the plane of the antenna."""
        space = 20.0 * np.log10(4.0 * np.pi * np.asarray(distance) * np.asarray(frequency) / SPEED)
        return self.power - space + np.interp(sine, *GAIN) - self.loss - BOLTZMANN - 10.0 * np.log10(self.temperature)


def parse_modulation(text: str) -> Modulation:
    """``"BPSK(1)"``, ``"BOC(1,1)"``, ``"MBOC"``, ``"AltBOC"``; the numbers are multiples of 1.023 MHz."""
    name = str(text).replace(" ", "").upper()
    if name in ("MBOC", "MBOC(6,1,1/11)"):
        return MBOC
    if name in ("ALTBOC", "ALTBOC(15,10)"):
        return ALTBOC
    m = re.fullmatch(r"BPSK\(?([0-9.]+)\)?", name)
    if m:
        return bpsk(float(m[1]))
    m = re.fullmatch(r"BOC\(([0-9.]+),([0-9.]+)\)", name)
    if m:
        return boc(float(m[1]), float(m[2]))
    raise ValueError(f"unknown modulation {text!r}; examples: 'BPSK(1)', 'BOC(1,1)', 'MBOC', 'AltBOC'")


def register(system: str, name: str, signals: list[dict]) -> list[str]:
    """Make the signals of a constellation known to the simulator and to pygnsslab; returns their names, e.g. ``["1C", "5Q"]``."""
    known = {"band", "mode", "name", "frequency", "modulation", "power", "loss", "temperature"}
    if system not in gnss.SYSTEMS:
        gnss.add_system(system, name)
    out = []
    for s in signals:
        unknown = set(s) - known
        if unknown:
            raise ValueError(f"signal of {name!r}: unknown setting {sorted(unknown)[0]!r}; available: {', '.join(sorted(known))}")
        band, mode = str(s.get("band", "")), str(s.get("mode", ""))
        if not re.fullmatch(r"[1-9]", band) or not re.fullmatch(r"[A-Z]", mode) or "frequency" not in s:
            raise ValueError(f"signal of {name!r}: band (a digit), mode (a capital letter) and frequency are needed")
        old = gnss.FREQUENCIES[system].get(band)
        if old is not None and abs(old - float(s["frequency"])) > 1.0 and system in "GRECJIS":
            raise ValueError(f"signal of {name!r}: the band {band} of the constellation {system} has the frequency {old / 1e6:g} MHz; use another letter")
        first = out[0][0] if out else ""
        gnss.add_band(system, band, float(s["frequency"]), str(s.get("name", f"band {band}")), mode, pair_with=first if first != band else "")
        key = system + band + mode
        catalog._MODES[key] = parse_modulation(s.get("modulation", "BPSK(1)"))
        catalog.NOISE[key] = (1.0, 1.0, 1.0, 1.0)                                                # the formulas of the loops without corrections
        catalog.LINKS[key] = Link(float(s.get("power", 20.0)), float(s.get("loss", 1.0)), float(s.get("temperature", 400.0)))
        out.append(band + mode)
    if len({str(s["band"]) for s in signals}) < len({(str(s["band"]), float(s["frequency"])) for s in signals}):
        raise ValueError(f"constellation {name!r}: two signals of one band have different frequencies")
    return out
