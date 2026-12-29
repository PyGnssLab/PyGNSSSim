"""The product files of a simulation."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

from . import files
from .errors import ProductOrbits, biased


class ProductSet:
    """What the user of the simulated observations knows about satellites, clocks and biases."""

    def __init__(self, world, streams):
        self.world, self.config, self._streams = world, world.scenario.products, streams

    @cached_property
    def orbits(self) -> ProductOrbits:
        """Orbits and clocks with the errors of the product; same interface as the truth."""
        return ProductOrbits(self.world.orbits, self.config.accuracy, self.world.scenario.epochs, self._streams)

    @cached_property
    def bias(self):
        """Biases with the errors of the product, or ``None``."""
        return biased(self.world.bias, self.orbits.accuracy, self._streams) if self.world.bias is not None else None

    def _epochs(self, interval: float, margin: float) -> np.ndarray:
        """Multiples of ``interval`` [s] that cover the scenario and ``margin`` [s] on both sides, as far as the truth has satellites."""
        e = self.world.scenario.epochs
        day = e[0].astype("datetime64[D]").astype("datetime64[ns]")
        first = np.floor(((e[0] - day).astype(np.int64) / 1e9 - margin) / interval)
        last = np.ceil(((e[-1] - day).astype(np.int64) / 1e9 + margin) / interval)
        t = day + np.round(np.arange(first, last + 1) * interval * 1e9).astype(np.int64).astype("timedelta64[ns]")
        names = self.world.satellites
        known = np.array([np.isfinite(self.world.orbits.state(names, x)[0]).any() for x in t])
        ends = np.flatnonzero(known)
        return t[ends[0]: ends[-1] + 1]

    def write(self, folder) -> list[Path]:
        """Write the files that the scenario names."""
        folder, scenario = Path(folder), self.world.scenario
        stem, names, out = scenario.name, self.world.satellites, []
        precise = getattr(self.world.orbits, "reference_point", "COM") == "COM"
        for kind in self.config.files:
            path = folder / f"{stem}.{ {'nav': 'nav', 'sp3': 'sp3', 'clk': 'clk', 'bia': 'bia', 'erp': 'erp'}[kind]}"
            if kind in ("sp3", "clk", "bia") and not precise:
                raise ValueError(f"[products]: {kind!r} belongs to precise orbits; broadcast orbits are described by 'nav'")
            if kind == "nav":
                out.append(files.write_nav(path, self.world.nav, [s for s in self.world.nav.satellites if s[0] in scenario.space.systems]))
            elif kind == "sp3":
                out.append(files.write_sp3(path, self.orbits, names, self._epochs(self.config.orbit_interval, 6 * self.config.orbit_interval)))
            elif kind == "clk":
                out.append(files.write_clk(path, self.orbits, names, self._epochs(self.config.clock_interval, self.config.clock_interval)))
            elif kind == "bia" and self.bias is not None:
                e = scenario.epochs
                out.append(files.write_bias(path, self.bias, e[0].astype("datetime64[D]"), e[-1].astype("datetime64[D]") + np.timedelta64(1, "D"),
                                            self.world.antex))
            elif kind == "erp" and self.world.erp is not None:
                out.append(files.write_erp(path, self.world.erp))
        return out
