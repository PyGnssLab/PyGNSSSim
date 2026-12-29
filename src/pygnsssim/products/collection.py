"""The product files of a simulation."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from ..space.faults import faults_of, faulty_navigation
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
    def nav(self):
        """Broadcast ephemerides, with the marks and errors of faulty satellites."""
        return faulty_navigation(self.world.nav, faults_of(self.world.scenario, self.world.satellites), self.world.scenario.epochs)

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
        precise = getattr(self.world.orbits, "reference_point", "COM") == "COM" or not scenario.space.systems                # only own satellites
        for kind in self.config.files:
            path = folder / f"{stem}.{ {'att': 'obx', 'ionex': 'inx'}.get(kind, kind)}"
            if kind in ("sp3", "clk", "bia") and not precise:
                raise ValueError(f"[products]: {kind!r} belongs to precise orbits; broadcast orbits are described by 'nav'")
            if kind == "nav":
                out.append(files.write_nav(path, self.nav, [s for s in self.nav.satellites if s[0] in scenario.space.systems]))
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
            elif kind == "att":
                out.append(files.write_orbex(path, self._epochs(self.config.clock_interval, self.config.clock_interval), names, self._axes))
            elif kind == "ionex":
                out.append(self._ionex(path))
        return out

    def _axes(self, t):
        """Body axes of all satellites at an epoch, as the simulation uses them."""
        from ..space.attitude import nominal_axes

        names = self.world.satellites
        pos, _, vel = self.world.orbits.state(names, t, velocity=True)
        sun = sun_moon_ecef(t, self.world.erp.at(t)[2] if self.world.erp is not None else 0.0)[0]
        axes = nominal_axes(self.world, names, pos, vel, np.tile(sun, (len(names), 1)), np.full(len(names), t))
        if self.world.attitude is not None:
            given = self.world.attitude.axes(names, t)
            ok = np.isfinite(given[0]).all(axis=1) & np.isfinite(given[2]).all(axis=1)
            for mine, other in zip(axes, given, strict=True):
                mine[ok] = other[ok]
        return axes

    def _ionex(self, path) -> Path:
        """Maps of the ionosphere of the simulation every hour, 2.5 by 5 degrees."""
        from ..effects import create
        from ..propagation.atmosphere import vertical_content

        scenario = self.world.scenario
        options = scenario.effect_options(scenario.receivers[0])
        if "ionosphere" not in options:
            raise ValueError("[products]: 'ionex' needs the effect 'ionosphere'")
        effect = create("ionosphere", options["ionosphere"])
        effect.prepare(self.world, scenario.receivers[0])
        first, last = scenario.epochs[0].astype("datetime64[h]"), scenario.epochs[-1].astype("datetime64[h]") + np.timedelta64(1, "h")
        epochs = np.arange(first, last + np.timedelta64(1, "h")).astype("datetime64[ns]")
        lats, lons = np.arange(87.5, -87.6, -2.5), np.arange(-180.0, 180.1, 5.0)
        lat, lon = (np.radians(v).ravel() for v in np.meshgrid(lats, lons, indexing="ij"))
        tec = np.array([vertical_content(effect, t, lat, lon).reshape(lats.size, lons.size) for t in epochs])
        return files.write_ionex(path, epochs, lats, lons, tec)
