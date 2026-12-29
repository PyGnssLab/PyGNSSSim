"""The data that all receivers of a simulation share: orbits, atmosphere products and other files.

Files that the scenario names are read from its folder; ``"auto"`` downloads them with pygnsslab.  Every file that was used is
listed with a checksum, so a simulation can be repeated.
"""

from __future__ import annotations

import hashlib
import warnings
from functools import cached_property
from pathlib import Path

import numpy as np
from pygnsslab import io

from .scenario.config import Scenario
from .space import orbits as orbit_sources
from .space.constellation import CombinedOrbits


class World:
    """Data of a scenario, loaded when they are needed."""

    def __init__(self, scenario: Scenario, orbits=None):
        self.scenario = scenario
        #: file name -> checksum of the files that were read
        self.files: dict[str, str] = {}
        #: messages about data that are missing, each one once
        self.messages: list[str] = []
        if orbits is not None:
            self.__dict__["orbits"] = orbits

    def warn(self, text: str) -> None:
        """Report missing data; the same message is shown once."""
        if text not in self.messages:
            self.messages.append(text)
            warnings.warn(text, stacklevel=3)

    # ---- files ----------------------------------------------------------
    @cached_property
    def downloader(self):
        from pygnsslab.download import Downloader

        return Downloader()

    @property
    def days(self) -> list[np.datetime64]:
        """The days of the scenario."""
        e = self.scenario.epochs
        first, last = e[0].astype("datetime64[D]"), e[-1].astype("datetime64[D]")
        return list(np.arange(first, last + np.timedelta64(1, "D")))

    def _files(self, value, download) -> list[Path]:
        if value == "auto":
            found = [Path(p) for day in self.days for p in np.atleast_1d(np.array(download(day), dtype=object))]
            paths = list(dict.fromkeys(found))
        else:
            paths = [self.scenario.path(p) for p in ([value] if isinstance(value, (str, Path)) else value)]
        for p in paths:
            if not p.is_file():
                raise FileNotFoundError(f"{p} not found")
            self.files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return paths

    # ---- satellites -----------------------------------------------------
    @cached_property
    def nav(self):
        """Broadcast navigation data."""
        return io.read_rinex_nav(*self._files(self.scenario.space.nav, lambda day: self.downloader.nav(day)))

    @cached_property
    def orbits(self):
        """Orbits and clocks of the truth, with those of own constellations."""
        own = [self._constellation(c) for c in self.scenario.constellations]
        sources = [self._gnss(), *own] if self.scenario.space.systems else own
        if not sources:
            raise ValueError("[space]: no systems and no constellation")
        return sources[0] if len(sources) == 1 else CombinedOrbits(sources)

    def _constellation(self, config):
        """An own constellation with simulated clocks."""
        from .receiver.clock import Oscillator
        from .space.clocks import SimulatedClocks

        source = config.orbits(self.scenario, self.erp if self.scenario.space.erp != "auto" else None)
        if config.tle or config.almanac:
            path = self.scenario.path(config.tle or config.almanac)
            self.files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if config.clock == "none":
            return source
        kind = Oscillator(**config.clock) if isinstance(config.clock, dict) else config.clock
        return SimulatedClocks(source, self.scenario.epochs, self.scenario.streams("satellite-clock"), dict.fromkeys(source.satellites, kind))

    def _gnss(self):
        """The satellites of the constellations that exist."""
        s = self.scenario.space
        if s.orbits == "broadcast":
            source = orbit_sources.broadcast(self.nav)
        elif s.orbits == "precise":
            sp3 = self._files(s.sp3, lambda day: self.downloader.sp3(day, ac=s.center, neighbours=True))
            clk = self._files(s.clk, lambda day: self.downloader.clk(day, ac=s.center)) if s.clk else None
            source = orbit_sources.precise(sp3, clk)
        else:
            raise ValueError(f"[space]: unknown orbits {s.orbits!r}: 'broadcast' or 'precise'")
        if not orbit_sources.covers(source, self.scenario.epochs):
            raise ValueError("the orbits do not cover the time of the scenario")
        if s.clocks == "simulated":
            from .space.clocks import SimulatedClocks

            types = {}
            for sat in orbit_sources.satellites_of(source):
                antenna = self.antex.satellite(sat, self.scenario.epochs[0])
                types[sat] = antenna.type.strip() if antenna is not None else ""
            source = SimulatedClocks(source, self.scenario.epochs, self.scenario.streams("satellite-clock"), types)
        elif s.clocks != "source":
            raise ValueError(f"[space]: unknown clocks {s.clocks!r}: 'source' or 'simulated'")
        return source

    @cached_property
    def satellites(self) -> list[str]:
        """Satellites of the wanted constellations."""
        s = self.scenario.space
        letters = s.systems + "".join(c.system for c in self.scenario.constellations)
        return [x for x in orbit_sources.satellites_of(self.orbits) if x[0] in letters and x not in s.exclude]

    @cached_property
    def channels(self) -> dict[str, int]:
        """Frequency channels of the GLONASS satellites."""
        return self.nav.glonass_channels() if "R" in self.scenario.space.systems else {}

    @cached_property
    def antex(self):
        """Antenna calibrations: one file, or one with the receivers and one with the satellites."""
        s = self.scenario.space
        paths = self._files(s.antex, lambda day: self.downloader.antex(day))
        if len(paths) > 1 and s.antex != "auto":
            return io.CombinedAntex(io.read_antex(paths[0]), io.read_antex(paths[1]))
        return io.read_antex(paths[0])

    def satellite_type(self, sat: str) -> str:
        """Type of a satellite in the antenna file, empty if it is unknown."""
        if any(sat[0] in c.system for c in self.scenario.constellations):
            return ""
        antenna = self.antex.satellite(sat, self.scenario.epochs[0])
        return antenna.type.strip() if antenna is not None else ""

    def _optional(self, name: str, download, read):
        value = getattr(self.scenario.space, name)
        return None if value in ("none", "", None) else read(*self._files(value, download))

    @cached_property
    def attitude(self):
        """Attitude quaternions, or ``None``."""
        if self.scenario.space.attitude == "auto" and self.scenario.space.orbits != "precise":
            return None                                             # the products of the day belong to precise orbits
        return self._optional("attitude", lambda day: self.downloader.attitude(day, ac=self.scenario.space.center), io.read_orbex)

    @cached_property
    def bias(self):
        """Biases of the satellites that belong to the precise clocks, or ``None``."""
        if self.scenario.space.orbits != "precise":
            return None
        return self._optional("bias", lambda day: self.downloader.bias(day, ac=self.scenario.space.center), io.read_bias)

    @cached_property
    def erp(self):
        """Earth rotation parameters, or ``None``."""
        return self._optional("erp", lambda day: self.downloader.erp(day, ac=self.scenario.space.center), io.read_erp)

    def sun(self, links) -> np.ndarray:
        """Earth-fixed positions of the Sun at the epochs of ``links``; computed once."""
        if "_sun" not in self.__dict__:
            from .space.attitude import sun_positions

            erp = self.erp if self.scenario.space.erp != "auto" or self.scenario.level == "geodetic" else None
            self._sun = sun_positions(links, erp)
        return self._sun

    # ---- atmosphere -----------------------------------------------------
    def klobuchar(self) -> tuple[np.ndarray, np.ndarray]:
        """Coefficients of the broadcast ionosphere model."""
        value = self.nav.klobuchar("G")
        if value is None:
            raise ValueError("the navigation file has no coefficients of the ionosphere model")
        return value

    def ionex(self):
        """Maps of the electron content."""
        if "_ionex" not in self.__dict__:
            paths = self._files(self.scenario.space.ionex, lambda day: self.downloader.ionex(day, ac=self.scenario.space.center))
            maps = [io.read_ionex(p) for p in paths]
            first = maps[0]
            for other in maps[1:]:
                keep = other.epochs > first.epochs[-1]
                first = io.ionex.Ionex(np.concatenate([first.epochs, other.epochs[keep]]), first.lats, first.lons,
                                       np.concatenate([first.tec, other.tec[keep]]), None, first.height, first.base_radius)
            self._ionex = first
        return self._ionex

    def nequick(self):
        """The model NeQuick G with the official data files, which are downloaded once."""
        if "_nequick" not in self.__dict__:
            from .propagation.nequick import load

            self._nequick = load(self.downloader)
        return self._nequick

    def troposphere(self, name):
        """A troposphere model by its name in pygnsslab, or an object that is one already."""
        if hasattr(name, "delay"):
            return name
        from pygnsslab.pipeline import troposphere_model

        e = self.scenario.epochs
        return troposphere_model(name, date=self.days[0], downloader=self.downloader, start=e[0], end=e[-1])
