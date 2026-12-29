"""The description of a simulation, as Python objects or as a TOML file.

A minimal file::

    [scenario]
    name = "first"
    start = 2024-04-09T00:15:00
    duration = "1h"
    interval = 30
    seed = 1

    [space]
    systems = "GE"
    orbits = "broadcast"
    nav = "BRDC00IGS_R_20241000000_01D_MN.rnx.gz"      # or "auto": download

    [[receiver]]
    name = "ZIMM"
    position = [46.8771, 7.4653, 956.4]                 # latitude, longitude [deg], ellipsoidal height [m]

Effects are changed with ``[effects.<name>]`` for all receivers or ``[receiver.effects.<name>]`` for one, and switched off with
``enabled = false``.  ``docs/guide.md`` explains all settings.
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pygnsslab.coords import geodetic_to_ecef

from ..randomness import RandomStreams
from ..receiver.profiles import Profile, profile
from ..signals.custom import register
from ..space.constellation import Constellation

#: effects that a simulation has unless they are switched off, by the level of detail
DEFAULT_EFFECTS = {
    "basic": ("group-delay", "shapiro", "troposphere", "ionosphere", "signal-strength", "noise"),
    "geodetic": ("group-delay", "shapiro", "troposphere", "ionosphere", "signal-strength", "noise", "satellite-antenna", "receiver-antenna",
                 "phase-windup", "solid-earth-tide", "pole-tide", "satellite-bias", "receiver-bias"),
    "realistic": ("group-delay", "beidou2-code-variation", "shapiro", "troposphere", "turbulence", "ionosphere", "signal-strength", "tracking-noise", "multipath-random",
                  "satellite-antenna", "receiver-antenna", "phase-windup", "solid-earth-tide", "pole-tide", "satellite-bias", "receiver-bias"),
}

#: signals that are simulated if the scenario does not name others: band and tracking attribute of RINEX 3
DEFAULT_SIGNALS = {
    "G": ["1C", "2W"],
    "E": ["1C", "5Q"],
    "C": ["2I", "6I"],
    "R": ["1C", "2C"],
    "J": ["1C", "5Q"],
    "I": ["5A"],
    "S": ["1C"],
}

#: files that ``[products]`` can name
PRODUCT_FILES = ("nav", "sp3", "clk", "bia", "erp", "att", "ionex", "ssr", "rtcm", "met", "nmea", "snr", "has", "sbas")

_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}


def seconds_of(value) -> float:
    """Seconds of a duration: a number or a text such as ``"30s"``, ``"90min"``, ``"24h"``, ``"2d"``."""
    if isinstance(value, (int, float)):
        return float(value)
    m = re.fullmatch(r"\s*([0-9.]+)\s*(s|min|h|d)\s*", str(value))
    if not m:
        raise ValueError(f"{value!r} is not a duration; examples: 3600, '90min', '24h'")
    return float(m[1]) * _UNITS[m[2]]


@dataclass
class Space:
    """The satellites.  ``orbits`` names the source of the truth: ``"broadcast"`` or ``"precise"``."""

    systems: str = "GE"
    orbits: str = "broadcast"
    #: files, a list of files, or "auto" for a download
    nav: str | list = "auto"
    sp3: str | list = "auto"
    clk: str | list = "auto"
    #: "source": the clocks of the orbit source; "simulated": clocks with the noise of the real ones, see :mod:`pygnsssim.space.clocks`
    clocks: str = "source"
    ionex: str | list = "auto"
    antex: str | list = "auto"
    #: attitude quaternions (ORBEX), biases (SINEX-BIAS), Earth rotation parameters; "none": nominal attitude, no biases, no polar motion
    attitude: str | list = "auto"
    bias: str | list = "auto"
    erp: str | list = "auto"
    #: analysis centre of downloaded products
    center: str = "COD"
    exclude: list = field(default_factory=list)


@dataclass
class Products:
    """What the user of the simulated data knows: product files, with errors if wanted."""

    #: "nav", "sp3", "clk", "bia", "erp", "att" (ORBEX), "ionex"; "ssr" (corrections to the broadcast ephemerides, RTCM 3);
    #: for every receiver "rtcm" (stream of a base station), "met" (meteorological data), "nmea" (true positions),
    #: "snr" (strength and direction of the satellites for gnssrefl); "has" (pages of the Galileo High Accuracy Service), "sbas" (messages for RTKLIB)
    files: list = field(default_factory=list)
    #: "exact", "final", "rapid", "ultra-observed", "ultra-predicted", or settings of :class:`pygnsssim.products.errors.Accuracy`
    accuracy: str | dict = "exact"
    orbit_interval: float = 900.0
    clock_interval: float = 30.0
    #: interval of the corrections of orbits and clocks in "ssr" [s]
    ssr_interval: float = 5.0

    def __post_init__(self):
        self.files = [self.files] if isinstance(self.files, str) else list(self.files)
        self.orbit_interval, self.clock_interval = seconds_of(self.orbit_interval), seconds_of(self.clock_interval)
        self.ssr_interval = seconds_of(self.ssr_interval)
        for f in self.files:
            if f not in PRODUCT_FILES:
                raise ValueError(f"[products]: unknown file {f!r}; available: {', '.join(PRODUCT_FILES)}")


@dataclass
class Platform:
    """A moving body with antennas and, if wanted, an inertial measurement unit (IMU)."""

    name: str = "BODY"
    #: motion on a route, see :class:`pygnsssim.motion.vehicles.Drive`: ``{vehicle = "car", route = [[lat, lon], ...], speed = 13.9}``
    motion: dict | None = None
    #: instead of ``motion``: a file or a list of points, as for a receiver
    trajectory: str | list | None = None
    #: "motion": heading and pitch follow the velocity (for ``motion`` also the lean of the vehicle); "level": axes to the north, east, down;
    #: or rows [seconds, roll, pitch, heading] in degrees.  Columns ``roll``, ``pitch``, ``heading`` of a trajectory file are used first
    attitude: str | list = "motion"
    #: settings of :class:`pygnsssim.motion.imu.Imu`; without it there is no IMU
    imu: dict | None = None
    #: further sensors with their options, see :mod:`pygnsssim.motion.sensors`: ``{wheel = {}, barometer = {}, magnetometer = {}}``
    sensors: dict = field(default_factory=dict)

    def __post_init__(self):
        if (self.motion is None) == (self.trajectory is None):
            raise ValueError(f"platform {self.name!r}: either motion or trajectory is needed")


@dataclass
class Receiver:
    """One receiver."""

    name: str = "SIMU"
    #: latitude, longitude [deg], ellipsoidal height [m]
    position: list | None = None
    #: Earth-fixed coordinates [m], instead of ``position``
    xyz: list | None = None
    #: a file, or a list of points [seconds, latitude, longitude, height]; instead of a position
    trajectory: str | list | None = None
    #: orbit of the receiver, for a receiver on a satellite: settings of :class:`pygnsssim.space.constellation.Constellation` for one satellite
    orbit: dict | None = None
    #: name of a platform that carries the antenna, instead of a position, and the place there: forward, right, down [m]
    platform: str | None = None
    lever_arm: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: roll, pitch, heading [deg] of the antenna, on a platform relative to its axes; the mark of the antenna points forward, or to the north
    orientation: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: antenna reference point above the marker: height, east, north [m], as in RINEX
    antenna_delta: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    antenna: str = ""
    elevation_mask: float = 5.0
    #: kind of receiver, a name of :data:`pygnsssim.receiver.profiles.PROFILES` or a file that ``pygnsssim fit`` wrote: options of the effects for level "realistic"
    profile: str = "geodetic"
    #: ``{"G": ["1C", "2W"]}``; constellations that are not named have the default signals
    signals: dict = field(default_factory=dict)
    #: time constant [s] with which the receiver smooths the code with the phase; 0: not at all
    smoothing: float = 0.0
    #: settings of :class:`pygnsssim.receiver.clock.ReceiverClock`
    clock: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)

    def __post_init__(self):
        self.smoothing = seconds_of(self.smoothing)

    def marker(self) -> np.ndarray | None:
        """Earth-fixed position of a receiver at rest."""
        if self.xyz is not None:
            return np.asarray(self.xyz, dtype=float)
        if self.position is not None:
            lat, lon, h = (float(v) for v in self.position)
            return geodetic_to_ecef(np.radians(lat), np.radians(lon), h)
        return None


@dataclass
class Scenario:
    """A complete simulation."""

    name: str = "simulation"
    start: np.datetime64 = np.datetime64("2024-04-09T00:00:00", "ns")
    duration: float = 3600.0
    interval: float = 30.0
    seed: int = 1
    #: number of the repetition: the same scenario with other random numbers, in the effects that ``vary`` names, or in all
    run: int = 0
    vary: list = field(default_factory=list)
    #: "basic", "geodetic", "realistic", or "auto": geodetic if the orbits are precise.  Decides which effects are active by default
    level: str = "auto"
    #: beginning of the campaign, default: ``start``.  Everything in the surroundings that changes with time (tides, moisture, ...) counts from here
    origin: np.datetime64 | None = None
    #: number of the day in a campaign (0: no campaign): other noise, but the same satellites, biases and surroundings on every day
    day: int = 0
    space: Space = field(default_factory=Space)
    products: Products = field(default_factory=Products)
    receivers: list[Receiver] = field(default_factory=list)
    platforms: list[Platform] = field(default_factory=list)
    constellations: list[Constellation] = field(default_factory=list)
    effects: dict = field(default_factory=dict)
    #: folder of the scenario file; relative paths start there
    folder: Path = field(default_factory=Path)

    def __post_init__(self):
        self.start = np.datetime64(self.start, "ns")
        self.origin = self.start if self.origin is None else np.datetime64(self.origin, "ns")
        self.duration, self.interval = seconds_of(self.duration), seconds_of(self.interval)
        if self.interval <= 0 or self.duration < 0:
            raise ValueError("the interval must be positive and the duration must not be negative")
        if int(self.run) != self.run or self.run < 0:
            raise ValueError("[scenario]: run must be a non-negative integer")
        self.vary = [self.vary] if isinstance(self.vary, str) else list(self.vary)
        if self.level == "auto":
            self.level = "geodetic" if self.space.orbits == "precise" else "basic"
        if self.level not in DEFAULT_EFFECTS:
            raise ValueError(f"[scenario]: unknown level {self.level!r}; available: auto, {', '.join(DEFAULT_EFFECTS)}")
        if not self.receivers:
            raise ValueError("a scenario needs at least one receiver")
        names = [r.name for r in self.receivers]
        if len(set(names)) < len(names):
            raise ValueError("two receivers have the same name")
        for r in self.receivers:
            given = [k for k in ("position", "xyz", "trajectory", "platform", "orbit") if getattr(r, k) is not None]
            if len(given) != 1:
                raise ValueError(f"receiver {r.name!r}: exactly one of position, xyz, trajectory, platform and orbit is needed, not {given or 'none'}")
            if r.platform is not None and r.platform not in [p.name for p in self.platforms]:
                raise ValueError(f"receiver {r.name!r}: there is no platform {r.platform!r}")
            if r.platform is not None and any(r.antenna_delta):
                raise ValueError(f"receiver {r.name!r}: on a platform the place of the antenna is its lever_arm, not antenna_delta")
        letters = [s for c in self.constellations for s in c.system]
        if len(set(letters)) < len(letters) or set(letters) & set(self.space.systems):
            raise ValueError("every constellation needs its own letter, which is not in [space] systems")
        for c in self.constellations:
            for letter in c.system:
                if c.signals:
                    DEFAULT_SIGNALS[letter] = register(letter, c.name, c.signals)
                elif letter not in "GRECJIS":
                    raise ValueError(f"constellation {c.name!r}: signals are needed for the new letter {letter}")
        if len({p.name for p in self.platforms}) < len(self.platforms):
            raise ValueError("two platforms have the same name")

    def streams(self, name: str) -> RandomStreams:
        """Random numbers of an effect, or of ``receiver-clock``, ``satellite-clock``, ``ambiguity``, ``motion``, ``imu``, ``products``."""
        path = ("run", str(self.run), name) if self.run and (not self.vary or name in self.vary) else (name,)
        return RandomStreams(self.seed, ("day", str(self.day), *path), path) if self.day else RandomStreams(self.seed, path)

    @property
    def epochs(self) -> np.ndarray:
        """Epochs of the observations, GPS time."""
        n = int(np.floor(self.duration / self.interval + 1e-9)) + 1
        return self.start + np.round(np.arange(n) * self.interval * 1e9).astype(np.int64).astype("timedelta64[ns]")

    def path(self, name) -> Path:
        """A file of the scenario."""
        p = Path(name).expanduser()
        return p if p.is_absolute() else self.folder / p

    def profile(self, receiver: Receiver) -> Profile:
        """Clock, signals and options of the effects of this kind of receiver."""
        name = receiver.profile
        return profile(self.path(name) if str(name).endswith(".toml") else name)

    def effect_options(self, receiver: Receiver) -> dict[str, dict]:
        """Name -> options of the effects of one receiver, in no particular order."""
        out: dict[str, dict] = {n: {} for n in DEFAULT_EFFECTS[self.level]}
        if self.level == "realistic":
            for name, options in self.profile(receiver).effects.items():
                if options is None:
                    out.pop(name, None)
                else:
                    out[name] = {**out.get(name, {}), **options}
        if receiver.orbit is not None:
            for name in ("troposphere", "turbulence", "solid-earth-tide", "pole-tide"):
                out.pop(name, None)
            out["receiver-relativity"] = {}
        for source in (self.effects, receiver.effects):
            for name, options in source.items():
                options = dict(options)
                if not options.pop("enabled", True):
                    out.pop(name, None)
                else:
                    out[name] = {**out.get(name, {}), **options}
        return out

    # ---- files --------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict, folder: Path | str = ".") -> Scenario:
        """A scenario from nested dictionaries with the structure of the TOML file."""
        data = dict(data)
        head = dict(data.pop("scenario", {}))
        space = _build(Space, data.pop("space", {}), "space")
        products = _build(Products, data.pop("products", {}), "products")
        receivers = [_build(Receiver, r, "receiver") for r in data.pop("receiver", [])]
        platforms = [_build(Platform, p, "platform") for p in data.pop("platform", [])]
        constellations = [_build(Constellation, c, "constellation") for c in data.pop("constellation", [])]
        effects = dict(data.pop("effects", {}))
        if data:
            raise ValueError(f"unknown section [{next(iter(data))}]; available: scenario, space, constellation, products, platform, receiver, effects")
        known = {f.name for f in dataclasses.fields(cls)} - {"space", "products", "receivers", "platforms", "constellations", "effects", "folder"}
        for k in head:
            if k not in known:
                raise ValueError(f"[scenario]: unknown setting {k!r}; available: {', '.join(sorted(known))}")
        return cls(**head, space=space, products=products, receivers=receivers, platforms=platforms, constellations=constellations, effects=effects, folder=Path(folder))

    @classmethod
    def read(cls, path) -> Scenario:
        """A scenario from a TOML file."""
        path = Path(path)
        with open(path, "rb") as fh:
            return cls.from_dict(tomllib.load(fh), path.parent)

    def to_dict(self) -> dict:
        """The inverse of :meth:`from_dict`, with all settings."""
        head = {k: getattr(self, k) for k in ("name", "duration", "interval", "seed", "run", "vary", "day", "level")}
        head["start"], head["origin"] = str(self.start), str(self.origin)
        return {"scenario": head, "space": dataclasses.asdict(self.space), "products": dataclasses.asdict(self.products),
                "constellation": [{k: v for k, v in dataclasses.asdict(c).items() if v is not None} for c in self.constellations],
                "platform": [{k: v for k, v in dataclasses.asdict(p).items() if v is not None} for p in self.platforms],
                "receiver": [{k: v for k, v in dataclasses.asdict(r).items() if v is not None} for r in self.receivers],
                "effects": {k: dict(v) for k, v in self.effects.items()}}


def _build(cls, data: dict, section: str):
    known = [f.name for f in dataclasses.fields(cls)]
    for k in data:
        if k not in known:
            raise ValueError(f"[{section}]: unknown setting {k!r}; available: {', '.join(known)}")
    return cls(**data)
