"""The engine: runs all effects and assembles the observations.

The observations of a receiver r, a satellite s and a signal with the wavelength lambda are ::

    P = rho + c (dt_r - dt_s) + (sum of the effects on the code)
    L = rho + c (dt_r - dt_s) + (sum of the effects on the phase) + lambda N          [m], written in cycles
    D = -(rate of L) / lambda                                                          [Hz]

with the distance ``rho`` between the satellite at the time of transmission and the antenna at the time of reception and the
offsets ``dt`` of the clocks from GPS time.  ``docs/conventions.md`` explains the signs.

References
----------
* Hauschild (2017a): basic observation equations

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C
from pygnsslab.coords import ecef_to_geodetic
from pygnsslab.io import write_rinex_obs
from pygnsslab.io.rinex_obs import ObsData

from . import __version__, effects
from .geometry import RATE_STEP, observe
from .motion.trajectory import Static, Waypoints, read_trajectory
from .products.collection import ProductSet
from .randomness import RandomStreams
from .receiver.clock import ReceiverClock
from .receiver.profiles import profile
from .scenario.config import DEFAULT_SIGNALS, Receiver, Scenario
from .signals.catalog import sends
from .truth import Truth
from .world import World


@dataclass
class ReceiverData:
    """Result for one receiver."""

    config: Receiver
    observations: ObsData
    truth: Truth


class Simulation:
    """Result of a scenario: observations and truth by the name of the receiver."""

    def __init__(self, scenario: Scenario, world: World, receivers: dict[str, ReceiverData]):
        self.scenario, self.world, self.receivers = scenario, world, receivers

    def __getitem__(self, name: str) -> ReceiverData:
        return self.receivers[name]

    def __iter__(self):
        return iter(self.receivers.values())

    @cached_property
    def products(self) -> ProductSet:
        """Orbits, clocks and biases as the user knows them."""
        return ProductSet(self.world, RandomStreams(self.scenario.seed).child("products"))

    @property
    def first(self) -> ReceiverData:
        """The first (or only) receiver."""
        return next(iter(self.receivers.values()))

    def write(self, folder=".", truth: str = "npz", version: float = 3.05) -> list[Path]:
        """Write a RINEX observation file and a truth file for every receiver, the product files that the scenario names, and a record of the
        simulation (``.json``).

        ``truth``: ``"npz"``, ``"csv"`` or ``"none"``.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        out = []
        for name, data in self.receivers.items():
            stem = f"{self.scenario.name}_{name}"
            out.append(write_rinex_obs(data.observations, folder / f"{stem}.rnx", version, f"pygnsssim {__version__}", "PyGNSSLab"))
            if truth != "none":
                out.append(data.truth.write(folder / f"{stem}_truth.{truth}"))
        out += self.products.write(folder)
        record = {"program": f"pygnsssim {__version__}", "numpy": np.__version__, "scenario": self.scenario.to_dict(), "input": self.world.files,
                  "messages": self.world.messages}
        path = folder / f"{self.scenario.name}.json"
        path.write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        return [*out, path]


def simulate(scenario, without: tuple[str, ...] = (), world: World | None = None) -> Simulation:
    """Simulate all receivers of a scenario.

    Parameters
    ----------
    scenario : a :class:`~pygnsssim.scenario.config.Scenario`, a dictionary with the same structure, or a TOML file
    without : names of effects to leave out, for comparisons; also ``"receiver-clock"``
    world : data that are loaded already
    """
    if isinstance(scenario, (str, Path)):
        scenario = Scenario.read(scenario)
    elif isinstance(scenario, dict):
        scenario = Scenario.from_dict(scenario)
    known = {"receiver-clock", *effects.names()}
    for name in without:
        if name not in known:
            raise ValueError(f"unknown effect {name!r}; available: {', '.join(sorted(known))}")
    world = world or World(scenario)
    streams = RandomStreams(scenario.seed)
    return Simulation(scenario, world, {r.name: _receiver(scenario, world, r, streams, without) for r in scenario.receivers})


def _trajectory(scenario: Scenario, receiver: Receiver):
    marker = receiver.marker()
    if marker is not None:
        return Static(marker)
    if isinstance(receiver.trajectory, (str, Path)):
        return read_trajectory(scenario.path(receiver.trajectory), scenario.start)
    if hasattr(receiver.trajectory, "state"):
        return receiver.trajectory
    t, lat, lon, h = np.array(receiver.trajectory, dtype=float).T
    return Waypoints(t, np.radians(lat), np.radians(lon), h)


def _offset(xyz: np.ndarray, enu: np.ndarray) -> np.ndarray:
    """A constant local vector (east, north, up) as Earth-fixed vectors at the positions (E, 3)."""
    if not enu.any():
        return np.zeros_like(xyz)
    lat, lon, _ = ecef_to_geodetic(xyz)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    e, n, u = enu
    return np.column_stack([-so * e - sl * co * n + cl * co * u, co * e - sl * so * n + cl * so * u, cl * n + sl * u])


def _receiver(scenario: Scenario, world: World, receiver: Receiver, streams: RandomStreams, without) -> ReceiverData:
    epochs = scenario.epochs
    seconds = (epochs - epochs[0]).astype(np.int64) / 1e9
    chain = [effects.create(n, o) for n, o in scenario.effect_options(receiver).items() if n not in without]
    chain.sort(key=lambda e: (effects.STAGES.index(e.stage), e.name))
    for e in chain:
        e.prepare(world, receiver)

    settings = {**(profile(receiver.profile).clock if scenario.level == "realistic" else {}), **receiver.clock}
    clock = ReceiverClock(**settings) if "receiver-clock" not in without else ReceiverClock(None)
    offset, drift = clock.simulate(seconds, streams("receiver-clock", receiver.name))
    path = _trajectory(scenario, receiver)
    delta = np.array([receiver.antenna_delta[1], receiver.antenna_delta[2], receiver.antenna_delta[0]], dtype=float)
    movers = [e for e in chain if e.stage == "site"]

    def position(shift: float) -> tuple[np.ndarray, np.ndarray]:
        xyz, velocity = path.state(seconds - offset + shift)
        moved = xyz + _offset(xyz, delta)
        for e in movers:
            moved = moved + e.displacement(epochs + np.round((shift - offset) * 1e9).astype("timedelta64[ns]"), xyz)
        return moved, velocity

    signals = {s: receiver.signals.get(s, DEFAULT_SIGNALS[s]) for s in dict.fromkeys(x[0] for x in world.satellites)}
    signals = {s: list(v) for s, v in signals.items() if v}
    satellites = [s for s in world.satellites if s[0] in signals]
    now, before, after = observe(world.orbits, satellites, signals, epochs, offset, position, receiver.name,
                                 np.radians(receiver.elevation_mask), world.channels)

    truth = Truth(now, offset, drift)
    lost = np.isnan(now.frequency) | ~_sent(world, now)
    slip = np.zeros(now.shape)
    flag = np.zeros(now.shape, dtype=bool)
    for links, sign in ((now, 0.0), (before, -1.0), (after, 1.0)):
        links.cn0 = np.zeros(links.shape)
        base = {"range": links.distance, "receiver-clock": C * (offset + sign * RATE_STEP * drift)[links.epoch_index],
                "satellite-clock": -C * links.sat_clock, "relativistic-clock": -C * links.sat_clock_relativistic}
        if links is now:
            truth.code.update(base)
            truth.phase.update(base)
        else:
            for name, v in base.items():
                truth.rate[name] = truth.rate.get(name, 0.0) + sign * v / (2.0 * RATE_STEP)

    for effect in chain:
        if effect.stage == "site":
            continue
        random = streams.child(effect.name, receiver.name)
        c = effect(now, random)
        if effect.deterministic:
            a, b = effect(before, random), effect(after, random)
            if a.phase is not None:
                truth.rate[effect.name] = (b.phase - a.phase) / (2.0 * RATE_STEP)
        elif c.rate is not None:
            truth.rate[effect.name] = c.rate
        if c.code is not None:
            truth.code[effect.name] = c.code
        if c.phase is not None:
            truth.phase[effect.name] = c.phase
        if c.cn0 is not None:
            for links in (now, before, after):
                links.cn0 = links.cn0 + _columns(c.cn0, now.shape)
        if c.lost is not None:
            lost = lost | _columns(c.lost, now.shape)
        if c.slip is not None:
            slip = slip + _columns(c.slip, now.shape)
            flag = flag | _columns(c.flag if c.flag is not None else np.asarray(c.slip) != 0, now.shape)

    truth.lost, truth.slip, truth.flag = lost, slip, flag
    truth.ambiguity = _ambiguities(now, lost, slip, streams.child("ambiguity", receiver.name))
    if receiver.smoothing > 0.0:
        truth.code["smoothing"] = _smoothing(truth, receiver.smoothing)
    return ReceiverData(receiver, _observations(world, receiver, truth), truth)


def _smoothing(truth: Truth, constant: float) -> np.ndarray:
    """Change of the code [m] if the receiver smooths it with the phase: a recursive filter with the weight interval / ``constant``, which starts anew
    after every interruption and slip (Hauschild, 2017b)."""
    links = truth.links
    code, phase = truth.total("code"), truth.total("phase") + truth.ambiguity * truth.wavelength
    out = np.zeros(links.shape)
    t = links.seconds
    for j in range(len(links.satellites)):
        rows = links.rows_of_satellite(j)
        k = links.epoch_index[rows]
        for i in range(links.shape[1]):
            value, count = 0.0, 0
            for a, r in enumerate(rows):
                if truth.lost[r, i] or not np.isfinite(phase[r, i]):
                    count = 0
                    continue
                if count == 0 or k[a] != k[a - 1] + 1 or truth.slip[r, i] != 0:
                    value, count = code[r, i], 1
                    continue
                count += 1
                weight = max(1.0 / count, min((t[k[a]] - t[k[a - 1]]) / constant, 1.0))
                value = weight * code[r, i] + (1.0 - weight) * (value + phase[r, i] - phase[rows[a - 1], i])
                out[r, i] = value - code[r, i]
    return out


def _sent(world: World, links) -> np.ndarray:
    """Which signals the satellites send, by their type in the antenna file (from the level "geodetic" on)."""
    out = np.ones(links.shape, dtype=bool)
    if world.scenario.level == "basic":
        return out
    for j, sat in enumerate(links.satellites):
        antenna = world.antex.satellite(sat, links.epochs[0])
        for i, signal in enumerate(links.signals[sat[0]]):
            if antenna is not None and not sends(antenna.type.strip(), signal):
                out[links.rows_of_satellite(j), i] = False
    return out


def _columns(value: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    value = np.asarray(value)
    return np.broadcast_to(value if value.ndim == 2 else value[:, None], shape)


def _ambiguities(links, lost, slip, random) -> np.ndarray:
    """Ambiguities [cycles]: a random integer for every uninterrupted arc, changed by the slips."""
    out = np.full(links.shape, np.nan)
    n = links.epochs.size
    for j, sat in enumerate(links.satellites):
        rows = links.rows_of_satellite(j)
        if not rows.size:
            continue
        k = links.epoch_index[rows]
        for i, signal in enumerate(links.signals[sat[0]]):
            seen = np.zeros(n, dtype=bool)
            seen[k] = ~lost[rows, i]
            if not seen.any():
                continue
            start = seen & ~np.concatenate([[False], seen[:-1]])
            # one number per epoch, so that the ambiguity of an arc does not depend on the other arcs
            numbers = random(sat, signal).integers(-10**6, 10**6, size=n, endpoint=True)
            first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
            jumps = np.zeros(n)
            jumps[k] = slip[rows, i]
            jumps[start] = 0.0                                                 # a new arc has a new number anyway
            total = np.cumsum(jumps)
            value = numbers[first] + total - total[first]
            out[rows, i] = np.where(seen[k], value[k], np.nan)
    return out


def _observations(world: World, receiver: Receiver, truth: Truth) -> ObsData:
    links = truth.links
    code, phase, rate = truth.total("code"), truth.total("phase"), truth.total("rate")
    keep = ~truth.lost
    observed = {
        "C": np.where(keep, code, np.nan),
        "L": np.where(keep, phase / truth.wavelength + truth.ambiguity, np.nan),
        "D": np.where(keep, -rate / truth.wavelength, np.nan),
        "S": np.where(keep, links.cn0, np.nan),
    }
    values: dict[str, np.ndarray] = {}
    lli: dict[str, np.ndarray] = {}
    for letter, names in links.signals.items():
        rows = links.system == letter
        for i, name in enumerate(names):
            for kind, v in observed.items():
                values.setdefault(kind + name, np.full(len(links), np.nan))[rows] = v[rows, i]
            lli.setdefault("L" + name, np.zeros(len(links), dtype=int))[rows] = truth.flag[rows, i] & keep[rows, i]
    order = sorted(values, key=lambda c: (c[1:], "CLDS".index(c[0])))
    approximate = np.round(links.receiver_xyz[0])                                   # to the metre: the truth is not in the file
    header = {
        "marker_name": receiver.name, "approx_position": approximate, "antenna_delta": np.asarray(receiver.antenna_delta, dtype=float),
        "antenna_type": receiver.antenna, "receiver_type": "SIMULATED", "receiver_version": __version__, "agency": "PyGNSSLab",
        "observer": "simulation", "signal_strength_unit": "DBHZ", "leap_seconds": int(gtime.gpst_minus_utc(links.epochs[0])),
        "comments": ["SIMULATED DATA, NOT MEASURED"],
        "glonass_slots": {s: c for s, c in world.channels.items() if s in links.satellites},
        "phase_shifts": {(s, "L" + n): 0.0 for s, names in links.signals.items() for n in names},
    }
    if "R" in links.signals:
        header["glonass_code_phase_bias"] = {f"C{n}": 0.0 for n in links.signals["R"]}
    ok = np.zeros(len(links), dtype=bool)
    for v in values.values():
        ok |= np.isfinite(v)
    return ObsData.from_records(links.epochs[links.epoch_index][ok], links.names[ok], {c: values[c][ok] for c in order},
                                {c: v[ok] for c, v in lli.items()}, **header)
