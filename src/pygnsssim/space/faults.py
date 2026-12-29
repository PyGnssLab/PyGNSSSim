"""Faults of satellites: clocks that jump or drift, manoeuvres, wrong ephemerides, faulty signals.

A fault begins at a moment and lasts for some time.  Its size is ``size + rate t + acceleration t^2 / 2`` with the time t since its beginning.

==============  ==========================================================================================================
kind            what happens
==============  ==========================================================================================================
``clock``       code and phase of all signals change by the size [m]: the clock of the satellite jumps or drifts
``orbit``       the satellite moves by the size [m] in the ``direction`` (radial, along-track, cross-track), while its ephemeris does not know it
``code``        only the code changes, for all or some ``signals``
``divergence``  code and phase change in opposite directions
``silent``      the satellite does not send
``ephemeris``   the navigation file has a wrong orbit in the ``direction`` "radial", "along" or "cross"; the observations are right
==============  ==========================================================================================================

The faults belong to the satellites, all receivers see them.  With ``alert`` the navigation file says that the satellite is unhealthy from so many seconds
after the beginning; ephemerides in a file are valid for an hour or two, so that the mark covers the whole time of those that are used in the interval.

Faults at random are described by rates, as in the integrity support message of advanced RAIM: the number of faults of one satellite (or of all satellites of a
constellation together) per hour, and their mean duration.  The probability that a satellite is faulty at a moment is the product of both.

References
----------
* Yan et al. (2026): prior probabilities of satellite and constellation faults, table 3
* IS-GPS-200N (2022): ephemeris parameters, 20.3.3.4.3; health, 20.3.3.3.1.4

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..effects import Contribution, Effect, register

KINDS = ("clock", "orbit", "code", "divergence", "silent", "ephemeris")


@dataclass
class Fault:
    """One fault; ``satellites``: names, letters of constellations, or ``"*"``."""

    satellites: list[str]
    kind: str = "clock"
    start: float = 0.0
    duration: float = np.inf
    size: float = 0.0
    rate: float = 0.0
    acceleration: float = 0.0
    direction: object = None
    signals: list[str] = field(default_factory=lambda: ["*"])
    alert: float | None = None

    def __post_init__(self):
        if isinstance(self.satellites, str):
            self.satellites = [self.satellites]
        if isinstance(self.signals, str):
            self.signals = [self.signals]
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind of fault {self.kind!r}; available: {', '.join(KINDS)}")
        if self.kind != "silent" and not (self.size or self.rate or self.acceleration):
            raise ValueError(f"a fault of the kind {self.kind!r} needs a size, a rate or an acceleration")
        if self.kind == "ephemeris":
            self.direction = self.direction or "along"
            if self.direction not in ("radial", "along", "cross"):
                raise ValueError("the direction of a wrong ephemeris is 'radial', 'along' or 'cross'")
        elif self.kind == "orbit":
            v = np.asarray([0.0, 1.0, 0.0] if self.direction is None else self.direction, dtype=float)
            if v.shape != (3,) or not v.any():
                raise ValueError("the direction of an orbit fault has three numbers: radial, along-track, cross-track")
            self.direction = v / np.linalg.norm(v)
        if not self.duration > 0:
            raise ValueError("the duration of a fault must be positive")

    def concerns(self, sat: str) -> bool:
        return any(s in ("*", sat, sat[0]) for s in self.satellites)

    def active(self, seconds) -> np.ndarray:
        s = np.asarray(seconds, dtype=float)
        return (s >= self.start) & (s < self.start + self.duration)

    def value(self, seconds) -> np.ndarray:
        """Size [m] at a time of the scenario, zero outside of the fault."""
        t = np.asarray(seconds, dtype=float) - self.start
        return np.where(self.active(seconds), self.size + self.rate * t + 0.5 * self.acceleration * t**2, 0.0)


def random_faults(streams, satellites: list[str], duration: float, rate: float = 1e-5, constellation_rate: float = 0.0, length: float = 3600.0, kinds: list | None = None,
                  size: tuple[float, float] = (5.0, 100.0), alert: float | None = None) -> list[Fault]:
    """Faults at random times (Poisson process) with exponentially distributed durations.

    ``rate``: faults of one satellite per hour, ``constellation_rate``: of a whole constellation; ``length``: mean duration [s]; ``kinds``: they are equally likely;
    ``size``: smallest and largest size [m], uniform in the logarithm, with random sign.  Faults that began before the scenario are included.
    """
    kinds = list(kinds or ["clock"])
    low, high = (float(v) for v in size)
    if not 0 < low <= high:
        raise ValueError("faults at random: size = [smallest, largest], both positive")
    out = []
    before = 10.0 * length
    for name, r in [(s, rate) for s in satellites] + [(s, constellation_rate) for s in sorted({s[0] for s in satellites})]:
        rng = streams(name)
        for _ in range(rng.poisson(r * (duration + before) / 3600.0)):
            start, lasts = rng.uniform(-before, duration), rng.exponential(length)
            kind, value = kinds[rng.integers(len(kinds))], float(np.exp(rng.uniform(np.log(low), np.log(high)))) * rng.choice([-1.0, 1.0])
            if start + lasts > 0.0:
                out.append(Fault([name], kind, start, lasts, value, alert=alert))
    return sorted(out, key=lambda f: f.start)


def faults_of(scenario, satellites: list[str]) -> list[Fault]:
    """All faults of a scenario: the listed ones and those at random."""
    options = scenario.effects.get("faults")
    if options is None or not options.get("enabled", True):
        return []
    events = [Fault(**e) for e in options.get("events", [])]
    if options.get("random"):
        events += random_faults(scenario.streams("faults"), satellites, scenario.duration, **options["random"])
    return events


@register("faults")
class Faults(Effect):
    """Faults of satellites: clock, orbit, code, divergence of code and phase, silence, wrong ephemerides.

    ``events``: list of tables with ``satellites``, ``kind``, ``start`` and ``duration`` [s], ``size`` [m], ``rate`` [m/s], ``acceleration`` [m/s^2], ``direction``,
    ``signals``, ``alert`` [s]; ``random``: ``{rate, constellation_rate, length, kinds, size, alert}``, see :func:`random_faults`.  They are the same for all receivers:
    use ``[effects.faults]``, not the effects of one receiver.
    """

    stage = "space"

    def __init__(self, events: list | None = None, random: dict | None = None):
        self.events, self.random = list(events or []), dict(random or {})
        for e in self.events:
            Fault(**e)

    def prepare(self, world, receiver) -> None:
        self.faults = faults_of(world.scenario, world.satellites)

    def __call__(self, links, random) -> Contribution:
        seconds = links.seconds[links.epoch_index] + links.shift
        begun = links.seconds[links.epoch_index]                                        # the derivative of a jump is not of interest
        code, phase = np.zeros(links.shape), np.zeros(links.shape)
        lost, faulty = np.zeros(links.shape, dtype=bool), np.zeros(len(links), dtype=bool)
        names = links.signal_names()
        for f in self.faults:
            rows = np.flatnonzero(np.array([f.concerns(s) for s in links.satellites])[links.sat_index] & f.active(begun))
            if not rows.size:
                continue
            faulty[rows] = True
            t = seconds[rows] - f.start
            value = f.size + f.rate * t + 0.5 * f.acceleration * t**2
            used = np.isin(names[rows], f.signals) if "*" not in f.signals else np.ones((rows.size, links.shape[1]), dtype=bool)
            if f.kind == "silent":
                lost[rows] |= used
            elif f.kind in ("clock", "divergence"):
                code[rows] += value[:, None]
                phase[rows] += (value if f.kind == "clock" else -value)[:, None]
            elif f.kind == "code":
                code[rows] += value[:, None] * used
            elif f.kind == "orbit":
                x, v = links.sat_xyz[rows], links.sat_velocity[rows]
                radial = x / np.linalg.norm(x, axis=1)[:, None]
                cross = np.cross(x, v + np.cross([0.0, 0.0, 7.2921151467e-5], x))
                cross /= np.linalg.norm(cross, axis=1)[:, None]
                moved = x + value[:, None] * (f.direction[0] * radial + f.direction[1] * np.cross(cross, radial) + f.direction[2] * cross)
                here = links.receiver_xyz[links.epoch_index[rows]]
                change = np.linalg.norm(moved - here, axis=1) - np.linalg.norm(x - here, axis=1)
                code[rows] += change[:, None]
                phase[rows] += change[:, None]
        if links.shift != 0.0:
            return Contribution(code=code, phase=phase)
        links.notes["fault"] = faulty
        return Contribution(code=code, phase=phase, lost=lost)


def faulty_navigation(nav, faults: list[Fault], epochs: np.ndarray):
    """The navigation data with the unhealthy marks and the wrong ephemerides of the ``faults``."""
    if not any(f.alert is not None or f.kind == "ephemeris" for f in faults):
        return nav
    nav = copy.copy(nav)
    nav.tables = {s: copy.copy(t) for s, t in nav.tables.items()}
    for table in nav.tables.values():
        table.columns = {k: np.array(v, copy=True) for k, v in table.columns.items()}
    start, end = epochs[0], float((epochs[-1] - epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9
    for f in faults:
        for table in nav.tables.values():
            for sat in {str(s) for s in table.columns["sat"]}:
                if not f.concerns(sat):
                    continue
                rows = np.flatnonzero(table.columns["sat"] == sat)
                toe = (table.columns["toe_time"][rows] - start).astype("timedelta64[ns]").astype(np.int64) / 1e9
                if f.kind == "ephemeris" and "sqrta" in table.columns:
                    hit = rows[_used(toe, sat[0], max(f.start, 0.0), min(f.start + f.duration, end))]
                    _spoil(table.columns, hit, f)
                if f.alert is not None and f.start + f.alert < min(f.start + f.duration, end):
                    table.columns["health"][rows[_used(toe, sat[0], max(f.start + f.alert, 0.0), min(f.start + f.duration, end))]] = 1
    return nav


def _used(toe: np.ndarray, system: str, begin: float, end: float) -> np.ndarray:
    """Which ephemerides a program takes between two times: the nearest one, for Galileo and BeiDou the last one that has begun."""
    out = np.zeros(toe.size, dtype=bool)
    if end <= begin:
        return out
    for t in np.arange(begin, end, 30.0):
        d = np.abs(toe - t) if system not in "EC" else np.where(toe <= t + 600.0, t - toe, np.inf)
        if d.size and np.isfinite(d).any():
            out |= d == d.min()
    return out


def _spoil(columns: dict, rows: np.ndarray, f: Fault) -> None:
    """Change the elements so that the orbit is wrong by about ``size`` metres."""
    a = columns["sqrta"][rows] ** 2
    if f.direction == "along":
        columns["m0"][rows] += f.size / a
    elif f.direction == "cross":
        columns["i0"][rows] += f.size / a
    else:
        columns["sqrta"][rows] = np.sqrt(a + f.size)
