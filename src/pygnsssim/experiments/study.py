"""Repetitions (Monte Carlo) and parameter studies.

A study runs a scenario many times.  Between the repetitions the random numbers change, in all effects or only in some of them (``vary``), so that for example
the same atmosphere is seen with other noise.  Settings can be changed on a grid.  A measure makes a few numbers out of every simulation; the study collects
them in a table.

Whether the standard deviations of a program are right is seen from the normalised squared error ``e^T Q^-1 e`` of its positions with their covariance Q:
over many runs its mean must be the number of coordinates, 3.  The bounds of the mean of n runs follow from the chi-square distribution with 3 n degrees of
freedom (Bar-Shalom et al.).

References
----------
* Bar-Shalom et al. (2002): consistency of estimators

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import copy
import csv
import itertools
import os
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..scenario.config import Scenario


# ---------------------------------------------------------------------------
# measures
# ---------------------------------------------------------------------------
def _position(error: np.ndarray, cov: np.ndarray | None, rotation: np.ndarray) -> dict:
    out = dict(zip(("east", "north", "up"), (float(v) for v in error), strict=True))
    if cov is not None and np.isfinite(cov).all():
        q = rotation @ cov @ rotation.T
        out |= dict(zip(("sigma_east", "sigma_north", "sigma_up"), (float(v) for v in np.sqrt(np.diag(q))), strict=True))
        out["nees"] = float(error @ np.linalg.solve(q, error))
    return out


def _rotation(xyz) -> np.ndarray:
    from pygnsslab.coords import ecef_to_geodetic, enu_rotation

    lat, lon, _ = ecef_to_geodetic(xyz)
    return enu_rotation(float(lat), float(lon))


def _closure(result, truth: np.ndarray, limit: float) -> dict:
    """Numbers of a closed loop: final or last position, RMS, share of fixed epochs, time until the error stays below ``limit`` [m]."""
    s = result.solution
    rotation = _rotation(truth)
    if result.final is not None:
        out = _position(result.final, s.final_cov, rotation)
    else:
        ok = np.flatnonzero(np.isfinite(result.epochs).all(axis=1))
        out = _position(result.epochs[ok[-1]], s.cov[ok[-1]], rotation) if ok.size else dict.fromkeys(("east", "north", "up"), np.nan)
    e = result.epochs
    known = np.isfinite(e).all(axis=1)
    out["rms_horizontal"] = float(np.sqrt(np.mean(np.sum(e[known, :2] ** 2, axis=1)))) if known.any() else np.nan
    out["rms_up"] = float(np.sqrt(np.mean(e[known, 2] ** 2))) if known.any() else np.nan
    if result.fixed is not None:
        out["fixed"] = float(result.fixed)
    size = np.where(known, np.linalg.norm(np.nan_to_num(e), axis=1), np.inf)
    above = np.flatnonzero(size > limit)
    first = above[-1] + 1 if above.size else 0
    seconds = (s.epochs - s.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9
    out["converged"] = float(seconds[first]) if first < seconds.size else np.nan
    return out


def _spp(sim, **options) -> dict:
    from ..analysis.closure import close_spp

    result = close_spp(sim, options.pop("receiver", None), **options)
    return _closure(result, sim.first.truth.links.receiver_xyz[-1], 5.0)


def _ppp(sim, **options) -> dict:
    from ..analysis.closure import close_ppp

    return _closure(close_ppp(sim, options.pop("receiver", None), **options), sim.first.truth.links.receiver_xyz[-1], options.pop("limit", 0.1))


def _ppp_ar(sim, **options) -> dict:
    return _ppp(sim, ambiguity_resolution=True, **options)


def _rtk(sim, **options) -> dict:
    from ..analysis.closure import close_rtk

    names = list(sim.receivers)
    rover, base = options.pop("rover", names[-1]), options.pop("base", names[0])
    return _closure(close_rtk(sim, rover, base, **options), sim[rover].truth.links.receiver_xyz[-1], 0.05)


#: measures that can be given by their name
MEASURES: dict[str, Callable] = {"spp": _spp, "ppp": _ppp, "ppp-ar": _ppp_ar, "rtk": _rtk}


# ---------------------------------------------------------------------------
# studies
# ---------------------------------------------------------------------------
@dataclass
class Study:
    """Table of results: one row per simulation."""

    rows: list[dict] = field(default_factory=list)
    #: names of the settings that were changed
    settings: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        """All names, in the order of their first appearance."""
        return list(dict.fromkeys(k for r in self.rows for k in r))

    def __getitem__(self, name: str) -> np.ndarray:
        """One column."""
        if name not in self.columns:
            raise KeyError(f"no column {name!r}; available: {', '.join(self.columns)}")
        values = [r.get(name, np.nan) for r in self.rows]
        return np.array(values, dtype=float) if all(isinstance(v, (int, float)) for v in values) else np.array(values, dtype=object)

    def groups(self) -> list[tuple[dict, Study]]:
        """The runs of every combination of settings."""
        out: dict[tuple, list] = {}
        for r in self.rows:
            out.setdefault(tuple(str(r[s]) for s in self.settings), []).append(r)
        return [({s: rows[0][s] for s in self.settings}, Study(rows, self.settings)) for rows in out.values()]

    def summary(self) -> str:
        """Mean and scatter of every number, by setting."""
        numbers = [c for c in self.columns if c not in (*self.settings, "run", "error")]
        lines = []
        for setting, part in self.groups():
            title = ", ".join(f"{k} = {v}" for k, v in setting.items()) or "all runs"
            lines.append(f"{title}  ({len(part.rows)} runs)")
            for name in numbers:
                v = part[name].astype(float)
                v = v[np.isfinite(v)]
                if v.size:
                    lines.append(f"  {name:<16s} mean {v.mean():12.5g}   std {v.std():12.5g}   rms {np.sqrt(np.mean(v**2)):12.5g}   median {np.median(v):12.5g}")
            if "nees" in self.columns:
                mean, low, high = part.consistency()
                lines.append(f"  covariance: mean normalised squared error {mean:.2f}, expected 3 (95 %: {low:.2f} to {high:.2f})")
        return "\n".join(lines)

    def consistency(self, probability: float = 0.95) -> tuple[float, float, float]:
        """Mean of the normalised squared errors, and the bounds that it has with this probability if the covariance is right."""
        v = self["nees"]
        v = v[np.isfinite(v)]
        n = 3 * v.size
        return (float(v.mean()), *(chi_square_quantile(p, n) / v.size for p in (0.5 - probability / 2, 0.5 + probability / 2)))

    def write(self, path) -> Path:
        """The table as CSV."""
        path = Path(path)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, self.columns)
            w.writeheader()
            w.writerows(self.rows)
        return path


def chi_square_quantile(probability: float, n: int) -> float:
    """Quantile of the chi-square distribution with ``n`` degrees of freedom, by bisection of the regularised incomplete gamma function."""
    from math import exp, lgamma, log

    def below(x: float) -> float:
        a, y = 0.5 * n, 0.5 * x
        if y <= 0.0:
            return 0.0
        front = exp(-y + a * log(y) - lgamma(a))
        if y < a + 1.0:                                                   # series
            term = total = 1.0 / a
            k = a
            while abs(term) > 1e-15 * abs(total):
                k += 1.0
                term *= y / k
                total += term
            return front * total
        b, c = y + 1.0 - a, 1e300                                          # continued fraction
        d = 1.0 / b
        h = d
        for i in range(1, 100000):
            an = -i * (i - a)
            b += 2.0
            d = 1.0 / (an * d + b)
            c = b + an / c
            h *= d * c
            if abs(d * c - 1.0) < 1e-14:
                break
        return 1.0 - front * h

    low, high = 0.0, 10.0 * n + 100.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if below(middle) < probability else (low, middle)
    return 0.5 * (low + high)


def change(scenario: dict, name: str, value) -> None:
    """Set one entry of the dictionary of a scenario, e.g. ``"effects.noise.code"`` or ``"receiver.0.elevation_mask"`` (``receiver.*``: all receivers)."""
    parts = name.split(".")

    def walk(node, rest):
        key = rest[0]
        if isinstance(node, list):
            for i in range(len(node)) if key == "*" else [int(key)]:
                if len(rest) == 1:
                    node[i] = value
                else:
                    walk(node[i], rest[1:])
        elif len(rest) == 1:
            node[key] = value
        else:
            walk(node.setdefault(key, {}), rest[1:])

    walk(scenario, parts)


_worlds: dict = {}


def _one(task) -> dict:
    """One simulation and its measure; the loaded files are kept for the next one."""
    from ..engine import simulate
    from ..world import World

    description, folder, measure, options, without, setting, number = task
    row = {**setting, "run": number}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scenario = Scenario.from_dict(copy.deepcopy(description), folder)
        key = repr((scenario.space, scenario.start, scenario.duration, scenario.interval, scenario.level))
        world = None
        if scenario.space.clocks != "simulated":                                       # else the clocks change with the random numbers
            if key not in _worlds:
                _worlds.clear()
                _worlds[key] = World(scenario)
            world = _worlds[key]
            world.scenario = scenario
        try:
            sim = simulate(scenario, tuple(without), world)
            found = MEASURES[measure](sim, **dict(options)) if isinstance(measure, str) else measure(sim, **dict(options))
        except Exception as e:                                                          # one failure must not end a long study
            return {**row, "error": f"{type(e).__name__}: {e}"}
    return {**row, **{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in found.items()}}


def run(scenario, measure, runs: int = 20, changes: dict[str, Iterable] | None = None, vary: Iterable[str] = (), without: Iterable[str] = (),
        workers: int | None = None, first: int = 1, **options) -> Study:
    """Run a study.

    Parameters
    ----------
    scenario : a :class:`~pygnsssim.scenario.config.Scenario`, a dictionary, or a TOML file
    measure : ``"spp"``, ``"ppp"``, ``"ppp-ar"``, ``"rtk"``, or a function (simulation, **options) -> dictionary with numbers.  With several processes the
        function must be defined in a module, not inside of another function
    runs : repetitions of every combination of settings
    changes : settings and their values, e.g. ``{"effects.noise.code": [0.3, 1.0], "receiver.*.elevation_mask": [5, 15]}``; all combinations are run
    vary : effects whose random numbers change from run to run (default: all)
    workers : number of processes; default: one per processor, 1: no further process
    first : number of the first repetition, to continue a study

    The runs do not depend on the number of processes.  Run number k has the same random numbers for all settings, so that differences between the settings are
    not hidden by chance.
    """
    if isinstance(scenario, (str, Path)):
        scenario = Scenario.read(scenario)
    folder = scenario.folder if isinstance(scenario, Scenario) else Path()
    base = scenario.to_dict() if isinstance(scenario, Scenario) else copy.deepcopy(scenario)
    if isinstance(measure, str) and measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}; available: {', '.join(MEASURES)}, or a function")
    names = list(changes or {})
    tasks = []
    for values in itertools.product(*(list(v) for v in (changes or {}).values())):
        description = copy.deepcopy(base)
        for name, value in zip(names, values, strict=True):
            change(description, name, copy.deepcopy(value))
        setting = {n: v if isinstance(v, (int, float, str)) else str(v) for n, v in zip(names, values, strict=True)}
        for number in range(first, first + int(runs)):
            d = copy.deepcopy(description)
            d.setdefault("scenario", {}).update(run=number, vary=list(vary))
            tasks.append((d, folder, measure, tuple(options.items()), tuple(without), setting, number))
    Scenario.from_dict(copy.deepcopy(tasks[0][0]), folder)                                             # mistakes are explained before anything runs
    workers = min(workers or os.cpu_count() or 1, len(tasks))
    if workers == 1:
        rows = [_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_one, tasks, chunksize=max(1, len(tasks) // (8 * workers))))
    failed = [r for r in rows if "error" in r]
    if failed:
        warnings.warn(f"{len(failed)} of {len(rows)} simulations failed, the first one with: {failed[0]['error']}", stacklevel=2)
    return Study(rows, names)
