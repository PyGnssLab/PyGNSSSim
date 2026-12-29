"""Labelled data sets for training and testing methods of machine learning.

One row for every observation (repetition, receiver, epoch, satellite, signal), with what a receiver knows (features) and what only the simulation knows (labels).
Whole repetitions belong to the training, validation or test part, never single rows, because rows of one simulation are not independent.  Settings can be
drawn at random for every repetition, so that a method does not learn one scenario.
"""

from __future__ import annotations

import copy
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import __version__
from ..randomness import RandomStreams
from ..scenario.config import Scenario
from .study import change

#: column -> (kind, meaning)
COLUMNS = {
    "run": ("key", "number of the repetition"),
    "receiver": ("key", "number of the receiver in the scenario"),
    "epoch": ("key", "number of the epoch"),
    "satellite": ("key", "constellation times 100 plus number: G 1, R 2, E 3, C 4, J 5, I 6, S 7"),
    "signal": ("key", "column of the signal of this constellation"),
    "frequency": ("feature", "carrier frequency [Hz]"),
    "elevation": ("feature", "elevation [deg]"),
    "azimuth": ("feature", "azimuth [deg]"),
    "cn0": ("feature", "carrier-to-noise density [dB-Hz]"),
    "cn0_change": ("feature", "change since the last epoch [dB]"),
    "code_minus_phase_change": ("feature", "change of code minus phase since the last epoch [m]"),
    "phase_minus_doppler": ("feature", "change of the phase since the last epoch minus the mean Doppler of both epochs [m]"),
    "geometry_free_change": ("feature", "change of the difference of the phases of this signal and the first one of the satellite [m]"),
    "code_residual": ("feature", "code minus distance and satellite clock, less the median of all satellites at the epoch [m]"),
    "code_error": ("label", "error of the code from receiver and surroundings: noise, multipath and the like [m]"),
    "phase_error": ("label", "the same for the phase, without slips [m]"),
    "multipath": ("label", "part of the error of the code that comes from reflections [m]"),
    "slip": ("label", "cycle slip at this epoch [cycles]"),
    "reported": ("label", "the receiver reported the slip"),
    "nlos": ("label", "the straight line to the satellite is blocked"),
    "fault": ("label", "the satellite is faulty"),
    "spoofed": ("label", "the signal is a false one"),
    "jam_to_noise": ("label", "power of disturbing transmitters in the band relative to the thermal noise [dB], -60 without any"),
}
_NUMBERS = {"G": 1, "R": 2, "E": 3, "C": 4, "J": 5, "I": 6, "S": 7}
#: effects that describe the receiver and its surroundings
_REFLECTIONS = ("multipath", "multipath-random", "scene", "ground-reflection", "land-mobile")
_LOCAL = ("noise", "tracking-noise", "phone-tracking", "smoothing", *_REFLECTIONS)


def table(sim, number: int = 0) -> dict[str, np.ndarray]:
    """The columns of :data:`COLUMNS` for one simulation; observations that a receiver does not have are left out."""
    parts: list[dict] = []
    for r, data in enumerate(sim):
        t, k = data.truth, data.truth.links
        n, m = k.shape
        kept = ~t.lost
        code, phase, rate = t.total("code"), t.total("phase") + t.wavelength * t.ambiguity, t.total("rate")
        known = np.broadcast_to(sum(t.table("code")[c] for c in ("range", "satellite-clock", "relativistic-clock")), (n, m))
        residual = np.where(kept, code - known, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for rows in k.rows_of_epoch:
                if rows.start < rows.stop:
                    residual[rows] -= np.nanmedian(residual[rows][:, 0])
        change_of = {c: np.full((n, m), np.nan) for c in ("cn0", "cmp", "pmd", "gf")}
        seconds = k.seconds
        observed = np.where(kept, phase, np.nan)
        for j in range(len(k.satellites)):
            rows = k.rows_of_satellite(j)
            if rows.size < 2:
                continue
            step = np.diff(k.epoch_index[rows])
            near = (step == 1)[:, None] & kept[rows[1:]] & kept[rows[:-1]]
            dt = np.diff(seconds[k.epoch_index[rows]])[:, None]
            change_of["cn0"][rows[1:]] = np.where(near, np.diff(k.cn0[rows], axis=0), np.nan)
            change_of["cmp"][rows[1:]] = np.where(near, np.diff((code - observed)[rows], axis=0), np.nan)
            change_of["pmd"][rows[1:]] = np.where(near, np.diff(observed[rows], axis=0) - 0.5 * (rate[rows[1:]] + rate[rows[:-1]]) * dt, np.nan)
            other = observed[rows] - observed[rows][:, :1]
            change_of["gf"][rows[1:]] = np.where(near, np.diff(other, axis=0), np.nan)
        zero = np.zeros((n, m))

        def total(kind, names, truth=t, empty=zero):
            found = truth.table(kind)
            return sum((found[c] for c in names if c in found), empty)

        columns = {
            "run": np.full((n, m), number), "receiver": np.full((n, m), r), "epoch": np.repeat(k.epoch_index[:, None], m, axis=1),
            "satellite": np.repeat(np.array([100 * _NUMBERS[s[0]] + int(s[1:]) for s in k.names])[:, None], m, axis=1),
            "signal": np.repeat(np.arange(m)[None, :], n, axis=0), "frequency": k.frequency,
            "elevation": np.repeat(np.degrees(k.elevation)[:, None], m, axis=1), "azimuth": np.repeat(np.degrees(k.azimuth)[:, None], m, axis=1), "cn0": k.cn0,
            "cn0_change": change_of["cn0"], "code_minus_phase_change": change_of["cmp"], "phase_minus_doppler": change_of["pmd"],
            "geometry_free_change": change_of["gf"], "code_residual": residual, "code_error": total("code", _LOCAL), "phase_error": total("phase", _LOCAL),
            "multipath": total("code", _REFLECTIONS), "slip": t.slip, "reported": t.flag,
            **{c: np.broadcast_to(np.asarray(k.notes.get(c, np.zeros(n, dtype=bool)))[:, None], (n, m)) for c in ("nlos", "fault", "spoofed")},
            "jam_to_noise": k.notes.get("jam-to-noise", np.full((n, m), -60.0)),
        }
        parts.append({c: np.asarray(v)[kept] for c, v in columns.items()})
    integers = ("run", "receiver", "epoch", "satellite", "signal", "reported", "nlos", "fault", "spoofed")
    return {c: np.concatenate([p[c] for p in parts]).astype(np.int32 if c in integers else np.float64 if c == "frequency" else np.float32) for c in COLUMNS}


def _part(task) -> dict[str, np.ndarray]:
    from ..engine import simulate

    description, folder, number = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return table(simulate(Scenario.from_dict(copy.deepcopy(description), folder)), number)


def write_dataset(scenario, folder, runs: int = 20, draw: dict | None = None, split: tuple = (0.7, 0.15, 0.15), csv: bool = False, workers: int | None = None) -> dict:
    """Simulate a scenario many times and write ``train``, ``validation`` and ``test`` files (``.npz``, or ``.csv``) and a description (``dataset.json``).

    ``draw``: settings that are drawn at random for every repetition: ``{"effects.cycle-slips.rate": [0.5, 10.0]}`` between two numbers (evenly; integers stay
    integers), or from a list of choices ``{"receiver.0.profile": {"choices": ["low-cost", "geodetic"]}}``.  ``split``: shares of the repetitions.
    """
    if isinstance(scenario, (str, Path)):
        scenario = Scenario.read(scenario)
    place = scenario.folder if isinstance(scenario, Scenario) else Path()
    base = scenario.to_dict() if isinstance(scenario, Scenario) else copy.deepcopy(scenario)
    seed = Scenario.from_dict(copy.deepcopy(base), place).seed
    if len(split) != 3 or abs(sum(split) - 1.0) > 1e-9 or min(split) < 0:
        raise ValueError("split needs three shares with the sum one")
    tasks, drawn = [], []
    for number in range(1, runs + 1):
        d, chosen = copy.deepcopy(base), {}
        for name, options in (draw or {}).items():
            rng = RandomStreams(seed).child("dataset", number)(name)
            if isinstance(options, dict):
                value = options["choices"][int(rng.integers(len(options["choices"])))]
            else:
                low, high = options
                value = int(rng.integers(low, high + 1)) if isinstance(low, int) and isinstance(high, int) else float(rng.uniform(low, high))
            change(d, name, value)
            chosen[name] = value
        d.setdefault("scenario", {})["run"] = number
        tasks.append((d, place, number))
        drawn.append(chosen)
    workers = min(workers or os.cpu_count() or 1, len(tasks))
    if workers == 1:
        parts = [_part(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_part, tasks))
    order = RandomStreams(seed).child("dataset")("split").permutation(runs)
    edges = np.round(np.cumsum([0.0, *split]) * runs).astype(int)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    description = {"program": f"pygnsssim {__version__}", "scenario": base, "repetitions": runs, "drawn": drawn, "parts": {},
                   "columns": {c: {"kind": kind, "meaning": meaning} for c, (kind, meaning) in COLUMNS.items()}}
    for i, name in enumerate(("train", "validation", "test")):
        chosen = sorted(int(v) for v in order[edges[i]: edges[i + 1]])
        merged = {c: np.concatenate([parts[k][c] for k in chosen]) if chosen else np.zeros(0) for c in COLUMNS}
        if csv:
            path = folder / f"{name}.csv"
            np.savetxt(path, np.column_stack(list(merged.values())), delimiter=",", header=",".join(merged), comments="", fmt="%.9g")
        else:
            path = folder / f"{name}.npz"
            np.savez_compressed(path, **merged)
        description["parts"][name] = {"file": path.name, "repetitions": [k + 1 for k in chosen], "rows": int(merged["run"].size),
                                      "slips": int(np.count_nonzero(merged["slip"]))}
    (folder / "dataset.json").write_text(json.dumps(description, indent=1, default=str), encoding="utf-8")
    return description
