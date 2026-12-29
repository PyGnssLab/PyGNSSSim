"""Campaigns: weeks and months of observations, one file for every day.

Every day is a simulation of its own, so that memory does not matter and several days can be computed at the same time.  Noise is new on every day; what belongs to the
satellites, the receiver and the surroundings stays the same, and everything that changes slowly (tides, moisture, ...) counts from the beginning of the campaign.
"""

from __future__ import annotations

import copy
import os
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..scenario.config import Scenario

DAY = np.timedelta64(86400, "s")


def days(scenario: Scenario) -> list[Scenario]:
    """The scenario cut at midnight (GPS time)."""
    out, last = [], scenario.epochs[-1]
    step = np.timedelta64(int(round(scenario.interval * 1e9)), "ns")
    begin, number = scenario.start, 0
    while begin <= last:
        midnight = begin.astype("datetime64[D]").astype("datetime64[ns]") + DAY
        count = int(np.ceil((min(midnight, last + step) - begin) / step))
        part = copy.copy(scenario)
        number += 1
        part.start, part.duration, part.day, part.origin = begin, (count - 1) * scenario.interval, number, scenario.origin
        out.append(part)
        begin = begin + count * step
    return out


def file_name(receiver: str, scenario: Scenario) -> str:
    """Name of an observation file after the convention of RINEX 3, with the country XXX."""
    start = scenario.start.astype("datetime64[m]")
    number = int((start.astype("datetime64[D]") - start.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)) + 1
    text = str(start)
    minutes = int(np.ceil((scenario.duration + scenario.interval) / 60.0 - 1e-9))
    length = "01D" if minutes == 1440 else f"{minutes // 60:02d}H" if minutes % 60 == 0 and minutes < 6000 else f"{min(minutes, 99):02d}M"
    seconds = int(round(scenario.interval))
    interval = (f"{int(round(1.0 / scenario.interval)):02d}Z" if scenario.interval < 1.0 else f"{seconds // 3600:02d}H" if seconds % 3600 == 0
                else f"{seconds // 60:02d}M" if seconds % 60 == 0 else f"{seconds:02d}S")
    station = "".join(c for c in receiver.upper() if c.isalnum())[:4].ljust(4, "0")
    return f"{station}00XXX_S_{text[:4]}{number:03d}{text[11:13]}{text[14:16]}_{length}_{interval}_MO"


def _one(task) -> list[tuple[str, str, dict]]:
    """Simulate and write one day; the surroundings of every receiver."""
    from pygnsslab.io import write_rinex_obs

    from .. import __version__
    from ..engine import simulate

    scenario, folder, truth, version = task
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = simulate(scenario)
    out = []
    for name, data in sim.receivers.items():
        stem = file_name(name, scenario)
        path = write_rinex_obs(data.observations, folder / f"{stem}.rnx", version, f"pygnsssim {__version__}", "PyGNSSLab")
        if truth != "none":
            data.truth.write(folder / f"{stem}_truth.{truth}")
        out.append((name, str(path), {"epochs": data.truth.links.epochs, **(data.truth.links.notes.get("environment") or {})}))
    label = str(scenario.start)[:10]
    # days that are computed at the same time have product files of the same name: every day writes its own into a folder of its own first
    with tempfile.TemporaryDirectory(dir=folder, prefix=f".{label}_") as own:
        for path in sim.products.write(own):
            os.replace(path, folder / f"{label}_{Path(path).name}")
    return out


def run(scenario, folder, workers: int | None = None, truth: str = "none", version: float = 3.05, every: int = 1) -> list[Path]:
    """Simulate a scenario day by day and write the files.

    ``scenario``: file, dictionary or :class:`~pygnsssim.scenario.config.Scenario`; ``workers``: number of processes, default: one for every processor; ``truth``:
    ``"npz"``, ``"csv"`` or ``"none"``.  Written are observation files with the names of the RINEX convention, the product files that the scenario names, and for every
    receiver with surroundings that change a table of them for the whole campaign.  ``every``: 5 stands for every fifth day, for seasons and years.
    """
    from ..engine import write_environment

    scenario = Scenario.read(scenario) if isinstance(scenario, (str, Path)) else Scenario.from_dict(scenario) if isinstance(scenario, dict) else scenario
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if every < 1:
        raise ValueError("a campaign needs every = 1 or more")
    tasks = [(s, folder, truth, version) for s in days(scenario)[::every]]
    workers = min(workers or os.cpu_count() or 1, len(tasks))
    if workers <= 1:
        results = [_one(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(_one, tasks))
    out = [Path(path) for day in results for _, path, _ in day]
    for name in dict.fromkeys(name for day in results for name, *_ in day):
        tables = [table for day in results for n, _, table in day if n == name]
        columns = [c for c in tables[0] if c != "epochs"]
        if columns:
            whole = {c: np.concatenate([t[c] for t in tables]) for c in tables[0]}
            out.append(write_environment(folder / f"{scenario.name}_{name}_environment.csv", whole.pop("epochs"), whole))
    return out
