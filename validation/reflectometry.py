"""Known heights of an antenna above water, soil and snow, found again by the independent program gnssrefl (Roesler and Larson, 2018).

usage: python validation/reflectometry.py FOLDER_OF_THE_PROGRAMS_OF_GNSSREFL [DATE]

The folder is the one with ``gnssir`` and ``gnssir_input`` (``pip install gnssrefl``, best in an environment of its own).  One day of GPS and Galileo is simulated
for every case with the strength of realistic signals; gnssrefl reads the ``.snr66`` files.  Broadcast ephemerides are downloaded.
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pygnsssim as ps

PLACE = [46.9, 7.4, 500.0]
CASES = {
    "soil, 2 m": ({"height": 2.0, "surface": "wet soil"}, 2.0),
    "sea, 4 m": ({"height": 4.0, "surface": "sea water", "roughness": 0.05}, 4.0),
    "sea, 7 m": ({"height": 7.0, "surface": "sea water", "roughness": 0.05}, 7.0),
    "snow, 0.6 m of 3 m, above ice": ({"height": 3.0, "surface": {"permittivity": 3.2}, "layer": {"surface": {"kind": "snow", "density": 0.45}, "depth": 0.6}}, 2.4),
    "tide, 5 m +- 1 m": ({"height": {"mean": 5.0, "tides": [[1.0, 12.42, 40.0]]}, "surface": "sea water", "roughness": 0.05}, None),
}


def case(i: int, programs: str, date: str) -> str:
    """Simulate and evaluate case number ``i``; returns a line of the table."""
    name, (options, height) = list(CASES.items())[i]
    day = np.datetime64(date)
    year, number = date[:4], int((day - np.datetime64(f"{date[:4]}-01-01")).astype(int)) + 1
    station = f"sm{i:02d}"
    scenario = ps.Scenario.from_dict({
        "scenario": {"name": "ir", "start": f"{date}T00:00:00", "duration": 86370, "interval": 30, "seed": i + 1, "level": "realistic"},
        "space": {"systems": "GE"}, "products": {"files": ["snr"]},
        "receiver": [{"name": station.upper(), "position": PLACE, "elevation_mask": 3, "signals": {"G": ["1C", "5Q"], "E": ["1C", "5Q"]}}],
        "effects": {"ionosphere": {"enabled": False}, "multipath-random": {"enabled": False}, "ground-reflection": options}})
    with tempfile.TemporaryDirectory() as folder:
        ps.simulate(scenario).write(Path(folder) / year / "snr" / station)
        for sub in ("orbits", "exe"):
            (Path(folder) / sub).mkdir()
        environment = {**os.environ, "REFL_CODE": folder, "ORBITS": f"{folder}/orbits", "EXE": f"{folder}/exe", "MPLBACKEND": "Agg"}
        settings = f"-lat {PLACE[0]} -lon {PLACE[1]} -height {PLACE[2]} -h1 1 -h2 9 -frlist 1 5 201 205 -ampl 0 -peak2noise 2.8 -e1 5 -e2 25 -delTmax 120"
        for command in (["gnssir_input", station, *settings.split()], ["gnssir", station, year, str(number)]):
            subprocess.run([str(Path(programs) / command[0]), *command[1:]], env=environment, check=True, capture_output=True, timeout=600)
        table = np.loadtxt(next(Path(folder).glob(f"{year}/results/{station}/*.txt")), comments="%", ndmin=2)
    found = table[:, 2]
    truth = np.full(found.size, height, dtype=float) if height is not None else _tide(options["height"], table)
    d = found - truth
    text = "changes" if height is None else f"{height:.3f}"
    spread = 1.4826 * np.median(np.abs(d - np.median(d)))
    return f"{name:32s}{text:>8s}{found.size:6d}{np.median(found):9.3f}{spread:9.3f}   median {np.median(d):+.3f}, rms {np.sqrt(np.mean(d**2)):.3f}"


def main(programs: str, date: str = "2026-06-01") -> None:
    print(f"{date}: heights of the antenna above the surface [m]; arcs of all signals, elevation 5 to 25 degrees\n")
    print(f"{'case':32s}{'truth':>8s}{'arcs':>6s}{'median':>9s}{'scatter':>9s}   difference to the truth")
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for line in pool.map(case, range(len(CASES)), [programs] * len(CASES), [date] * len(CASES)):
            print(line)


def _tide(height: dict, table: np.ndarray) -> np.ndarray:
    """Height that an arc shows while the surface moves: H + dH/dt tan(e) / (de/dt); the last factor is a column of gnssrefl [rad / (rad/hour)]."""
    from pygnsssim.environment.ground_reflection import variable

    seconds = table[:, 4] * 3600.0
    rate = (variable(height, seconds + 60) - variable(height, seconds - 60)) / 120.0 * 3600.0
    return variable(height, seconds) + rate * table[:, 12]


if __name__ == "__main__":
    main(*sys.argv[1:])
