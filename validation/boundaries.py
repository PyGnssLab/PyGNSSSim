"""Changes of the week, the day, the year and leap seconds: positions must not notice them.

usage: python validation/boundaries.py

Two minutes before to two minutes after every change are simulated with the broadcast ephemerides of both days (they are downloaded) and computed by RTKLIB
(``rnx2rtkp``) as single point positions.  Without noise the errors before and after the change must be alike.
"""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic, geodetic_to_ecef

import pygnsssim as ps

PLACE = [46.9, 7.4, 500.0]
CASES = {"GPS week 2048 (10 bits begin anew)": "2019-04-07T00:00:00", "leap second of 2016-12-31": "2017-01-01T00:00:17",
         "GPS week 2399": "2025-12-28T00:00:00", "new year 2026": "2026-01-01T00:00:00", "ordinary midnight": "2024-04-09T00:00:00",
         "29 February 2024": "2024-02-29T00:00:00"}
OPTIONS = """pos1-posmode=single
pos1-frequency=l1
pos1-elmask=10
pos1-ionoopt=off
pos1-tropopt=saas
pos1-sateph=brdc
pos1-navsys=1
out-solformat=xyz
out-timesys=gpst
"""


def case(name: str, moment: str) -> str:
    t = np.datetime64(moment, "s")
    scenario = {"scenario": {"name": "b", "start": str(t - np.timedelta64(120, "s")), "duration": 240, "interval": 1, "seed": 1}, "space": {"systems": "G"},
                "products": {"files": ["nav"]}, "receiver": [{"name": "A", "position": PLACE}],
                "effects": {"ionosphere": {"enabled": False}, "troposphere": {"model": "niell"}}}
    with tempfile.TemporaryDirectory() as folder:
        ps.simulate(scenario, without=("noise",)).write(folder)
        (Path(folder) / "o.conf").write_text(OPTIONS)
        subprocess.run(["rnx2rtkp", "-k", "o.conf", "-o", "o.pos", "b_A.rnx", "b.nav"], cwd=folder, check=True, capture_output=True)
        lines = [x.split() for x in (Path(folder) / "o.pos").read_text().splitlines() if not x.startswith("%")]
    xyz = np.array([[float(v) for v in x[2:5]] for x in lines])
    truth = geodetic_to_ecef(np.radians(PLACE[0]), np.radians(PLACE[1]), PLACE[2])
    lat, lon, _ = ecef_to_geodetic(truth)
    d = ecef_to_enu(xyz - truth, float(lat), float(lon))
    a, b = d[100:120].mean(axis=0), d[121:141].mean(axis=0)
    step = 1e3 * np.abs(np.diff(d[118:123], axis=0)).max()
    return f"{name:38s}{moment:21s}{len(d):4d} of 241   step at the change {step:6.1f} mm   mean of 20 s after - before {1e3 * np.abs(b - a).max():6.1f} mm"


if __name__ == "__main__":
    print("change                                GPS time             positions")
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(case, CASES, CASES.values()):
            print(line)
