"""Checks with RTKLIB, which shares no code with this project or with pygnsslab."""

import gzip
import shutil
import subprocess

import numpy as np
import pytest
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic

import pygnsssim as ps

pytestmark = [pytest.mark.external, pytest.mark.skipif(shutil.which("rnx2rtkp") is None, reason="RTKLIB is not installed")]

OPTIONS = {"pos1-elmask": "7", "pos1-ionoopt": "brdc", "pos1-tropopt": "saas", "out-solformat": "xyz", "pos1-navsys": "9"}


def _solve(folder, files, **options):
    text = "\n".join(f"{k.replace('_', '-')} ={v}" for k, v in {**OPTIONS, **options}.items())
    (folder / "o.conf").write_text(text + "\n")
    subprocess.run(["rnx2rtkp", "-k", "o.conf", "-o", "o.pos", *files], cwd=folder, check=True, capture_output=True)
    rows = [line.split() for line in (folder / "o.pos").read_text().splitlines() if not line.startswith("%")]
    return np.array([[float(v) for v in r[2:5]] for r in rows]), np.array([int(r[5]) for r in rows])


def _enu(xyz, truth):
    lat, lon, _ = ecef_to_geodetic(truth)
    return ecef_to_enu(xyz - truth, float(lat), float(lon))


@pytest.fixture
def files(baseline, tmp_path):
    baseline["scenario"]["duration"] = "1h"
    sim = ps.simulate(baseline)
    sim.write(tmp_path, truth="none")
    with gzip.open(baseline["space"]["nav"]) as a, open(tmp_path / "nav.rnx", "wb") as b:
        shutil.copyfileobj(a, b)
    return sim, tmp_path


def test_point_positioning(files):
    sim, folder = files
    xyz, _ = _solve(folder, ["baseline_ROVE.rnx", "nav.rnx"], **{"pos1-posmode": "single"})
    e = _enu(xyz, sim["ROVE"].config.marker())
    assert len(e) == 121
    # the troposphere of RTKLIB assumes another humidity: some decimetres in height
    assert np.all(np.abs(e.mean(axis=0)) < [0.2, 0.3, 1.0])
    assert np.all(e.std(axis=0) < [1.0, 1.5, 3.0])


def test_baseline(files):
    sim, folder = files
    b = sim["BASE"].config.marker()
    fixed = {"ant2-postype": "xyz", **{f"ant2-pos{i + 1}": f"{b[i]:.4f}" for i in range(3)}}
    xyz, q = _solve(folder, ["baseline_ROVE.rnx", "baseline_BASE.rnx", "nav.rnx"],
                    **{"pos1-posmode": "static", "pos1-navsys": "1", "pos2-armode": "continuous", **fixed})
    e = _enu(xyz, sim["ROVE"].config.marker())
    assert np.mean(q == 1) > 0.6
    assert np.all(np.abs(np.median(e[60:][q[60:] == 1], axis=0)) < [0.006, 0.006, 0.015])            # fixed epochs of the second half
