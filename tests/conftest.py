import copy
from pathlib import Path

import numpy as np
import pytest

import pygnsssim as ps

DATA = Path(__file__).parent / "data"
NAV = DATA / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz"

BASELINE = {
    "scenario": {"name": "baseline", "start": "2024-04-09T00:15:00", "duration": "30min", "interval": 30, "seed": 3},
    "space": {"systems": "GE", "nav": str(NAV)},
    "receiver": [{"name": "BASE", "position": [46.8771, 7.4653, 956.4]}, {"name": "ROVE", "position": [46.9071, 7.4953, 900.0]}],
}


@pytest.fixture(scope="session")
def data() -> Path:
    return DATA


@pytest.fixture
def baseline() -> dict:
    """Description of two receivers 4 km apart; every test gets its own copy."""
    return copy.deepcopy(BASELINE)


@pytest.fixture(scope="session")
def simulated():
    """The baseline with all default effects."""
    return ps.simulate(copy.deepcopy(BASELINE))


@pytest.fixture(scope="session")
def quiet():
    """The baseline without noise."""
    return ps.simulate(copy.deepcopy(BASELINE), without=("noise",))


@pytest.fixture
def rng():
    return np.random.default_rng(20260101)
