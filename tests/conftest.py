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


PRODUCT = str(DATA / "COD0OPSFIN_20241000000_")
#: station ZIMM with the precise products of the day
ZIMM = {
    "scenario": {"name": "zimm", "start": "2024-04-09T00:00:00", "duration": "170min", "interval": 30, "seed": 3},
    "space": {"systems": "G", "orbits": "precise", "sp3": PRODUCT + "ORB_sample.SP3.gz", "clk": PRODUCT + "CLK_sample.CLK.gz",
              "attitude": PRODUCT + "ATT_sample.OBX.gz", "bias": PRODUCT + "OSB_GPS_sample.BIA.gz", "erp": PRODUCT + "01D_01D_ERP.ERP.gz",
              "nav": str(NAV), "antex": [str(DATA / "igs20_sample.atx.gz"), str(DATA / "igs20_2309_satellites_sample.atx.gz")]},
    "products": {"files": ["nav", "sp3", "clk", "bia", "erp"], "orbit_interval": 300},
    "receiver": [{"name": "ZIMM", "xyz": [4331296.7974, 567556.2244, 4633134.1571], "antenna": "TRM59800.00     NONE",
                  "antenna_delta": [0.1, 0, 0], "signals": {"G": ["1W", "2W"]}}],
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


@pytest.fixture
def zimm() -> dict:
    """Description of a station with precise products, two hours and fifty minutes of GPS."""
    return copy.deepcopy(ZIMM)


@pytest.fixture(scope="session")
def precise():
    """The station with precise products, without noise."""
    return ps.simulate(copy.deepcopy(ZIMM), without=("noise",))
