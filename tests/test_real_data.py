"""Simulated phases against those of a real receiver (see validation/real_station.py)."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.positioning.ppp import PPPConfig, ppp

import pygnsssim as ps


@pytest.fixture(scope="module")
def station():
    path = Path(__file__).parents[1] / "validation" / "real_station.py"
    spec = importlib.util.spec_from_file_location("real_station", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    real = io.read_rinex_obs(module.DATA / "ZIMM00CHE_R_20241000000_03H_30S_MO.rnx.gz")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world = ps.simulate(module.scenario(real.header, [[0, 0], [1e5, 0]])).world
        s = ppp(real, world.orbits, antex=world.antex, bias=world.bias, erp=world.erp, attitude=world.attitude, config=PPPConfig(systems="G"))
    seconds = (real.epochs - real.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9
    ok = np.isfinite(s.clock["G"])
    scenario = module.scenario(real.header, np.column_stack([seconds[ok], s.clock["G"][ok] / module.C]).tolist())

    def rms(*without):
        truth = ps.simulate(scenario, without=("noise", "receiver-bias", "satellite-bias", *without), world=world).first.truth
        r, el = module.residuals(real, truth)
        return np.sqrt(np.mean(r**2)), np.sqrt(np.mean(r[el > np.radians(40)] ** 2))

    return rms


def test_real_phases_are_explained(station):
    every, high = station()
    assert every < 0.0080 and high < 0.0032


@pytest.mark.parametrize("effect, least", [("satellite-antenna", 0.015), ("receiver-antenna", 0.0085), ("phase-windup", 0.0082),
                                           ("solid-earth-tide", 0.018), ("troposphere", 0.015)])
def test_every_effect_is_in_the_real_data(station, effect, least):
    """Without the effect the real phases fit worse."""
    assert station(effect)[0] > least
