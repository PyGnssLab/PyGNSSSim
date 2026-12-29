"""Attitude files, maps of the ionosphere, RINEX 4, and the attitude law of Galileo."""

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.io.orbex import quaternion_to_matrix

import pygnsssim as ps
from pygnsssim.products.files import quaternion
from pygnsssim.space.attitude import galileo_axes


def test_quaternions(rng):
    q = rng.normal(size=(500, 4))
    q[:4] = np.eye(4)                                                       # turns by 180 degrees have no scalar part
    q /= np.linalg.norm(q, axis=1)[:, None]
    m = quaternion_to_matrix(q)                                            # columns: body axes in the Earth-fixed frame
    back = quaternion(m[:, :, 0], m[:, :, 1], m[:, :, 2])
    assert np.abs(np.sum(back * q, axis=1)) == pytest.approx(1.0, abs=1e-12)
    assert (back[:, 0] >= 0).all()


def test_orbex_is_what_the_simulation_used(zimm, tmp_path):
    zimm["products"] = {"files": ["att"], "clock_interval": 30}
    zimm["scenario"]["duration"] = "10min"
    sim = ps.simulate(zimm)
    path = next(p for p in sim.write(tmp_path) if p.suffix == ".obx")
    ours, given = io.read_orbex(path), sim.world.attitude
    t = sim.scenario.epochs[7]
    sats = [s for s in sim.world.satellites if np.isfinite(given.axes([s], t)[0]).all()]
    for a, b in zip(ours.axes(sats, t), given.axes(sats, t), strict=True):
        assert a == pytest.approx(b, abs=1e-9)


@pytest.mark.parametrize("model", ["klobuchar", "ionex"])
def test_ionex_gives_the_delays_of_the_simulation(baseline, tmp_path, model):
    """The maps are read as the truth of a second simulation, which has the same delays."""
    from conftest import DATA

    baseline["space"]["ionex"] = str(DATA / "COD0OPSFIN_20241000000_GIM_sample.INX.gz")
    baseline["effects"] = {"ionosphere": {"model": model}}
    baseline["products"] = {"files": ["ionex"]}
    sim = ps.simulate(baseline)
    path = next(p for p in sim.write(tmp_path) if p.suffix == ".inx")
    baseline["space"]["ionex"] = str(path)
    baseline["effects"] = {"ionosphere": {"model": "ionex"}}
    again = ps.simulate(baseline).first.truth
    high = again.links.elevation > np.radians(40)
    a, b = again.code["ionosphere"][high, 0], sim.first.truth.code["ionosphere"][high, 0]
    assert a == pytest.approx(b, rel=0.03 if model == "ionex" else 0.12)


def test_rinex_4(simulated, tmp_path):
    path = simulated.write(tmp_path, version=4.02)[0]
    obs = io.read_rinex_obs(path)
    assert obs.header.version == pytest.approx(4.02)
    first = simulated.first.observations
    assert obs.grid("G", "L1C") == pytest.approx(first.grid("G", "L1C"), abs=6e-4, nan_ok=True)


# ---- Galileo ---------------------------------------------------------------------
def _pass_near_noon(beta: float, minutes=60):
    """Satellite on a circular orbit around noon; the Sun ``beta`` degrees above the orbital plane.  Returns angle after noon, positions, velocities, Sun."""
    period = 10 * 86164.0905 / 17
    t = np.arange(-minutes * 60, minutes * 60, 10.0)
    mu = 2 * np.pi * t / period
    r = 29.6e6
    xyz = r * np.column_stack([np.cos(mu), np.sin(mu), 0 * mu])
    inertial = r * 2 * np.pi / period * np.column_stack([-np.sin(mu), np.cos(mu), 0 * mu])
    velocity = inertial - np.cross([0, 0, 7.292115e-5], xyz)
    b = np.radians(beta)
    return mu, xyz, velocity, np.tile(1.5e11 * np.array([np.cos(b), 0, np.sin(b)]), (t.size, 1)), inertial


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("beta", [-1.0, 0.3, 1.5, 3.0, 20.0])
def test_galileo_attitude(first, beta):
    mu, xyz, velocity, sun, inertial = _pass_near_noon(beta)
    ex, ey, ez = galileo_axes(xyz, velocity, sun, first)
    assert np.sum(ex * ey, axis=1) == pytest.approx(0, abs=1e-12) and np.cross(ex, ey) == pytest.approx(ez, abs=1e-12)
    s = sun - xyz
    s /= np.linalg.norm(s, axis=1)[:, None]
    far = np.abs(np.degrees(mu)) > 16
    assert np.abs(np.sum(ey * s, axis=1))[far].max() < 1e-9 and np.sum(ex * s, axis=1)[far].min() > 0             # solar panels towards the Sun
    along = inertial / np.linalg.norm(inertial, axis=1)[:, None]
    yaw = np.unwrap(np.arctan2(np.sum(ex * np.cross(ez, along), axis=1), np.sum(ex * along, axis=1)))
    speed = np.degrees(np.abs(np.diff(yaw))) / 10
    assert speed.max() < 0.21                                                                                     # degrees per second; the nominal law needs up to 1.4
    if beta == 20.0:
        assert np.abs(np.sum(ey * s, axis=1)).max() < 1e-9
