"""Moving disturbances of the atmosphere and movements of the ground."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.site.ground import GroundMotion, OwnDisplacement


def _one(baseline, **effects):
    baseline["effects"] = effects
    return ps.simulate(baseline)


def test_travelling_wave(baseline):
    baseline["scenario"].update(duration="90min")
    baseline["space"]["systems"] = "G"
    sim = _one(baseline, **{"travelling-ionosphere": {"amplitude": 1.0, "period": 600, "speed": 300, "azimuth": 0.0}})
    t = sim.first.truth
    delay, links = t.code["travelling-ionosphere"], t.links
    assert t.phase["travelling-ionosphere"] == pytest.approx(-delay) and delay[:, 1] / delay[:, 0] == pytest.approx((1575.42 / 1227.6) ** 2)
    # one TECU delays L1 by 16.2 cm; the slant factor is at most 3
    high = links.elevation > np.radians(60)
    assert np.abs(delay[high, 0]).max() == pytest.approx(0.162 * 1.05, rel=0.1)
    # 27 km further north the wave arrives 90 s later
    a = baseline["receiver"][0]["position"]
    baseline["receiver"][1]["position"] = [a[0] + np.degrees(27000 / 6371e3), a[1], a[2]]
    sim = ps.simulate(baseline)
    x, y = (sim[n].truth for n in ("BASE", "ROVE"))
    sat = "G30"
    rows = [np.flatnonzero(v.links.names == sat) for v in (x, y)]
    assert y.code["travelling-ionosphere"][rows[1][3:], 0] == pytest.approx(x.code["travelling-ionosphere"][rows[0][:-3], 0], abs=0.02)   # the directions differ a little


def test_storm_front(baseline):
    baseline["scenario"].update(duration="60min", interval=10)
    sim = _one(baseline, **{"ionosphere-front": {"gradient": 300, "width": 30, "speed": 100, "azimuth": 0, "arrival": 1200}})
    a, b = (sim[n].truth for n in ("BASE", "ROVE"))
    passed = 0
    for j in range(len(a.links.satellites)):
        da, db = (t.code["ionosphere-front"][t.links.rows_of_satellite(j), 0] for t in (a, b))
        if da.size == db.size and da.size and da.min() == 0 and da.max() > 8.99:
            assert da.max() == pytest.approx(9.0)                                                  # 300 mm/km over 30 km
            # the second station is 3.34 km further north: 300 mm/km times this distance less; the pierce points of low satellites are a little closer
            assert (da - db).max() == pytest.approx(0.95 * 0.3e-3 * np.radians(0.03) * 6371e3, rel=0.1)
            passed += 1
    assert passed >= 3


def test_weather_front(baseline):
    baseline["scenario"].update(duration="90min")
    baseline["effects"] = {"troposphere-front": {"amplitude": 0.08, "width": 20, "speed": 15, "azimuth": 90, "arrival": 2700}}
    t = ps.simulate(baseline).first.truth
    v, links = t.code["troposphere-front"], t.links
    time, up = links.seconds[links.epoch_index], np.sin(links.elevation)
    high = links.elevation > np.radians(30)
    assert np.abs(v[time < 1500][links.elevation[time < 1500] > 0.5]).max() == 0
    assert (v * up)[high & (time > 4000)] == pytest.approx(0.08, rel=0.01)
    # half of the change when the middle passes; satellites in the west see more of it
    now = high & (np.abs(time - 2700) < 16)
    west = np.sin(links.azimuth[now]) < 0
    assert (v * up)[now][west].mean() > 0.04 > (v * up)[now][~west].mean()


def test_disturbances_have_a_doppler(baseline):
    baseline["scenario"].update(duration="10min", interval=1)
    t = _one(baseline, **{"travelling-ionosphere": {"amplitude": 1.0, "period": 300}}).first.truth
    rows = t.links.rows_of_satellite(t.links.satellites.index("G30"))
    p, d = t.phase["travelling-ionosphere"][rows, 0], t.rate["travelling-ionosphere"][rows, 0]
    assert (p[2:] - p[:-2]) / 2 == pytest.approx(d[1:-1], abs=1e-6) and np.abs(d).max() > 1e-3


def test_ground_motion():
    t = np.arange(0, 1000, 0.1)
    quake = GroundMotion(steps=[[100, 0.5, -0.2, 0.1, 10]], waves=[[100, 0, 0, 0.3, 5, 30]], creep=[[200, 0.864, 0, 0]])
    d = quake.enu(t)
    assert not d[t < 100].any() and d[-1] == pytest.approx([0.5 + 0.864 * 800 / 86400, -0.2, 0.1], abs=1e-4)
    assert 0.2 < np.abs(d[:, 2] - 0.1).max() < 0.5 and np.abs(np.diff(d, axis=0)).max() < 0.06
    assert OwnDisplacement([[0, 0, 0, 0], [10, 1, 0, 0]]).enu(np.array([5.0]))[0] == pytest.approx([0.5, 0, 0])
    with pytest.raises(ValueError, match="rows of 5"):
        GroundMotion(steps=[[1, 2, 3]])


def test_earthquake_moves_the_antenna(baseline):
    from pygnsssim.analysis.closure import close_spp

    baseline["scenario"].update(duration="5min", interval=10)
    baseline["effects"] = {"ground-motion": {"steps": [[150, 1.0, 2.0, -0.5, 5]]}}
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    xyz = sim.first.truth.links.receiver_xyz
    assert np.linalg.norm(xyz[-1] - xyz[0]) == pytest.approx(np.sqrt(5.25), abs=1e-6)
    assert np.abs(close_spp(sim).epochs).max() < 5e-4                                                       # the position follows
