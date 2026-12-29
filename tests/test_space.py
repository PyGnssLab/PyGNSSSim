"""Frames, propagation, constellations, own signals, receivers in orbit."""

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.constants import OMEGA_EARTH, C
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from pygnsslab.orbits.precise import PreciseEphemeris

import pygnsssim as ps
from pygnsssim.space.constellation import Constellation, OrbitTable, read_yuma, walker
from pygnsssim.space.frames import EarthRotation
from pygnsssim.space.propagation import GM, RADIUS, Forces, elements_of, gravity, kepler_state, propagate, secular_rates, sunlit

START = np.datetime64("2024-04-09T00:00:00", "ns")
SIGNALS = [{"band": "1", "mode": "C", "frequency": 1575.42e6, "modulation": "BPSK(1)", "power": 5.0},
           {"band": "5", "mode": "Q", "frequency": 1176.45e6, "modulation": "BPSK(10)", "power": 5.0}]


# ---- frames --------------------------------------------------------------------
def test_rotation_is_that_of_the_official_routine():
    erfa = pytest.importorskip("erfa")
    r = EarthRotation(START, 86400.0)
    for s in (0.0, 12345.678, 86000.0):
        utc = 60409.0 + (s - 18.0) / 86400.0
        expected = erfa.c2t06a(2400000.5, 60409.0 + (s + 51.184) / 86400.0, 2400000.5, utc, 0.0, 0.0)
        assert np.abs(r.matrices([s])[0] - expected).max() < 2e-10                                        # 5 mm at GNSS satellites


def test_there_and_back(rng):
    r = EarthRotation(START, 3600.0)
    x, v = rng.normal(size=(5, 3)) * 2e7, rng.normal(size=(5, 3)) * 3e3
    y, w = r.to_fixed([1000.0] * 5, x, v)
    a, b = r.to_celestial([1000.0] * 5, y, w)
    assert a == pytest.approx(x, abs=1e-6) and b == pytest.approx(v, abs=1e-8)
    # a place on the Earth moves with the rotation of the Earth
    _, u = r.to_celestial([1000.0], np.array([[RADIUS, 0, 0]]), np.zeros((1, 3)))
    assert np.linalg.norm(u) == pytest.approx(OMEGA_EARTH * RADIUS, rel=1e-6)


# ---- forces --------------------------------------------------------------------
def test_gravity_is_the_gradient_of_the_potential():
    """Potential of the second degree in closed form, and freedom of divergence for the full field."""
    x = np.array([[5e6, 3e6, 4.5e6], [-7e6, 1e6, 1e6]])
    c20, c21, s21 = np.sqrt(5) * -0.48416948e-3, np.sqrt(5 / 3) * -2.066155090742e-10, np.sqrt(5 / 3) * 1.384413891380e-09
    c22, s22 = np.sqrt(5 / 12) * 2.439383573283e-06, np.sqrt(5 / 12) * -1.400273703859e-06

    def potential(p):
        a, b, c = p.T
        r2 = np.sum(p**2, axis=1)
        shape = c20 * (1.5 * c**2 / r2 - 0.5) + 3 * c * (c21 * a + s21 * b) / r2 + 3 * (c22 * (a**2 - b**2) + 2 * s22 * a * b) / r2
        return GM / np.sqrt(r2) * (RADIUS**2 / r2 * shape)                                              # without the point mass

    h = 100.0
    slope = np.column_stack([(potential(x + h * e) - potential(x - h * e)) / (2 * h) for e in np.eye(3)])
    assert gravity(x, 2) - gravity(x, 0) == pytest.approx(slope, abs=1e-10)
    assert gravity(x, 0) == pytest.approx(-GM * x / np.linalg.norm(x, axis=1)[:, None] ** 3)
    h = 10.0
    divergence = sum((gravity(x + h * e, 20) - gravity(x - h * e, 20)) @ e for e in np.eye(3)) / (2 * h)
    assert np.abs(divergence).max() < 1e-12


def test_shadow():
    sun = np.array([1.5e11, 0, 0])
    x = np.array([[7e6, 0, 0], [-7e6, 0, 0], [-7e6, 6.9e6, 0], [0, 7e6, 0]])
    assert sunlit(x, sun) == pytest.approx([1, 0, 1, 1])
    y = np.linspace(6.20e6, 6.60e6, 801)
    share = sunlit(np.column_stack([np.full(801, -2e7), y, 0 * y]), sun)
    width = y[share > 0.999][0] - y[share < 0.001][-1]
    assert np.all(np.diff(share) >= -1e-12) and width == pytest.approx(2 * 6.957e8 / 1.5e11 * 2e7, rel=0.05)              # disc of the Sun


# ---- propagation ------------------------------------------------------------------
def test_ellipse_and_elements(rng):
    e = np.column_stack([rng.uniform(7e6, 4e7, 20), rng.uniform(0.001, 0.3, 20), *rng.uniform(0.1, 3.0, (4, 20))])
    x, v = kepler_state(e)
    assert elements_of(x, v) == pytest.approx(e, rel=1e-7)
    r = EarthRotation(START, 90000.0)
    _, path, _ = propagate(x[:4], v[:4], r, 86400.0, 30.0, Forces(degree=0, sun=False, moon=False, relativity=False))
    assert np.linalg.norm(path[-1] - kepler_state(e[:4], 86400.0)[0], axis=1).max() < 0.05


def test_mean_rates_of_the_flattened_earth():
    """Node and perigee of a numerical orbit in the field of J2 against the formulas of the first order."""
    e = np.array([[RADIUS + 800e3, 0.01, np.radians(63.0), 1.0, 0.7, 0.2], [26560e3, 0.01, np.radians(55.0), 1.0, 0.7, 0.2]])
    r = EarthRotation(START, 5 * 86400.0)
    t, x, v = propagate(*kepler_state(e), r, 4 * 86400.0, 60.0, Forces(degree=2, sun=False, moon=False, relativity=False))
    node = np.unwrap(np.array([elements_of(x[k], v[k])[:, 3] for k in range(0, t.size, 5)]), axis=0)
    rate = [np.polyfit(t[::5], node[:, i], 1)[0] for i in range(2)]
    assert rate == pytest.approx(secular_rates(e)[:, 0], rel=0.01)


def test_relativity_moves_a_satellite_forward():
    """The radial acceleration 3 (GM / c)^2 / r^3 of a circular orbit gives the drift -2 a t / n along the orbit."""
    a = RADIUS + 550e3
    e = np.array([[a, 0.0, 0.9, 1.0, 0.0, 0.2]])
    r = EarthRotation(START, 90000.0)
    paths = [propagate(*kepler_state(e), r, 86400.0, 30.0, Forces(degree=0, sun=False, moon=False, relativity=on))[1][-1, 0] for on in (True, False)]
    push = 3 * (GM / C) ** 2 / a**3
    assert np.linalg.norm(paths[0] - paths[1]) == pytest.approx(2 * push * 86400 / np.sqrt(GM / a**3), rel=0.01)


def test_drag_lowers_an_orbit():
    """Loss of the semi-major axis per revolution: 2 pi (Cd A / m) rho a^2 in an atmosphere at rest."""
    a = RADIUS + 400e3
    e = np.array([[a, 0.0001, np.radians(1.0), 1.0, 0.0, 0.2]])
    r = EarthRotation(START, 90000.0)
    period = 2 * np.pi * np.sqrt(a**3 / GM)
    _, x, v = propagate(*kepler_state(e), r, 10 * period, 30.0, Forces(degree=0, sun=False, moon=False, relativity=False, drag=0.02))
    lost = (a - elements_of(x[-1], v[-1])[0, 0]) / 10
    speed = 1 - OMEGA_EARTH * a / np.sqrt(GM / a)                                                      # the atmosphere turns with the Earth
    assert lost == pytest.approx(2 * np.pi * 0.02 * 3.822e-12 * a**2 * speed**2, rel=0.05)


@pytest.mark.external
def test_against_brahe():
    """One day with the same gravity field of degree 20: an independent program agrees within some millimetres."""
    bh = pytest.importorskip("brahe")
    bh.set_global_eop_provider(bh.StaticEOPProvider.from_zero())
    from pygnsssim.space import propagation as p

    start = np.datetime64("2024-04-09T00:00:18", "ns")                                                   # midnight UTC
    e = np.array([[RADIUS + 550e3, 0.001, np.radians(53), 1.0, 0.5, 0.3], [RADIUS + 1200e3, 0.001, np.radians(87.9), 2.0, 0.5, 1.3],
                  [26560e3, 0.01, np.radians(55), 2.0, 0.5, 1.3]])
    x, v = kepler_state(e)
    # the other program has the tide-free C20
    old = p._field(20)[0].copy()
    model = bh.GravityModel.from_model_type(bh.GravityModelType.EGM2008_120)
    factor = model.get(2, 0)[0] / -0.48416948e-3
    field = p._field(20)[0]
    part = (-0.48416948e-3) * np.sqrt(5) * (factor - 1)
    field[0, 3, 1] -= part
    p._field(20)[1][1, 3, 1] -= part
    field[2, 3, 0] -= 3 * part
    try:
        _, path, _ = propagate(x, v, EarthRotation(start, 90000.0), 86400.0, 30.0, Forces(degree=20, sun=False, moon=False, relativity=False))
    finally:
        p._field.cache_clear()
    assert old.shape == field.shape
    epoch = bh.Epoch.from_datetime(2024, 4, 9, 0, 0, 0.0, 0.0, bh.TimeSystem.UTC)
    force = bh.ForceModelConfig(gravity=bh.GravityConfiguration(degree=20, order=20), mass=bh.ParameterSource.value(100.0))
    for i in range(3):
        o = bh.NumericalOrbitPropagator(epoch, np.concatenate([x[i], v[i]]), bh.NumericalPropagationConfig.high_precision(), force, None)
        o.propagate_to(epoch + 86400.0)
        assert np.linalg.norm(path[-1, i] - np.array(o.current_state())[:3]) < 0.02


def test_real_satellites(data):
    """GPS satellites from the first position of precise orbits: some metres after two hours."""
    orbit = PreciseEphemeris(io.read_sp3(data / "COD0OPSFIN_20241000000_ORB_sample.SP3.gz"))
    erp = io.read_erp(data / "COD0OPSFIN_20241000000_01D_01D_ERP.ERP.gz")
    begin = START + np.timedelta64(30, "m")
    sats = [str(s) for s in orbit.sp3.sats if np.isfinite(orbit.state([str(s)], begin)[0]).all()]
    r = EarthRotation(begin, 9000.0, erp)
    p, _, v = orbit.state(sats, begin, velocity=True)
    x, w = r.to_celestial(np.zeros(len(sats)), p, v)
    t, path, _ = propagate(x, w, r, 7200.0, 300.0, Forces(degree=12, radiation=0.02))
    there = orbit.state(sats, begin + np.timedelta64(7200, "s"))[0]
    error = np.linalg.norm(r.to_fixed([7200.0] * len(sats), path[24]) - there, axis=1)
    assert len(sats) >= 25 and t[24] == 7200.0 and np.nanmedian(error) < 3 and np.nanmax(error) < 10


# ---- constellations -----------------------------------------------------------------
def test_walker():
    e = walker(24, 3, 1, 56.0, 23222e3)
    nodes, slots = np.degrees(e[:, 3]).reshape(3, 8), np.degrees(e[:, 5]).reshape(3, 8)
    assert nodes[:, 0] == pytest.approx([0, 120, 240]) and np.diff(slots[0]) == pytest.approx(45) and slots[1, 0] - slots[0, 0] == pytest.approx(15)
    star = np.degrees(walker(66, 6, 2, 86.4, 780e3, "star")[:, 3]).reshape(6, 11)
    assert np.diff(star[:, 0]) == pytest.approx(30)
    with pytest.raises(ValueError, match="multiple"):
        walker(10, 3)


@pytest.mark.parametrize("motion, limit", [("kepler", 3000), ("j2", 2000)])
def test_kinds_of_motion(motion, limit):
    """Two hours of a medium orbit: ellipse and mean rates against the numerical orbit."""
    scenario = ps.Scenario.from_dict({"scenario": {"start": "2024-04-09", "duration": 7200, "interval": 600}, "space": {"systems": ""},
                                      "receiver": [{"position": [0, 0, 0]}],
                                      "constellation": [{"system": "L", "walker": {"total": 6, "planes": 3}, "signals": SIGNALS}]})
    c = scenario.constellations[0]
    full = c.orbits(scenario)
    c.motion = motion
    simple = c.orbits(scenario)
    t = scenario.epochs
    assert np.linalg.norm(full.state(full.satellites, t[0])[0] - simple.state(simple.satellites, t[0])[0], axis=1).max() < 0.01
    d = np.linalg.norm(full.state(full.satellites, t[-1])[0] - simple.state(simple.satellites, t[-1])[0], axis=1).max()
    assert 5 < d < limit


def test_table_of_orbits():
    """The polynomials reproduce the orbit between the nodes, and its derivative is the velocity."""
    t = np.arange(0, 1200.0, 30.0)
    n = np.sqrt(GM / 6.9e6**3)
    xyz = 6.9e6 * np.stack([np.cos(n * t), np.sin(n * t), 0 * t], axis=1)[:, None]
    table = OrbitTable(["L01"], START, 30.0, xyz, np.array([[1e-5, 1e-9]]))
    s = np.array([400.0, 517.3, 605.05])
    p, c, v = table.state(["L01"] * 3, START, s, velocity=True)
    assert p == pytest.approx(6.9e6 * np.stack([np.cos(n * s), np.sin(n * s), 0 * s], axis=1), abs=1e-5)
    assert v == pytest.approx(6.9e6 * n * np.stack([-np.sin(n * s), np.cos(n * s), 0 * s], axis=1), abs=1e-6)
    assert c == pytest.approx(1e-5 + 1e-9 * s, abs=1e-15) and np.isnan(table.state(["L01", "L02"], START, [5000.0, 1.0])[0]).all()


def test_elements_of_an_earlier_epoch():
    d = {"scenario": {"start": "2024-04-09T06:00:00", "duration": 600, "interval": 60}, "space": {"systems": ""}, "receiver": [{"position": [0, 0, 0]}],
         "constellation": [{"system": "L", "walker": {"total": 3, "planes": 3, "altitude": 1200e3}, "signals": SIGNALS, "epoch": "2024-04-09T00:00:00"}]}
    late = ps.Scenario.from_dict(d)
    d["scenario"].update(start="2024-04-09T00:00:00", duration="6h")
    whole = ps.Scenario.from_dict(d)
    a, b = (s.constellations[0].orbits(s) for s in (late, whole))
    t = late.epochs[0]
    assert a.state(a.satellites, t)[0] == pytest.approx(b.state(b.satellites, t)[0], abs=0.01)


def test_almanac(data):
    """The almanac of the day: some kilometres from the broadcast ephemerides."""
    path = data / "yuma_2024_100_sample.alm"
    records = read_yuma(path, START)
    assert set(records) == {5, 13, 15, 30} and abs(records[5]["time"] - START) < np.timedelta64(8, "D")
    scenario = ps.Scenario.from_dict({"scenario": {"start": "2024-04-09T00:15:00", "duration": 3600, "interval": 600}, "space": {"systems": ""},
                                      "constellation": [{"system": "G", "almanac": str(path)}], "receiver": [{"position": [0, 0, 0]}]})
    orbit = scenario.constellations[0].orbits(scenario)
    nav = BroadcastEphemeris(io.read_rinex_nav(data / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz"))
    p, c = orbit.state(orbit.satellites, scenario.epochs[2])
    q, d = nav.state(orbit.satellites, scenario.epochs[2])
    error = np.linalg.norm(p - q, axis=1)
    assert np.nanmax(error) < 8e3 and np.nanmax(np.abs(c - d)) < 3e-6 and np.isfinite(error).sum() >= 3


def test_two_line_elements(tmp_path):
    """SGP4 in the Earth-fixed frame: height and inclination of the space station."""
    api = pytest.importorskip("sgp4.api")
    text = ("ISS (ZARYA)\n1 25544U 98067A   24100.17263889  .00015945  00000+0  28594-3 0  9994\n"
            "2 25544  51.6403 287.8391 0004682  52.4214  79.4213 15.49963537447774\n")
    lines = text.splitlines()
    text = "\n".join([lines[0], *(x[:68] + str(sum(int(c) if c.isdigit() else c == "-" for c in x[:68]) % 10) for x in lines[1:])]) + "\n"
    (tmp_path / "iss.tle").write_text(text)
    scenario = ps.Scenario.from_dict({"scenario": {"start": "2024-04-09T04:00:00", "duration": 6000, "interval": 60}, "space": {"systems": ""},
                                      "receiver": [{"position": [0, 0, 0]}],
                                      "constellation": [{"system": "T", "tle": str(tmp_path / "iss.tle"), "select": ["ZARYA"], "signals": SIGNALS}]})
    orbit = scenario.constellations[0].orbits(scenario)
    p = np.array([orbit.state(["T01"], t)[0][0] for t in scenario.epochs])
    r = np.linalg.norm(p, axis=1)
    assert 405e3 < r.min() - 6371e3 < r.max() - 6371e3 < 435e3
    assert np.degrees(np.arcsin(np.abs(p[:, 2] / r)).max()) == pytest.approx(51.64, abs=0.2)
    assert api.accelerated in (True, False)
    c = Constellation(system="T", tle="iss.tle", select=["99999"])
    with pytest.raises(ValueError, match="no such satellites"):
        c.orbits(type("S", (), {"epochs": scenario.epochs, "path": lambda self, n: tmp_path / n})())


# ---- simulations -----------------------------------------------------------------------
@pytest.fixture
def leo() -> dict:
    return {"scenario": {"name": "leo", "start": "2024-04-09T00:15:00", "duration": 600, "interval": 30, "seed": 1}, "space": {"systems": ""},
            "constellation": [{"system": "LMN", "name": "low orbit", "signals": SIGNALS,
                               "walker": {"total": 240, "planes": 12, "phasing": 1, "inclination": 55, "altitude": 1000e3}}],
            "receiver": [{"name": "ROOF", "position": [46.9, 7.4, 500]}], "effects": {"ionosphere": {"enabled": False}}}


def test_positions_with_an_own_constellation(leo, tmp_path):
    from pygnsssim.analysis.closure import close_spp

    leo["products"] = {"files": ["sp3", "clk"], "orbit_interval": 30, "clock_interval": 30}
    sim = ps.simulate(leo, without=("noise", "shapiro"))
    truth, links = sim.first.truth, sim.first.truth.links
    assert len(sim.world.satellites) == 240 and np.abs(close_spp(sim).epochs).max() < 1e-3
    # the Doppler of a low satellite is some ten times larger
    assert 25e3 < np.nanmax(np.abs(sim.first.observations.grid("L", "D1C"))) < 38e3
    # link budget: closer satellites are stronger
    assert np.corrcoef(links.cn0[:, 0], links.distance)[0, 1] < -0.9 and 30 < links.cn0[:, 0].min() < links.cn0[:, 0].max() < 60
    names = {p.suffix: p for p in sim.write(tmp_path)}
    again = io.read_rinex_obs(names[".rnx"])
    assert again.grid("L", "C1C") == pytest.approx(sim.first.observations.grid("L", "C1C"), abs=6e-4, nan_ok=True)
    orbit = PreciseEphemeris(io.read_sp3(names[".sp3"]), io.read_rinex_clk(names[".clk"]))
    t = sim.scenario.epochs[7]
    sats = [s for s in sorted(set(links.names)) if orbit.has(s)]
    p, c = orbit.state(sats, t, 11.0)
    q, d = sim.world.orbits.state(sats, t, 11.0)
    assert p == pytest.approx(q, abs=0.01) and c == pytest.approx(d, abs=5e-11)
    assert truth.code["troposphere"].min() > 2


def test_together_with_gps(leo, baseline):
    from pygnsssim.analysis.closure import close_spp

    leo["space"] = {"systems": "G", "nav": baseline["space"]["nav"]}
    sim = ps.simulate(leo, without=("noise", "shapiro"))
    assert {"G", "L"} < set(sim.first.truth.links.system) <= set("GLMN") and np.abs(close_spp(sim).epochs).max() < 1e-3
    assert ps.simulate(ps.Scenario.from_dict(sim.scenario.to_dict())).first.truth.links.names.size == sim.first.truth.links.names.size


def test_receiver_in_orbit(baseline):
    from pygnsssim.analysis.closure import close_spp

    baseline["scenario"].update(duration="50min")
    baseline["receiver"] = [{"name": "SAT", "elevation_mask": -25, "orbit": {"elements": [[RADIUS + 500e3, 0.001, 97.4, 20, 0, 0]]}}]
    with pytest.raises(ValueError, match="nequick"):
        ps.simulate(baseline)
    baseline["effects"] = {"ionosphere": {"enabled": False}}
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    t, k = sim.first.truth, sim.first.truth.links
    assert np.abs(close_spp(sim, elevation_mask=0).epochs).max() < 1e-3 and "troposphere" not in t.code
    # satellites below the horizon, but not behind the Earth: the limb is 22 degrees below
    low = np.degrees(k.elevation).min()
    assert -22.5 < low < -15
    # clock on a circular orbit: (W0 - 3/2 GM / a) / c^2, 8 cm per second
    rate = np.polyfit(k.seconds[k.epoch_index], t.code["receiver-relativity"], 1)[0]
    assert rate == pytest.approx((62636856.0 - 1.5 * GM / (RADIUS + 500e3)) / C, rel=0.01)
    up = k.antenna_axes[:, :, 2]
    assert np.sum(up * k.receiver_xyz, axis=1) == pytest.approx(-np.linalg.norm(k.receiver_xyz, axis=1))


def test_coverage(leo, baseline, tmp_path, capsys):
    from pygnsssim.analysis.coverage import coverage
    from pygnsssim.cli import main

    scenario = ps.Scenario.from_dict({**leo, "scenario": {**leo["scenario"], "duration": 3600}, "constellation": [
        {"system": "L", "signals": SIGNALS, "motion": "kepler", "walker": {"total": 24, "planes": 3, "phasing": 1, "inclination": 56, "altitude": 23222e3}}]})
    world = ps.World(scenario)
    c = coverage(world.orbits, world.satellites, scenario.epochs[::30], 30.0)
    assert c.share(4).min() == 1.0 and 6 < c.count.mean() < 11 and "whole Earth" in c.summary()
    # the same numbers as the table of one receiver
    from pygnsssim.analysis.sky import sky

    one = ps.simulate({**scenario.to_dict(), "receiver": [{"position": [c.latitudes[3], c.longitudes[5], 0], "elevation_mask": 10}]}, without=("noise",))
    s = sky(one.first.truth.links)
    assert s.total[0] == c.count[0, 3, 5] and s.pdop[0] == pytest.approx(c.pdop[0, 3, 5], rel=1e-3)
    text = f"""[scenario]
start = 2024-04-09T00:15:00
duration = 600
[space]
systems = "GE"
nav = "{baseline['space']['nav']}"
[[receiver]]
position = [0, 0, 0]
"""
    (tmp_path / "c.toml").write_text(text)
    assert main(["coverage", str(tmp_path / "c.toml"), "--grid", "30", "--epochs", "2"]) == 0 and "median PDOP" in capsys.readouterr().out


def test_mistakes(leo):
    c = leo["constellation"][0]
    for changes, text in (({"signals": []}, "signals are needed"), ({"system": "l"}, "capital letter"), ({"elements": [[1, 2, 3, 4, 5, 6]]}, "exactly one"),
                          ({"motion": "magic"}, "'numerical'"), ({"signals": [{"band": "1", "mode": "C"}]}, "frequency"),
                          ({"signals": [{**SIGNALS[0], "modulation": "FM"}]}, "BPSK")):
        with pytest.raises(ValueError, match=text):
            ps.Scenario.from_dict({**leo, "constellation": [{**c, **changes}]})
    with pytest.raises(ValueError, match="own letter"):
        ps.Scenario.from_dict({**leo, "space": {"systems": "GL"}})
