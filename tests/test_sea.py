"""Water with tides, surges and waves, and ships, piers and buildings, in the effect ``landscape``."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.environment.multipath import Antenna, fresnel, reflect
from pygnsssim.environment.relief import Cover, Grid, Reflector, reach
from pygnsssim.environment.structures import Box
from pygnsssim.environment.surfaces import permittivity
from pygnsssim.environment.terrain import amount
from pygnsssim.environment.water import GRAVITY, Coast, Water, Waves, argument, glitter, resolve, slopes, wind_sea

WAVE = 0.190293673
SEA = complex(permittivity("sea water", 1.57542e9))
ANTENNA = Antenna(1.0, 10.0, 15.0, None, -90.0)


def direction(e, a):
    e, a = np.broadcast_arrays(np.radians(np.atleast_1d(e)), np.radians(np.atleast_1d(a)))
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def shore(baseline, options, minutes: int = 61, **receiver) -> dict:
    baseline["scenario"].update(duration=f"{minutes}min", start="2024-04-09T00:05:00", interval=60)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 3.0, "signals": {"G": ["1C", "2L"]}, **receiver}]
    baseline["effects"] = {"noise": {"enabled": False}, "landscape": options}
    return baseline


def difference(a, b, lowest: float = 5.0) -> np.ndarray:
    return (a.links.cn0 - b.links.cn0)[np.degrees(a.links.elevation) > lowest]


# ---- level -----------------------------------------------------------------------------------------
def test_arguments_of_the_tides():
    """The same as in the loading of pygnsslab (IERS routine), and the known speeds of the constituents."""
    from pygnsslab.models.tides import ocean_loading

    speeds = {"M2": 28.9841042, "S2": 30.0, "N2": 28.4397295, "K1": 15.0410686, "O1": 13.9430356, "MF": 1.0980331, "SSA": 0.0821373}
    t = np.datetime64("2026-06-13T07:41:00", "ns")
    for name, speed in speeds.items():
        assert argument(name, t)[1] == pytest.approx(speed, abs=2e-6)
        later = argument(name, t + np.timedelta64(5, "h"))[0]
        assert np.mod(later - argument(name, t)[0] - 5.0 * speed + 180.0, 360.0) - 180.0 == pytest.approx(0.0, abs=1e-3)
    xyz = np.array([6378137.0, 0.0, 0.0])                                                      # radial is x
    for i, name in enumerate(["M2", "S2", "N2", "K2", "K1", "O1", "P1", "Q1", "MF", "MM", "SSA"]):
        size, lag = np.zeros((3, 11)), np.zeros((3, 11))
        size[0, i], lag[0, i] = 1.0, 40.0
        up = ocean_loading(xyz, t, size, lag)[0]
        assert up == pytest.approx(np.cos(np.radians(argument(name, t - np.timedelta64(18, "s"))[0] - 40.0)), abs=1e-3)
    with pytest.raises(ValueError, match="unknown constituent"):
        argument("M9", t)


def test_level(tmp_path):
    """Tides, a surge, the pressure of the air and the record of a gauge add up."""
    seconds = 3600.0 * np.arange(0.0, 48.0, 0.5)
    w = Water(level={"mean": -3.0, "storms": [[86400.0, 0.5, 10.0]]}, pressure={"mean": 1013.25, "storms": [[86400.0, -30.0, 24.0]]})
    level = w.level(seconds)
    assert level.max() == pytest.approx(-3.0 + 0.5 + 0.298, abs=0.002) and seconds[np.argmax(level)] == 86400.0
    assert amount({"storms": [[0.0, 2.0, 10.0]]}, np.array([18000.0])) == pytest.approx(1.0)

    class Scenario:
        origin = np.datetime64("2026-06-01T00:00:00", "ns")

        @staticmethod
        def path(name):
            return tmp_path / name

    (tmp_path / "gauge.csv").write_text("# comment\ntime,level\n2026-06-01T00:00:00,1.0\n2026-06-01T01:00:00Z,2.0\n")
    files = {}
    w = Water(level={"mean": 0.5, "file": "gauge.csv", "constituents": {"M2": [1.0, 60.0]}})
    w.prepare(Scenario, files)
    tide = np.cos(np.radians(argument("M2", Scenario.origin + np.timedelta64(30, "m"))[0] - 60.0))
    assert w.level(np.array([1800.0])) == pytest.approx(2.0 + tide, abs=1e-6) and "gauge.csv" in files
    (tmp_path / "gauge.csv").write_text("0,1.0\n0,2.0\n")
    with pytest.raises(ValueError, match="ascending"):
        resolve({"file": "gauge.csv"}, Scenario)


def test_coasts():
    quay, beach = Coast({"direction": 90.0, "distance": 10.0, "depth": 5.0}), Coast({"direction": 90.0, "distance": 10.0, "slope": 10.0, "depth": 2.0})
    x, y = np.array([0.0, 15.0, 100.0]), np.zeros(3)
    assert quay.share(x, y).tolist() == [0.0, 1.0, 1.0] and quay.fall(x, y).tolist() == [0.0, 0.0, 0.0]
    assert beach.share(x, y).tolist() == [0.0, 0.0, 0.0] and beach.fall(x, y) == pytest.approx([0.0, 0.5, 2.0])
    assert Coast({"circle": [15.0, 0.0, 3.0]}).share(x, y).tolist() == [0.0, 1.0, 0.0]
    for wrong in ({}, {"direction": 1.0}, {"direction": 1.0, "distance": 1.0, "colour": 1}, {"direction": 0.0, "distance": 1.0, "slope": -3.0}):
        with pytest.raises(ValueError, match="coast"):
            Coast(wrong)


# ---- waves -----------------------------------------------------------------------------------------
def test_growth_of_the_waves():
    m0, f, full = wind_sea(10.0, 1e4)
    x = GRAVITY * 1e4 / 100.0
    assert 4.0 * np.sqrt(m0) * GRAVITY / 100.0 == pytest.approx(0.0016 * np.sqrt(x)) and f * 10.0 / GRAVITY == pytest.approx(3.5 * x**-0.33) and not full
    m0, f, full = wind_sea(10.0, 1e7)
    assert 4.0 * np.sqrt(m0) == pytest.approx(0.241 * 100.0 / GRAVITY, rel=0.01) and f == pytest.approx(0.13 * GRAVITY / 10.0) and full
    grown = wind_sea(10.0, np.geomspace(1e2, 1e7, 60))
    assert np.all(np.diff(grown[0]) >= 0.0) and np.all(np.diff(grown[1]) <= 0.0) and wind_sea(0.0, 1e5)[0] == 0.0
    # shorter signals see more of the waves; slopes of a moderate sea are some hundredths (Hwang, 2019, figure 4)
    assert slopes(*wind_sea(10.0, 1e6)[:2], 0.19, 1.0) < slopes(*wind_sea(10.0, 1e6)[:2], 0.02, 1.0) and 0.012 < slopes(*wind_sea(10.0, 1e6)[:2], 0.19, 1.0) < 0.03


def test_surface_height_over_time():
    """The random height has the variance 1 and the mean period of the spectrum; wind sea and swell add up."""
    w = Waves(6.0, 5e3, 0.3, 9.0)
    eta = np.array([w.surface(np.random.default_rng(s))(np.arange(0.0, 1800.0, 0.05)) for s in range(12)])
    assert np.var(eta) == pytest.approx(1.0, abs=0.05) and np.mean(eta) == pytest.approx(0.0, abs=0.02)
    height, period = w.height_and_period(0.0)
    assert height == pytest.approx(np.sqrt(16.0 * wind_sea(6.0, 5e3)[0] + 0.09))
    assert 2.0 * np.pi / np.std(np.diff(eta, axis=1) / 0.05) == pytest.approx(period, rel=0.12)


def test_reflection_from_waves():
    """Mean and correlation in time of the reflected wave follow the theory; its power is kept."""
    w = Water(swell={"height": 0.3, "period": 3.0}, average=0.0)
    s, t = np.sin(np.radians(12.0)), np.arange(0.0, 3000.0, 0.05)
    depth = 4.0 * np.pi / WAVE * 0.075 * s
    power = np.full(t.size, 0.25 * (1.0 - np.exp(-(depth**2))))
    calm, sine = np.full(t.size, 0.5 + 0j), np.full(t.size, s)
    wave = np.concatenate([w.moving(calm, power, sine, WAVE, t, w.sway(w.waves.surface(np.random.default_rng(n)), t)) for n in range(6)])
    assert np.mean(wave).real == pytest.approx(0.5 * np.exp(-0.5 * depth**2), abs=0.02) and np.mean(np.abs(wave) ** 2) == pytest.approx(0.25, abs=0.005)
    # Soulat et al. (2004), equations 3 and 4: exp(-(dt / tau)^2 / 2), tau = lambda tau_z / (pi sin(e) SWH), with tau_z = period / (2 pi)
    tau = WAVE * w.waves.height_and_period(0.0)[1] / (2.0 * np.pi) / (np.pi * s * 0.3)
    n = 4
    c = np.mean(np.conj(wave[:-n]) * wave[n:]).real / 0.25
    assert c == pytest.approx(np.exp(-0.5 * (0.05 * n / tau) ** 2), abs=0.03) and c < 0.95
    calm = w.moving(np.full(3, 0.5 + 0j), np.zeros(3), np.full(3, s), WAVE, np.zeros(3), np.zeros((3, 1)))
    assert calm == pytest.approx(0.5 * np.exp(-0.5 * depth**2))


def test_scattered_power():
    """Little is lost to other directions: the scattered power is what the regular wave has lost, and nothing comes from hidden places."""
    e = np.radians([15.0, 25.0, 40.0])
    grid = Grid.around(4.0, reach(4.0, e[0]))
    grid.shape(lambda x, y: 0.0 * x)
    r = Reflector(grid, [Cover(lambda sine, wavelength, time: fresnel(sine, SEA))], ANTENNA)
    flat = np.abs(r.fields(e, np.zeros(3), np.full(3, 4.0), WAVE, np.zeros(3))) ** 2
    for rms, slope in ((0.02, 0.008), (0.1, 0.02)):
        power = glitter(r, e, np.zeros(3), np.full(3, 4.0), WAVE, np.full(3, rms), np.full(3, slope))
        assert power / (flat * -np.expm1(-((4.0 * np.pi / WAVE * rms * np.sin(e)) ** 2))) == pytest.approx(1.0, abs=0.3)
    r.antenna = Antenna(1.0, 10.0, 15.0)                                                       # with another phase for left-handed waves one side is a little stronger
    power = glitter(r, e, np.zeros(3), np.full(3, 4.0), WAVE, np.full(3, 0.1), np.full(3, 0.02))
    half = glitter(r, e, np.zeros(3), np.full(3, 4.0), WAVE, np.full(3, 0.1), np.full(3, 0.02), lambda j, x, y: (x > 0.0).astype(float))
    assert half / power == pytest.approx(0.5, abs=0.02)
    assert np.all(glitter(r, e, np.zeros(3), np.full(3, 4.0), WAVE, np.zeros(3), np.full(3, 0.02)) == 0.0)


# ---- water in the landscape --------------------------------------------------------------------------
@pytest.mark.parametrize("coast", [{"direction": 100, "distance": 15}, {"circle": [20, 20, 12]}])
def test_land_and_water_of_one_kind_are_one_plane(baseline, coast):
    plane = ps.simulate(shore(baseline, {"height": 4.0, "ground": {"surface": "sea water"}, "scattered": False})).first.truth
    both = ps.simulate(shore(baseline, {"height": 4.0, "ground": {"surface": "sea water"}, "water": {"coast": coast}})).first.truth
    d = difference(plane, both)
    assert np.sqrt(np.mean(d**2)) < 0.05 and np.abs(d).max() < 0.25
    assert np.nanmax(np.abs(plane.links.notes["reflector-height"] - both.links.notes["reflector-height"])) < 1e-9


def test_tide_at_a_quay(baseline):
    """The strength over open water oscillates with the height above the changing level; behind the edge of a quay the sea is hidden."""
    level = {"mean": -3.0, "tides": [[1.0, 12.42, 0.0]]}
    t = ps.simulate(shore(baseline, {"height": 5.0, "water": {"level": {"mean": 0.0, "tides": [[1.0, 12.42, 0.0]]}}})).first.truth
    known = ps.simulate(shore(baseline, {"height": {"mean": 5.0, "tides": [[-1.0, 12.42, 0.0]]}, "ground": {"surface": "sea water"}, "scattered": False})).first.truth
    assert np.abs(difference(t, known)).max() < 1e-6 and np.nanmax(np.abs(t.links.notes["reflector-height"] - known.links.notes["reflector-height"])) < 1e-9
    k = ps.simulate(shore(baseline, {"height": 2.0, "water": {"level": level, "coast": {"direction": 180, "distance": 8}}})).first.truth.links
    h, south, low = k.notes["reflector-height"], np.cos(k.azimuth) < -0.8, np.degrees(k.elevation) < 12.0
    if (south & low).any():
        assert np.nanmin(h[south & low]) > 3.9
    assert np.nanmax(np.abs(h[np.cos(k.azimuth) > 0.2] - 2.0)) < 1e-9
    table = k.notes["environment"]
    assert table["water_level"][0] == pytest.approx(-2.0, abs=1e-3) and {"antenna_height", "water_level", "wave_height", "wave_period"} <= set(table)


def test_waves_weaken_the_oscillation(baseline):
    """More wind, less oscillation at high elevations; the noise that the waves add is the same in every run."""
    def change(**water):
        """Influence of the reflections on the strength, against a sea so rough that no regular reflection is left."""
        t = ps.simulate(shore(baseline, {"height": 5.0, "antenna": "turnstile", "scattered": water.pop("scattered", False), "water": water})).first.truth
        e = np.degrees(t.links.elevation)
        return t.links.cn0[(e > 30.0) & (e < 60.0)]

    rough = change(swell={"height": 5.0})
    calm = np.std(change() - rough)
    for wind in (1.5, 3.0, 12.0):
        k = 4.0 * np.pi / WAVE * np.sqrt(wind_sea(wind, 2e3)[0]) * np.sin(np.radians(np.linspace(30.0, 60.0, 31)))
        assert np.std(change(wind=wind, fetch=2.0) - rough) / calm == pytest.approx(np.mean(np.exp(-0.5 * k**2)), abs=0.08)
    one, two = (change(wind=4.0, fetch=2.0, scattered=True) for _ in range(2))
    assert np.array_equal(one, two) and np.std(one - rough) > 0.2
    # very fast changes are averaged away by the receiver
    wild = [np.std(change(swell={"height": 3.0, "period": 4.0}, scattered=True, average=a) - rough) for a in (0.0, 0.1, 1.0)]
    assert wild[0] > 1.5 * wild[1] > 3.0 * wild[2]


# ---- structures ------------------------------------------------------------------------------------
def test_screen_of_a_ship():
    """Half of the field at the upper edge, nearly nothing deep behind it, all of it far beside it; a deck lets waves pass below."""
    ship = Box([400.0, 10.0, 20.0], center=[0.0, 105.0], heading=90.0)

    def strength(e, a, box=ship):
        return abs(box.screen(direction(e, a), WAVE, np.zeros(1), np.zeros(1), np.array([5.0]))[0])

    edge = np.degrees(np.arctan(15.0 / 100.0))
    assert strength(edge, 0.0) == pytest.approx(0.5, abs=0.04) and strength(1.0, 0.0) < 0.07
    assert strength(3.0, 180.0) == 1.0 and strength(20.0, 0.0) == pytest.approx(1.0, abs=0.06) and strength(3.0, 80.0) == pytest.approx(1.0, abs=0.05)
    deck = Box([400.0, 10.0, 1.0], center=[0.0, 105.0], heading=90.0, bottom=40.0)
    assert strength(1.0, 0.0, deck) == pytest.approx(1.0, abs=0.05)


def test_shadow_on_the_water():
    ship = Box([40.0, 10.0, 8.0], center=[0.0, 50.0], heading=90.0, base="water")
    points = np.array([[0.0, 30.0, 0.0], [0.0, 70.0, 0.0], [0.0, 50.0, 0.0], [60.0, 50.0, 0.0]])
    which, args = np.zeros(4, dtype=int), (np.array([6.0]), np.zeros(1), np.zeros(1))
    # before the ship the satellite is hidden, behind it the antenna
    assert ship.hides(which, points, direction(10.0, 0.0), *args).tolist() == [True, True, True, False]
    assert ship.hides(which, points, direction(30.0, 0.0), *args).tolist() == [False, True, True, False]
    gone = Box([40.0, 10.0, 8.0], center=[0.0, 50.0], heading=90.0, base="water", present=[100.0, 200.0])
    assert not gone.hides(which, points, direction(10.0, 0.0), *args).any()


def test_reflection_at_a_hull():
    """The closed form follows the sum over the side of a ship; the ways by the water have the detour of the image."""
    box, height = Box([60.0, 12.0, 10.0], center=[0.0, 40.0], heading=90.0, base="water"), 6.0
    k = 2.0 * np.pi / WAVE

    def mirror(sine):
        return -1.0 + 0j * sine, 1.0 + 0j * sine

    def calm(which, x, y, sine):
        return fresnel(sine, SEA)

    u, v = (np.arange(1200) + 0.5) / 1200 - 0.5, (np.arange(300) + 0.5) / 300 - 0.5
    p = np.stack(np.broadcast_arrays(60.0 * u[:, None], 34.0, 5.0 - height + 10.0 * v[None]), axis=-1)
    r = np.sqrt(np.sum(p**2, axis=-1))
    for e, a, near in ((3.0, 180.0, 0.05), (5.0, 170.0, 0.08), (12.0, 200.0, 0.04)):
        s = direction(e, a)
        detour, wave = box.waves(s, WAVE, np.zeros(1), np.zeros(1), np.array([height]), ANTENNA, None, calm)
        total = 1j * k / (4.0 * np.pi) * np.sum((s[0] - p / r[..., None]) @ [0.0, -1.0, 0.0] / r * np.exp(-1j * k * (r - p @ s[0]))) * 0.05 * (10.0 / 300)
        one = reflect(s, [([0.0, -1.0, 0.0], mirror)], np.array([WAVE]), ANTENNA)[0]
        n = int(np.argmax(np.abs(wave[0, :4])))
        assert abs(wave[0, n] / one) == pytest.approx(abs(total), abs=near) and detour[0, n] == pytest.approx(68.0 * -s[0, 1])
        assert detour[0, 5 + n] == pytest.approx(68.0 * -s[0, 1] + 12.0 * s[0, 2])
    # a low satellite: the side alone gives nothing below the water, one of the ways by the water exists
    assert np.abs(wave[0, 5 + n]) > 0.0
    roof = Box([50.0, 50.0, 3.0], center=[0.0, 0.0])
    detour, wave = roof.waves(direction(60.0, 10.0), WAVE, np.zeros(1), np.zeros(1), np.array([5.0]), ANTENNA, None, calm)
    whole = reflect(direction(60.0, 10.0), [([0.0, 0.0, 1.0], "metal")], np.array([WAVE]), ANTENNA)[0]
    assert detour[0, 4] == pytest.approx(4.0 * np.sin(np.radians(60.0))) and wave[0, 4] == pytest.approx(whole, abs=0.03)


def test_ship_on_its_way(baseline):
    """A ship changes the observations only while it is there; it follows the tide and may hide satellites."""
    calm = {"height": 6.0, "water": {"level": {"tides": [[1.0, 12.42, 0.0]]}}}
    ship = {"size": [150.0, 25.0, 30.0], "track": [[1200.0, -400.0, 60.0], [2400.0, 400.0, 60.0]], "base": "water"}
    a, b = (ps.simulate(shore(baseline, {**calm, **more})).first.truth for more in ({}, {"structures": [ship]}))
    s = a.links.seconds[a.links.epoch_index]
    there = (s >= 1140.0) & (s <= 2460.0)
    d = np.abs(a.links.cn0 - b.links.cn0)
    assert np.nanmax(d[~there]) < 0.2 and np.nanmax(d[there]) > 1.0
    assert np.nanmax(np.abs(b.rate["landscape"])) < 0.5
    box = Box(**ship)
    place, along, low, high = box.pose(np.array([1200.0, 1800.0]), np.array([0.5, 0.2]))
    assert place.tolist() == [[-400.0, 60.0], [0.0, 60.0]] and along[0] == pytest.approx([1.0, 0.0])
    assert low.tolist() == [0.5, 0.2] and high.tolist() == [30.5, 30.2]
    assert box.exists(np.array([0.0, 1200.0, 2400.0, 2401.0])).tolist() == [False, True, True, False]


def test_moored_ship(baseline):
    """A ship that comes and goes gives the same as one that is always there while it is there, and nothing before and after."""
    ship = {"size": [80.0, 14.0, 12.0], "center": [10.0, 40.0], "heading": 90.0, "base": "water"}
    empty, always, some = (ps.simulate(shore(baseline, {"height": 6.0, "water": {}, "structures": s})).first.truth.links.cn0
                           for s in ([], [ship], [{**ship, "present": [1230.0, 2430.0]}]))
    k = ps.simulate(shore(baseline, {"height": 6.0, "water": {}})).first.truth.links
    t = k.seconds[k.epoch_index]
    there = (t >= 1230.0) & (t <= 2430.0)
    assert np.nanmax(np.abs(some - always)[there]) < 0.1 and np.nanmax(np.abs(some - empty)[~there]) < 0.1 and np.nanmax(np.abs(always - empty)) > 1.0


def test_building_on_land_and_mistakes(baseline):
    house = {"size": [12.0, 10.0, 8.0], "center": [0.0, 25.0], "surface": "concrete"}
    a, b = (ps.simulate(shore(baseline, {"height": 2.0, **more})).first.truth for more in ({}, {"structures": [house]}))
    north = (np.cos(a.links.azimuth) > 0.97) & (np.degrees(a.links.elevation) < 13.0)
    if north.any():
        assert np.median((b.links.cn0 - a.links.cn0)[north]) < -3.0
    assert np.abs(difference(a, b)).max() > 0.1
    for options, text in (({"structures": [{**house, "colour": 1}]}, "no setting 'colour'"), ({"structures": [{**house, "base": "water"}]}, "needs water"),
                          ({"structures": [{"size": [1.0, 1.0, 1.0]}]}, "center or a track"), ({"structures": [{**house, "size": [1.0, 0.0, 1.0]}]}, "size"),
                          ({"water": {"salt": 1}}, "no setting 'salt'"), ({"water": {"swell": {"length": 1.0}}}, "swell"), ({"water": {"fetch": 0.0}}, "fetch"),
                          ({"structures": [{"size": [1.0, 1.0, 1.0], "track": [[0.0, 1.0, 1.0]]}]}, "track")):
        with pytest.raises(ValueError, match=text):
            ps.simulate(shore(baseline, {"height": 2.0, **options}))
