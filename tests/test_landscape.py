"""Reflections in three dimensions, terrain, soil, and campaigns."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import reflection_phases, reflector_heights
from pygnsssim.cli import main
from pygnsssim.environment.ground_reflection import layered
from pygnsssim.environment.landscape import Patch, _cubic
from pygnsssim.environment.multipath import Antenna, fresnel, reflect
from pygnsssim.environment.relief import Cover, Grid, Horizon, Reflector, reach, zones_for
from pygnsssim.environment.surfaces import permittivity
from pygnsssim.environment.terrain import Ground, Terrain, amount, read_heights, stack
from pygnsssim.experiments.campaign import days, file_name, run
from pygnsssim.randomness import RandomStreams

WAVE = 0.190293673
SOIL = complex(permittivity({"kind": "soil", "moisture": 0.2}, 1.57542e9))
GROUND = Cover(lambda sine, wavelength, time: fresnel(sine, SOIL))
ANTENNA = Antenna(1.0, 10.0, 15.0, None, -90.0)
FIELD = {"height": 2.0, "ground": {"surface": {"kind": "soil", "moisture": 0.25}, "roughness": 0.01}}


def direction(e, a):
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def field_of(baseline, options, **receiver) -> dict:
    baseline["scenario"].update(duration="110min", start="2024-04-09T00:05:00")
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 3.0, "signals": {"G": ["1C", "2L"], "E": ["1C"]}, **receiver}]
    baseline["effects"] = {"noise": {"enabled": False}, "landscape": options}
    return baseline


@pytest.mark.parametrize("slope", [0.0, 8.0])
@pytest.mark.parametrize("height", [1.5, 6.0])
def test_sum_over_the_cells_of_a_plane(height, slope):
    """It is the reflection at the plane, within some percent and degrees; a wrong reference plane, eight percent steeper, matters little."""
    terrain = Terrain(slope=slope, aspect=135.0)
    grid = Grid.around(height, reach(height, np.radians(2.0)))
    grid.shape(terrain)
    normal = np.array([-terrain.tilt[0], -terrain.tilt[1], 1.0]) / np.sqrt(1.0 + 1e-4 * slope**2)
    e, a = np.repeat(np.radians([6.0, 12.0, 20.0, 35.0]), 6), np.tile(np.arange(6) * np.pi / 3.0 + 0.1, 4)
    s = direction(e, a)
    keep = np.arcsin(s @ normal) > np.radians(3.0)
    e, a, s = e[keep], a[keep], s[keep]
    exact = reflect(s, [(normal, lambda x: fresnel(x, SOIL))], np.full(len(s), WAVE), ANTENNA)
    exact = exact * np.exp(-4j * np.pi / WAVE * height * (normal[2] * (s @ normal) - s[:, 2]))
    r = Reflector(grid, [GROUND], ANTENNA)
    for plane, size, turn in (((0.0, *terrain.tilt), 0.05, 4.0), ((0.0, 0.0, 0.0), 0.12, 15.0)):
        v = r.fields(e, a, np.full(len(s), height), WAVE, np.zeros(len(s)), plane) / exact
        assert np.abs(v) == pytest.approx(1.0, abs=size) and np.degrees(np.angle(v)) == pytest.approx(0.0, abs=turn)
        assert np.std(np.abs(v)) < 0.5 * size
    assert r.field(float(e[3]), float(a[3]), height, WAVE) == pytest.approx(complex(r.fields(e, a, np.full(len(s), height), WAVE, np.zeros(len(s)))[3]))


def test_edge_of_a_surface():
    """A surface that ends at the point of reflection sends half of the wave, one that ends far behind it all of it, and nothing without a surface."""
    height, e = 5.0, np.radians(15.0)
    grid = Grid.around(height, reach(height, np.radians(4.0)))
    grid.shape(lambda x, y: 0.0 * x)
    nothing = Cover(lambda sine, wavelength, time: (0j * sine, 0j * sine))
    whole = Reflector(grid, [GROUND], ANTENNA).field(e, 0.0, height, WAVE)
    size = []
    for y in (0.0, height / np.tan(e), 1e4):
        grid.cover = (grid.north < y).astype(int)
        size.append(abs(Reflector(grid, [nothing, GROUND], ANTENNA).field(e, 0.0, height, WAVE) / whole))
    assert size[2] == pytest.approx(1.0) and size[1] == pytest.approx(0.5, abs=0.08) and size[0] < 0.25


def test_roughness():
    """The mean wave of many rough surfaces follows the theory, and the power that is missing is scattered."""
    height, e = 1.5, np.radians([20.0, 35.0])
    grid = Grid.around(height, reach(height, e[0]))
    grid.shape(lambda x, y: 0.0 * x)

    def waves(rms, seed, scattered=True):
        r = Reflector(grid, [Cover(GROUND.coefficients, rms, 0.3)], ANTENNA, seed=seed)
        return r.fields(e, np.zeros(2), np.full(2, height), WAVE, np.zeros(2), scattered=scattered)

    smooth = waves(1e-9, 1)
    theory = np.exp(-0.5 * (4.0 * np.pi / WAVE * 0.02 * np.sin(e)) ** 2)
    assert np.abs(waves(0.02, 1, False) / smooth) == pytest.approx(theory, abs=0.02)
    many = np.array([waves(0.02, s) for s in range(150)]) / smooth
    assert np.abs(many.mean(axis=0)) == pytest.approx(theory, abs=0.12) and 0.05 < np.var(many[:, 0]) < np.var(many[:, 1]) < 0.8
    assert np.array_equal(waves(0.02, 7), waves(0.02, 7))


def test_what_a_wall_hides():
    """A bank of three metres in the north: cells behind it do not see the antenna, those before it do not see low satellites behind it."""
    def bank(x, y):
        return np.where((y > 20.0) & (y < 22.0), 3.0, 0.0)

    horizon = Horizon(bank, 200.0, 0.5)
    sky = np.degrees(horizon.sky(2.0))
    assert sky[0] == pytest.approx(np.degrees(np.arctan(1.0 / 20.5)), abs=0.4) and sky[360] < 0.0
    grid = Grid.around(2.0, 100.0)
    grid.shape(bank)
    seen, needed = horizon.inwards(grid, 2.0), horizon.outwards(grid)
    north, south = np.abs(grid.azimuth - np.pi) > 2.9, np.abs(grid.azimuth - np.pi) < 0.2
    assert not seen[north & (grid.ring > 24.0) & (grid.ring < 60.0)].any() and seen[south].all()
    before = north & (grid.ring > 9.0) & (grid.ring < 11.0)
    assert np.degrees(np.arctan(needed[before])) == pytest.approx(np.degrees(np.arctan(3.0 / 10.5)), abs=2.5) and np.all(needed[south & (grid.ring < 90.0)] <= 0.0)


def test_antenna_tables():
    """The gains of the turnstile as a table give the same response; the shielding begins gradually."""
    e = np.arange(-90.0, 90.5, 0.5)
    s, shield = np.sin(np.radians(e)), 10.0**-0.5
    right, left = np.maximum((1.0 + s) / 2.0, 1e-9) * np.where(s >= 0.0, 1.0, shield), np.maximum((1.0 - s) / 2.0, 1e-9) * shield
    rows = tuple(zip(e, 20.0 * np.log10(right), 20.0 * np.log10(left), strict=True))
    d, w = direction(np.radians([10.0, 30.0, 60.0]), np.array([0.1, 2.0, 4.0])), np.full(3, WAVE)
    up = [([0.0, 0.0, 1.0], "wet soil")]
    assert reflect(d, up, w, Antenna(table=rows)) == pytest.approx(reflect(d, up, w, Antenna()), abs=1e-3)
    right = Antenna(transition=15.0)._gains(np.sin(np.radians([-20.0, 0.0, 20.0])))[0]
    assert right == pytest.approx([shield, 0.5 * (1.0 + shield), 1.0])


def test_plane_is_the_ground_reflection(baseline):
    """Without relief, patches and scattered waves the effect is the same as ``ground-reflection``, and close to the sum over the cells."""
    old = field_of(baseline, {})
    old["effects"] = {"noise": {"enabled": False}, "ground-reflection": {"height": 2.0, "surface": FIELD["ground"]["surface"], "roughness": 0.01}}
    a = ps.simulate(old).first.truth
    b = ps.simulate(field_of(baseline, {**FIELD, "scattered": False, "transition": 0.0, "turn": 0.0})).first.truth
    e = np.degrees(a.links.elevation)
    assert np.abs(a.links.cn0 - b.links.cn0)[e > 3.5].max() < 1e-3
    assert np.abs(a.phase["ground-reflection"] - b.phase["landscape"])[e > 3.5].max() < 1e-5 and np.abs(a.rate["ground-reflection"] - b.rate["landscape"]).max() < 1e-4
    same = {"circle": [0.0, 0.0, 0.001], **FIELD["ground"]}
    b, c = (ps.simulate(field_of(baseline, {**FIELD, "scattered": False, **more})).first.truth for more in ({}, {"patches": [same]}))
    assert np.abs(b.links.cn0 - c.links.cn0)[e > 5.0].max() < 0.25 and np.sqrt(np.mean((b.links.cn0 - c.links.cn0)[e > 5.0] ** 2)) < 0.04
    assert np.array_equal(b.links.notes["reflector-height"], c.links.notes["reflector-height"]) and np.nanmax(np.abs(c.links.notes["reflector-height"] - 2.0)) < 1e-9


def test_slope_changes_the_height_that_is_found(baseline):
    """The oscillation of a tilted plane belongs to the height H cos(b) cos(e - b) / cos(e), larger where the ground falls away from the antenna."""
    t = ps.simulate(field_of(baseline, {**FIELD, "scattered": False, "turn": 0.0, "terrain": {"slope": 8.0, "aspect": 90.0}})).first.truth
    arcs = reflector_heights(t, (5.0, 30.0), (1.0, 3.0))
    east = [a.height for a in arcs if 60.0 < a.azimuth < 120.0]
    west = [a.height for a in arcs if 240.0 < a.azimuth < 300.0]
    b, e = np.arctan(0.08), np.radians(17.0)
    if east:
        assert np.median(east) == pytest.approx(2.0 * np.cos(b) * np.cos(e + b) / np.cos(e), abs=0.05)
    if west:
        assert np.median(west) == pytest.approx(2.0 * np.cos(b) * np.cos(e - b) / np.cos(e), abs=0.05)
    assert east or west


def test_moisture_changes_the_phase(baseline):
    """About one degree for 1.5 % of water, as the program gnssrefl supposes, and none with an ideal turnstile."""
    def median(water, turn):
        t = ps.simulate(field_of(baseline, {"height": 2.0, "turn": turn, "ground": {"surface": {"kind": "soil", "moisture": water}}})).first.truth
        return {(p.satellite, p.signal, round(p.azimuth)): p.phase for p in reflection_phases(t, 2.0)}

    for turn, change in ((-90.0, 25.0 / 1.45), (0.0, 0.0)):
        dry, wet = median(0.08, turn), median(0.33, turn)
        d = [np.degrees(np.angle(np.exp(1j * np.radians(wet[k] - dry[k])))) for k in dry]
        assert np.median(d) == pytest.approx(change, abs=3.0)


def test_heights_of_the_terrain(tmp_path):
    x, y = np.meshgrid(1005.0 + 10.0 * np.arange(7), 2005.0 + 10.0 * np.arange(5))
    z = 100.0 + 0.1 * (x - 1005.0) + 0.2 * (y - 2005.0)
    head = "ncols 7\nnrows 5\nxllcorner 1000\nyllcorner 2000\ncellsize 10\nNODATA_value -9999\n"
    (tmp_path / "m.asc").write_text(head + "\n".join(" ".join(f"{v:.3f}" for v in row) for row in z[::-1]))
    np.savetxt(tmp_path / "m.xyz", np.column_stack([x.ravel(), y.ravel(), z.ravel()]))
    np.savez(tmp_path / "m.npz", x=x[0], y=y[:, 0], z=z)
    for name in ("m.asc", "m.xyz", "m.npz"):
        t = Terrain(file=tmp_path / name, origin=[1025.0, 2025.0])
        assert t(np.array([0.0, 10.0, 0.0]), np.array([0.0, 0.0, 5.0])) == pytest.approx([0.0, 1.0, 1.0], abs=2e-3)
    assert t.plane(1.0, 0.0)[1:] == pytest.approx((0.1, 0.2), abs=0.03)
    with pytest.raises(ValueError, match="outside"):
        Terrain(file=tmp_path / "m.asc", origin=[0.0, 0.0])
    (tmp_path / "hole.asc").write_text(head + "\n".join(" ".join(["-9999"] * 7) for _ in range(5)))
    for name, text in (("hole.asc", "missing"), ("m.tif", "gdal_translate")):
        with pytest.raises(ValueError, match=text):
            read_heights(tmp_path / name)
    # degrees: one arc second is about thirty metres
    np.savez(tmp_path / "geo.npz", x=7.0 + np.arange(20) / 3600.0, y=46.0 + np.arange(20) / 3600.0, z=np.tile(np.arange(20.0), (20, 1)))
    assert Terrain(file=tmp_path / "geo.npz", place=(46.0026, 7.0026))(np.array([21.5]), np.array([0.0]))[0] == pytest.approx(1.0, abs=0.02)


def test_random_terrain(rng):
    x, y = rng.uniform(-300.0, 300.0, size=(2, 1500))
    for kind, theory in (("gaussian", np.exp(-0.25)), ("exponential", np.exp(-0.5))):
        pairs = []
        for seed in range(25):
            t = Terrain(undulation={"rms": 0.1, "length": 4.0, "correlation": kind, "seed": seed})
            pairs.append([np.mean((t(x, y) + t._zero) * (t(x + d, y) + t._zero)) for d in (0.0, 2.0)])
        a, b = np.mean(pairs, axis=0)
        assert a == pytest.approx(0.01, rel=0.08) and b / a == pytest.approx(theory, abs=0.05)
    f = Terrain(furrows={"depth": 0.1, "spacing": 0.8, "azimuth": 30.0})
    along, across = np.array([np.sin(np.pi / 6), np.cos(np.pi / 6)]), np.array([np.cos(np.pi / 6), -np.sin(np.pi / 6)])
    assert f(*(3.3 * along)) == pytest.approx(0.0, abs=1e-12) and f(*(0.4 * across)) == pytest.approx(-0.1) and f(*(0.8 * across)) == pytest.approx(0.0, abs=1e-12)
    assert zones_for(None) == (1.0, 8.0) and zones_for(f.details)[1] == 40.0
    with pytest.raises(ValueError, match="unknown correlation"):
        Terrain(undulation={"correlation": "square"})
    with pytest.raises(ValueError, match="unknown setting"):
        Terrain(furrows={"width": 1.0})
    with pytest.raises(ValueError, match="as roughness"):
        Grid.around(2.0, 5000.0, [(0.01, 0.5)])


def test_layers_and_moisture():
    s = np.sin(np.radians([5.0, 15.0, 40.0]))
    snow, soil = complex(permittivity("snow", 1.5e9)), complex(permittivity("wet soil", 1.5e9))
    assert np.array(stack(s, WAVE, [(snow, 0.1)] * 3, soil)) == pytest.approx(np.array(layered(s, WAVE, snow, 0.3, soil)))
    assert np.array(stack(s, WAVE, [], soil)) == pytest.approx(np.array(fresnel(s, soil)))
    rain = {"mean": 0.1, "pulses": [[86400.0, 0.2, 2.0]]}
    assert amount(rain, 86400.0 * np.array([0.5, 1.0, 3.0])) == pytest.approx([0.1, 0.3, 0.1 + 0.2 * np.exp(-1.0)])
    g = Ground({"kind": "soil", "moisture": rain, "deep": 0.3})
    dry, wet = (np.array(g.coefficients(s, WAVE, 86400.0 * t)) for t in (0.0, 1.0))
    assert wet == pytest.approx(np.array(fresnel(s, complex(permittivity({"kind": "soil", "moisture": 0.3}, 299792458.0 / WAVE)))), abs=2e-3)
    assert np.abs(dry - wet).max() > 0.1 and g.water(0.0) == pytest.approx(0.1) and Ground("sea water").water(0.0) is None
    both = np.array(g.coefficients(np.repeat(s, 2), WAVE, np.tile([0.0, 86400.0], 3)))
    assert both[:, ::2] == pytest.approx(dry) and both[:, 1::2] == pytest.approx(wet)
    with pytest.raises(ValueError, match="mean, tides, pulses"):
        amount({"average": 1.0}, 0.0)
    for texture in ("silty clay", "loam", "sandy loam"):
        assert np.isfinite(permittivity({"kind": "soil", "moisture": 0.02, "texture": texture}, 1.2e9))


def test_patches():
    x, y = np.array([0.0, 5.0, 0.0, -8.0]), np.array([1.0, 5.0, 30.0, 0.0])
    assert Patch({"circle": [0, 0, 6]}).inside(x, y).tolist() == [True, False, False, False]
    assert Patch({"polygon": [[-1, 0], [6, 0], [6, 6], [-1, 6]], "surface": "sea water"}).inside(x, y).tolist() == [True, True, False, False]
    assert Patch({"sector": [350, 50, 2, 40]}).inside(x, y).tolist() == [False, True, True, False]
    for wrong in ({}, {"circle": [0, 0]}, {"circle": [0, 0, 1], "colour": 1}, {"circle": [0, 0, 1], "length": 0.0}):
        with pytest.raises(ValueError, match="landscape"):
            Patch(wrong)


def test_cubic_interpolation():
    x = np.sort(np.append(np.linspace(0.0, 10.0, 40), 10.0))[:-1]
    t = np.linspace(0.0, 10.0, 301)
    assert np.abs(_cubic(x, np.exp(1j * x), t) - np.exp(1j * t)).max() < 0.01 and _cubic(x[:2], x[:2] + 0j, x[:2]).real == pytest.approx(x[:2])


def test_uneven_field(baseline, tmp_path):
    """Terrain, patches and a pond in one scenario: the height over the pond is in the truth, and the surroundings are written."""
    options = {"height": 2.0, "terrain": {"undulation": {"rms": 0.03, "length": 3.0}}, "ground": {**FIELD["ground"], "length": 0.05},
               "patches": [{"sector": [0, 180, 0, 300], "surface": "fresh water", "step": -0.5}]}
    baseline["space"]["systems"] = "G"
    data = field_of(baseline, options)
    data["scenario"]["duration"] = "61min"
    sim = ps.simulate(data)
    k = sim.first.truth.links
    h, east = k.notes["reflector-height"], np.sin(k.azimuth) > 0.2
    low = np.degrees(k.elevation) < 40.0
    assert np.nanmean(h[east & low]) == pytest.approx(2.5, abs=0.15) and np.nanmean(h[(np.sin(k.azimuth) < -0.2) & low]) == pytest.approx(2.0, abs=0.15)
    assert np.std(k.cn0[low, 0]) > 0.3
    names = [p.name for p in sim.write(tmp_path)]
    lines = (tmp_path / "baseline_BASE_environment.csv").read_text().splitlines()
    assert "baseline_BASE_environment.csv" in names and lines[1] == "time,antenna_height,moisture_ground" and lines[2].endswith(",2,0.25") and len(lines) == 2 + 13


def test_uneven_ground_gets_more_zones(baseline, monkeypatch):
    """The effect itself has to use the zones that the relief needs, not only the functions below it."""
    from pygnsssim.environment import landscape

    used = []

    class Watched(landscape.Reflector):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            used.append(self.zones)

    monkeypatch.setattr(landscape, "Reflector", Watched)
    baseline["space"]["systems"] = "G"
    data = field_of(baseline, {"height": 2.0, "scattered": False, "terrain": {"undulation": {"rms": 0.05, "length": 4.0}}})
    data["scenario"]["duration"] = "10min"
    ps.simulate(data)
    assert used == [zones_for([(4.0, 0.05)])] and used[0][1] >= 16.0


def test_elevation_model_in_a_scenario(baseline, tmp_path):
    """A geographic model around the receiver: the ground falls by 5 % to the east; a hill hides low satellites; the file is in the record."""
    lat, lon = 46.8771 + (np.arange(61) - 30) / 10800.0, 7.4653 + (np.arange(61) - 30) / 10800.0
    east = np.radians(lon - 7.4653) * 6378137.0 * np.cos(np.radians(46.8771))
    north = np.radians(lat - 46.8771) * 6371000.0
    z = 900.0 - 0.05 * east[None, :] + 60.0 * np.exp(-((np.hypot(east[None, :] + 150.0, north[:, None]) / 40.0) ** 2))
    np.savez(tmp_path / "hill.npz", x=lon, y=lat, z=z)
    baseline["space"]["systems"] = "G"
    data = field_of(baseline, {"height": 2.0, "scattered": False, "terrain": {"file": "hill.npz"}})
    data["scenario"]["duration"] = "61min"
    sim = ps.simulate(ps.Scenario.from_dict(data, tmp_path))
    t = sim.first.truth
    k, a = t.links, np.degrees(t.links.azimuth)
    assert "hill.npz" in sim.world.files
    behind = (np.abs(a - 270.0) < 8.0) & (np.degrees(k.elevation) < 18.0)
    assert t.lost[behind].all() and not t.lost[(a < 200.0) & (np.degrees(k.elevation) > 8.0), 0].any()
    down = (np.abs(a - 90.0) < 40.0) & (np.degrees(k.elevation) < 20.0)
    if down.any():
        assert np.nanmin(k.notes["reflector-height"][down]) > 2.1


def test_campaign(baseline, tmp_path, capsys):
    """Days are cut at midnight; time in the surroundings runs on; noise is new on every day, the power of the satellites is not."""
    rain = {"mean": 0.1, "pulses": [[1800.0, 0.2, 1.0]]}
    data = field_of(baseline, {"height": 2.0, "ground": {"surface": {"kind": "soil", "moisture": rain}}})
    data["scenario"].update(start="2024-04-08T23:30:00", duration="60min", interval=60)
    data["effects"].update({"noise": {}, "signal-strength": {"satellite_sigma": 1.0}})
    parts = days(ps.Scenario.from_dict(data))
    assert [(str(p.start)[:16], p.duration, p.day) for p in parts] == [("2024-04-08T23:30", 1740.0, 1), ("2024-04-09T00:00", 1800.0, 2)]
    assert all(p.origin == parts[0].start for p in parts) and file_name("roof 1", parts[1]) == "ROOF00XXX_S_20241000000_31M_01M_MO"
    data["scenario"].update(start="2024-04-09T00:00:00", duration="50min")
    long = ps.simulate(data).first.truth.links.notes["environment"]["moisture_ground"]
    data["scenario"].update(start="2024-04-09T00:40:00", duration="10min", origin="2024-04-09T00:00:00", day=2)
    second = ps.simulate(data)
    assert second.first.truth.links.notes["environment"]["moisture_ground"] == pytest.approx(long[-11:])
    data["scenario"]["day"] = 3
    third = ps.simulate(data)
    a, b = second.first.truth, third.first.truth
    assert a.links.cn0 == pytest.approx(b.links.cn0, abs=1e-4) and not np.allclose(a.code["noise"], b.code["noise"])
    data["scenario"].update(start="2024-04-09T00:00:00", duration="20min", day=0)
    files = run(data, tmp_path / "a", workers=1)
    assert [p.name for p in files] == ["BASE00XXX_S_20241000000_21M_01M_MO.rnx", "baseline_BASE_environment.csv"]
    from pygnsssim.receiver.profiles import write_toml

    data["scenario"]["start"] = str(data["scenario"]["start"])
    data["scenario"].pop("origin")
    path = write_toml(tmp_path / "s.toml", data)
    assert main(["run", str(path), "--by-day", "--workers", "1", "-o", str(tmp_path / "b")]) == 0 and "environment.csv" in capsys.readouterr().out


def test_lasting_numbers():
    s = RandomStreams(3, ("day", "2", "x"), ("x",)).child("ROOF")
    assert s.lasting("G01").normal() == RandomStreams(3, ("x",)).child("ROOF")("G01").normal() != s("G01").normal()
    plain = RandomStreams(3, ("x",))
    assert plain.lasting("a").normal() == plain("a").normal()


@pytest.mark.parametrize("slope", [0.0, 6.0])
def test_height_that_the_oscillation_shows(baseline, slope):
    """On a slope it is not the height above the point of reflection, but the rate of the detour over the sine of the elevation; here from the image of the antenna."""
    k = ps.simulate(field_of(baseline, {"height": 2.0, "terrain": {"slope": slope, "aspect": 120.0}, "bending": False})).first.truth.links
    a = np.radians(120.0)
    normal = np.array([np.sin(a), np.cos(a), 100.0 / slope if slope else 1e9])
    normal /= np.linalg.norm(normal)
    detour = lambda e: direction(e, k.azimuth) @ (2.0 * 2.0 * normal[2] * normal)                                                   # noqa: E731
    e, h = k.elevation, 1e-5
    expected = 0.5 * (detour(e + h) - detour(e - h)) / (np.sin(e + h) - np.sin(e - h))
    low = np.degrees(e) < 40.0
    assert np.nanmax(np.abs(k.notes["apparent-height"] - expected)[low]) < 2e-3
    vertical = np.nanmax(np.abs(k.notes["reflector-height"] - expected)[low])
    assert vertical < 1e-3 if slope == 0.0 else vertical > 0.5
