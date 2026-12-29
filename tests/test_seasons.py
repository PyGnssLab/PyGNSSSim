"""Plants, snow, frozen soil and sea ice: materials, layers, and their change over months."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.environment.layers import FLOE, SEA, Canopy, Covering, SeaIce, Snow
from pygnsssim.environment.multipath import fresnel
from pygnsssim.environment.surfaces import brine_share, dry_snow, ice, permittivity, salinity_of_ice, sea_ice, soil, vegetation
from pygnsssim.environment.terrain import Ground, amount, stack

DAY, WAVE = 86400.0, 0.19
SOIL = {"kind": "soil", "moisture": 0.2}


def field_of(baseline, options, minutes: int = 61) -> dict:
    baseline["scenario"].update(duration=f"{minutes}min", start="2024-04-09T00:05:00", interval=60)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 3.0, "signals": {"G": ["1C", "2L"]}}]
    baseline["effects"] = {"noise": {"enabled": False}, "landscape": {"scattered": False, "transition": 0.0, "turn": 0.0, **options}}
    return baseline


# ---- materials ---------------------------------------------------------------------------------------
def test_ice_and_snow_of_the_recommendation():
    """Values read from the figures 7 to 10 of ITU-R P.527-6."""
    def close(value, real, loss, within=0.03):
        assert complex(value) == pytest.approx(real - 1j * loss, rel=within)

    close(sea_ice(1.0, 0.2, -5.0, "frazil")[0], 6.1, 4.2)
    close(sea_ice(10.0, 0.2, -5.0, "frazil")[0], 4.85, 1.6)
    along, across = sea_ice(1.0, 0.2, -5.0, "columnar")
    close(along, 4.0, 0.05)
    close(across, 9.6, 10.8)
    old = sea_ice(1.5, 3.0, -10.0, "old", air=0.1)[0]
    assert old.real == pytest.approx(3.18 * (1.0 - 0.1 * 0.9), abs=0.05) and sea_ice(1.5, 3.0, -10.0, "old", air=0.0)[0] == pytest.approx(ice(1.5, -10.0))
    close(dry_snow(1.0, 0.4, -10.0), 1.76, 1e-4)
    assert dry_snow(1.4, 0.4, 0.0, 1e-9) == pytest.approx(dry_snow(1.4, 0.4, 0.0), rel=1e-6)
    wet = [complex(dry_snow(1.4, 0.4, 0.0, w)) for w in (0.0, 0.02, 0.05, 0.1)]
    assert np.all(np.diff(np.real(wet)) > 0.0) and np.all(np.diff(np.imag(wet)) < 0.0)
    # volume of the brine: about S (49.2 / |T| + 0.5) / 1000
    assert salinity_of_ice(0.3573) == pytest.approx(7.31, abs=0.01) and brine_share(-5.0, 10.0) == pytest.approx(0.104, abs=0.005) and brine_share(-20.0, 10.0) < 0.035
    with pytest.raises(ValueError, match="frazil"):
        sea_ice(1.5, 1.0, -5.0, "green")


def test_plants_of_the_recommendation():
    """Values read from the figures 17 to 20 of ITU-R P.527-6."""
    for f, m, t, real, loss in ((0.1, 0.68, 22.0, 37.0, 52.0), (10.0, 0.68, 22.0, 20.5, 9.0), (0.1, 0.26, 22.0, 10.6, 6.3), (10.0, 0.26, 22.0, 4.7, 1.5),
                                (0.1, 0.68, -7.0, 14.2, 5.8), (1.0, 0.68, -7.0, 13.5, 1.45), (0.1, 0.68, -10.0, 7.9, 1.3), (10.0, 0.68, -10.0, 6.7, 0.63)):
        assert complex(vegetation(f, m, t)) == pytest.approx(real - 1j * loss, rel=0.03)
    with pytest.raises(ValueError, match="0.7"):
        vegetation(1.5, 0.9)


def test_frozen_soil():
    """Water that freezes counts as ice: the soil becomes nearly as dry soil, the colder the more; with little water nothing changes."""
    e = [complex(soil(1.4, 0.25, "loam", t)).real for t in (10.0, 0.5, -0.5, -2.0, -10.0)]
    assert e[0] > 12.0 and e[1] > 12.0 and e[2] < 9.0 and np.all(np.diff(e[1:]) < 0.0) and e[4] == pytest.approx(complex(soil(1.4, 0.03)).real, abs=1.0)
    assert complex(soil(1.4, 0.03, "loam", -1.0)) == pytest.approx(complex(soil(1.4, 0.03, "loam", -0.9)), rel=0.01)
    g = Ground({**SOIL, "temperature": {"rows": [[0.0, 5.0], [DAY, -5.0]]}})
    s = np.array([0.3, 0.3])
    h, _ = g.coefficients(s, WAVE, np.array([0.0, DAY]))
    assert h[0] == pytest.approx(complex(fresnel(0.3, permittivity({**SOIL, "temperature": 5.0}, 299792458.0 / WAVE))[0]), abs=1e-3) and abs(h[1]) < abs(h[0]) - 0.1


# ---- layers ------------------------------------------------------------------------------------------
def test_layers_with_a_direction():
    s = np.sin(np.radians([5.0, 20.0, 50.0]))
    e, below = 4.0 - 0.1j, 60.0 - 50.0j
    assert np.array(stack(s, WAVE, [((e, e), 0.3)], below)) == pytest.approx(np.array(stack(s, WAVE, [(e, 0.3)], below)))
    along, across = 4.0 - 0.05j, 9.6 - 10.8j
    h, v = stack(s, WAVE, [((along, across), 0.3)], below)
    assert h == pytest.approx(stack(s, WAVE, [(along, 0.3)], below)[0]) and np.abs(v - stack(s, WAVE, [(along, 0.3)], below)[1]).max() > 0.02
    # a half space with a vertical axis: the angle without reflection, sin^2 of the zenith angle = ez (ex - 1) / (ex ez - 1)
    ex, ez = 3.0, 5.0
    zenith = np.arcsin(np.sqrt(ez * (ex - 1.0) / (ex * ez - 1.0)))
    assert abs(stack(np.array([np.cos(zenith)]), WAVE, [], (ex, ez))[1][0]) < 1e-9
    # a thickness that changes from place to place takes the waves from below away
    flat, rough = (stack(s, WAVE, [(4.0 - 1e-6j, 0.5, d)], below)[0] for d in (0.0, 0.1))
    assert rough == pytest.approx(fresnel(s, 4.0 - 1e-6j)[0], abs=1e-3) and np.abs(flat - rough).max() > 0.2


def test_attenuation_by_plants():
    """An even layer gives the optical depth that radiometers find, 0.11 +- 0.03 per kg/m^2 of water (Jackson and Schmugge, 1991)."""
    s, wave = np.array([1.0]), 299792458.0 / 1.413e9
    bare = abs(stack(s, wave, [], 80.0)[0][0])
    for water in (0.5, 2.0):
        plants = Canopy(height=1.0, water=water, loss=1.0, delay=1.0)
        r = abs(stack(s, wave, plants.layers(wave, 0.0), 80.0)[0][0])
        assert -np.log(r / bare) / water == pytest.approx(0.116, abs=0.01)
        strong = abs(stack(s, wave, Canopy(height=1.0, water=water).layers(wave, 0.0), 80.0)[0][0])
        assert np.log(strong / bare) / np.log(r / bare) == pytest.approx(2.5, abs=0.15)
    assert Canopy(height=0.0).layers(WAVE, 0.0) == [] and sum(d for _, d in Canopy(height=0.5).layers(WAVE, 0.0, 0.2)) == pytest.approx(0.3)
    for wrong in ({"moisture": 0.9}, {"density": 0.0}, {"top": 2.0}):
        with pytest.raises(ValueError, match="canopy"):
            Canopy(**wrong)


def test_growth():
    g = {"mean": 0.05, "growth": [[50.0 * DAY, 0.9, 40.0], [120.0 * DAY, -0.85, 1.0]]}
    assert amount(g, DAY * np.array([0.0, 30.0, 50.0, 70.0, 110.0, 130.0])) == pytest.approx([0.05, 0.14, 0.5, 0.86, 0.95, 0.10], abs=0.01)


# ---- snow --------------------------------------------------------------------------------------------
def test_snow_from_the_weather():
    """Ten cold hours with 1 mm/h, then warm days: water is kept, melts by 3 mm per degree and day, and freezes again."""
    rain = {"rows": [[0.0, 1.0], [9.5 * 3600.0, 1.0], [9.6 * 3600.0, 0.0], [1e7, 0.0]]}
    warm = {"rows": [[0.0, -5.0], [5.0 * DAY, -5.0], [5.0 * DAY + 60.0, 2.0], [6.0 * DAY, 2.0], [6.0 * DAY + 60.0, -10.0], [1e7, -10.0]]}
    snow = Snow(precipitation=rain, temperature=warm)
    t = snow.table(DAY * np.array([0.0, 0.5, 4.9, 6.0, 6.2, 30.0]))
    assert t["water"][:3] == pytest.approx([0.0, 10.0, 10.0]) and t["density"][1] == pytest.approx(110.0, abs=8.0)
    assert t["density"][2] == pytest.approx(300.0 - 200.0 * np.exp(-0.24 * 4.7), abs=6.0) and t["depth"][2] == pytest.approx(10.0 / t["density"][2], rel=1e-4)
    # one day of 2 degrees melts 6 mm; the 4 mm that are left hold 0.4 mm of water
    assert t["water"][3] == pytest.approx(4.4, abs=0.35) and t["wetness"][3] > 0.02 and t["wetness"][5] < 1e-6 and t["water"][5] == pytest.approx(t["water"][4])
    given = Snow(depth=0.5, density=300.0, wetness=0.02).table(0.0)
    assert given["water"] == pytest.approx(0.5 * 320.0) and Snow(depth=0.0).layers(WAVE, 0.0) == []
    for wrong in ({}, {"depth": 1.0, "precipitation": 1.0, "temperature": 0.0}, {"precipitation": 1.0}):
        with pytest.raises(ValueError, match="snow"):
            Snow(**wrong)


@pytest.mark.parametrize("depth", [0.15, 0.6])
def test_snow_is_the_layer_of_the_older_effect(baseline, depth):
    """``ground-reflection`` was written independently: a layer of snow on soil has to give the same strengths and phases."""
    data = field_of(baseline, {"height": 2.5, "ground": {"surface": SOIL}, "snow": {"depth": depth, "density": 250.0, "uneven": 0.0}})
    a = ps.simulate(data).first.truth
    layer = {"surface": {"kind": "snow", "density": 0.25}, "depth": depth}
    data["effects"] = {"noise": {"enabled": False}, "ground-reflection": {"height": 2.5, "surface": SOIL, "layer": layer}}
    b = ps.simulate(data).first.truth
    ok = np.degrees(a.links.elevation) > 4.0
    assert np.abs(a.links.cn0 - b.links.cn0)[ok].max() < 0.02 and np.abs(a.phase["landscape"] - b.phase["ground-reflection"])[ok].max() < 1e-4
    assert np.nanmax(np.abs(a.links.notes["reflector-height"] - (2.5 - depth))) < 1e-9 and a.links.notes["environment"]["snow_depth"][0] == pytest.approx(depth)


# ---- sea ice -----------------------------------------------------------------------------------------
def test_growth_of_the_ice():
    ice_ = SeaIce(temperature=-21.8)
    assert ice_.thickness(50.0 * DAY) == pytest.approx(0.0133 * 1000.0**0.58, rel=0.01) and ice_.thickness(0.0) == 0.0
    assert ice_.freeboard(50.0 * DAY) == pytest.approx(ice_.thickness(50.0 * DAY) * (1.0 - FLOE / SEA)) and ice_._cold(50.0 * DAY) == pytest.approx(-11.8)
    spring = SeaIce(temperature={"rows": [[0.0, -11.8], [100.0 * DAY, -11.8], [101.0 * DAY, 8.2], [400.0 * DAY, 8.2]]})
    assert spring.thickness(100.0 * DAY) > 0.7 > spring.thickness(180.0 * DAY) and spring.thickness(300.0 * DAY) == 0.0 and spring.share(300.0 * DAY) == 0.0
    for wrong in ({}, {"thickness": 1.0, "temperature": 1.0}, {"thickness": 1.0, "kind": "black"}):
        with pytest.raises(ValueError, match="ice"):
            SeaIce(**wrong)


def test_lake_ice_is_the_layer_of_the_older_effect(baseline):
    depth, water = 0.4, "fresh water"
    up = depth * (1.0 - FLOE / 1000.0)
    data = field_of(baseline, {"height": 4.0, "water": {"surface": water, "wind": 9.0, "ice": {"thickness": depth, "kind": "fresh", "cold": -5.0, "uneven": 0.0}}})
    a = ps.simulate(data).first.truth
    layer = {"surface": {"kind": "ice", "temperature": -5.0}, "depth": depth}
    data["effects"] = {"noise": {"enabled": False}, "ground-reflection": {"height": 4.0 - up + depth, "surface": water, "layer": layer}}
    b = ps.simulate(data).first.truth
    ok = np.degrees(a.links.elevation) > 4.0
    assert np.abs(a.links.cn0 - b.links.cn0)[ok].max() < 0.02                                      # the waves are gone below the ice
    data = field_of(baseline, {"height": 4.0, "water": {"surface": water, "wind": 9.0, "fetch": 5.0, "ice": {"thickness": depth, "kind": "fresh", "share": 0.5}}})
    half = ps.simulate(data).first.truth
    table = half.links.notes["environment"]
    assert table["ice_share"][0] == 0.5 and table["ice_thickness"][0] == depth and 0.0 < table["wave_height"][0] < 0.4


def test_ice_makes_a_rough_sea_reflect(baseline):
    """The oscillation at low satellites is stronger above ice than above waves, as at real stations (Song et al., 2026)."""
    size = []
    for more in ({}, {"ice": {"thickness": 0.15, "roughness": 0.01}}):
        t = ps.simulate(field_of(baseline, {"height": 5.0, "water": {"wind": 8.0, "fetch": 100.0, **more}})).first.truth
        low = np.degrees(t.links.elevation) < 15.0
        size.append(np.std(t.links.cn0[low, 0]))
    assert size[1] > 1.5 * size[0]


# ---- in the landscape --------------------------------------------------------------------------------
def test_plants_weaken_the_oscillation(baseline):
    """Amplitudes for wet weights of 0.35 and 0.7 kg/m^2 as in the relation of the program gnssrefl, about 0.82 and 0.5; and the plants are in the table."""
    from pygnsssim.analysis.reflectometry import reflection_phases

    def amplitudes(water):
        options = {"height": 2.0, "transition": 15.0, "turn": -90.0, "ground": {"surface": SOIL, **({"canopy": {"height": 0.3, "water": water}} if water else {})}}
        t = ps.simulate(field_of(baseline, options, 121)).first.truth
        return {(p.satellite, round(p.azimuth)): (p.amplitude, p.phase) for p in reflection_phases(t, 2.0, elevation=(5.0, 25.0)) if p.signal == "2L"}, t

    bare, _ = amplitudes(0.0)
    for water, size in ((0.245, 0.82), (0.49, 0.5)):
        some, t = amplitudes(water)
        assert np.median([some[k][0] / bare[k][0] for k in bare]) == pytest.approx(size, abs=0.12)
        assert np.median([(some[k][1] - bare[k][1] + 180.0) % 360.0 - 180.0 for k in bare]) < 0.0
    assert t.links.notes["environment"]["canopy_water_ground"][0] == pytest.approx(0.49)
    # a patch with the same plants changes nothing
    ground = {"surface": SOIL, "canopy": {"height": 0.3, "water": 0.4}}
    patch = {"patches": [{"circle": [0, 0, 0.001], **ground}]}
    a, b = (ps.simulate(field_of(baseline, {"height": 2.0, "ground": ground, **more})).first.truth for more in ({}, patch))
    ok = np.degrees(a.links.elevation) > 5.0
    assert np.sqrt(np.mean((a.links.cn0 - b.links.cn0)[ok] ** 2)) < 0.05
    with pytest.raises(ValueError, match="up to the antenna"):
        ps.simulate(field_of(baseline, {"height": 1.0, "ground": {"canopy": {"height": 1.2}}}))
    with pytest.raises(ValueError, match="canopy has no setting"):
        ps.simulate(field_of(baseline, {"ground": {"canopy": {"leaves": 3}}}))


def test_every_other_day(baseline, tmp_path):
    from pygnsssim.experiments.campaign import run

    data = field_of(baseline, {"height": 2.0, "ground": {"surface": SOIL, "canopy": {"height": 0.3, "water": {"growth": [[2.0 * DAY, 1.0, 4.0]]}}}})
    data["scenario"].update(start="2024-04-09T00:00:00", duration="110min", interval=600, origin="2024-04-07T00:00:00")
    files = run(data, tmp_path, workers=1, every=2)
    assert len(files) == 2 and files[1].read_text().splitlines()[2].endswith(",0.3,0.5")
    with pytest.raises(ValueError, match="every"):
        run(data, tmp_path, workers=1, every=0)


def test_covering_and_files(baseline, tmp_path):
    """Snow buries plants; amounts may come from files; a winter runs on over the days of a campaign."""
    ground, canopy = Ground(SOIL), Canopy(height=0.3, water=0.5)
    s, t = np.sin(np.radians([10.0, 30.0])), np.zeros(2)
    only = Covering(ground, None, Snow(depth=0.4)).coefficients(s, WAVE, t)
    both = Covering(ground, canopy, Snow(depth=0.4)).coefficients(s, WAVE, t)
    assert np.array(both) == pytest.approx(np.array(only))
    assert np.array(Covering(ground).coefficients(s, WAVE, t)) == pytest.approx(np.array(ground.coefficients(s, WAVE, t)))
    (tmp_path / "air.csv").write_text("time,temperature\n2024-04-08T00:00:00,-8.0\n2024-04-10T00:00:00,-8.0\n")
    data = field_of(baseline, {"height": 2.0, "snow": {"precipitation": 0.5, "temperature": {"file": "air.csv"}}, "ground": {"surface": SOIL}}, 11)
    data["scenario"]["origin"] = "2024-04-08T00:05:00"
    sim = ps.simulate(ps.Scenario.from_dict(data, tmp_path))
    table = sim.first.truth.links.notes["environment"]
    assert table["snow_water"][0] == pytest.approx(12.0, abs=0.1) and "air.csv" in sim.world.files
