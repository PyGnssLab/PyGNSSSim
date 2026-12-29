"""Scenes with buildings, reflectometry, and the statistical channel."""

import json

import numpy as np
import pytest
from pygnsslab.constants import C
from scipy.special import fresnel as fresnel_integrals
from scipy.stats import ncx2, norm

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import reflector_heights
from pygnsssim.environment import land_mobile
from pygnsssim.environment.ground_reflection import GroundReflection, bending, layered, variable
from pygnsssim.environment.multipath import fresnel
from pygnsssim.environment.scene import Scene, SceneEffect, knife_edge
from pygnsssim.truth import read_truth

L1 = C / 1575.42e6
CANYON = [{"footprint": [[10, -100], [20, -100], [20, 100], [10, 100]], "height": 20},
          {"footprint": [[-20, -100], [-10, -100], [-10, 100], [-20, 100]], "height": 20, "surface": "glass"}]


def _unit(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


# ---- diffraction ----------------------------------------------------------------
def test_knife_edge():
    """Fresnel integrals of SciPy, and equation (31) of ITU-R P.526."""
    v = np.linspace(-5, 5, 1001)
    s, c = fresnel_integrals(v)
    exact = 0.5 * (1 + 1j) * ((0.5 - c) - 1j * (0.5 - s))
    assert np.abs(knife_edge(v) - exact).max() < 0.003
    loss = 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)
    assert -20 * np.log10(np.abs(knife_edge(v)))[v > -0.7] == pytest.approx(loss[v > -0.7], abs=0.3)


def test_edge_of_a_wall():
    """Distances to the upper edge of a long wall in closed form, and only the outline of a building counts."""
    scene = Scene([47, 7, 0])
    scene.add_building([[10, -500], [20, -500], [20, 500], [10, 500]], 15.0)
    scene.prepare()
    e = np.array([40.0, 50.0, 53.0, 60.0])
    u, start = _unit([90] * 4, e), np.tile([0.0, 0.0, 1.5], (4, 1))
    rays, faces = scene.hits(start, u)
    blockers = np.unique(np.column_stack([rays, scene.owners[faces]]), axis=0)
    top = np.arctan2(13.5, 10.0)                                                     # direction to the near edge
    assert set(blockers[:, 0]) == {0, 1, 2} and np.degrees(top) == pytest.approx(53.47, abs=0.01)
    h, d = scene.edge_parameter(start, u, blockers)
    r = np.hypot(10.0, 13.5)
    assert h == pytest.approx(r * np.abs(np.sin(top - np.radians(e)))) and d == pytest.approx(r * np.cos(top - np.radians(e)))
    # from above the roof the far edge belongs to the outline as well
    high = np.array([[0.0, 0.0, 25.0]])
    h, d = scene.edge_parameter(high, _unit([90], [-28.0]), np.zeros((0, 2), dtype=int), limit=1e9)
    assert d[0] == pytest.approx(np.hypot(20, 10) * np.cos(np.arctan2(10, 20) - np.radians(28)))


# ---- rays -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def town():
    """Eight turned boxes around the antenna, and 1500 rays from places near the middle."""
    rng = np.random.default_rng(5)
    scene, boxes = Scene([46.9, 7.4, 500.0]), []
    for _ in range(8):
        c, a, (w, d, h) = rng.uniform(-40, 40, 2), rng.uniform(0, np.pi), rng.uniform(6, 25, 3)
        if np.linalg.norm(c) < 20:
            c = c / np.linalg.norm(c) * 21
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        scene.add_building(0.5 * np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) @ turn.T + c, h)
        boxes.append((c, turn, w, d, h))
    scene.add_ground()
    scene.prepare()
    n = 1500
    place = np.column_stack([rng.uniform(-3, 3, (n, 2)), np.full(n, 1.5)])
    return scene, boxes, place, _unit(rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(0.05, 0.98, n))))


def _inside(boxes, p):
    out = np.zeros(p.shape[:-1], dtype=bool)
    for c, turn, w, d, h in boxes:
        q = (p[..., :2] - c) @ turn
        out |= (np.abs(q[..., 0]) < w / 2 - 0.02) & (np.abs(q[..., 1]) < d / 2 - 0.02) & (p[..., 2] < h - 0.02) & (p[..., 2] > 0.02)
    return out


def test_blocked_rays_go_through_a_building(town):
    """Points along every ray, tested one by one."""
    scene, boxes, place, u = town
    effect = SceneEffect()
    effect.scene = scene
    hidden = np.zeros(len(u), dtype=bool)
    hidden[effect._trace(place, u)["blockers"][:, 0]] = True
    t = np.arange(0, 120, 0.02)[:, None]
    truth = np.array([_inside(boxes, place[i] + t * u[i]).any() for i in range(len(u))])
    assert np.mean(hidden != truth) < 0.002 and 0.1 < hidden.mean() < 0.9                       # rays within 2 cm of an edge


def test_reflections_are_the_shortest_ways(town):
    """Every reflection, and only these, is found by minimising the length of the way over the faces (Fermat's principle)."""
    scene, boxes, place, u = town
    effect = SceneEffect()
    effect.scene = scene
    paths = effect._trace(place, u)
    detour = effect._detour(place[paths["index"]], u[paths["index"]], paths["faces"])
    found = {(int(i), int(f)): d for i, (f, _), d in zip(paths["index"], paths["faces"], detour, strict=True)}
    t, number, wrong = np.arange(0.02, 100, 0.02)[:, None], 0, 0
    for i in range(0, len(u), 6):
        for f, corners in enumerate(scene.faces):
            if len(corners) != 4 or scene.owner[f] == 8:
                continue
            o, one, two = corners[0], corners[1] - corners[0], corners[-1] - corners[0]
            normal = np.cross(one, two)
            if (place[i] - o) @ normal <= 0 or u[i] @ normal <= 0:
                continue

            def way(q, o=o, one=one, two=two, i=i):
                w = o + q[..., :1] * one + q[..., 1:] * two - place[i]
                return np.linalg.norm(w, axis=-1) - w @ u[i]

            at, span = np.array([0.5, 0.5]), 0.75
            for _ in range(70):
                g = np.linspace(-1, 1, 9) * span
                trial = at + np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
                at, span = trial[np.argmin(way(trial))], span * 0.75
            point = o + at[0] * one + at[1] * two
            exists = bool(np.all((at > 0) & (at < 1)))
            if exists:
                q = np.linspace(0.001, 0.999, 1500)[:, None]
                exists = not (_inside(boxes, place[i] + q * (point - place[i])).any() or _inside(boxes, point + t * u[i]).any())
            wrong += exists != ((i, f) in found)
            if exists and (i, f) in found:
                number += 1
                assert found[i, f] == pytest.approx(float(way(at[None])[0]), abs=1e-5)
    assert number > 20 and wrong <= 1


def test_two_reflections_between_parallel_walls():
    """Satellite in the plane across a street: the images of the antenna are at 2 w and at 2 w plus twice the distance."""
    scene = Scene([47, 7, 0])
    for b in CANYON:
        scene.add_building(**{**b, "surface": "metal", "height": 180})
    scene.prepare()
    effect = SceneEffect(order=2)
    effect.scene = scene
    u, place = _unit([90], [80]), np.array([[2.0, 0.0, 1.5]])
    paths = effect._trace(place, u)
    detour = effect._detour(place[paths["index"]], u[paths["index"]], paths["faces"])
    c = np.cos(np.radians(80))
    # single: wall in the west, 12 m away; double: the image moves by twice the width of the street
    assert detour == pytest.approx([2 * 12 * c, 2 * 20 * c])
    wave = effect._amplitude(np.repeat(u, len(detour), axis=0), paths["faces"], np.full(len(detour), L1), None)
    assert np.abs(wave[1]) > np.abs(wave[0])                               # two reflections restore the polarisation


def test_ground_alone_is_the_multipath_model(baseline):
    """The scene with nothing but the ground gives the numbers of the effect ``multipath``, for a tilted antenna too."""
    baseline["receiver"] = [{"name": "A", "position": [46.9, 7.4, 500], "orientation": [5, 10, 40]}]
    out = []
    for effects in ({"multipath": {"planes": [{"kind": "ground", "height": 1.5}]}}, {"scene": {}},
                    {"ground-reflection": {"height": 1.5, "surface": "concrete", "bending": False}}):
        out.append(ps.simulate({**baseline, "effects": effects}, without=("noise",)).first.truth)
    for other, name in zip(out[1:], ("scene", "ground-reflection"), strict=True):
        for kind in ("code", "phase", "rate"):
            assert getattr(other, kind)[name] == pytest.approx(getattr(out[0], kind)["multipath"], abs=1e-6, nan_ok=True)
        assert other.links.cn0 == pytest.approx(out[0].links.cn0, abs=1e-5, nan_ok=True)


# ---- a street ------------------------------------------------------------------------
def test_street(baseline, tmp_path):
    """Blocked satellites have ranges that are too long, weak signals, and a mark in the truth."""
    baseline["receiver"] = [{"name": "A", "position": [46.9, 7.4, 500]}]
    baseline["effects"] = {"scene": {"buildings": CANYON, "order": 2}}
    sim = ps.simulate(baseline, without=("noise",))
    t = sim.first.truth
    hidden, ok, e = t.links.notes["nlos"], ~t.lost[:, 0], t.code["scene"][:, 0]
    assert 0.3 < hidden.mean() < 0.95 and (hidden & ok).sum() > 100
    assert np.median(e[hidden & ok]) > 5 and e[hidden & ok].min() > -1 and np.abs(np.median(e[~hidden])) < 0.5
    assert np.median(t.links.cn0[hidden & ok, 0]) < np.median(t.links.cn0[~hidden, 0]) - 10
    # satellites along the street are seen
    along = np.abs(np.sin(t.links.azimuth)) < 0.05
    assert not hidden[along].any()
    data = read_truth(t.write(tmp_path / "t.npz"))
    assert np.array_equal(data["nlos"], hidden)
    line = t.write(tmp_path / "t.csv").read_text().splitlines()
    assert line[0].split(",")[8] == "nlos" and {x.split(",")[8] for x in line[1:]} == {"0", "1"}


def test_phase_while_walking_out_of_a_street(baseline):
    """The Doppler belongs to the phase, for reflected and diffracted signals as well."""
    baseline["scenario"].update(duration=20, interval=0.01)
    baseline["space"]["systems"] = "G"
    lat = 46.9
    baseline["receiver"] = [{"name": "A", "trajectory": [[-5, lat, 7.4, 500], [30, lat + 0.00025, 7.40001, 500]]}]
    baseline["effects"] = {"scene": {"buildings": CANYON, "origin": [lat - 0.0008, 7.4, 498.5]}, "ionosphere": {"enabled": False}}
    t = ps.simulate(baseline, without=("noise",)).first.truth
    checked, moving = 0, 0
    for j in range(len(t.links.satellites)):
        rows = t.links.rows_of_satellite(j)
        if rows.size < 3:
            continue
        phase, rate = t.phase["scene"][rows, 0], t.rate["scene"][rows, 0]
        quiet = (t.slip[rows, 0] == 0) & ~t.lost[rows, 0]
        same = quiet[1:-1] & quiet[2:] & quiet[:-2]
        # steps appear only where a ray begins or ends, or where the sum of the waves goes through zero
        d = (phase[2:] - phase[:-2]) / 0.02 - rate[1:-1]
        if same.sum() > 50:
            assert np.quantile(np.abs(d[same]), 0.95) < 0.02
            checked += int(same.sum())
            moving += np.std(rate[rows.size // 2:]) > 0.005
    assert checked > 5000 and moving >= 3 and t.slip.any()


def test_trees(baseline):
    """Way through an ellipsoid, and the law of ITU-R P.833."""
    scene = Scene([47, 7, 0])
    scene.add_tree([10, 0], radius=3, bottom=2, top=8)
    way = scene.leaves(np.array([[0, 0, 5.0], [0, 0, 5.0], [10, 0, 0.0], [10, 0, 5.0]]), np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0, 0, 1.0]]))
    assert way == pytest.approx([6, 0, 6, 3])
    baseline["receiver"] = [{"name": "A", "position": [46.9, 7.4, 500]}]
    out = []
    for trees in ([], [{"position": [0, 0], "radius": 6.0, "bottom": 3.0, "top": 11.0}]):
        effects = {"scene": {"ground": "none", "trees": trees, "leaves": 0.3}}
        out.append(ps.simulate({**baseline, "effects": effects}, without=("noise",)).first.truth.links)
    scene.trees.clear()
    scene.add_tree([0, 0], radius=6, bottom=3, top=11)
    way = scene.leaves(np.tile([0, 0, 1.5], (len(out[0]), 1)), out[0].enu)
    assert way.max() > 7 and (out[0].cn0 - out[1].cn0)[:, 0] == pytest.approx(28 * (1 - np.exp(-0.3 * way / 28)), abs=0.02)


# ---- files of buildings -------------------------------------------------------------------
def _corners(e, n):
    """Latitude and longitude [deg] of points near 47 N, 7 E on the ellipsoid."""
    m, r = 6378137.0 * (1 - 0.00669438) / (1 - 0.00669438 * np.sin(np.radians(47)) ** 2) ** 1.5, 6378137.0 / np.sqrt(1 - 0.00669438 * np.sin(np.radians(47)) ** 2)
    return 47 + np.degrees(np.asarray(n) / m), 7 + np.degrees(np.asarray(e) / (r * np.cos(np.radians(47))))


def test_files(tmp_path):
    e, n = np.array([10, 20, 20, 10, 10.0]), np.array([-5, -5, 5, 5, -5.0])
    lat, lon = _corners(e, n)
    ring = [[float(b), float(a)] for a, b in zip(lat, lon, strict=True)]
    (tmp_path / "a.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"height": "12 m"}, "geometry": {"type": "Polygon", "coordinates": [ring]}},
        {"type": "Feature", "properties": {"building:levels": "4"}, "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]}},
        {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": ring[0]}}]}))
    nodes = "".join(f'<node id="{i}" lat="{a:.9f}" lon="{b:.9f}"/>' for i, (a, b) in enumerate(zip(lat[:4], lon[:4], strict=True)))
    refs = "".join(f'<nd ref="{i}"/>' for i in (0, 1, 2, 3, 0))
    (tmp_path / "a.osm").write_text(f'<osm version="0.6">{nodes}<way id="9">{refs}<tag k="building" v="yes"/><tag k="height" v="12"/></way>'
                                    f'<way id="10">{refs}<tag k="landuse" v="grass"/></way></osm>')
    (tmp_path / "a.obj").write_text("o house\nusemtl glass\n" + "".join(f"v {x} {y} {z}\n" for z in (0, 12) for x, y in zip(e[:4], n[:4], strict=True))
                                    + "f 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\nf 5 6 7 8\n")
    faces = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]]
    points = [(x + 2600000, y + 1200000, z + 400) for z in (0, 12) for x, y in zip(e[:4], n[:4], strict=True)]
    lists = "".join("<gml:surfaceMember><gml:Polygon><gml:exterior><gml:LinearRing><gml:posList>" + " ".join(f"{v}" for i in (*f, f[0]) for v in points[i])
                    + "</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon></gml:surfaceMember>" for f in faces)
    (tmp_path / "a.gml").write_text('<core:CityModel xmlns:core="http://www.opengis.net/citygml/2.0" xmlns:bldg="http://www.opengis.net/citygml/building/2.0" '
                                    f'xmlns:gml="http://www.opengis.net/gml"><core:cityObjectMember><bldg:Building>{lists}</bldg:Building></core:cityObjectMember></core:CityModel>')
    direct = Scene([47, 7, 0])
    direct.add_building(np.column_stack([e, n]), 12.0)
    scenes = {k: Scene([47, 7, 0]) for k in ("geojson", "osm", "obj", "gml")}
    assert scenes["geojson"].add_geojson(tmp_path / "a.geojson") == 2 and scenes["osm"].add_osm(tmp_path / "a.osm") == 1
    assert scenes["obj"].add_obj(tmp_path / "a.obj") == 5 and scenes["gml"].add_citygml(tmp_path / "a.gml", [2600000, 1200000, 400]) == 5
    rng = np.random.default_rng(1)
    u = _unit(rng.uniform(0, 360, 400), rng.uniform(2, 88, 400))
    start = np.tile([0.0, 0.0, 1.5], (400, 1))
    direct.prepare()
    expected = direct.blocked(start, u)
    for scene in scenes.values():
        scene.prepare()
        assert np.array_equal(scene.blocked(start, u), expected) and len({tuple(np.round(n, 3)) for n in scene.normal}) == 5 and len(scene.edges) >= 8
    assert scenes["obj"].surfaces[0] == "glass" and 20 < expected.sum() < 200
    (tmp_path / "bad.osm").write_text('<!DOCTYPE x [<!ENTITY a "b">]><osm/>')
    with pytest.raises(ValueError, match="entities"):
        direct.add_osm(tmp_path / "bad.osm")


def test_mistakes(baseline, tmp_path):
    scene = Scene([47, 7, 0])
    with pytest.raises(ValueError, match="three points"):
        scene.add_building([[0, 0], [1, 1]], 5)
    with pytest.raises(ValueError, match="unknown surface"):
        scene.add_building([[0, 0], [1, 0], [1, 1]], 5, surface="cheese")
    with pytest.raises(ValueError, match="order"):
        SceneEffect(order=3)
    with pytest.raises(ValueError, match="environment"):
        land_mobile.LandMobile("moon")
    with pytest.raises(ValueError, match="positive"):
        GroundReflection(height=0.0)
    with pytest.raises(ValueError, match="'depth'"):
        GroundReflection(layer={"surface": "snow"})
    (tmp_path / "a.xyz").write_text("")
    baseline["effects"] = {"scene": {"file": str(tmp_path / "a.xyz")}}
    with pytest.raises(ValueError, match="unknown kind of scene"):
        ps.simulate(baseline)


# ---- reflectometry ----------------------------------------------------------------------------
def test_layers():
    """No layer, a very thick lossy one, and the matrices of a stratified medium."""
    s = np.linspace(0.05, 1, 20)
    for a, b in zip(layered(s, L1, 1.5 - 0.001j, 0.0, 20 - 3j), fresnel(s, 20 - 3j), strict=True):
        assert a == pytest.approx(b)
    for a, b in zip(layered(s, L1, 5 - 0.5j, 50.0, 20 - 3j), fresnel(s, 5 - 0.5j), strict=True):
        assert a == pytest.approx(b)
    # characteristic matrix of a layer: fields at both faces, with the admittances of the media
    top, below, d, k = 2.0 - 0.01j, 15 - 2j, 0.13, 2 * np.pi / L1
    q0, q1, q2 = s + 0j, np.sqrt(top - 1 + s**2), np.sqrt(below - 1 + s**2)
    for p0, p1, p2, value in ((q0, q1, q2, layered(s, L1, top, d, below)[0]), (1 / q0, top / q1, below / q2, -layered(s, L1, top, d, below)[1])):
        x = k * q1 * d
        b, c = np.cos(x) + 1j * np.sin(x) * p2 / p1, 1j * p1 * np.sin(x) + p2 * np.cos(x)
        assert value == pytest.approx((p0 * b - c) / (p0 * b + c))


def test_bending():
    """Bennett's formula: 34.5' for a star at the horizon, 9.9' at 5 degrees, 1' at 45 degrees (all apparent elevations)."""
    for apparent, minutes in ((0.0, 34.5), (5.0, 9.9), (45.0, 0.99)):
        true = np.radians(apparent - minutes / 60)
        assert np.degrees(bending(true)) * 60 == pytest.approx(minutes, abs=0.1)


def test_heights_that_change():
    assert variable([[0, 2.0], [100, 3.0]], [0, 50, 200]) == pytest.approx([2, 2.5, 3])
    assert variable({"mean": 5, "tides": [[1.0, 12.0, 90.0]]}, [0, 3 * 3600.0]) == pytest.approx([5, 6])
    assert variable(4, [0, 1]) == pytest.approx([4, 4])


@pytest.fixture
def pier() -> dict:
    from conftest import NAV

    return {"scenario": {"name": "pier", "start": "2024-04-09T00:15:00", "duration": 5400, "interval": 15, "seed": 1}, "space": {"systems": "GE", "nav": str(NAV)},
            "receiver": [{"name": "TIDE", "position": [46.9, 7.4, 500], "elevation_mask": 3}], "effects": {"ionosphere": {"enabled": False}}}


@pytest.mark.parametrize("height, surface, limit", [(2.0, "wet soil", 0.02), (4.0, "sea water", 0.01), (7.0, "sea water", 0.01)])
def test_known_heights_are_found(pier, height, surface, limit):
    pier["effects"]["ground-reflection"] = {"height": height, "surface": surface, "azimuth": [0, 360]}
    arcs = reflector_heights(ps.simulate(pier).first.truth)
    assert len(arcs) >= 15 and np.median([a.height for a in arcs]) == pytest.approx(height, abs=limit)
    # without the correction of the bending the heights are too small
    low = reflector_heights(ps.simulate(pier).first.truth, air=None)
    assert np.median([a.height for a in low]) < height - 0.004 * height


def test_moving_water_and_snow(pier):
    """An arc shows H + dH/dt tan e / (de/dt); snow brings the reflection nearer to the antenna."""
    rise = 0.3 / 3600.0                                                                          # 0.3 m per hour
    pier["effects"]["ground-reflection"] = {"height": [[0, 5.0], [7200, 5.0 + 7200 * rise]], "surface": "sea water"}
    sim = ps.simulate(pier)
    d = [a.height - (5.0 + rise * (a.time - sim.scenario.epochs[0]) / np.timedelta64(1, "s") + rise * a.lag) for a in reflector_heights(sim.first.truth)]
    assert abs(np.median(d)) < 0.02 and np.quantile(np.abs(d), 0.8) < 0.05
    ground = {"height": 4.0, "surface": {"permittivity": 3.2}}
    deep = {**ground, "layer": {"surface": {"kind": "snow", "density": 0.45}, "depth": [[0, 1.0], [7200, 1.0]]}}
    a, b = (np.median([x.height for x in reflector_heights(ps.simulate({**pier, "effects": {"ground-reflection": g}}).first.truth)]) for g in (ground, deep))
    assert a == pytest.approx(4.0, abs=0.02) and b == pytest.approx(3.0, abs=0.12)


def test_files_for_gnssrefl(pier, tmp_path):
    pier["effects"]["ground-reflection"] = {"height": 4.0, "azimuth": [90, 270]}
    pier["products"] = {"files": ["snr"]}
    sim = ps.simulate(pier)
    path = next(p for p in sim.write(tmp_path) if p.suffix == ".snr66")
    assert path.name == "tide1000.24.snr66"
    table, k = np.loadtxt(path), sim.first.truth.links
    assert table.shape[1] == 11 and table[:, 1].max() <= 30 and table[0, 3] == 900.0
    rows = np.flatnonzero((k.names == "E03") & (np.degrees(k.elevation) <= 30)) if "E03" in k.satellites else []
    for sat in (s for s in k.satellites if s[0] == "G"):
        rows, mine = np.flatnonzero((k.names == sat) & (np.degrees(k.elevation) <= 30)), table[table[:, 0] == int(sat[1:])]
        if rows.size > 5 and np.all(np.diff(rows) > 0) and rows.size == len(mine):
            assert mine[:, 6] == pytest.approx(k.cn0[rows, 0], abs=0.006) and mine[:, 1] == pytest.approx(np.degrees(k.elevation[rows]), abs=1e-4)
            step = np.diff(mine[:, 3])
            assert 0.5 * (mine[1:, 4] + mine[:-1, 4])[step == 15] == pytest.approx((np.diff(mine[:, 1]) / step)[step == 15], abs=2e-5)
    assert set(table[:, 0] // 100) == {0.0, 2.0}


# ---- statistical channel ------------------------------------------------------------------------
def test_parameters_of_the_channel():
    table = land_mobile.parameters()
    assert set(table) == set(land_mobile.ENVIRONMENTS) and sum(len(v) for v in table.values()) == 24
    good, bad, f1, f2 = table["urban"][30]
    assert (good["mu"], good["shortest"], good["g2"], good["length"]) == (2.7332, 7.3174, 0.9323, 1.4731)
    assert (bad["mean"], bad["h2"], f1, f2) == (-17.4276, -0.8009, 0.1378, 3.3733)


@pytest.mark.parametrize("name, elevation, read", [("urban", 30, (0.29, 0.465, 0.60)), ("suburban", 30, (0.055, 0.14, 0.235)), ("urban", 60, (0.045, 0.085, 0.14))])
def test_distribution_of_the_fading(name, elevation, read):
    """Share of the way below -15, -10 and -5 dB: the closed form of section 6.1, and figure 12 of the recommendation (read from the graph)."""
    way = np.arange(0, 200000, 2.0)
    mean, spread, power, length, bad = land_mobile.states(np.random.default_rng(3), name, way, np.full(way.size, float(elevation)))
    good, poor, f1, f2 = land_mobile.parameters()[name][elevation]
    a, b, t = land_mobile._mean_length(good), land_mobile._mean_length(poor), f1 * (good["mean"] - poor["mean"]) + f2
    share = (b + t) / (a + b + 2 * t)
    assert bad.mean() == pytest.approx(share, abs=0.02)
    rng = np.random.default_rng(1)
    direct = 10 ** ((mean + spread * land_mobile._correlated(rng, way, length)) / 20)
    x = np.abs(direct + np.sqrt(10 ** (power / 10) / 2) * (rng.normal(size=way.size) + 1j * rng.normal(size=way.size)))

    def distribution(limit, p, width):
        m, z, out = np.linspace(-width, width, 41), np.linspace(-3, 3, 61), 0.0
        for q in m:
            ma = p["mean"] + q * p["spread"]
            amplitude, s2 = 10 ** ((ma + max(p["g1"] * ma + p["g2"], 1e-3) * z) / 20), 10 ** ((p["h1"] * ma + p["h2"]) / 10) / 2
            out += norm.pdf(q) * np.sum(norm.pdf(z) * ncx2.cdf(limit**2 / s2, 2, amplitude**2 / s2)) / norm.pdf(z).sum()
        return out / norm.pdf(m).sum()

    for level, graph in zip((-15, -10, -5), read, strict=True):
        limit = 10 ** (level / 20)
        closed = (1 - share) * distribution(limit, good, 1.645) + share * distribution(limit, poor, 1.2816)
        assert np.mean(x < limit) == pytest.approx(closed, abs=0.03) and closed == pytest.approx(graph, abs=0.035)


def test_channel_in_a_simulation(baseline):
    """Low satellites suffer more, nothing changes at rest, and there is no code error without delays."""
    baseline["scenario"].update(duration=300, interval=1)
    baseline["receiver"] = [{"name": "CAR", "trajectory": [[-5, 46.9, 7.4, 500], [400, 46.93, 7.4, 500]]}, {"name": "REST", "position": [46.9, 7.4, 500]}]
    baseline["effects"] = {"land-mobile": {"environment": "urban"}}
    sim, clear = ps.simulate(baseline), ps.simulate(baseline, without=("land-mobile",))
    t = sim.first.truth
    drop = [(sim[n].truth.links.cn0 - clear[n].truth.links.cn0)[:, 0] for n in ("CAR", "REST")]
    low = t.links.elevation < np.radians(40)
    assert np.median(drop[0][low]) < np.median(drop[0][~low]) and np.abs(t.code["land-mobile"]).max() < 1e-9
    j = t.links.rows_of_satellite(0)
    assert np.std(drop[0][j]) > 0.5 and drop[0].min() < -15 and 0.1 < t.links.notes["nlos"].mean() < 0.7
    rest = sim["REST"].truth.links
    for k in range(len(rest.satellites)):
        rows = rest.rows_of_satellite(k)
        assert rows.size == 0 or np.ptp(drop[1][rows]) < 1e-9
    baseline["effects"]["land-mobile"]["delay"] = 30.0
    assert 0.1 < np.std(ps.simulate(baseline).first.truth.code["land-mobile"]) < 30


def test_mean_power():
    """The closed form of the average against numbers along the way."""
    rng = np.random.default_rng(2)
    wave, turns = 0.3 * (rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))), rng.uniform(-10, 10, (3, 5))
    length = np.array([0.0001, 0.05, 2.0])
    x = np.linspace(-0.5, 0.5, 20001)[:, None] * length
    direct = np.mean(np.abs(1 + np.sum(wave * np.exp(2j * np.pi * turns * x[:, :, None]), axis=2)) ** 2, axis=0)
    assert land_mobile._mean_power(wave, turns, length) == pytest.approx(direct, rel=1e-3)
