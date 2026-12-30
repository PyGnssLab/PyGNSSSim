"""Pictures of a simulation: not how they look, but whether they show the numbers of the simulation."""

import re
import sys

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim import effects, pictures
from pygnsssim.cli import main
from pygnsssim.pictures import stages, surroundings
from pygnsssim.pictures.page import chapters, excerpt
from pygnsssim.pictures.style import length, unit
from pygnsssim.pictures.words import WORDS, sentence

QUAY = {
    "height": 2.0,
    "terrain": {"undulation": {"rms": 0.03, "length": 3.0, "seed": 1}},
    "ground": {"surface": {"kind": "soil", "moisture": {"mean": 0.1, "pulses": [[1800, 0.2, 0.5]]}}, "canopy": {"height": 0.3, "water": 0.4}},
    "water": {"level": {"mean": -3.0, "rows": [[0, -3.2], [7200, -2.6]]}, "wind": 3.0, "coast": {"direction": 180, "distance": 5}},
    "structures": [{"size": [20, 6, 5], "center": [10, -20], "heading": 90, "base": "water"}],
}


@pytest.fixture(scope="module")
def pair():
    return ps.simulate("examples/baseline.toml")


@pytest.fixture(scope="module")
def quay():
    from conftest import BASELINE

    d = {**BASELINE, "scenario": {**BASELINE["scenario"], "start": "2024-04-09T00:05:00", "duration": "110min", "name": "quay"},
         "receiver": [{**BASELINE["receiver"][0], "elevation_mask": 3.0, "signals": {"G": ["1C"], "E": ["1C"]}}], "effects": {"landscape": QUAY}}
    d["effects"]["landscape"]["water"]["level"] = {"rows": [[0, -3.2], [7200, -2.6]]}
    return ps.simulate(d)


@pytest.fixture(autouse=True)
def at_the_project(monkeypatch, request):
    monkeypatch.chdir(request.config.rootpath)


def test_a_sentence_for_every_step(pair):
    for name in effects.names():
        assert name in WORDS or effects.get(name).__module__.startswith("tests"), name
    assert all(sentence(n).endswith(".") for n in stages.components(pair.first.truth))


def test_one_observation_is_the_sum_of_its_steps(pair):
    """The table of the page, the observations, and the line of the file have the same numbers."""
    data = pair["ROVE"]
    a = stages.account(data, "G05")
    signal = "1C"
    n = int(np.searchsorted(data.observations.epochs, a["epoch"]))
    assert a["code"] == pytest.approx(sum(s[2] for s in a["steps"])) == pytest.approx(data.observations.series("G05", "C" + signal)[n], abs=1e-6)
    assert a["phase"] == pytest.approx(data.observations.series("G05", "L" + signal)[n], abs=1e-6)
    assert {"range", "satellite-clock", "troposphere", "receiver-clock", "noise"} <= {s[1] for s in a["steps"]}
    head, body = excerpt(data, a)
    line = re.search(r"<mark>(.*?)</mark>", body).group(1)
    assert line.startswith("G05") and float(line[3:17]) == round(a["code"], 3) and float(line[19:33]) == round(a["phase"], 3)
    assert "SIMULATED DATA, NOT MEASURED" in head and "ROVE" in head


def test_journey_draws_the_truth(pair):
    data = pair.first
    k, fig = data.truth.links, pictures.journey(data, "G05")
    panels = {ax.get_title(loc="left").split(" [")[0]: ax for ax in fig.axes if ax.get_title(loc="left")}
    assert set(panels) == {n for n in stages.components(data.truth)}
    rows = k.rows_of_satellite(k.satellites.index("G05"))
    drawn = panels["troposphere"].lines[0].get_ydata()
    assert np.nanmax(np.abs(drawn[k.epoch_index[rows]] - data.truth.code["troposphere"][rows])) < 1e-9                          # metres
    code, phase = (line.get_ydata() for line in panels["ionosphere"].lines)
    assert np.nanmax(np.abs(code + phase)) < 1e-9 and np.nanmin(code) > 0.0


def test_order_of_the_steps(pair):
    order = [stages.STAGES.index(stages.stage_of(n)) for n in stages.components(pair.first.truth)]
    assert order == sorted(order) and stages.components(pair.first.truth)[0] == "range"


def test_units():
    assert [unit(v)[1] for v in (2.1e7, 2e4, 3.0, 0.3, 0.004, 1e-6)] == ["km", "km", "m", "cm", "mm", "µm"]
    assert length(-0.0123) == "\N{MINUS SIGN}12.30 mm" and length(4.2142) == "+4.21 m" and length(0.0) == "0"


@pytest.mark.parametrize("height, elevation", [(2.0, 5.0), (17.0, 12.0)])
def test_zone_of_reflection(height, elevation):
    """Waves by way of the outline arrive half a wavelength later than by way of the point of reflection."""
    e = np.radians(elevation)
    along, across = surroundings.zone(height, e, 0.19)
    to = np.array([np.cos(e), 0.0, np.sin(e)])

    def detour(x, y):
        p = np.stack([x, y, np.full(np.shape(x), -height)], axis=-1)
        return np.linalg.norm(p, axis=-1) - p @ to

    assert np.ptp(detour(along, across)) < 1e-9
    assert detour(along, across)[0] - detour(np.array(height / np.tan(e)), np.array(0.0)) == pytest.approx(0.095, abs=1e-9)


def test_surroundings(quay):
    """The surface of the pictures is that of the effect."""
    land = surroundings.landscape_of(quay)
    g = surroundings._Ground(land, 3600.0)
    z, which, kinds = g.at(np.array([0.0, 0.0]), np.array([3.0, -30.0]))
    assert [kinds[i][1] for i in which] == ["plants", "water"] and z[1] == pytest.approx(-2.9) and abs(z[0]) < 0.15
    (corners, low, high), = g.boxes()
    assert low == pytest.approx(-2.9) and high - low == 5.0 and np.allclose(corners.mean(axis=0), [10, -20])
    for draw in (pictures.relief, pictures.section, pictures.footprints, pictures.changes):
        assert draw(quay).axes
    assert surroundings.landscape_of(ps.simulate("examples/baseline.toml")) is None


def test_heights_against_the_truth(quay, baseline):
    water = [(a.height, t) for a, t, wet in surroundings.arcs_with_truth(quay.first.truth) if wet]
    assert len(water) >= 3 and all(4.5 < t < 5.3 for _, t in water)
    assert pictures.oscillation(quay.first).axes and pictures.heights(quay.first).axes
    # a level surface without anything else, whose height is the same for all satellites
    baseline["scenario"].update(start="2024-04-09T00:05:00", duration="110min")
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 3.0}]
    baseline["effects"] = {"ground-reflection": {"height": 5.0, "surface": "sea water"}}
    truth = ps.simulate(baseline).first.truth
    assert np.nanmax(np.abs(surroundings._common(truth) - 5.0)) < 1e-9 and surroundings._common(quay.first.truth) is None
    found = [a.height for a, *_ in surroundings.arcs_with_truth(truth)]
    assert len(found) >= 6 and np.median(np.abs(np.array(found) - 5.0)) < 0.05


def test_page(quay, tmp_path):
    files = pictures.show(quay, tmp_path / "p")
    page = files[0].read_text(encoding="utf-8")
    names = [f.stem[3:] for f in files[1:]]
    assert files[0].name == "index.html" and all(f.stat().st_size > 5000 for f in files[1:])
    assert {"sky", "relief", "section", "changes", "footprints", "journey", "sizes", "receiver", "observations", "oscillation", "heights"} <= set(names)
    assert page.count("data:image/png;base64,") == len(names) and "Simulated data, not measured" in page
    assert not re.search(r"(src|href)=['\"]?https?:", page)                                                                    # it can be opened without the internet
    active = quay.scenario.effect_options(quay.first.config)
    assert {n for n in effects.names() if f">{n}</span>" in page} == set(active) >= {"landscape", "troposphere", "signal-strength", "noise"}


def test_buildings_and_ways(baseline):
    baseline["scenario"].update(duration="2min", interval=10)
    baseline["receiver"] = [{"name": "CAR", "trajectory": [[-5, 46.8771, 7.4653, 951.5], [130, 46.8780, 7.4653, 951.5]]}]
    baseline["effects"] = {"scene": {"origin": [46.8775, 7.4653, 950.0], "buildings": [{"footprint": [[9, -70], [21, -70], [21, 70], [9, 70]], "height": 18}]}}
    sim = ps.simulate(baseline)
    assert pictures.street(sim).axes and len(pictures.places(sim).axes) == 3
    titles = [t for t, _, _ in chapters(sim)]
    assert "Surroundings" in titles


def test_command(tmp_path, capsys, monkeypatch):
    out = tmp_path / "p"
    assert main(["show", "examples/baseline.toml", "-o", str(out), "--receiver", "ROVE", "--satellite", "G05", "--format", "svg"]) == 0
    assert (out / "index.html").exists() and len(list(out.glob("*.svg"))) == len(capsys.readouterr().out.split()) - 1
    assert "signal of G05" in (out / "index.html").read_text(encoding="utf-8")
    assert main(["show", "examples/baseline.toml", "-o", str(out), "--satellite", "G99"]) == 1
    assert main(["show", "examples/harbour.toml", "-o", str(out), "--day", "9"]) == 1
    err = capsys.readouterr().err
    assert "'G99' was not visible" in err and "days 1 to 4" in err
    for name in [m for m in sys.modules if m.startswith(("pygnsssim.pictures", "matplotlib"))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.delattr(ps, "pictures")
    assert main(["show", "examples/baseline.toml", "-o", str(out)]) == 1
    assert "pip install matplotlib" in capsys.readouterr().err
