"""Repetitions, studies, consistency of errors and covariances, data sets, coordinate series, telephones, sensors."""

import json

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.experiments import CoordinateNoise, coordinate_series, run, write_dataset
from pygnsssim.experiments.series import power_law_noise
from pygnsssim.experiments.study import Study, change, chi_square_quantile
from pygnsssim.randomness import smooth_noise


# ---- repetitions --------------------------------------------------------------
def test_repetitions_change_only_what_they_shall(baseline):
    baseline["scenario"].update(duration="10min")
    baseline["effects"] = {"turbulence": {}}
    first = ps.simulate(baseline)
    baseline["scenario"].update(run=1)
    all_new = ps.simulate(baseline).first.truth
    baseline["scenario"].update(vary=["noise"])
    noise_new = ps.simulate(baseline).first.truth
    t = first.first.truth
    assert not np.array_equal(all_new.code["noise"], t.code["noise"]) and not np.array_equal(all_new.code["turbulence"], t.code["turbulence"])
    assert np.array_equal(noise_new.code["turbulence"], t.code["turbulence"]) and np.array_equal(noise_new.ambiguity, t.ambiguity, equal_nan=True)
    assert noise_new.code["noise"] == pytest.approx(all_new.code["noise"], abs=1e-5)                   # the other clock changes the elevations by 1e-9
    again = ps.Scenario.from_dict(first.scenario.to_dict())
    assert again.run == 0 and np.array_equal(ps.simulate(again).first.truth.code["noise"], t.code["noise"])


def test_chi_square():
    stats = pytest.importorskip("scipy.stats")
    for n in (1, 3, 60, 1500):
        for p in (0.025, 0.5, 0.975):
            assert chi_square_quantile(p, n) == pytest.approx(stats.chi2.ppf(p, n), rel=1e-9)


def test_change_of_settings():
    d = {"receiver": [{"name": "A"}, {"name": "B"}]}
    change(d, "effects.noise.code", 0.5)
    change(d, "receiver.*.elevation_mask", 15)
    change(d, "receiver.1.name", "C")
    assert d == {"receiver": [{"name": "A", "elevation_mask": 15}, {"name": "C", "elevation_mask": 15}], "effects": {"noise": {"code": 0.5}}}


def test_study_of_noise(baseline, tmp_path):
    """Twice the noise gives twice the error; the runs do not depend on the number of processes."""
    baseline["scenario"].update(duration=0, interval=30)
    baseline["receiver"] = baseline["receiver"][:1]
    changes = {"effects.noise.code": [0.2, 0.4]}
    study = run(baseline, "spp", runs=12, changes=changes, without=["shapiro"], workers=2)
    alone = run(baseline, "spp", runs=12, changes=changes, without=["shapiro"], workers=1)
    assert len(study.rows) == 24 and all(np.array_equal(study[c], alone[c], equal_nan=study[c].dtype != object) for c in study.columns)
    (first, a), (second, b) = study.groups()
    assert first == {"effects.noise.code": 0.2} and b["up"] == pytest.approx(2 * a["up"], rel=0.02)
    assert "nees" in study.summary() and "effects.noise.code = 0.4" in study.summary()
    text = study.write(tmp_path / "s.csv").read_text().splitlines()
    assert len(text) == 25 and text[0].startswith("effects.noise.code,run,east")


def test_failures_do_not_end_a_study(baseline):
    baseline["scenario"].update(duration=0)
    with pytest.warns(UserWarning, match="2 of 2 simulations failed"):
        study = run(baseline, _fails, runs=2, workers=1)
    assert "ZeroDivisionError" in study.rows[0]["error"]
    with pytest.raises(ValueError, match="available"):
        run(baseline, "nonsense")


def _fails(sim):
    return {"x": 1 / 0}


# ---- errors against their covariance ----------------------------------------------
def test_errors_agree_with_the_covariance_of_point_positions(baseline):
    """Noise as the program expects it (sigma / sin(elevation)): the normalised squared error has the mean 3."""
    baseline["scenario"].update(duration=0)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = baseline["receiver"][:1]
    baseline["effects"] = {"noise": {"enabled": False}, "sine-noise": {}}
    from pygnsssim.effects import _REGISTRY, Contribution, Effect, register

    @register("sine-noise")
    class SineNoise(Effect):
        stage, deterministic = "receiver", False

        def __call__(self, links, random):
            w = np.array([random(s).normal(size=links.shape[1]) for s in links.names])
            return Contribution(code=0.5 * w / np.sin(links.elevation)[:, None])

    try:
        study = run(baseline, "spp", runs=300, without=["shapiro"], workers=1)
    finally:
        _REGISTRY.pop("sine-noise")
    mean, low, high = study.consistency()
    # the program enlarges its covariance if the residuals are large, never the opposite: slightly below 3
    assert 0.8 * low < mean < high
    for a in ("east", "north", "up"):
        assert abs(study[a].mean()) < 4 * study[a].std() / np.sqrt(300)
        assert study[a].std() == pytest.approx(np.sqrt(np.mean(study["sigma_" + a] ** 2)), rel=0.2)


@pytest.mark.parametrize("measure", ["rtk"])
def test_errors_agree_with_the_covariance_of_baselines(baseline, measure):
    """A short static baseline with the noise that the weights of the program describe."""
    baseline["scenario"].update(duration="5min", interval=30)
    baseline["receiver"][1]["position"] = [46.8789, 7.4653, 956.4]                                       # 200 m
    study = run(baseline, measure, runs=60, workers=4)
    mean, low, high = study.consistency()
    assert np.mean(study["fixed"]) > 0.5
    good = Study([r for r in study.rows if np.linalg.norm([r["east"], r["north"], r["up"]]) < 0.05], [])
    assert len(good.rows) >= 57                                                                           # wrong integers are rare
    mean, low, high = good.consistency()
    assert 0.6 * low < mean < 1.3 * high


# ---- data sets -------------------------------------------------------------------------
def test_data_set(baseline, tmp_path):
    baseline["scenario"].update(duration="10min", interval=10)
    baseline["receiver"] = baseline["receiver"][:1]
    baseline["effects"] = {"multipath-random": {}}
    d = write_dataset(baseline, tmp_path, runs=6, draw={"effects.cycle-slips.rate": [5.0, 20.0], "receiver.0.elevation_mask": {"choices": [5, 15]}},
                      split=(0.5, 0.25, 0.25), workers=3)
    parts = {n: np.load(tmp_path / f"{n}.npz") for n in ("train", "validation", "test")}
    runs = [set(np.unique(p["run"])) for p in parts.values()]
    assert not (runs[0] & runs[1] or runs[0] & runs[2] or runs[1] & runs[2]) and set.union(*runs) == set(range(1, 7))
    train = parts["train"]
    assert len({len(train[c]) for c in train.files}) == 1 and d["parts"]["train"]["slips"] == np.count_nonzero(train["slip"]) > 5
    # a slip shows up in the change of the phase against the Doppler
    wave = 299792458.0 / train["frequency"]
    slipped = (train["slip"] != 0) & np.isfinite(train["phase_minus_doppler"])
    assert np.corrcoef(train["phase_minus_doppler"][slipped], (train["slip"] * wave)[slipped])[0, 1] > 0.5
    quiet = (train["slip"] == 0) & np.isfinite(train["geometry_free_change"]) & (train["signal"] == 1)
    assert np.nanstd(train["geometry_free_change"][quiet & (train["elevation"] > 40)]) < 0.02
    assert 0.2 < np.std(train["code_error"]) < 3 and np.abs(np.median(train["code_residual"])) < 5
    text = json.loads((tmp_path / "dataset.json").read_text())
    assert len(text["drawn"]) == 6 and 5 <= text["drawn"][0]["effects.cycle-slips.rate"] <= 20 and set(text["columns"]) == set(train.files)


# ---- coordinate series -----------------------------------------------------------------------
def test_flicker_noise(rng):
    """Variance of the difference of two values k apart: 4 / pi (1 + 1/3 + ... + 1/(2 k - 1)) for noise without beginning."""
    x = np.array([power_law_noise(rng, 200, -1.0, past=20000) for _ in range(400)])
    for k in (1, 3, 10, 50):
        expected = 4 / np.pi * np.sum(1 / (2 * np.arange(1, k + 1) - 1))
        assert np.mean((x[:, k:] - x[:, :-k]) ** 2) == pytest.approx(expected, rel=0.04)
    walk = np.array([power_law_noise(rng, 200, -2.0) for _ in range(400)])
    assert np.mean((walk[:, 100:] - walk[:, :-100]) ** 2) == pytest.approx(100, rel=0.1)
    assert power_law_noise(rng, 100000, 0.0).std() == pytest.approx(1, rel=0.02)


def test_series_is_found_again():
    """The fit of pygnsslab finds velocity, seasons and steps; its uncertainty of the velocity agrees with the errors."""
    place = np.array([4208830.0, 2334850.0, 4171267.0])
    errors, sigmas = [], []
    for seed in range(12):
        series, motion = coordinate_series(place, "2015-01-01", 5, velocity=(20, 15, -2), annual=(1, 2, 5), steps=[["2017-06-01", 10, -5, 20]], interval=7,
                                           noise=CoordinateNoise(), missing=0.05, seed=seed)
        fit = series.fit(steps=["2017-06-01"])
        errors.append(1e3 * fit.velocity - [20, 15, -2])
        sigmas.append(1e3 * fit.velocity_sigma)
        assert np.abs(1e3 * fit.components["up"].steps[0] - 20) < 15
    ratio = np.sqrt(np.mean(np.square(errors), axis=0) / np.mean(np.square(sigmas), axis=0))
    assert np.all((ratio > 0.5) & (ratio < 1.8))
    quiet, motion = coordinate_series(place, "2015-01-01", 3, velocity=(20, 0, 0), noise=CoordinateNoise((0, 0, 0), (0, 0, 0)))
    assert quiet.enu == pytest.approx(motion, abs=1e-6) and motion[-1, 0] == pytest.approx(0.06, abs=1e-4)


def test_station_motion_and_loading(baseline, tmp_path):
    from pygnsssim.site.ground import OwnDisplacement, StationMotion

    world = type("W", (), {"scenario": ps.Scenario.from_dict(baseline)})()                              # 2024-04-09 00:15
    effect = StationMotion(velocity=[10, 0, 0], annual=[0, 0, 4], reference="2020-01-01")
    effect.prepare(world, None)
    e = effect.enu(np.array([0.0]))[0]
    assert e[0] == pytest.approx(0.010 * 1560.01 / 365.25, abs=1e-6) and e[2] == pytest.approx(0.004 * np.cos(2 * np.pi * 99.01 / 365.25), abs=1e-6)
    path = tmp_path / "load.csv"
    path.write_text("# loading\nmjd,east,north,up\n60409.0,0.001,0,0.002\n60410.0,0.001,0,0.006\n")
    loading = OwnDisplacement(file=str(path))
    loading.prepare(world, None)
    assert loading.enu(np.array([-900.0, 42300.0])) == pytest.approx(np.array([[1, 0, 2], [1, 0, 4]]) / 1e3)
    world.scenario.start = np.datetime64("2024-04-11", "ns")
    with pytest.raises(ValueError, match="cover"):
        OwnDisplacement(file=str(path)).prepare(world, None)


# ---- telephones ---------------------------------------------------------------------------------
def test_smooth_noise(rng):
    x = smooth_noise(rng, np.arange(4000) * 0.5, 4.35, 60)
    assert x.std() == pytest.approx(1, abs=0.03)
    for lag in (1, 4, 20):
        t = 0.5 * lag / 4.35
        assert np.mean(x[lag:] * x[:-lag]) == pytest.approx((1 + t) * np.exp(-t), abs=0.03)


def test_smartphone(baseline):
    from conftest import ZIMM

    baseline["scenario"].update(level="realistic", duration="30min", interval=1)
    baseline["space"]["antex"] = ZIMM["space"]["antex"]
    baseline["receiver"] = [{"name": "PHON", "position": [46.8771, 7.4653, 500], "profile": "smartphone", "signals": {"G": ["1C", "5Q"], "E": ["1C", "5Q"]}}]
    r = ps.simulate(baseline).first
    t = r.truth
    code, strength, there = t.code["phone-tracking"][:, 0], t.links.cn0[:, 0], ~t.lost[:, 0]
    assert "tracking-noise" not in t.code and code[(strength > 40) & (strength < 44)].std() == pytest.approx(2.4, rel=0.2)
    assert code[(strength > 28) & (strength < 32)].std() == pytest.approx(10.6, rel=0.25)
    assert np.mean(t.phase_lost[there, 0]) == pytest.approx(0.06, abs=0.03) and np.isnan(t.ambiguity[t.phase_lost]).all()
    hours = np.sum(~t.phase_lost[there, 0]) / 3600
    assert np.count_nonzero(t.slip[there, 0]) / hours == pytest.approx(156, rel=0.2) and t.flag[there, 0].any()
    # the code is there while the phase is missing
    grid = r.observations
    assert np.isfinite(grid.grid("G", "C1C")).sum() > np.isfinite(grid.grid("G", "L1C")).sum()
    baseline["effects"] = {"phone-tracking": {"duty_cycle": True}}
    baseline["scenario"]["duration"] = "2min"
    t = ps.simulate(baseline).first.truth
    assert np.all(t.slip[~t.phase_lost] != 0)


# ---- further sensors ---------------------------------------------------------------------------------
def test_sensors_of_a_vehicle(baseline, tmp_path):
    from pygnsslab.models.troposphere import standard_atmosphere

    baseline["scenario"].update(duration="4min", interval=10)
    baseline["platform"] = [{"name": "CAR", "motion": {"vehicle": "car", "route": [[46.88, 7.46, 900], [46.89, 7.46, 940], [46.89, 7.48, 900]]},
                             "sensors": {"wheel": {"scale": 0, "noise": 0.0, "step": 0.1}, "barometer": {"offset": 0, "weather": 0, "noise": 0.0},
                                         "magnetometer": {"vehicle": 0, "noise": 0.0}}}]
    baseline["receiver"] = [{"name": "ROOF", "platform": "CAR"}]
    sim = ps.simulate(baseline)
    s, body = sim.platforms["CAR"].sensors, sim.platforms["CAR"].body
    speed = np.linalg.norm(body.state(s["wheel"]["seconds"])[1], axis=1)
    assert s["wheel"]["speed"] == pytest.approx(speed, abs=0.2) and np.allclose(s["wheel"]["speed"] * 10, np.round(s["wheel"]["speed"] * 10))
    assert s["barometer"]["pressure"][0] == pytest.approx(standard_atmosphere(900.0)[0], abs=0.01)
    m = s["magnetometer"]
    size = np.linalg.norm([m[f"field_{a}"][0] for a in ("forward", "right", "down")])
    assert 47000 < size < 49500 and m["field_down"][0] > 40000                                                # Switzerland: 48 microtesla, steep
    assert np.arctan2(m["field_right"][0], m["field_forward"][0]) == pytest.approx(np.radians(3.3), abs=0.02)            # declination, heading north
    assert {"baseline_CAR_wheel.csv", "baseline_CAR_barometer.csv", "baseline_CAR_magnetometer.csv"} <= {p.name for p in sim.write(tmp_path)}
    baseline["platform"][0]["sensors"] = {"radar": {}}
    with pytest.raises(ValueError, match="available: wheel"):
        ps.simulate(baseline)


# ---- command line ----------------------------------------------------------------------------------------
def test_commands(baseline, tmp_path, capsys):
    from pygnsssim.cli import main

    text = f"""[scenario]
name = "x"
start = 2024-04-09T00:15:00
duration = 60
[space]
systems = "G"
nav = "{baseline['space']['nav']}"
[[receiver]]
position = [46.9, 7.4, 500]
"""
    (tmp_path / "x.toml").write_text(text)
    assert main(["study", str(tmp_path / "x.toml"), "--runs", "3", "--set", "effects.noise.code=0.1,0.3", "--workers", "1", "-o", str(tmp_path / "s.csv")]) == 0
    assert "effects.noise.code = 0.3" in capsys.readouterr().out and (tmp_path / "s.csv").exists()
    assert main(["dataset", str(tmp_path / "x.toml"), "--runs", "4", "--draw", "effects.noise.code=0.1:0.5", "--csv", "--workers", "1", "-o", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d" / "train.csv").read_text().startswith("run,receiver,epoch")
    assert main(["study", str(tmp_path / "x.toml"), "--set", "nonsense"]) == 1
