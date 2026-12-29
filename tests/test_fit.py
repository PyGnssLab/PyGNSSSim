"""Measuring a receiver from its observations, and profiles from files."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.cli import main
from pygnsssim.receiver.clock import ReceiverClock
from pygnsssim.receiver.fit import MIDDLE, clock_settings, compare, explain, fit
from pygnsssim.receiver.measure import Measures, _arcs, _since, changes, deviation, measure
from pygnsssim.receiver.profiles import Profile, profile, write_toml

LAGS = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0])
#: settings of a receiver, to be found again
KNOWN = Profile(clock={"oscillator": "tcxo", "steering": "millisecond", "drift": 5e-7}, signals={"G": ["1C", "2W"], "E": ["1C", "5Q"]}, effects={
    "signal-strength": {"model": "geodetic", "resolution": 0.5,
                        "signals": {"G1": {"elevation": [0.0, 90.0], "strength": [36.0, 48.0], "slow": [1.0, 1.0], "time": 120.0}}},
    "tracking-noise": {"signals": {"G1C": {"code": 0.4, "code_slope": 0.0, "phase": 0.0012, "phase_slope": 1.0}, "G2": {"phase": 0.00154, "phase_slope": 1.0},
                                   "E1C": {"code": 0.1, "code_slope": 0.0}}},
    "multipath-random": {"signals": {n: {"elevation": [0.0, 90.0], "code": [0.6, 0.6], "phase": [0.0, 0.0], "time": 60.0} for n in ("G1", "G2", "E1", "E5")}}})


@pytest.fixture(scope="module")
def recorded(data):
    """Observations of the receiver with the known settings, and what a fit needs."""
    from conftest import ZIMM

    space = {"antex": ZIMM["space"]["antex"]}
    nav = str(data / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")
    s = {"scenario": {"name": "known", "start": "2024-04-09T00:00:00", "duration": "115min", "interval": 10, "seed": 5, "level": "realistic"},
         "space": {"systems": "GE", "nav": nav, **space}, "receiver": [{"name": "TRUE", "position": [46.8771, 7.4653, 956.4], "elevation_mask": 0.0, "profile": KNOWN}]}
    return ps.simulate(s), {"nav": nav, "space": space}


def process(rng, epochs, satellites, white, slow, time):
    """White noise plus a Gauss-Markov process, one column for every satellite."""
    keep = np.exp(-1.0 / time)
    x = np.empty((epochs, satellites))
    x[0] = rng.normal(size=satellites)
    for k in range(1, epochs):
        x[k] = keep * x[k - 1] + np.sqrt(1.0 - keep**2) * rng.normal(size=satellites)
    return slow * x + white * rng.normal(size=x.shape)


def test_white_and_slow_part(rng):
    """The changes of an artificial series follow the formulas in the module, with first and third differences, and both parts are found again."""
    v = process(rng, 40000, 6, 0.3, 0.5, 40.0)
    arcs, bins = np.zeros(v.shape, dtype=int) + np.arange(6), np.full(v.shape, 7)
    r = np.exp(-LAGS / 40.0)
    for order, g in ((1, 1.0 - r), (3, 1.0 - 1.5 * r + 0.6 * r**2 - 0.1 * r**3)):
        table = changes(v, arcs, bins, LAGS.astype(int), order=order)
        assert table[:, 7] == pytest.approx(np.sqrt(0.09 + 0.25 * g), rel=0.05) and np.isnan(table[:, 6]).all()
        p = explain(table, LAGS, np.full(MIDDLE.size, 45.0), order)
        assert (p.white, p.slow[7], p.time) == (pytest.approx(0.3, rel=0.05), pytest.approx(0.5, rel=0.06), pytest.approx(40.0, rel=0.3))


def test_a_parabola_does_not_matter(rng):
    t = np.arange(3000.0)[:, None]
    v = rng.normal(size=(3000, 4))
    arcs, bins = np.zeros(v.shape, dtype=int) + np.arange(4), np.full(v.shape, 3)
    a, b = (changes(x, arcs, bins, np.array([1, 4, 16]), order=3)[:, 3] for x in (v, v + 1e-3 * t**2 + 5.0 * t))
    assert a == pytest.approx(b, rel=1e-6)


def test_noise_that_depends_on_the_strength():
    """Exact numbers: noise with a slope, multipath with a table."""
    strength = np.linspace(28.0, 50.0, MIDDLE.size)
    slow = np.linspace(0.8, 0.2, MIDDLE.size)
    d = 0.2**2 * 10.0 ** (-1.2 * (strength - 45.0) / 10.0) + slow**2 * (1.0 - np.exp(-LAGS / 60.0))[:, None]
    p = explain(np.sqrt(d), LAGS, strength, time=60.0)
    assert (p.white, p.slope) == (pytest.approx(0.2, rel=0.02), pytest.approx(1.2, abs=0.05)) and p.slow[4:] == pytest.approx(slow[4:], rel=0.05)


def test_known_noise(rng):
    """If the white part is given, the rest is adjusted to it."""
    v = process(rng, 40000, 6, 0.3, 0.5, 40.0)
    table = changes(v, np.zeros(v.shape, dtype=int) + np.arange(6), np.full(v.shape, 7), LAGS.astype(int))
    p = explain(table, LAGS, np.full(MIDDLE.size, 45.0), white=0.3, slope=1.0)
    assert (p.white, p.slope) == (pytest.approx(0.3), 1.0) and p.slow[7] == pytest.approx(0.5, rel=0.03)


def test_outliers(rng):
    x = rng.normal(size=5000)
    assert deviation(np.append(x, [80.0] * 20)) == pytest.approx(1.0, abs=0.04) and np.isnan(deviation(x[:10]))


def test_jumps_across_missing_epochs():
    v = np.array([[0.0], [0.0], [np.nan], [9.0], [9.0]])
    assert _since(v)[[1, 3, 4], 0].tolist() == [0.0, 9.0, 0.0]
    ok = np.isfinite(v)
    assert _arcs(ok, np.nan_to_num(np.abs(_since(v))) > 1.0, 1)[:, 0].tolist() == [0, 0, -1, 1, 1] and _arcs(ok, np.zeros_like(ok), 1)[:, 0].tolist() == [0, 0, -1, 0, 0]


def test_known_receiver_is_found(recorded):
    sim, options = recorded
    f = fit(sim.first.observations, rounds=2, **options)
    m, effects = f.real, f.profile.effects
    assert (m.interval, m.steering, set(m.systems())) == (10.0, "millisecond", {"G", "E"}) and set(f.signals) == {"G1C", "G2W", "E1C", "E5Q"}
    assert effects["signal-strength"]["resolution"] == 0.5 and f.profile.signals == KNOWN.signals
    assert f.profile.clock["drift"] == pytest.approx(5e-7, rel=0.05)
    strength, noise, wave = (effects[n]["signals"] for n in ("signal-strength", "tracking-noise", "multipath-random"))
    high = slice(6, 11)                                                                            # 17 to 55 degrees: many observations
    assert np.array(strength["G1C"]["strength"])[high] == pytest.approx((36.0 + 12.0 * MIDDLE / 90.0)[high], abs=1.2)
    assert np.mean(strength["G1C"]["slow"][6:11]) == pytest.approx(1.0, abs=0.35)
    # white and slow part of the code, noise of the phases
    assert noise["G1C"]["code"] == pytest.approx(0.4, rel=0.15) and noise["E1C"]["code"] == pytest.approx(0.1, abs=0.06)
    assert np.mean(wave["G1C"]["code"][6:11]) == pytest.approx(0.6, rel=0.25)
    for n, size in (("G1C", 0.0012), ("G2W", 0.00154)):                                           # thermal noise is proportional to the wavelength
        s = m.signals[n].strength[8]
        assert noise[n]["phase"] * 10.0 ** (-noise[n]["phase_slope"] * (s - 45.0) / 20.0) == pytest.approx(size * 10.0 ** (-(s - 45.0) / 20.0), rel=0.3)
    ratios = f.ratios()
    assert np.median(ratios["code, changes"]) == pytest.approx(1.0, abs=0.06) and np.std(ratios["strength"]) < 0.5
    assert "ratio" in f.summary() and "G1C: strength in steps of 0.5 dB" in str(f)


def test_files_of_a_fit(recorded, tmp_path, capsys):
    """The profile and the scenario that are written can be used, also from the command line."""
    sim, options = recorded
    f = fit(sim.first.observations, rounds=0, longest=3600.0, **options)
    names = [p.name for p in f.write(tmp_path, options["nav"])]
    assert names == ["profile.toml", "again.toml", "report.txt"] and Profile.read(tmp_path / "profile.toml") == f.profile
    again = ps.Scenario.read(tmp_path / "again.toml")
    assert again.interval == 10.0 and again.receivers[0].effects["horizon"]["profile"] == f.real.horizon
    again.duration = 600.0
    result = ps.simulate(again)
    assert "profile.toml" in result.world.files and result.first.observations.systems.keys() == {"G", "E"}
    known = compare(sim.first.observations, tmp_path / "profile.toml", longest=3600.0, **options)
    assert np.median(known.ratios()["code, changes"]) == pytest.approx(1.0, abs=0.2)
    path = sim.write(tmp_path, truth="none")[0]
    assert main(["fit", str(path), "--nav", options["nav"], "--rounds", "0", "--hours", "1", "-o", str(tmp_path / "x"), "--position", "46.8771", "7.4653", "956.4"]) == 0
    assert (tmp_path / "x" / "profile.toml").exists() and "rising satellites" in capsys.readouterr().out


def test_position_of_a_file_without_one(recorded):
    from pygnsslab import io

    sim, options = recorded
    obs = sim.first.observations
    old = obs.header.approx_position
    obs.header.approx_position = np.zeros(3)
    try:
        found = measure(obs, io.read_rinex_nav(options["nav"])).xyz
    finally:
        obs.header.approx_position = old
    assert np.linalg.norm(found - old) < 10.0


def test_reported_strength(recorded):
    """Steps and errors of the estimate change what is written, not the noise."""
    sim, _ = recorded
    s = sim.first.observations.grid("G", "S1C")
    assert np.nanmax(np.abs(s / 0.5 - np.round(s / 0.5))) < 1e-9
    t = sim.first.truth
    assert np.abs(t.reported_strength - t.links.cn0).max() <= 0.25 + 1e-9 and np.any(t.links.cn0 % 0.5 > 0.01)


def test_strength_table(baseline):
    table = {"elevation": [0.0, 30.0, 90.0], "strength": [30.0, 40.0, 45.0], "noise": 0.3}
    baseline["effects"] = {"signal-strength": {"signals": {"G1": table, "G2W": [53.0, 23.0]}, "offset": -3.0}}                       # the table has no offset
    t = ps.simulate(baseline).first.truth
    g = t.links.system == "G"
    assert t.links.cn0[g, 0] == pytest.approx(np.interp(np.degrees(t.links.elevation[g]), *(table[k] for k in ("elevation", "strength"))))
    assert t.links.cn0[g, 1] == pytest.approx(20.0 + 30.0 * np.sin(t.links.elevation[g]))
    assert np.std((t.reported_strength - t.links.cn0)[g, 0]) == pytest.approx(0.3, rel=0.15) and not np.any((t.reported_strength - t.links.cn0)[:, 1])
    for wrong in ({"elevation": [0.0, 1.0]}, {"elevation": [0.0, 1.0], "strength": [1.0]}, {**table, "colour": 1}):
        baseline["effects"]["signal-strength"]["signals"] = {"G1C": wrong}
        with pytest.raises(ValueError, match="signal-strength"):
            ps.simulate(baseline)


def test_reflections_of_a_profile_can_be_left_out(baseline):
    """For simulations that compute the reflections themselves: the settings of the scenario are merged with those of the profile."""
    from conftest import ZIMM

    baseline["scenario"].update(level="realistic", duration="20min")
    baseline["space"]["antex"] = ZIMM["space"]["antex"]
    baseline["receiver"] = [{**baseline["receiver"][0], "profile": "low-cost", "effects": {"multipath-random": {"enabled": False}, "signal-strength": {"slow": False}}}]
    r = ps.simulate(baseline).first
    k, table = r.truth.links, profile("low-cost").effects["signal-strength"]["signals"]["G1"]
    g = k.system == "G"
    rest = k.cn0[g, 0] - np.interp(np.degrees(k.elevation[g]), table["elevation"], table["strength"])
    assert "multipath-random" not in r.truth.code and all(np.ptp(rest[k.names[g] == s]) < 1e-9 for s in set(k.names[g]))          # one number for every satellite
    assert np.nanmax(r.observations.grid("G", "S1C") % 1.0) == 0.0


def test_rising_satellites(baseline):
    """They need a stronger signal and some time; satellites that are there at the beginning, and setting ones, are followed down to the threshold."""
    baseline["scenario"].update(duration="100min", start="2024-04-09T00:05:00")
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 0.0}]
    options = {"threshold": 36.0, "acquisition": 40.0, "search": 0.0}
    baseline["effects"] = {"noise": {"enabled": False}, "tracking-noise": options, "signal-strength": {"zenith": 52.0, "horizon": 34.0}}
    t = ps.simulate(baseline).first.truth
    k = t.links
    rising = setting = 0
    for j in range(len(k.satellites)):
        rows = k.rows_of_satellite(j)
        got, s = ~t.lost[rows, 0], k.cn0[rows, 0]
        if not got.any():
            continue
        a, b = np.flatnonzero(got)[[0, -1]]
        if k.epoch_index[rows[0]] > 0 and s[-1] > s[0]:
            assert s[a] >= 40.0 and s[a - 1] < 40.0
            rising += 1
        if s[-1] < 36.0 and s[0] > s[-1] and k.epoch_index[rows[0]] == 0:
            assert 36.0 <= s[b] < 36.6
            setting += 1
    assert rising >= 2 and setting >= 1
    options["search"] = 1200.0
    later = ps.simulate(baseline).first.truth.lost[:, 0]
    assert np.all(later >= t.lost[:, 0]) and 0 < np.sum(later & ~t.lost[:, 0]) < 40 * 4 * rising


def test_clock_of_a_measurement():
    t = np.arange(0.0, 86400.0, 30.0)
    x, _ = ReceiverClock({"h0": 1e-19, "h2": 1e-21}, offset=1e-4, drift=2e-8).simulate(t, np.random.default_rng(4))
    m = Measures(np.zeros(3), 30.0, np.datetime64("2026-01-01"), t.size, {}, LAGS, [], x, "none", 0)
    c = clock_settings(m)
    assert c["oscillator"]["h2"] == pytest.approx(1e-21, rel=0.5) and c["offset"] == pytest.approx(1e-4)
    m.clock, m.steering = np.zeros(t.size), "continuous"
    assert clock_settings(m) == {"oscillator": "tcxo", "steering": "continuous"}


def test_profile_files(tmp_path, baseline):
    effects = {"noise": None, "tracking-noise": {"signals": {"G1C": {"code": 0.2}}}, "cycle-slips": {"events": [["G01", "*", 5, 1]]}}
    p = Profile({"steering": "none"}, effects, {"G": ["1C"]})
    path = p.write(tmp_path / "p.toml", ["a comment"])
    assert profile(path) == p and profile(p) is p and path.read_text().startswith("# a comment")
    (tmp_path / "wrong.toml").write_text("[clocks]\na = 1\n")
    with pytest.raises(ValueError, match="unknown section"):
        profile(tmp_path / "wrong.toml")
    assert set(profile("low-cost").effects["signal-strength"]["signals"]) >= {"G1", "G2", "R1", "R2", "E1", "E7"}
    text = write_toml(tmp_path / "t.toml", {"a": 'quote " and \\', "list": [{"x": 1}, {"x": 2, "y": {"z": True}}], "odd name": {"k": [1.5, "b"]}}).read_text()
    import tomllib

    assert tomllib.loads(text) == {"a": 'quote " and \\', "list": [{"x": 1}, {"x": 2, "y": {"z": True}}], "odd name": {"k": [1.5, "b"]}}


def test_short_files(recorded):
    sim, options = recorded
    few = ps.simulate({**sim.scenario.to_dict(), "scenario": {**sim.scenario.to_dict()["scenario"], "duration": 1800.0}})
    with pytest.raises(ValueError, match="one hour"):
        fit(few.first.observations, **options)
