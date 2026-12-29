"""Tracking, slips, gaps, steering of the clock, smoothing, kinds of receivers."""

import numpy as np
import pytest
from pygnsslab import io

import pygnsssim as ps
from pygnsssim.receiver.clock import ReceiverClock
from pygnsssim.receiver.profiles import FILES, PROFILES


def test_noise_follows_the_strength(baseline):
    baseline["scenario"]["duration"] = "90min"
    baseline["effects"] = {"tracking-noise": {}, "noise": {"enabled": False}}
    t = ps.simulate(baseline).first.truth
    strong, weak = t.links.cn0[:, 0] > 48, t.links.cn0[:, 0] < 40
    gps = t.links.system == "G"
    for table in (t.code, t.phase):
        ratio = table["tracking-noise"][gps & weak, 0].std() / table["tracking-noise"][gps & strong, 0].std()
        assert 2 < ratio < 6
    assert t.phase["tracking-noise"][gps & strong, 0].std() == pytest.approx(0.0007, abs=0.0004)


def test_noise_is_correlated_in_time(baseline):
    """A loop of 0.25 Hz forgets with exp(-t) per second."""
    baseline["scenario"].update(interval=0.5, duration="30min")
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = baseline["receiver"][:1]
    baseline["effects"] = {"tracking-noise": {}, "noise": {"enabled": False}}
    t = ps.simulate(baseline).first.truth
    r = []
    for j in range(4):
        rows = t.links.rows_of_satellite(j)
        if rows.size > 1000:
            x = t.code["tracking-noise"][rows, 0]
            r.append(np.corrcoef(x[1:], x[:-1])[0, 1])
    assert np.mean(r) == pytest.approx(np.exp(-0.5), abs=0.05)


def test_common_part_of_the_noise(baseline):
    baseline["scenario"]["duration"] = "90min"
    baseline["space"]["systems"] = "G"
    baseline["effects"] = {"tracking-noise": {"common": 0.6}, "noise": {"enabled": False}}
    t = ps.simulate(baseline).first.truth
    x = t.phase["tracking-noise"] / t.phase["tracking-noise"].std(axis=0)
    assert np.corrcoef(x[:, 0], x[:, 1])[0, 1] == pytest.approx(0.6, abs=0.12)


def test_threshold_and_reacquisition(baseline):
    baseline["scenario"].update(interval=1, duration="10min")
    baseline["effects"] = {"tracking-noise": {"threshold": 39.0, "reacquisition": 60.0}, "noise": {"enabled": False}}
    t = ps.simulate(baseline).first.truth
    below = t.links.cn0 < 39.0
    assert below.any() and t.lost[below].all()
    for j in range(len(t.links.satellites)):
        rows = t.links.rows_of_satellite(j)
        again = np.flatnonzero(np.diff(below[rows, 0].astype(int)) == -1)
        if again.size and rows.size > again[-1] + 62:
            assert t.lost[rows[again[-1] + 30], 0] and not t.lost[rows[again[-1] + 61], 0]


def test_slips_are_whole_cycles_and_reported(baseline, tmp_path):
    baseline["effects"] = {"cycle-slips": {"events": [["G05", "1C", 600, 7], ["G30", "*", 900, -2]]}, "noise": {"enabled": False}}
    sim = ps.simulate(baseline)
    t, k = sim.first.truth, sim.first.truth.links
    time = k.seconds[k.epoch_index]
    a = (k.names == "G05")
    jump = np.diff(t.ambiguity[a, 0])
    assert jump[time[a][1:] == 600] == 7 and np.count_nonzero(jump) == 1 and not np.diff(t.ambiguity[a, 1]).any()
    b = (k.names == "G30") & (time == 900)
    assert t.slip[b].tolist() == [[-2, -2]] and t.flag[b].all()
    obs = io.read_rinex_obs(sim.write(tmp_path)[0])
    lli = obs.grid("G", "L1C", what="lli")
    col = [str(s) for s in obs.systems["G"].sats].index("G05")
    assert lli[20, col] == 1 and np.count_nonzero(np.nan_to_num(lli[:, col])) == 1


def test_random_slips(baseline):
    baseline["scenario"]["duration"] = "90min"
    baseline["effects"] = {"cycle-slips": {"rate": 4.0, "together": 0.0, "flagged": 0.5}}
    t = ps.simulate(baseline).first.truth
    hours = len(t.links) * 30 / 3600
    n = np.count_nonzero(t.slip)
    assert abs(n - 4 * hours) < 4 * np.sqrt(4 * hours)
    assert 0.25 < np.count_nonzero(t.flag) / n < 0.75
    baseline["effects"]["cycle-slips"]["half"] = True
    half = ps.simulate(baseline).first.truth.slip
    assert np.array_equal(2 * half, np.round(2 * half)) and (half != np.round(half)).any()


def test_gaps_and_channels(baseline):
    baseline["effects"] = {"data-gaps": {"events": [["*", 300, 390], ["G05", 0, 100]], "rate": 2.0, "length": 100}, "channels": {"satellites": 6}}
    r = ps.simulate(baseline).first
    t, k = r.truth, r.truth.links
    time = k.seconds[k.epoch_index]
    assert t.lost[(time >= 300) & (time <= 390)].all() and t.lost[(k.names == "G05") & (time <= 100)].all()
    kept = np.array([np.sum(~t.lost[rows, 0]) for rows in k.rows_of_epoch])
    assert kept.max() <= 6 and kept.max() >= 5
    highest = k.rows_of_epoch[30]
    order = np.argsort(-k.elevation[highest])
    assert t.lost[np.arange(highest.start, highest.stop)[order[6:]]].all()


def test_millisecond_jumps():
    t = np.arange(0, 7200, 30.0)
    free = ReceiverClock(None, offset=2e-4, drift=5e-7).simulate(t, np.random.default_rng(1))
    x, y = ReceiverClock(None, offset=2e-4, drift=5e-7, steering="millisecond").simulate(t, np.random.default_rng(1))
    jumps = np.round((free[0] - x) / 1e-3)
    assert free[0] - x == pytest.approx(jumps * 1e-3, abs=1e-15) and np.abs(x).max() <= 5.2e-4 and jumps.max() == 4
    assert np.array_equal(y, free[1])


def test_continuous_steering():
    """A constant frequency error y leaves the offset y T, and the steered frequency becomes zero."""
    t = np.arange(0, 3600, 1.0)
    x, y = ReceiverClock(None, offset=0.0, drift=1e-7, steering="continuous", steering_time=100.0).simulate(t, np.random.default_rng(1))
    assert x[-1] == pytest.approx(1e-5, rel=1e-6) and y[-1] == pytest.approx(0, abs=1e-14)
    assert (x[2:] - x[:-2]) / 2 == pytest.approx(y[1:-1], rel=1e-3)
    with pytest.raises(ValueError, match="steering"):
        ReceiverClock(None, steering="sometimes")


@pytest.mark.parametrize("steering", ["millisecond", "continuous"])
def test_steered_observations_are_consistent(baseline, steering):
    """The position does not depend on what the receiver does with its clock."""
    from pygnsssim.analysis.closure import close_spp

    baseline["scenario"]["duration"] = "10min"
    baseline["receiver"][0]["clock"] = {"oscillator": "tcxo-low", "offset": 4e-4, "drift": 1e-6, "steering": steering}
    assert np.abs(close_spp(ps.simulate(baseline, without=("noise", "shapiro")), "BASE").epochs).max() < 5e-4


def test_smoothing(baseline):
    """The filter reduces white noise by sqrt(dt / (2 T)) and starts anew after a slip."""
    baseline["scenario"].update(interval=1, duration="30min")
    baseline["receiver"][0]["smoothing"] = 100
    baseline["effects"] = {"ionosphere": {"enabled": False}}
    r = ps.simulate(baseline).first
    t = r.truth
    rows = t.links.rows_of_satellite(t.links.satellites.index("G30"))[500:]
    raw = t.code["noise"][rows, 0]
    assert (raw + t.code["smoothing"][rows, 0]).std() / raw.std() == pytest.approx(np.sqrt(1 / 200), rel=0.35)
    baseline["effects"]["cycle-slips"] = {"events": [["G30", "*", 900, 5]]}
    again = ps.simulate(baseline).first.truth
    first = again.links.rows_of_satellite(again.links.satellites.index("G30"))
    assert again.code["smoothing"][first[900], 0] == 0 and again.code["smoothing"][first[899], 0] != 0


@pytest.mark.parametrize("name", [*PROFILES, *FILES])
def test_profiles(baseline, name):
    baseline["scenario"].update(level="realistic", duration="10min")
    baseline["space"]["antex"] = "auto"
    baseline["receiver"][0]["profile"] = name
    from conftest import ZIMM

    baseline["space"]["antex"] = ZIMM["space"]["antex"]
    r = ps.simulate(baseline).first
    own = {"phone-tracking"} if name == "smartphone" else {"tracking-noise", "multipath-random"}
    assert own | {"turbulence"} <= set(r.truth.code)
    if name == "low-cost":
        assert 0.2 < r.truth.code["multipath-random"].std() < 0.9 and np.nanmax(r.observations.grid("G", "S1C") % 1.0) == 0.0
    baseline["receiver"][0]["profile"] = "wrong"
    with pytest.raises(ValueError, match="available"):
        ps.simulate(baseline)


def test_signals_that_are_not_sent(zimm):
    """Satellites of the block IIR have no signal on L5."""
    zimm["receiver"][0]["signals"] = {"G": ["1C", "5Q"]}
    zimm["scenario"]["duration"] = "10min"
    r = ps.simulate(zimm).first
    world = ps.World(ps.Scenario.from_dict(zimm))
    kinds = {s: world.satellite_type(s) for s in set(r.truth.links.names)}
    seen = {s for s, ok in zip(r.truth.links.names, ~r.truth.lost[:, 1], strict=True) if ok}
    assert seen == {s for s, k in kinds.items() if k.startswith(("BLOCK IIF", "BLOCK III"))} and len(seen) < len(kinds)


def test_strength_of_each_signal(zimm):
    zimm["effects"] = {"signal-strength": {"model": "geodetic", "satellite_sigma": 0.0, "offset": -3.0}}
    zimm["scenario"]["duration"] = "10min"
    t = ps.simulate(zimm).first.truth
    s = np.sin(t.links.elevation)
    assert t.links.cn0[:, 1] == pytest.approx(19.7 + 49.1 * s - 15.2 * s**2 - 3.0)


def test_beidou2_code(baseline):
    from conftest import ZIMM

    baseline["space"].update(systems="C", antex=ZIMM["space"]["antex"])
    baseline["effects"] = {"beidou2-code-variation": {}}
    t = ps.simulate(baseline).first.truth
    v = t.code["beidou2-code-variation"][:, 0]
    second = np.array([int(s[1:]) <= 16 for s in t.links.names])
    assert np.abs(v[~second]).max() == 0 and np.abs(v).max() < 1.1
    assert "beidou2-code-variation" not in t.phase


def test_antenna_deviation(baseline):
    baseline["effects"] = {"antenna-deviation": {"phase": 0.004, "code": 0.1, "tables": {"GC1C": [[0, 0.5], [90, 0.0]]}}}
    baseline["scenario"]["duration"] = "90min"
    a = ps.simulate(baseline)["BASE"].truth
    v = a.phase["antenna-deviation"]
    assert 0.001 < v[:, 0].std() < 0.008
    # smooth in time: 30 seconds change the direction by a quarter of a degree
    rows = a.links.rows_of_satellite(0)
    assert np.abs(np.diff(v[rows, 0])).max() < 2e-4
    del baseline["effects"]["antenna-deviation"]["tables"]
    b = ps.simulate(baseline)["BASE"].truth
    gps = a.links.system == "G"
    difference = (a.code["antenna-deviation"] - b.code["antenna-deviation"])[gps, 0]
    assert difference == pytest.approx(0.5 - 0.5 * np.degrees(a.links.elevation[gps]) / 90)
    assert ps.simulate(baseline)["ROVE"].truth.phase["antenna-deviation"][0, 0] != pytest.approx(b.phase["antenna-deviation"][0, 0])


def test_doppler_belongs_to_the_phase_of_all_effects(baseline):
    """The whole realistic level without noise: Doppler against the change of the phase in one second."""
    from conftest import ZIMM

    baseline["scenario"].update(level="realistic", interval=1, duration="5min")
    baseline["space"].update(systems="G", antex=ZIMM["space"]["antex"])
    r = ps.simulate(baseline, without=("tracking-noise", "multipath-random")).first
    t = r.truth
    rows = t.links.rows_of_satellite(t.links.satellites.index("G30"))
    phase, rate = t.total("phase")[rows, 0], t.total("rate")[rows, 0]
    middle = (phase[2:] - phase[:-2]) / 2
    clock = t.phase["receiver-clock"][rows], t.rate["receiver-clock"][rows]
    assert np.std(middle - (clock[0][2:] - clock[0][:-2]) / 2 - rate[1:-1] + clock[1][1:-1]) < 1e-3
