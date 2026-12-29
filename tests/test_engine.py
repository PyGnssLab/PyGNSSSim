"""The engine as a whole: sums, repeatability, independence of the effects, files."""

import json

import numpy as np
import pytest
from pygnsslab import io

import pygnsssim as ps
from pygnsssim.truth import read_truth


def _grid(result, code):
    obs = result.observations
    out = {}
    for so in obs.systems.values():
        if code in so.codes:
            for e, j, v in zip(so.epoch_idx, so.sat_idx, so.values[:, so.codes.index(code)], strict=True):
                out[int(e), str(so.sats[j])] = v
    return out


def test_sum_of_the_components_is_the_observation(simulated):
    r = simulated["ROVE"]
    t, k = r.truth, r.truth.links
    code, phase = sum(t.table("code").values()), sum(t.table("phase").values())
    c1, l1, s1 = (_grid(r, c) for c in ("C1C", "L1C", "S1C"))
    lam = 299792458.0 / k.frequency[:, 0]
    for i in range(0, len(k), 53):
        key = (int(k.epoch_index[i]), str(k.names[i]))
        assert c1[key] == code[i, 0]
        assert l1[key] * lam[i] == pytest.approx(phase[i, 0] + lam[i] * t.ambiguity[i, 0], abs=1e-6)
        assert s1[key] == k.cn0[i, 0]
    assert np.array_equal(t.ambiguity, np.round(t.ambiguity))


def test_same_seed_same_data(baseline, simulated):
    again = ps.simulate(baseline)
    for name in ("BASE", "ROVE"):
        for s, so in again[name].observations.systems.items():
            assert np.array_equal(so.values, simulated[name].observations.systems[s].values, equal_nan=True)
    baseline["scenario"]["seed"] = 4
    other = ps.simulate(baseline)
    assert not np.array_equal(other["BASE"].truth.code["noise"], simulated["BASE"].truth.code["noise"])
    assert not np.array_equal(other["BASE"].truth.clock, again["BASE"].truth.clock)


@pytest.mark.parametrize("left_out", ["ionosphere", "troposphere", "shapiro", "noise", "signal-strength", "group-delay"])
def test_effects_are_independent(baseline, simulated, left_out):
    """Without one effect every other component is the same to the last bit."""
    a, b = simulated["ROVE"].truth, ps.simulate(baseline, without=(left_out,))["ROVE"].truth
    assert left_out not in b.code and left_out not in b.phase
    for kind in ("code", "phase", "rate"):
        x, y = getattr(a, kind), getattr(b, kind)
        assert set(x) - set(y) <= {left_out}
        for name in y:
            assert np.array_equal(x[name], y[name]), (kind, name)
    assert np.array_equal(a.ambiguity, b.ambiguity)


def test_other_satellites_and_receivers_do_not_matter(baseline, simulated):
    baseline["space"].update(systems="G", exclude=["G05"])
    baseline["receiver"] = baseline["receiver"][1:]
    few, many = ps.simulate(baseline)["ROVE"].truth, simulated["ROVE"].truth
    assert "G05" in many.links.names and "G05" not in few.links.names
    pick = np.flatnonzero((many.links.system == "G") & (many.links.names != "G05"))
    for name in few.code:
        assert np.array_equal(few.code[name], many.code[name][pick]), name
    assert np.array_equal(few.ambiguity, many.ambiguity[pick])


def test_doppler_is_the_derivative_of_the_phase(baseline):
    baseline["scenario"].update(duration=20, interval=0.1)
    baseline["receiver"] = [{"name": "CAR", "trajectory": [[0, 46.9, 7.4, 500], [10, 46.901, 7.401, 505], [20, 46.9015, 7.4, 503]],
                             "clock": {"oscillator": "none", "offset": 2e-4, "drift": 3e-9}}]
    t = ps.simulate(baseline, without=("noise",)).first.truth
    phase, rate = t.total("phase"), t.total("rate")
    for j in range(len(t.links.satellites)):
        rows = t.links.rows_of_satellite(j)
        if rows.size == t.links.epochs.size:
            numeric = (phase[rows[2:]] - phase[rows[:-2]]) / 0.2
            assert rate[rows[1:-1]] == pytest.approx(numeric, abs=2e-3)


def test_ambiguities_change_after_a_gap(baseline):
    from pygnsssim import effects

    @effects.register("test-gap", replace=True)
    class Gap(effects.Effect):
        """No signals of G05 in the middle of the session, one slip of G07."""

        stage = "receiver"
        deterministic = False

        def __call__(self, links, random):
            slip = np.zeros(links.shape)
            slip[(links.names == "G07") & (links.epoch_index == 30), 0] = 3
            return effects.Contribution(lost=(links.names == "G05") & (links.epoch_index > 20) & (links.epoch_index < 30), slip=slip)

    try:
        baseline["effects"] = {"test-gap": {}}
        r = ps.simulate(baseline).first
        t, k = r.truth, r.truth.links
        a = t.ambiguity[k.names == "G05"]
        assert np.isnan(a[21:30]).all() and np.ptp(a[:21, 0]) == 0 and np.ptp(a[30:, 0]) == 0 and a[0, 0] != a[40, 0]
        b = t.ambiguity[k.names == "G07"]
        assert np.ptp(b[:30, 0]) == 0 and b[30, 0] == b[29, 0] + 3 == b[-1, 0] and np.ptp(b[:, 1]) == 0
        g = r.observations.systems["G"]
        flags = g.lli[:, g.codes.index("L1C")]
        assert flags.sum() == 1 and str(g.sats[g.sat_idx[np.argmax(flags)]]) == "G07"
        assert (0, "G05") in _grid(r, "C1C") and (25, "G05") not in _grid(r, "C1C")
    finally:
        effects._REGISTRY.pop("test-gap")


def test_files(simulated, tmp_path):
    paths = simulated.write(tmp_path)
    assert {p.name for p in paths} == {f"baseline_{n}" for n in ("BASE.rnx", "ROVE.rnx", "BASE_truth.npz", "ROVE_truth.npz")} | {"baseline.json"}
    obs = io.read_rinex_obs(tmp_path / "baseline_ROVE.rnx")
    assert obs.header.comments == ["SIMULATED DATA, NOT MEASURED"]
    original = simulated["ROVE"].observations
    for s, so in obs.systems.items():
        o = original.systems[s]
        assert so.values[:, [so.codes.index(c) for c in o.codes]] == pytest.approx(o.values, abs=5.1e-4, nan_ok=True)      # three decimals
    truth = read_truth(tmp_path / "baseline_ROVE_truth.npz")
    t = simulated["ROVE"].truth
    assert truth["signals"] == {"E": ["1C", "5Q"], "G": ["1C", "2W"]}
    assert np.array_equal(truth["code/noise"], t.code["noise"]) and np.array_equal(truth["receiver_clock"], t.clock)
    record = json.loads((tmp_path / "baseline.json").read_text())
    assert len(record["input"]["BRDC00IGS_R_20241000000_02H_MN.rnx.gz"]) == 64
    again = ps.simulate(record["scenario"])
    assert np.array_equal(again["ROVE"].truth.code["noise"], t.code["noise"])


def test_truth_as_text(simulated, tmp_path):
    t = simulated["BASE"].truth
    lines = t.write(tmp_path / "t.csv").read_text().splitlines()
    head = lines[0].split(",")
    assert len(lines) == 1 + 2 * len(t.links)
    row = dict(zip(head, lines[1].split(","), strict=True))
    assert row["satellite"] == t.links.names[0] and row["signal"] == "1C"
    assert float(row["code_range_m"]) == pytest.approx(t.links.distance[0], abs=1e-5)


def test_antenna_above_the_marker(baseline, quiet):
    baseline["receiver"][0]["antenna_delta"] = [1.5, 0.2, -0.1]
    from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic

    a = quiet.first.truth.links.receiver_xyz[0]
    b = ps.simulate(baseline, without=("noise",)).first.truth.links.receiver_xyz[0]
    lat, lon, _ = ecef_to_geodetic(a)
    assert ecef_to_enu(b - a, float(lat), float(lon)) == pytest.approx([0.2, -0.1, 1.5], abs=1e-6)


def test_mistakes(baseline):
    with pytest.raises(ValueError, match="unknown effect 'x'"):
        ps.simulate(baseline, without=("x",))
    baseline["scenario"]["start"] = "2024-04-10T00:00:00"
    with pytest.raises(ValueError, match="do not cover"):
        ps.simulate(baseline)
    baseline["space"]["nav"] = "nothing.rnx"
    with pytest.raises(FileNotFoundError, match="nothing.rnx"):
        ps.simulate(baseline)


def test_all_constellations(baseline, tmp_path):
    """Every constellation of the navigation file gives observations that can be written and read."""
    baseline["space"]["systems"] = "GRECJIS"
    sim = ps.simulate(baseline)
    obs = sim.first.observations
    assert set(obs.systems) >= set("GREC")
    channel = sim.world.channels
    k = sim.first.truth.links
    r = np.flatnonzero(k.system == "R")
    assert k.frequency[r, 0] == pytest.approx([1602e6 + 562.5e3 * channel[str(s)] for s in k.names[r]])
    sim.write(tmp_path, truth="none")
    again = io.read_rinex_obs(tmp_path / "baseline_BASE.rnx")
    assert again.header.glonass_slots == obs.header.glonass_slots
    assert sorted(again.systems) == sorted(obs.systems)
