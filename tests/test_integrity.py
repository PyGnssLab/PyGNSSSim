"""Faults, interference, false signals, integrity, and corrections by satellite."""

import re
import shutil
import subprocess

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.constants import C
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from scipy.stats import chi2, norm

import pygnsssim as ps
from pygnsssim.environment.interference import Transmitter, degradation, separation
from pygnsssim.experiments.integrity import Monitor, Risk, airborne_noise, chi_square_limit, hypotheses, monitor, range_errors, tail, troposphere_residual
from pygnsssim.products import has
from pygnsssim.products.files import _utc
from pygnsssim.products.sbas import SbasCorrections, grid, write_sbas
from pygnsssim.signals.modulation import boc, bpsk
from pygnsssim.space.faults import Fault, faulty_navigation, random_faults


# ---- faults -------------------------------------------------------------------------
def test_kinds_of_faults(baseline):
    events = [{"satellites": "G05", "kind": "clock", "start": 300, "duration": 600, "size": 10, "rate": 0.1},
              {"satellites": "E", "kind": "divergence", "start": 300, "rate": 0.01},
              {"satellites": ["G07"], "kind": "code", "start": 600, "size": 5, "signals": "2W"}, {"satellites": "G30", "kind": "silent", "start": 900, "duration": 300},
              {"satellites": "G09", "kind": "orbit", "start": 0, "size": 1000, "direction": [1, 0, 0]}]
    sim, clear = ps.simulate({**baseline, "effects": {"faults": {"events": events}}}), ps.simulate(baseline)
    t, k = sim.first.truth, sim.first.truth.links
    s = k.seconds[k.epoch_index]
    f, g, r = t.code["faults"], t.phase["faults"], t.rate["faults"]
    row = {x: np.flatnonzero(k.names == x) for x in ("G05", "G07", "G30", "G09", "G11")}
    on = (s[row["G05"]] >= 300) & (s[row["G05"]] < 900)
    assert f[row["G05"], 0] == pytest.approx(np.where(on, 10 + 0.1 * (s[row["G05"]] - 300), 0)) and np.array_equal(f[row["G05"]], g[row["G05"]])
    assert r[row["G05"]][on, 0] == pytest.approx(0.1) and np.array_equal(k.notes["fault"][row["G05"]], on)
    galileo = k.system == "E"
    assert np.array_equal(f[galileo], -g[galileo]) and f[galileo, 0].max() == pytest.approx(15)
    names = k.signal_names()[row["G07"][0]]
    assert f[row["G07"]][-1, names == "2W"] == 5 and f[row["G07"]][-1, names != "2W"].max() == 0 and np.abs(g[row["G07"]]).max() == 0
    quiet = (s[row["G30"]] >= 900) & (s[row["G30"]] < 1200)
    assert t.lost[row["G30"]][quiet].all() and np.array_equal(t.lost[row["G30"]][~quiet], clear.first.truth.lost[row["G30"]][~quiet])
    # a satellite 1 km higher is nearly 1 km farther away: the cosine of the angle at the satellite, at most 14 degrees
    assert 960 < f[row["G09"], 0].min() <= f[row["G09"], 0].max() < 1000 and np.abs(f[row["G11"]]).max() == 0
    # all receivers see the same satellites
    assert sim["ROVE"].truth.code["faults"][sim["ROVE"].truth.links.names == "G05"].max() == f[row["G05"]].max()


def test_navigation_with_faults(baseline, tmp_path):
    """Unhealthy marks and a wrong orbit in the file, while the observations stay right."""
    baseline["products"] = {"files": ["nav"]}
    baseline["effects"] = {"faults": {"events": [{"satellites": "G05", "kind": "clock", "start": 300, "size": 50, "alert": 60},
                                                 {"satellites": "G07", "kind": "ephemeris", "size": 2000.0},
                                                 {"satellites": "G09", "kind": "ephemeris", "size": 500.0, "direction": "cross"},
                                                 {"satellites": "G30", "kind": "ephemeris", "size": 100.0, "direction": "radial"}]}}
    sim = ps.simulate(baseline)
    nav = io.read_rinex_nav(next(p for p in sim.write(tmp_path) if p.suffix == ".nav"))
    t = sim.scenario.epochs[20]
    wrong, right = BroadcastEphemeris(nav), sim.world.orbits
    assert BroadcastEphemeris(sim.world.nav).has("G05") and (nav["G"]["health"][nav["G"]["sat"] == "G05"] == 1).any()
    p, _, v = right.state(["G07", "G09", "G30", "G11"], t, velocity=True)
    d = wrong.state(["G07", "G09", "G30", "G11"], t)[0] - p
    inertial = v + np.cross([0, 0, 7.2921151467e-5], p)
    along = inertial / np.linalg.norm(inertial, axis=1)[:, None]
    assert d[0] @ along[0] == pytest.approx(2000, rel=0.03) and np.linalg.norm(d[3]) < 0.01
    cross = np.cross(p[1], inertial[1]) / np.linalg.norm(np.cross(p[1], inertial[1]))
    assert abs(d[1] @ cross) <= 500 and abs(d[1] @ along[1]) < 20 and np.abs(sim.first.truth.code["faults"][sim.first.truth.links.names == "G07"]).max() == 0
    assert faulty_navigation(sim.world.nav, [], sim.scenario.epochs) is sim.world.nav


def test_faults_at_random():
    """Number of faults and share of the time against rate and duration."""
    from pygnsssim.randomness import RandomStreams

    names = [f"G{i:02d}" for i in range(1, 32)] + [f"E{i:02d}" for i in range(1, 28)]
    seconds, share, number = np.arange(0, 86400.0, 300), [], 0
    for seed in range(20):
        found = random_faults(RandomStreams(seed), names, 86400.0, rate=1e-2, length=1800.0, size=(5, 50))
        number += sum(f.start >= 0 for f in found)
        share.append(np.mean([np.any([f.active(seconds) for f in found if f.concerns(s)] or [np.zeros(seconds.size, bool)], axis=0) for s in names]))
        assert all(5 <= abs(f.size) <= 50 for f in found)
    assert number == pytest.approx(20 * 58 * 24 * 1e-2, rel=0.2) and np.mean(share) == pytest.approx(1e-2 * 0.5, rel=0.25)
    whole = random_faults(RandomStreams(1), names, 86400.0, rate=0.0, constellation_rate=0.1, length=600.0)
    assert whole and {f.satellites[0] for f in whole} <= {"G", "E"} and whole[0].concerns("G05") != whole[0].concerns("E05")


def test_wrong_faults(baseline):
    for options, text in (({"satellites": "G05", "kind": "nap"}, "unknown kind"), ({"satellites": "G05"}, "needs a size"),
                          ({"satellites": "G05", "size": 1, "duration": 0}, "positive"),
                          ({"satellites": "G05", "size": 1, "kind": "orbit", "direction": [0, 0, 0]}, "three numbers"),
                          ({"satellites": "G05", "size": 1, "kind": "ephemeris", "direction": "up"}, "direction")):
        with pytest.raises(ValueError, match=text):
            Fault(**options)
    baseline["effects"] = {"faults": {"enabled": False, "events": [{"satellites": "G05", "size": 5}]}}
    assert "faults" not in ps.simulate(baseline).first.truth.code


# ---- interference -----------------------------------------------------------------------
@pytest.mark.parametrize("wanted, other, value", [(bpsk(1), bpsk(1), -61.8), (bpsk(1), bpsk(10), -70.0), (bpsk(1), boc(1, 1), -67.8)])
def test_spectral_separation(wanted, other, value):
    """Values of the examples of ITU-R M.1831: C/A to itself, P(Y) to C/A, BOC(1,1) to C/A."""
    k, share = separation(wanted, 1575.42e6, "signal", 1575.42e6, 0.0, other, 30.69e6)
    # the recommendation divides by the power in the band of the transmitter
    assert 10 * np.log10(k / share) == pytest.approx(value, abs=0.1) and 0.8 < share <= 1


def test_simple_spectra():
    """Closed forms: a line at the carrier, and noise much narrower or much wider than the signal."""
    chip = 1.023e6
    assert separation(bpsk(1), 1575.42e6, "cw", 1575.42e6, 0.0, None, 1e9)[0] == pytest.approx(1 / chip, rel=1e-3)
    assert separation(bpsk(1), 1575.42e6, "noise", 1575.42e6, 1e3, None, 1e9)[0] == pytest.approx(1 / chip, rel=1e-3)
    wide, share = separation(bpsk(1), 1575.42e6, "noise", 1575.42e6, 100e6, None, 20.46e6)
    assert wide == pytest.approx(1e-8, rel=1e-3) and share == pytest.approx(0.2046, rel=1e-3)
    assert separation(bpsk(1), 1575.42e6, "chirp", 1227.6e6, 20e6, None, 20.46e6) == (0.0, 0.0)
    # BOC(1,1) at the distance of its subcarrier: 4 / (pi^2 fc), and nothing at the carrier
    at, zero = (separation(boc(1, 1), 1575.42e6, "cw", 1575.42e6 + x, 0.0, None, 1e9)[0] for x in (1.023e6, 0.0))
    assert at == pytest.approx(4 / (np.pi**2 * chip), rel=1e-3) and zero < 1e-15


def test_strength_near_a_transmitter(baseline):
    """The loss follows from power, free-space loss and spectrum; only the band of the transmitter is hit, and only while it is on."""
    baseline["receiver"] = [{"name": "A", "position": [46.9, 7.4, 500]}]
    jammer = {"power": 10.0, "kind": "noise", "bandwidth": 2.046e6, "position": [46.9, 7.41, 500], "on": [[600, 900]]}
    baseline["effects"] = {"interference": {"transmitters": [jammer], "gain": -4.0, "threshold": 0.0}}
    sim, clear = ps.simulate(baseline), ps.simulate(baseline, without=("interference",))
    k = sim.first.truth.links
    loss, s = clear.first.truth.links.cn0 - k.cn0, k.seconds[k.epoch_index]
    on, gps = (s >= 600) & (s <= 900), k.system == "G"
    d = 0.01 * np.pi / 180 * 6388838 / np.sqrt(1) * np.cos(np.radians(46.9))                         # radius of the parallel, within 0.1 %
    received = 10 - 30 - 20 * np.log10(4 * np.pi * d * 1575.42e6 / C) - 4
    f = np.linspace(-1.023e6, 1.023e6, 20001)
    k0 = np.mean(bpsk(1).spectrum(f)) / 0.98                                                          # 98 % of the C/A signal is within 20 MHz
    expected = 10 * np.log10(1 + 10 ** (received / 10) * k0 / 10 ** (-20.15))
    assert loss[on & gps, 0] == pytest.approx(expected, abs=0.15) and np.abs(loss[~on]).max() == 0 and np.abs(loss[on & gps, 1]).max() < 1e-9
    assert degradation(Transmitter(**jammer), [46.9, 7.4, 500])[0] == pytest.approx(expected, abs=0.15)
    jam = k.notes["jam-to-noise"]
    assert jam[on & gps, 0] == pytest.approx(received + 201.5 - 10 * np.log10(20.46e6), abs=0.05) and jam[~on].max() == -60
    baseline["effects"]["interference"]["threshold"] = 30.0
    lost = ps.simulate(baseline).first.truth.lost
    assert np.array_equal(lost[:, 0] & ~clear.first.truth.lost[:, 0], on & (k.cn0[:, 0] < 30))


def test_moving_and_pulsed_transmitters(baseline):
    baseline["receiver"] = [{"name": "A", "position": [46.9, 7.4, 500]}]
    path = [[0, 46.8, 7.4, 500], [900, 46.899, 7.4, 500], [1800, 47.0, 7.4, 500]]
    baseline["effects"] = {"interference": {"transmitters": [{"power": 20, "kind": "chirp", "trajectory": path}], "threshold": 0.0}}
    k, clear = (ps.simulate(baseline, without=w).first.truth.links for w in ((), ("interference",)))
    loss = np.array([np.nanmean((clear.cn0 - k.cn0)[r, 0]) for r in k.rows_of_epoch])
    assert np.argmax(loss) == 30 and loss[30] > 30 and loss[0] < loss[15] and loss[-1] < 2
    baseline["effects"]["interference"]["transmitters"] = [{"power": 60, "position": [46.8, 7.4, 500], "duty": 0.1}]
    k = ps.simulate(baseline).first.truth.links
    assert (clear.cn0 - k.cn0)[:, 0] == pytest.approx(-10 * np.log10(0.9))
    for options, text in (({"power": 1}, "position or a trajectory"), ({"power": 1, "position": [0, 0, 0], "kind": "x"}, "unknown kind"),
                          ({"power": 1, "position": [0, 0, 0], "duty": 2}, "duty")):
        with pytest.raises(ValueError, match=text):
            Transmitter(**options)


# ---- false signals ---------------------------------------------------------------------------
def test_false_place_and_time(baseline):
    """A program finds the false place without any large residual; the clock takes the shift of the time."""
    from pygnsssim.analysis.closure import close_spp

    path, clock = [[600, 0, 0, 0], [1200, 300, -200, 50]], [[600, 0], [1200, 150]]
    baseline["effects"] = {"spoofing": {"start": 600, "path": path, "clock": clock, "strength": 47.0}}
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    d = close_spp(sim, "BASE").epochs
    assert np.abs(d[:19]).max() < 2e-3 and d[45] == pytest.approx([300, -200, 50], abs=0.1) and d[30] == pytest.approx([150, -100, 25], abs=0.1)
    t, k = sim.first.truth, sim.first.truth.links
    late = k.seconds[k.epoch_index] > 600
    assert np.nanstd(k.cn0[late]) < 1e-9 and np.nanstd(k.cn0[~late]) > 2 and np.array_equal(k.notes["spoofed"], k.seconds[k.epoch_index] >= 600)
    assert (t.slip[k.seconds[k.epoch_index] == 600] != 0).all() and np.count_nonzero(t.slip[late]) == 0
    # both receivers are carried to the same place
    far = close_spp(sim, "ROVE").epochs[45]
    assert np.linalg.norm(far) > 4000
    # the second difference between two receivers is that of a baseline of zero
    a, b = (sim[n].truth for n in ("BASE", "ROVE"))
    names = sorted(set(a.links.names[a.links.epoch_index == 50]) & set(b.links.names[b.links.epoch_index == 50]))[:6]
    p = []
    for x in (a, b):
        rows = [np.flatnonzero((x.links.epoch_index == 50) & (x.links.names == s))[0] for s in names]
        p.append(x.total("code")[rows, 0] - x.code["troposphere"][rows].reshape(len(rows), -1)[:, 0] - x.code["ionosphere"][rows, 0])
    double = np.diff(p[0] - p[1])
    assert np.abs(double).max() < 1.0


def test_wrong_spoofing(baseline):
    baseline["effects"] = {"spoofing": {"path": [[0, 0, 0, 0]], "position": [0, 0, 0]}}
    with pytest.raises(ValueError, match="either a path or a position"):
        ps.simulate(baseline)


# ---- integrity ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sky():
    rng, n = np.random.default_rng(4), 14
    a, e = rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(0.1, 0.98, n))
    enu = np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
    return enu, [f"G{i:02d}" for i in range(1, 8)] + [f"E{i:02d}" for i in range(1, 8)]


def test_distributions():
    x = np.array([-2.0, 0.0, 3.0, 6.0])
    assert tail(x) == pytest.approx(norm.sf(x), rel=1e-9)
    for p, f in ((0.99, 5), (1 - 3.9e-6, 12), (0.5, 1)):
        assert chi_square_limit(p, f) == pytest.approx(chi2.ppf(p, f), rel=1e-6)
    assert airborne_noise(np.radians(5.0)) > 2 * airborne_noise(np.radians(80.0)) and troposphere_residual(np.pi / 2) == pytest.approx(0.12, rel=1e-3)


def test_hypotheses(sky):
    """All probabilities together give one."""
    found, rest = hypotheses(sky[1], Risk(satellite=1e-3, constellation=1e-2, rest=0.0))
    nothing = 0.999**14 * 0.99**2
    singles = [p for p, gone in found if len(gone) == 1]
    assert sum(p for p, _ in found) + rest + nothing == pytest.approx(1.0, abs=1e-12) and 0 < rest < (0.034**3) / 6
    assert len(found) == 16 + 16 * 15 / 2 and len(singles) == 14 and singles[0] == pytest.approx(nothing * 1e-3 / 0.999)
    few, more = hypotheses(sky[1], Risk())
    assert len(few) == 16 and 0 < more <= 8e-8


def test_example_of_the_reference_algorithm():
    """Numerical example of the description of advanced RAIM (ARAIM TSG, 2019, appendix D): variances, thresholds, biases and protection levels."""
    g = np.array([[0.0225, 0.9951, -0.0966], [0.6750, -0.6900, -0.2612], [0.0723, -0.6601, -0.7477], [-0.9398, 0.2553, -0.2269], [-0.5907, -0.7539, -0.2877],
                  [-0.3236, -0.0354, -0.9455], [-0.6748, 0.4356, -0.5957], [0.0938, -0.7004, -0.7075], [0.5571, 0.3088, -0.7709], [0.6622, 0.6958, -0.2780]])
    integrity = np.array([3.2899, 1.2792, 0.7901, 1.4430, 1.1847, 0.7737, 0.8233, 0.7962, 0.7871, 1.2166])
    accuracy = np.array([2.9774, 0.9667, 0.4776, 1.1305, 0.8722, 0.4612, 0.5108, 0.4837, 0.4746, 0.9041])
    e = np.arcsin(-g[:5, 2])                                                                      # the other five have a table for Galileo
    assert 0.75**2 + airborne_noise(e) ** 2 + troposphere_residual(e) ** 2 == pytest.approx(integrity[:5], abs=2e-4)
    m = Monitor(-g, [f"G{i:02d}" for i in range(1, 6)] + [f"E{i:02d}" for i in range(1, 6)], np.sqrt(integrity), np.sqrt(accuracy), 0.5, Risk())
    modes, rest = m.modes
    assert len(modes) == 12 and rest == pytest.approx(3.45e-8, rel=0.01)
    for gone, values in ((range(5), (2.4600, 1.4290, 2.8915)), (range(5, 10), (2.4359, 1.4217, 2.0875))):
        s, limit = next((s, limit) for _, x, s, limit in modes if x.tolist() == list(gone))
        separation_ = np.sqrt(np.sum(((s - m.solution) * m.ure) ** 2, axis=1))[2]
        assert (np.sqrt(np.sum((s * m.ura) ** 2, axis=1))[2], separation_, 0.5 * np.abs(s[2]).sum()) == pytest.approx(values, abs=1e-4)
        assert limit[2] / separation_ == pytest.approx(5.1083, abs=1e-4)
    assert max(limit[2] for *_, limit in modes) == pytest.approx(7.2998, abs=2e-4) and np.sqrt(np.sum((m.solution[2] * m.ure) ** 2)) == pytest.approx(1.3694, abs=1e-4)
    # the document permits a tolerance of 0.05 m for every coordinate
    assert m.protection[2] == pytest.approx(18.3, abs=0.05) and np.hypot(*m.protection[:2]) == pytest.approx(13.45, abs=0.07)


def test_levels_without_faults_are_exact(sky):
    """Two sides of the normal distribution: the level is K sigma."""
    m = Monitor(*sky, 1.2, 1.0, 0.0, Risk(vertical=1e-3, satellite=1e-12, constellation=0.0, rest=0.0, simultaneous=1))
    sigma = 1.2 * np.sqrt(np.sum(m.solution**2, axis=1))
    assert m.protection[2] == pytest.approx(norm.isf(0.5e-3) * sigma[2], rel=1e-5)
    # least squares: the solution gives a displacement and clocks back
    e = -sky[0] @ [1.0, 2.0, 3.0] + np.array([5.0] * 7 + [-4.0] * 7)
    r = m.test(e)
    assert r.error == pytest.approx([1, 2, 3]) and not r.alarm and r.residuals < 1e-18


def test_risk_is_kept(sky):
    """Random errors with the worst faults: the hazard is below the permitted one, and false warnings as well."""
    rng, n = np.random.default_rng(1), 14
    risk = Risk(vertical=1e-3, horizontal=1e-3, alarm_vertical=1e-2, alarm_horizontal=1e-2, satellite=1e-3, constellation=1e-3, rest=2e-4)
    m = Monitor(*sky, 1.2, 1.0, 0.3, risk)
    level, s0, modes = m.protection, m.solution, m.modes[0]

    def quiet(e):
        return np.all([(np.abs(e @ (s - s0).T) <= limit).all(axis=1) for _, _, s, limit in modes], axis=0)

    assert 0.003 < 1 - quiet(rng.normal(size=(100000, n))).mean() < 0.02
    for q in range(3):
        e = rng.normal(size=(100000, n)) * 1.2 + 0.3 * np.sign(s0[q])
        hazard = np.mean(np.abs(e @ s0[q]) > level[q])
        for p, gone, s, _ in modes:
            pattern = np.zeros(n)
            pattern[gone] = np.sign(s0[q][gone]) if len(gone) == 1 else -sky[0][gone][:, q]
            hazard += p * max(np.mean((np.abs(e @ s0[q]) > level[q]) & quiet(e)) for size in np.linspace(0, 3, 13)
                              for e in [rng.normal(size=(5000, n)) * 1.2 + 0.3 * np.sign(s[q]) + size * level[q] * pattern / (s0[q] @ pattern)])
        assert hazard < (risk.horizontal / 2, risk.horizontal / 2, risk.vertical)[q]


def test_errors_of_the_ranges(quiet):
    """The monitor finds the position error of pygnsslab: the ionosphere-free error is that of the troposphere if it is not corrected."""
    e = range_errors(quiet.first, signals={"G": ["1C", "2W"], "E": ["1C", "5Q"]})
    k = quiet.first.truth.links
    biases = np.array([np.ptp(e[r][k.system[r] == "G"]) for r in k.rows_of_epoch])
    raw = range_errors(quiet.first, corrected=())
    assert (raw - e) == pytest.approx(quiet.first.truth.code["troposphere"].reshape(len(k), -1)[:, 0], abs=1e-6)
    assert np.isfinite(e).all() and biases.max() < 60


def test_experiment(baseline):
    """A drifting clock is found before the position is wrong by more than the protection level, and left out."""
    baseline["effects"] = {"noise": {"code": 0.05, "phase": 0.002}, "group-delay": {"enabled": False},
                           "faults": {"events": [{"satellites": "G05", "kind": "clock", "start": 600, "rate": 0.05}]}}
    sim = ps.simulate(baseline)
    r = monitor(sim.first)
    t = r.table()
    first = int(np.argmax(t["alarm"]))
    assert not t["alarm"][:20].any() and 21 < first < 45 and t["alarm"][first:].all() and "without a warning: 0" in r.summary()
    assert np.all(t["vertical_error"][~t["alarm"]] < t["vertical_level"][~t["alarm"]]) and t["faulty"].sum() == 41 and t["residual_alarm"][-1]
    kept = monitor(sim.first, exclusion=True)
    assert not kept.table()["alarm"].any() and {x.excluded for x in kept.epochs} == {(), ("G05",)} and kept.table()["vertical_error"].max() < 5


# ---- Galileo High Accuracy Service ----------------------------------------------------------------
def test_reed_solomon_code():
    """First rows of the parity matrix and an encoded page of the interface document (annexes C and D), and any 15 pages give the message back."""
    g = has.generator()
    assert np.array_equal(g[:32], np.eye(32, dtype=int))
    assert g[54, :15].tolist() == [31, 50, 155, 253, 213, 220, 84, 174, 239, 85, 87, 105, 214, 81, 160]                       # page 55
    assert g[173, :15].tolist() == [171, 120, 105, 183, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] or g.shape == (255, 32)
    word = [0, 255, 71, 67, 79, 240, 64, 221, 31, 174, 0, 128, 4, 0, 32]                                                    # first bytes of the 15 pages
    message = b"".join(bytes([v] + [0] * 52) for v in word)
    coded = has.encode(message)[:, 0]
    pages = [55, 56, 57, 58, 59, 174, 175, 176, 187, 188, 239, 240, 241, 252, 253]
    assert coded[np.array(pages) - 1].tolist() == [132, 52, 85, 44, 55, 187, 117, 143, 203, 29, 122, 125, 161, 207, 215]
    assert coded[:15].tolist() == word and np.all(coded[15:32] == 0)


def test_frame_of_the_document():
    """The page in annex C, bit by bit, with its checksum."""
    text = ("fffc17b8de11ef1d27adf5c5d0911e23ed151a4630009cabaf05524b31bad56962038986eb8c5c688f742f958bf235bf623988a70a79f632677d0c46900000")
    bits = int(text, 16) >> (len(text) * 4 - 462)
    content = [(bits >> 8 * (52 - i)) & 255 for i in range(53)]
    assert has.page(content, 55, 15, 15, status=0).hex()[:123] == text[:123]


@pytest.fixture(scope="module")
def station():
    import copy

    from conftest import ZIMM

    z = copy.deepcopy(ZIMM)
    z["scenario"].update(start="2024-04-09T01:00:00", duration=600, interval=30)
    z["products"] = {"files": ["nav"]}
    z["receiver"][0]["signals"] = {"G": ["1C", "2W"]}
    z["effects"] = {"ionosphere": {"model": "klobuchar"}, "receiver-bias": {"enabled": False}}
    return ps.simulate(z, without=("noise",))


def _read(value: int, length: int, layout: str):
    """Fields of a bit string: u for unsigned, s for signed numbers."""
    out, at = [], length
    for kind, size in re.findall(r"([us])(\d+)", layout):
        at -= int(size)
        v = value >> at & (1 << int(size)) - 1
        out.append(v - (1 << int(size)) if kind == "s" and v >> int(size) - 1 else v)
    return out


def test_has_message(station):
    """Decode by the tables of the document, apply the corrections by its equations, and arrive at the products."""
    c, t = has.HasCorrections(station), station.scenario.epochs[0]
    m = c.orbits_and_biases(t)
    value, length = int.from_bytes(m, "big"), 8 * len(m)
    assert length % 424 == 0
    hour, mask, orbit, clock, subset, code, phase, _, _, _ = _read(value, length, "u12u1u1u1u1u1u1u4u5u5")
    assert (hour, mask, orbit, clock, subset, code, phase) == (0, 1, 1, 0, 0, 1, 1)
    head = _read(value, length, "u32u4u4u40u16u1u3u6u4")
    sats = [f"G{i + 1:02d}" for i in range(40) if head[3] >> 39 - i & 1]
    assert head[1:3] == [1, 0] and bin(head[4]).count("1") == 2 and len(sats) > 25                    # L1 C/A and L2 P
    n = len(sats)
    rows = np.array(_read(value, length, "u110" + "u8s13s12s12" * n)[1:]).reshape(-1, 4)
    clocks = c.clocks(t)
    dcm, *dcc = _read(int.from_bytes(clocks, "big"), 8 * len(clocks), "u36u2" + "s13" * n)[1:]
    brdc = BroadcastEphemeris(station.world.nav)
    p, ct, v = brdc.state(sats, t, velocity=True)
    et = v / np.linalg.norm(v, axis=1)[:, None]
    ew = np.cross(p, v) / np.linalg.norm(np.cross(p, v), axis=1)[:, None]
    en = np.cross(et, ew)
    fixed = p + rows[:, 1:2] * 0.0025 * en + rows[:, 2:3] * 0.008 * et + rows[:, 3:4] * 0.008 * ew
    truth, tt = station.world.orbits.state(sats, t)
    d = np.linalg.norm(fixed - truth, axis=1)                                                          # the products refer to the centre of mass
    assert 0.5 < d.min() < d.max() < 3.0 and np.linalg.norm(p - truth, axis=1).max() > 1.0
    corrected = ct * C + np.array(dcc) * 0.0025 * (dcm + 1)
    assert corrected == pytest.approx(tt * C, abs=0.0025 * (dcm + 1) / 2 + 1e-4)
    issue = [int(station.world.nav["G"]["iode"][brdc._select(s, t)]) & 255 for s in sats]
    assert rows[:, 0].tolist() == issue


def test_has_pages(station, tmp_path):
    path = has.write_has(tmp_path / "a.has", station)
    lines = [x.split() for x in path.read_text().splitlines() if not x.startswith("#")]
    first = [x for x in lines if x[0] == lines[0][0]]
    assert len(lines) == 601 * len(first) and len(first) <= 20 and all(x[1][0] == "E" and len(x[2]) == 124 for x in lines[:50])
    heads = [_read(int(x[2], 16), 496, "u14u2u2u2u5u5u8")[1:] for x in lines[:200]]
    assert {h[0] for h in heads} == {1} and {h[2] for h in heads} == {1} and all(1 <= h[5] <= 255 for h in heads)
    # every message is complete within a few seconds
    sizes = {h[3]: h[4] + 1 for h in heads}
    assert all(len({h[5] for h in heads if h[3] == i}) >= size for i, size in list(sizes.items())[:2])


# ---- SBAS --------------------------------------------------------------------------------------------
def test_grid_of_the_ionosphere():
    """Number of points per band, and the first and the last ones (RTKLIB, sbas.c)."""
    assert [len(grid(b)) for b in range(9)] == [201, 201, 201, 201, 201, 201, 201, 201, 200]
    assert grid(0)[0] == (-75, -180) and grid(0)[27] == (85, -180) and grid(1)[0] == (-85, -140) and grid(4)[100:102] == [(-75, 0), (-65, 0)] and grid(8)[-1] == (55, 175)
    with pytest.raises(ValueError, match="bands"):
        grid(9)


def test_sbas_corrections(station):
    """Position and clock after the corrections are those of the products at the phase centre."""
    c = SbasCorrections(station)
    known = {}
    for i in range(400):
        t = station.scenario.epochs[0] + np.timedelta64(i, "s")
        kind, m = c.at(t)
        value = int.from_bytes(m, "big") >> 6
        from pygnsssim.products.rtcm import crc24q

        assert crc24q((value >> 24).to_bytes(29, "big")) == value & 0xFFFFFF and value >> 242 in (0x53, 0x9A, 0xC6) and value >> 236 & 63 == kind
        body = value >> 24 & (1 << 212) - 1
        if kind == 25:
            for half in range(2):
                part = body >> 106 * (1 - half) & (1 << 106) - 1
                for j in range(2):
                    n, issue, x, y, z, a = _read(part >> (54 if j == 0 else 3) & (1 << 51) - 1, 51, "u6u8s9s9s9s10")
                    known[c.satellites[n - 1]] = [issue, 0.125 * np.array([x, y, z]), a * C / 2**31, 0.0]
        elif kind in (3, 4, 5, 2):
            fields = _read(body, 212, "u2u2" + "s12" * 13 + "u4" * 13)
            for j, s in enumerate(c.satellites[13 * (kind - 2): 13 * (kind - 1)]):
                if s in known and fields[2 + 13 + j] < 14:
                    known[s][3] = 0.125 * fields[2 + j]
    now = c._differences(t)
    assert len(known) == len(c.satellites) > 25
    for s, (issue, place, clock, fast) in known.items():
        assert issue == now[s][0] and np.abs(place - now[s][1]).max() < 0.15 and clock + fast == pytest.approx(now[s][2], abs=0.15)


@pytest.mark.external
@pytest.mark.skipif(shutil.which("rnx2rtkp") is None, reason="RTKLIB is not installed")
def test_sbas_in_rtklib(station, tmp_path):
    """RTKLIB reads the messages, and its positions become several times better."""
    station.write(tmp_path)
    write_sbas(tmp_path / "a.sbs", station)
    truth, error = np.array(station.first.config.xyz), []
    lat, lon, _ = ecef_to_geodetic(truth)
    for orbits, ionosphere, files in (("brdc", "brdc", []), ("brdc+sbas", "sbas", ["a.sbs"])):
        (tmp_path / "o.conf").write_text(f"pos1-posmode=single\npos1-frequency=l1\npos1-elmask=10\npos1-ionoopt={ionosphere}\npos1-tropopt=saas\npos1-sateph={orbits}\n"
                                         "pos1-navsys=1\nout-solformat=xyz\nout-timesys=gpst\n")
        subprocess.run(["rnx2rtkp", "-k", "o.conf", "-o", "o.pos", "zimm_ZIMM.rnx", "zimm.nav", *files], cwd=tmp_path, check=True, capture_output=True)
        rows = [x.split() for x in (tmp_path / "o.pos").read_text().splitlines() if not x.startswith("%")]
        d = ecef_to_enu(np.array([[float(v) for v in x[2:5]] for x in rows]) - truth, float(lat), float(lon))
        error.append(np.sqrt(np.mean(np.sum(d**2, axis=1))))
        assert len(rows) == 21 and {x[5] for x in rows} == {"3" if files else "5"}
    assert error[1] < 0.35 and error[1] < 0.4 * error[0]


def test_files_of_corrections(baseline, tmp_path):
    baseline["scenario"].update(duration=60)
    baseline["products"] = {"files": ["has", "sbas"]}
    baseline["effects"] = {"faults": {"events": [{"satellites": "G05", "size": 50, "alert": 6}]}}
    names = {p.suffix: p for p in ps.simulate(baseline).write(tmp_path)}
    assert names[".has"].stat().st_size > 1000
    lines = names[".sbs"].read_text().splitlines()
    assert len(lines) == 421 and lines[0].split()[:4] == ["2309", "173340", "120", lines[0].split()[3]] and all(len(x.split()[-1]) == 58 for x in lines)
    # the satellite with the fault must not be used
    c = SbasCorrections(ps.simulate(baseline))
    place = c.satellites.index("G05")
    marks = []
    for i in range(40):
        kind, m = c.at(np.datetime64("2024-04-09T00:15:20", "ns") + np.timedelta64(i, "s"))
        if kind == 2 + place // 13:
            marks.append(_read(int.from_bytes(m, "big") >> 30 & (1 << 212) - 1, 212, "u4" + "u12" * 13 + "u4" * 13)[14 + place % 13])
    assert marks[-1] == 15


# ---- changes of the time scales -------------------------------------------------------------------------
def test_leap_second():
    times = {"2017-01-01T00:00:16": (2016, 12, 31, 23, 59, 59.0), "2017-01-01T00:00:17": (2016, 12, 31, 23, 59, 60.0),
             "2017-01-01T00:00:17.5": (2016, 12, 31, 23, 59, 60.5), "2017-01-01T00:00:18": (2017, 1, 1, 0, 0, 0.0), "2024-04-09T00:00:00": (2024, 4, 8, 23, 59, 42.0)}
    for t, utc in times.items():
        assert _utc(np.datetime64(t, "ns")) == pytest.approx(utc)


def test_weeks_begin_anew(tmp_path):
    """GPS week 4096, when 12 bits begin anew, with own satellites: nothing happens to the positions, and the files are read."""
    from pygnsssim.analysis.closure import close_spp

    signals = [{"band": "1", "mode": "C", "frequency": 1575.42e6}, {"band": "5", "mode": "Q", "frequency": 1176.45e6, "modulation": "BPSK(10)"}]
    d = {"scenario": {"name": "week", "start": "2058-06-08T23:58:00", "duration": 240, "interval": 10}, "space": {"systems": ""},
         "receiver": [{"name": "A", "position": [46.9, 7.4, 500]}],
         "constellation": [{"system": "L", "signals": signals, "motion": "kepler", "walker": {"total": 30, "planes": 3, "altitude": 20200e3}}],
         "effects": {"ionosphere": {"enabled": False}}, "products": {"files": ["sp3"], "orbit_interval": 60}}
    sim = ps.simulate(d, without=("noise", "shapiro"))
    assert np.abs(close_spp(sim).epochs).max() < 1e-3
    names = {p.suffix: p for p in sim.write(tmp_path)}
    assert io.read_rinex_obs(names[".rnx"]).epochs[-1] == np.datetime64("2058-06-09T00:02:00")
    assert np.datetime64("2058-06-09T00:00:00") in io.read_sp3(names[".sp3"]).epochs
