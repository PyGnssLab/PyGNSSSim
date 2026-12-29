"""RTCM messages and corrections, decoded by pyrtcm and RTKLIB."""

import collections
import copy
import gzip
import shutil
import subprocess

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.constants import C
from pygnsslab.orbits.broadcast import BroadcastEphemeris

import pygnsssim as ps
from pygnsssim.products import rtcm
from pygnsssim.products.stream import Corrections, messages, write_rtcm

rtklib = pytest.mark.skipif(shutil.which("convbin") is None, reason="RTKLIB is not installed")


@pytest.fixture(scope="module")
def base():
    from conftest import BASELINE

    d = copy.deepcopy(BASELINE)
    d["space"]["systems"] = "GREC"
    d["scenario"]["duration"] = "5min"
    d["receiver"][0]["antenna_delta"] = [1.5, 0.0, 0.0]
    d["effects"] = {"cycle-slips": {"events": [["G30", "1C", 120, 7]]}}
    return ps.simulate(d)


def test_frame():
    assert rtcm.crc24q(b"123456789") == 0xCDE703                                                   # check value of CRC-24Q
    assert rtcm.Bits().unsigned(5, 3).signed(-1, 5).frame()[3] == 0b10111111
    with pytest.raises(ValueError, match="does not fit"):
        rtcm.Bits().signed(128, 8)


def test_lock_indicator():
    assert [rtcm._lock(s, False) for s in (0, 0.032, 1.0, 100, 600)] == [0, 1, 5, 12, 15]
    assert [rtcm._lock(s, True) for s in (0, 0.063, 0.064, 0.127, 0.128, 30.0)] == [0, 63, 64, 95, 96, (30000 + 147456) // 512]


@pytest.mark.parametrize("level", [4, 7])
def test_messages_with_pyrtcm(base, tmp_path, level):
    pyrtcm = pytest.importorskip("pyrtcm")
    path = write_rtcm(tmp_path / "x.rtcm3", base, "BASE", number=17, level=level)
    count, station = collections.Counter(), None
    with open(path, "rb") as fh:
        for _, m in pyrtcm.RTCMReader(fh):
            count[m.identity] += 1
            if m.identity == "1006":
                station = m
    n = len(base.scenario.epochs)
    assert all(count[f"{k}{level}"] == n for k in (107, 108, 109, 112)) and count["1006"] == count["1033"] == count["1230"] == n
    from pygnsslab.coords import geodetic_to_ecef

    arp = geodetic_to_ecef(np.radians(46.8771), np.radians(7.4653), 956.4 + 1.5)
    assert [station.DF025, station.DF026, station.DF027] == pytest.approx(arp, abs=6e-5) and station.DF028 == pytest.approx(1.5)


@rtklib
@pytest.mark.external
@pytest.mark.parametrize("level, code, phase, doppler", [(4, 0.02, 0.003, None), (7, 1e-3, 1e-3, 1.2e-3)])
def test_observations_with_rtklib(base, tmp_path, level, code, phase, doppler):
    write_rtcm(tmp_path / "x.rtcm3", base, "BASE", level=level)
    subprocess.run(["convbin", "-r", "rtcm3", "-tr", "2024/04/09", "00:15:00", "-v", "3.04", "-os", "-od", "-o", "x.obs", "-n", "x.nav", "x.rtcm3"],
                   cwd=tmp_path, check=True, capture_output=True)
    got, sent = io.read_rinex_obs(tmp_path / "x.obs"), base["BASE"].observations
    limits = {"C": code, "L": phase, "D": doppler, "S": 0.51}
    for s, table in sent.systems.items():
        mine, theirs = ([str(x) for x in t.systems[s].sats] for t in (sent, got))
        assert set(mine) == set(theirs)
        for name in table.codes:
            if limits[name[0]] is None:
                continue
            a, b = sent.grid(s, name), got.grid(s, name)[:, [theirs.index(x) for x in mine]]
            assert np.array_equal(np.isfinite(a) & (np.abs(np.nan_to_num(a)) > 1e-3), np.isfinite(b)), name                  # RTKLIB writes no zeros
            d = b - a
            if name[0] == "L":
                d = d - np.round(d)                                                                     # whole cycles are left out at the beginning
            assert np.nanmax(np.abs(d)) < limits[name[0]] / (0.19 if name[0] == "L" and level == 4 else 1.0), name
    # the slip is reported
    g = [str(x) for x in got.systems["G"].sats].index("G30")
    assert got.grid("G", "L1C", what="lli")[4, g] == 1
    # ephemerides, to the last bit
    nav, truth = io.read_rinex_nav(tmp_path / "x.nav"), base.world.nav
    assert set(nav.systems) >= {"G", "R", "E", "C"}
    skip = {"sat", "msg", "toc", "toe_time", "ttm", "source", "fit"}
    for s in "GREC":
        for i in range(len(nav[s])):
            r = nav[s].record(i)
            q = next(truth[s].record(j) for j in truth[s].rows(str(r["sat"]))
                     if truth[s]["toe_time"][j] == r["toe_time"] and (s != "E" or str(truth[s]["msg"][j]) == "INAV"))
            for k in set(r) - skip:
                if np.isfinite(float(q[k])) and np.isfinite(float(r[k])):
                    assert float(r[k]) == pytest.approx(float(q[k]), rel=2e-9, abs=1e-13), (s, k)


def test_latency_and_outages(base):
    times = [t for t, _ in messages(base, "BASE", latency=1.5, outages=[[60, 130]], ephemerides=False)]
    assert min(times) == 1.5 and not any(60 <= t <= 130 for t in times) and 151.5 in times
    moving = copy.deepcopy(base.scenario.to_dict())
    moving["receiver"] = [{"name": "MOVE", "trajectory": [[-2, 46.9, 7.4, 500], [400, 46.9, 7.41, 500]]}]
    with pytest.raises(ValueError, match="moves"):
        next(messages(ps.simulate(moving), "MOVE"))


# ---- corrections -------------------------------------------------------------------
@pytest.fixture(scope="module")
def corrected():
    from conftest import ZIMM

    d = copy.deepcopy(ZIMM)
    d["scenario"]["duration"] = "2h"
    d["products"] = {"files": ["nav", "ssr"], "accuracy": "rapid", "ssr_interval": 30}
    return ps.simulate(d, without=("receiver-bias",))


def test_corrections_by_their_definition(corrected):
    """Broadcast ephemeris minus the correction is the product, at the phase centre of L1 (IGS SSR, chapter 4)."""
    pyrtcm = pytest.importorskip("pyrtcm")
    maker, t = Corrections(corrected, interval=30), corrected.scenario.epochs[20]
    broadcast, n = BroadcastEphemeris(corrected.world.nav), 0
    for raw in maker.orbit_clock(t):
        m = pyrtcm.RTCMReader.parse(raw)
        assert m.identity == "4076_023"
        for i in range(1, m.IDF010 + 1):
            v = [getattr(m, f"IDF0{k}_{i:02d}") / 1e3 for k in (13, 14, 15, 16, 17, 18, 19, 20)]
            sat = f"G{getattr(m, f'IDF011_{i:02d}'):02d}"
            for dt in (0.0, 15.0, 30.0):
                p, clock, speed = (x[0] for x in broadcast.state([sat], t, dt, velocity=True))
                along = speed / np.linalg.norm(speed)
                cross = np.cross(p, speed) / np.linalg.norm(np.cross(p, speed))
                o = np.array(v[:3]) + np.array(v[3:6]) * (dt - 15.0)
                fixed = p - (np.cross(along, cross) * o[0] + along * o[1] + cross * o[2])
                _, _, _, product, c = maker._states([sat], t, dt)
                assert np.linalg.norm(fixed - product[0]) < 3e-3
                assert abs(C * (clock - c[0]) + v[6] + v[7] * (dt - 15.0)) < 5e-3
                n += 1
    assert n > 80


def test_biases_are_added_to_the_observations(corrected):
    pyrtcm = pytest.importorskip("pyrtcm")
    found = 0
    for raw in Corrections(corrected).biases(corrected.scenario.epochs[0]):
        m = pyrtcm.RTCMReader.parse(raw)
        for i in range(1, m.IDF010 + 1):
            sat = f"G{getattr(m, f'IDF011_{i:02d}'):02d}"
            for j in range(1, getattr(m, f"IDF023_{i:02d}") + 1):
                signal = {v: k for k, v in rtcm.SSR_SIGNALS["G"].items()}[getattr(m, f"IDF024_{i:02d}_{j:02d}")]
                if m.identity == "4076_025":
                    osb, _ = corrected.products.bias.find_code_osb(sat, "C" + signal, corrected.scenario.epochs[0])
                    assert getattr(m, f"IDF025_{i:02d}_{j:02d}") == pytest.approx(-osb, abs=6e-3)
                    found += 1
    assert found > 80


@rtklib
@pytest.mark.external
def test_positioning_with_broadcast_and_corrections(corrected, data, tmp_path):
    from test_external import _enu, _solve

    corrected.write(tmp_path, truth="none")
    for name, target in (("igs20_2309_satellites_sample.atx.gz", "s.atx"), ("igs20_sample.atx.gz", "r.atx")):
        with gzip.open(data / name) as a, open(tmp_path / target, "wb") as b:
            shutil.copyfileobj(a, b)
    options = {"pos1-posmode": "ppp-static", "pos1-navsys": "1", "pos1-tidecorr": "on", "pos1-ionoopt": "dual-freq", "pos1-tropopt": "est-ztd",
               "pos1-posopt2": "on", "pos1-posopt3": "on", "pos2-armode": "off", "ant1-anttype": "*", "file-rcvantfile": tmp_path / "r.atx"}
    marker = corrected.first.config.marker()
    with_corrections, _ = _solve(tmp_path, ["zimm_ZIMM.rnx", "zimm.nav", "zimm_ssr.rtcm3"], **{**options, "pos1-sateph": "brdc+ssrapc"})
    without, _ = _solve(tmp_path, ["zimm_ZIMM.rnx", "zimm.nav"], **{**options, "pos1-sateph": "brdc"})
    good, poor = (_enu(x, marker)[-1] for x in (with_corrections, without))
    assert len(with_corrections) > 200 and np.all(np.abs(good) < [0.03, 0.03, 0.06])
    assert np.linalg.norm(poor) > 3 * np.linalg.norm(good)


# ---- networks -------------------------------------------------------------------------
def test_network_of_base_stations(baseline):
    """A virtual reference station of three stations 40 km apart, with a travelling disturbance."""
    from pygnsssim.analysis.closure import close_network

    baseline["scenario"].update(duration="40min", interval=20)
    baseline["receiver"] = [{"name": n, "position": p} for n, p in (
        ("MAST", [46.90, 7.40, 700]), ("AUX1", [47.25, 7.45, 600]), ("AUX2", [46.75, 7.85, 800]), ("ROVE", [46.98, 7.55, 560]))]
    baseline["effects"] = {"travelling-ionosphere": {"amplitude": 0.3}}
    result = close_network(ps.simulate(baseline), "ROVE", "MAST", ["AUX1", "AUX2"])
    late = result.epochs[80:]
    assert np.all(np.sqrt(np.nanmean(late**2, axis=0)) < [0.02, 0.02, 0.05])


# ---- files for receivers ------------------------------------------------------------------
def test_meteorological_file(baseline, tmp_path):
    from pygnsslab.io.rinex_met import read_rinex_met
    from pygnsslab.models.troposphere import standard_atmosphere

    baseline["products"] = {"files": ["met", "nmea", "rtcm"]}
    sim = ps.simulate(baseline)
    names = {p.suffix: p for p in sim.write(tmp_path) if "BASE" in p.name}
    met = read_rinex_met(names[".met"])
    p, t, e = standard_atmosphere(956.4)
    assert met.header.marker_name.strip() == "BASE" and met.epochs[0] == sim.scenario.epochs[0]
    assert met.get("PR") == pytest.approx(p, abs=0.06) and met.get("TD") == pytest.approx(t - 273.15, abs=0.06) and met.get("HR") == pytest.approx(50, abs=0.1)
    zenith = sim.first.truth.links.notes["zenith-delay"]
    assert met.get("ZW") == pytest.approx(1e3 * zenith[:, 1], abs=0.06)
    # the NMEA file is a trajectory for another scenario
    from pygnsssim.motion.trajectory import read_trajectory

    path = read_trajectory(names[".nmea"], sim.scenario.start)
    assert path.state([100.0])[0][0] == pytest.approx(sim.first.truth.links.receiver_xyz[0], abs=1e-3)
    assert names[".rtcm3"].stat().st_size > 10000
