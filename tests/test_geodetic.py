"""Effects of the geodetic level: antennas, wind-up, tides, biases, second-order ionosphere, clocks."""

import warnings

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic
from pygnsslab.models.satellite import phase_windup

import pygnsssim as ps
from pygnsssim.antenna.windup import windup
from pygnsssim.space.attitude import satellite_axes
from pygnsssim.space.clocks import SATELLITE_OSCILLATORS, SimulatedClocks


def test_level_follows_the_orbits(baseline, zimm):
    assert ps.Scenario.from_dict(baseline).level == "basic"
    assert ps.Scenario.from_dict(zimm).level == "geodetic"
    with pytest.raises(ValueError, match="unknown level"):
        ps.Scenario.from_dict({**baseline, "scenario": {"level": "x"}})


def test_satellite_antenna_moves_the_end_of_the_line(precise):
    """The effect of the offset is the difference of the distances to the shifted point; the variation is read from the file."""
    sim, truth = precise, precise.first.truth
    links = truth.links
    ex, ey, ez = satellite_axes(links, sim.world)
    ear = links.receiver_xyz[links.epoch_index]
    for i in range(0, len(links), 211):
        antenna = sim.world.antex.satellite(str(links.names[i]), links.epochs[0])
        down = ear[i] - links.sat_xyz[i]
        nadir = np.arccos(-links.sat_xyz[i] @ down / np.linalg.norm(links.sat_xyz[i]) / np.linalg.norm(down))
        for column, code in enumerate(("G01", "G02")):
            pco = antenna.pco(code)
            point = links.sat_xyz[i] + pco[0] * ex[i] + pco[1] * ey[i] + pco[2] * ez[i]
            expected = np.linalg.norm(point - ear[i]) - np.linalg.norm(links.sat_xyz[i] - ear[i])
            f = antenna.freqs[code]
            expected += np.interp(np.degrees(nadir), antenna.zen1 + antenna.dzen * np.arange(f.noazi.size), f.noazi)
            assert truth.code["satellite-antenna"][i, column] == pytest.approx(expected, abs=2e-6)
    assert -3.0 < truth.code["satellite-antenna"].mean() < -0.5                                  # the antenna points to the Earth


def test_receiver_antenna_moves_the_other_end(precise):
    truth, links = precise.first.truth, precise.first.truth.links
    antenna = precise.world.antex.receiver("TRM59800.00     NONE")
    n, e, u = antenna.pco("G01")
    lat, lon, _ = ecef_to_geodetic(links.receiver_xyz[0])
    for i in range(0, len(links), 211):
        ear = links.receiver_xyz[links.epoch_index[i]]
        from pygnsslab.coords import enu_to_ecef

        moved = ear + enu_to_ecef(np.array([e, n, u]), float(lat), float(lon))
        expected = np.linalg.norm(links.sat_xyz[i] - moved) - np.linalg.norm(links.sat_xyz[i] - ear)
        variation = antenna.pcv("G01", np.pi / 2 - links.elevation[i], links.azimuth[i])
        assert truth.phase["receiver-antenna"][i, 0] == pytest.approx(expected + float(variation), abs=2e-6)


def test_broadcast_orbits_need_no_satellite_antenna(baseline):
    baseline["effects"] = {"satellite-antenna": {}}
    assert "satellite-antenna" not in ps.simulate(baseline).first.truth.code


def test_unknown_antenna(zimm):
    zimm["receiver"][0]["antenna"] = "NOTHING         NONE"
    with pytest.raises(ValueError, match="no type 'NOTHING"):
        ps.simulate(zimm)


def _turn(v, axis, angle):
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * np.sum(axis * v, axis=1)[:, None] * (1 - np.cos(angle))


def test_windup_of_a_turning_antenna(rng):
    """One turn of either antenna about the line of sight is one cycle, in opposite directions for the two ends."""
    n = 50
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    x = np.cross(u, rng.normal(size=(n, 3)))
    x /= np.linalg.norm(x, axis=1)[:, None]
    sx, sy = x, np.cross(-u, x)                                              # satellite: right-handed with z towards the receiver
    rx, ry = x, np.cross(u, x)                                               # receiver: right-handed with z towards the satellite
    start = windup(u, sx, sy, rx, ry)
    for angle in (0.3, 1.0, -0.7):
        a = np.full((n, 1), angle)
        satellite = windup(u, _turn(sx, -u, a), _turn(sy, -u, a), rx, ry) - start
        receiver = windup(u, sx, sy, _turn(rx, u, a), _turn(ry, u, a)) - start
        assert satellite - np.round(satellite) == pytest.approx(np.full(n, satellite[0]), abs=1e-9)
        assert abs(satellite[0]) == pytest.approx(abs(angle) / (2 * np.pi), abs=1e-9)
        assert receiver - np.round(receiver) == pytest.approx(satellite - np.round(satellite), abs=1e-9)


def test_windup_agrees_with_pygnsslab_and_is_continuous(precise):
    truth, links = precise.first.truth, precise.first.truth.links
    cycles = truth.phase["phase-windup"][:, 0] * links.frequency[:, 0] / 299792458.0
    assert "phase-windup" not in truth.code
    assert truth.phase["phase-windup"][:, 1] * links.frequency[:, 1] / 299792458.0 == pytest.approx(cycles)
    ex, ey, _ = satellite_axes(links, precise.world)
    for j in range(len(links.satellites)):
        rows = links.rows_of_satellite(j)
        if rows.size:
            assert np.all(np.abs(np.diff(cycles[rows])) < 0.1)
    for k in (0, 100, 339):
        rows = links.rows_of_epoch[k]
        other = phase_windup(links.receiver_xyz[k], links.sat_xyz[rows], ex[rows], ey[rows])
        d = cycles[rows] - other
        assert d == pytest.approx(np.round(d), abs=1e-6)


def test_tides_move_the_antenna(zimm):
    a = ps.simulate(zimm).first.truth.links.receiver_xyz
    b = ps.simulate(zimm, without=("solid-earth-tide",)).first.truth.links.receiver_xyz
    lat, lon, _ = ecef_to_geodetic(b[0])
    enu = ecef_to_enu(a - b, float(lat), float(lon))
    assert 0.02 < np.ptp(enu[:, 2]) < 0.4                                                        # three hours, new moon of 8 April 2024
    assert np.abs(enu).max() < 0.45


def test_ocean_loading_from_a_file(zimm, tmp_path):
    """One tide with an amplitude of 10 mm in height."""
    rows = [[0.010] + [0.0] * 10, [0.0] * 11, [0.0] * 11] + [[0.0] * 11] * 3
    (tmp_path / "x.blq").write_text("$$ test\n  ZIMM\n" + "\n".join(" ".join(f"{v:.5f}" for v in r) for r in rows) + "\n")
    zimm["effects"] = {**zimm.get("effects", {}), "ocean-loading": {"file": str(tmp_path / "x.blq")}}
    a = ps.simulate(zimm).first.truth.links.receiver_xyz
    b = ps.simulate(zimm, without=("ocean-loading",)).first.truth.links.receiver_xyz
    lat, lon, _ = ecef_to_geodetic(b[0])
    enu = ecef_to_enu(a - b, float(lat), float(lon))
    assert np.abs(enu[:, :2]).max() < 1e-6 and 0.005 < np.ptp(enu[:, 2]) < 0.0201 and np.abs(enu[:, 2]).max() <= 0.010001
    zimm["effects"]["ocean-loading"]["station"] = "NONE"
    with pytest.raises(ValueError, match="no station NONE"):
        ps.simulate(zimm)


def test_own_displacement(baseline, quiet):
    baseline["effects"] = {"own-displacement": {"table": [[0, 0, 0, 0], [900, 0, 0, 0], [900.001, 0.1, -0.2, 0.3], [1e6, 0.1, -0.2, 0.3]]}}
    a = ps.simulate(baseline).first.truth.links.receiver_xyz
    b = quiet.first.truth.links.receiver_xyz
    lat, lon, _ = ecef_to_geodetic(b[0])
    enu = ecef_to_enu(a - b, float(lat), float(lon))
    assert enu[29] == pytest.approx(np.zeros(3), abs=1e-6) and enu[-1] == pytest.approx([0.1, -0.2, 0.3], abs=1e-6)


def test_satellite_biases_come_from_the_file(precise, data):
    truth, links = precise.first.truth, precise.first.truth.links
    lines = {}
    for line in io.common.read_lines(data / "COD0OPSFIN_20241000000_OSB_GPS_sample.BIA.gz"):
        p = line.split()
        if line.startswith(" OSB") and len(p) >= 8:
            lines[p[2], p[3]] = float(p[7]) * 0.299792458
    for i in range(0, len(links), 307):
        sat = str(links.names[i])
        assert truth.code["satellite-bias"][i] == pytest.approx([lines[sat, "C1W"], lines[sat, "C2W"]])
        assert truth.phase["satellite-bias"][i] == pytest.approx([lines[sat, "L1W"], lines[sat, "L2W"]])


def test_missing_bias_is_reported(zimm):
    zimm["receiver"][0]["signals"] = {"G": ["1W", "5Q"]}
    zimm["effects"] = {**zimm.get("effects", {}), "satellite-bias": {"matching": "strict"}}
    with pytest.warns(UserWarning, match="no bias of G"):
        sim = ps.simulate(zimm)
    assert any("no bias" in m for m in sim.world.messages)


def test_system_time_offset(baseline):
    """A constellation whose time is ahead has signals that seem to be sent later: the pseudoranges are shorter."""
    baseline["effects"] = {"system-time-offset": {"offsets": {"E": 1e-8}}}
    t = ps.simulate(baseline).first.truth
    e = t.links.system == "E"
    assert t.code["system-time-offset"][e] == pytest.approx(-2.99792458) and not t.code["system-time-offset"][~e].any()
    baseline["effects"] = {"system-time-offset": {}}
    t = ps.simulate(baseline).first.truth
    seconds = t.links.seconds[t.links.epoch_index[e]] + 900.0                                                       # since the reference time
    gagp = -5.2386894822e-10 - 8.437694987e-15 * seconds                                                            # of the header of the file
    assert t.code["system-time-offset"][e] == pytest.approx(-299792458 * gagp, rel=1e-6)


def test_receiver_biases(baseline):
    baseline["space"]["systems"] = "GR"
    baseline["effects"] = {"receiver-bias": {"values": {"GC1C": 0.5, "GL1C": 0.25}, "glonass_phase": 0.03, "glonass_code": -0.1, "code_sigma": 0.0,
                                             "phase": False, "system_sigma": 0.0}}
    sim = ps.simulate(baseline)
    t = sim.first.truth
    g, r = t.links.system == "G", t.links.system == "R"
    assert t.code["receiver-bias"][g] == pytest.approx(np.tile([0.5, 0.0], (g.sum(), 1)))
    assert t.phase["receiver-bias"][g, 0] == pytest.approx(0.25 * 299792458 / 1575.42e6)
    channel = np.array([sim.world.channels[str(s)] for s in t.links.names[r]])
    assert t.phase["receiver-bias"][r, 0] == pytest.approx(0.03 * channel) and t.code["receiver-bias"][r, 1] == pytest.approx(-0.1 * channel)
    baseline["effects"]["receiver-bias"] = {"values": {"C1C": 1.0}}
    with pytest.raises(ValueError, match="not a constellation"):
        ps.simulate(baseline)


def test_second_order_ionosphere(baseline, data):
    """Against an estimate with a magnetic dipole: phase - s2 / f^3, s2 = 1.1284e12 TEC B cos(theta), IERS Conventions (2010), (9.20) and (9.22)."""
    baseline["space"]["ionex"] = str(data / "COD0OPSFIN_20241000000_GIM_sample.INX.gz")
    baseline["effects"] = {"ionosphere": {"model": "ionex"}, "ionosphere-second-order": {}}
    t = ps.simulate(baseline).first.truth
    code, phase = t.code["ionosphere-second-order"], t.phase["ionosphere-second-order"]
    assert code == pytest.approx(-2.0 * phase)
    assert code[:, 1] / code[:, 0] == pytest.approx((t.links.frequency[:, 0] / t.links.frequency[:, 1]) ** 3)
    assert 1e-4 < np.abs(phase[:, 0]).max() < 0.02
    pole = np.radians([80.7, -72.7])
    m = np.array([np.cos(pole[0]) * np.cos(pole[1]), np.cos(pole[0]) * np.sin(pole[1]), np.sin(pole[0])])
    ratio = []
    for i in range(0, len(t.links), 37):
        u, r = t.links.direction[i], t.links.receiver_xyz[t.links.epoch_index[i]]
        layer = 6821e3
        p = r + u * (np.sqrt((u @ r) ** 2 - r @ r + layer**2) - u @ r)
        n = p / layer
        field = 2.98e-5 * (6371.0 / 6821.0) ** 3 * (m - 3.0 * (m @ n) * n)                   # the magnetic south pole is in the north
        tec = t.code["ionosphere"][i, 0] * t.links.frequency[i, 0] ** 2 / 40.3082
        ratio.append((phase[i, 0] * t.links.frequency[i, 0] ** 3) / (-1.1284e12 * tec * (field @ -u)))
    assert np.median(ratio) == pytest.approx(1.0, abs=0.15)


def test_simulated_satellite_clocks(zimm):
    """Offset and rate stay those of the product, the changes have the stability of the type of satellite."""
    zimm["space"]["clocks"] = "simulated"
    world = ps.simulate(zimm).world
    orbits = world.orbits
    assert isinstance(orbits, SimulatedClocks) and orbits.reference_point == "COM"
    epochs = world.scenario.epochs
    for sat in ("G05", "G24"):
        x, real = (np.array([o.state([sat], t)[1][0] for t in epochs]) for o in (orbits, orbits.source))
        assert np.abs(x - real).max() < 2e-7
        d = x[2:] - 2 * x[1:-1] + x[:-2]
        assert np.sqrt(np.mean(d**2) / 2) / 30 == pytest.approx(orbits.oscillator(sat).allan_deviation(30.0), rel=0.15)
    assert orbits.oscillator("G24") is SATELLITE_OSCILLATORS["BLOCK IIF"]
    zimm["space"]["clocks"] = "x"
    with pytest.raises(ValueError, match="unknown clocks"):
        ps.simulate(zimm)


def test_biases_only_with_precise_orbits(baseline):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim = ps.simulate({**baseline, "effects": {"satellite-bias": {}}})
    assert "satellite-bias" not in sim.first.truth.code
