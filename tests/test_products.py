"""Product files and their errors."""

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.orbits.precise import PreciseEphemeris

import pygnsssim as ps
from pygnsssim.products.errors import PROFILES, Accuracy, ProductOrbits
from pygnsssim.products.files import write_nav, write_sp3
from pygnsssim.randomness import RandomStreams


@pytest.fixture(scope="module")
def folder(precise, tmp_path_factory):
    out = tmp_path_factory.mktemp("products")
    precise.write(out)
    return out


def test_orbits_and_clocks_come_back(precise, folder):
    files = PreciseEphemeris(io.read_sp3(folder / "zimm.sp3"), io.read_rinex_clk(folder / "zimm.clk"))
    truth, names = precise.world.orbits, precise.world.satellites
    for t in ("2024-04-09T00:00:00", "2024-04-09T01:07:13", "2024-04-09T02:50:00"):
        a, b = files.state(names, np.datetime64(t)), truth.state(names, np.datetime64(t))
        ok = np.isfinite(a[1]) & np.isfinite(b[1])
        assert ok.sum() > 25
        assert np.abs(a[0] - b[0])[ok].max() < 5e-3                                 # interpolation at the ends, millimetres of the format
        assert np.abs(a[1] - b[1])[ok].max() < 2e-12


def test_layout_of_the_sp3_file(folder):
    """Columns of the SP3-d standard."""
    lines = (folder / "zimm.sp3").read_text().splitlines()
    assert lines[0].startswith("#dP2024  4  9  0  0  0.00000000") or lines[0].startswith("#dP2024  4  8")
    assert lines[1].startswith("## 2309") and lines[-1] == "EOF"
    assert lines[2][:9] == "+   32   " and lines[2][9:12] == "G01"
    header = [line for line in lines if line[0] in "+%/"]
    assert [line[:2] for line in header] == ["+ "] * 5 + ["++"] * 5 + ["%c"] * 2 + ["%f"] * 2 + ["%i"] * 2 + ["/*"] * 4
    p = next(line for line in lines if line.startswith("P"))
    assert len(p) == 60 and p[11] == p[25] == p[39] == p[53] == "."                 # columns 5-18, 19-32, 33-46, 47-60, F14.6


def test_biases_and_earth_rotation(precise, folder):
    a, b = precise.world.bias, io.read_bias(folder / "zimm.bia")
    assert set(a.osb) == set(b.osb)
    for key, entries in list(a.osb.items())[::17]:
        assert b.osb[key][0][2] == pytest.approx(entries[0][2], abs=1e-6) and b.osb[key][0][3] == entries[0][3]
    assert " OSB  G063 G01" in (folder / "zimm.bia").read_text()                      # space vehicle number of the antenna file
    t = np.datetime64("2024-04-09T05:00:00")
    assert io.read_erp(folder / "zimm.erp").at(t) == pytest.approx(precise.world.erp.at(t), rel=1e-3, abs=1e-10)


@pytest.mark.parametrize("systems", ["G", "GRECJ"])
def test_navigation_file(data, tmp_path, systems):
    nav = io.read_rinex_nav(data / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")
    write_nav(tmp_path / "x.nav", nav, [s for s in nav.satellites if s[0] in systems])
    again = io.read_rinex_nav(tmp_path / "x.nav")
    assert sorted(again.tables) == sorted(systems)
    assert again.header.iono["GPSA"] == pytest.approx(nav.header.iono["GPSA"], rel=1e-3)
    assert again.header.time_corr["GAGP"] == pytest.approx(nav.header.time_corr["GAGP"])
    for letter in systems:
        a, b = nav.tables[letter].columns, again.tables[letter].columns
        for name in a:
            if a[name].dtype.kind == "f":
                assert b[name] == pytest.approx(a[name], rel=1e-11, abs=1e-300, nan_ok=True), (letter, name)
            else:
                assert np.array_equal(a[name], b[name]), (letter, name)


def test_errors_have_the_stated_size(precise):
    epochs = np.datetime64("2024-04-09T00:00:00", "ns") + np.arange(2) * np.timedelta64(90, "m")
    orbits = ProductOrbits(precise.world.orbits, "rapid", epochs, RandomStreams(1))
    many = [ProductOrbits(precise.world.orbits, "rapid", epochs, RandomStreams(k)) for k in range(40)]
    values = [o.error(s, epochs[0]) for o in many for s in ("G01", "G07", "G30")]
    rac = np.array([v[0] for v in values])
    clock = np.array([v[1] for v in values])
    assert rac.std() == pytest.approx(0.025, rel=0.12)
    assert clock.std() == pytest.approx(75e-12, rel=0.2)
    # the errors are along the axes of the orbit
    pos, clk, vel = precise.world.orbits.state(["G07"], epochs[0], velocity=True)
    wrong, late = orbits.state(["G07"], epochs[0])
    e, dc = orbits.error("G07", epochs[0])
    d = (wrong - pos)[0]
    assert d @ pos[0] / np.linalg.norm(pos[0]) == pytest.approx(e[0], abs=1e-6)
    assert np.linalg.norm(d) == pytest.approx(np.linalg.norm(e), abs=1e-6)
    inertial = vel[0] + np.cross([0, 0, 7.2921151467e-5], pos[0])
    assert d @ np.cross(pos[0], inertial) / np.linalg.norm(np.cross(pos[0], inertial)) == pytest.approx(e[2], abs=1e-6)
    assert late[0] - clk[0] == pytest.approx(dc, abs=1e-15)


def test_errors_reach_the_files_not_the_observations(zimm, precise, tmp_path):
    zimm["products"]["accuracy"] = {"orbit": 0.05, "clock_variation": 1e-10, "code_bias": 0.1, "phase_bias": 0.01}
    sim = ps.simulate(zimm, without=("noise",))
    assert np.array_equal(sim.first.truth.code["range"], precise.first.truth.code["range"])
    sim.write(tmp_path, truth="none")
    t = np.datetime64("2024-04-09T01:00:00")
    files = PreciseEphemeris(io.read_sp3(tmp_path / "zimm.sp3"), io.read_rinex_clk(tmp_path / "zimm.clk"))
    d = files.state(sim.world.satellites, t)[0] - sim.world.orbits.state(sim.world.satellites, t)[0]
    assert 0.02 < np.nanstd(d) < 0.09
    new, old = io.read_bias(tmp_path / "zimm.bia"), sim.world.bias
    d = [new.osb[k][0][2] - old.osb[k][0][2] for k in old.osb if k[1][0] == "C"]
    assert np.std(d) * 0.299792458 == pytest.approx(0.1, rel=0.2)


def test_mistakes(baseline, tmp_path):
    with pytest.raises(ValueError, match="unknown file 'sp4'"):
        ps.simulate({**baseline, "products": {"files": ["sp4"]}})
    with pytest.raises(ValueError, match="belongs to precise orbits"):
        ps.simulate({**baseline, "products": {"files": "sp3"}}).write(tmp_path)
    with pytest.raises(ValueError, match="unknown accuracy"):
        ProductOrbits(None, "perfect", np.array(["2024-01-01"], dtype="datetime64[ns]"), RandomStreams(1))
    assert PROFILES["exact"] == Accuracy()


def test_products_of_broadcast_orbits(baseline, tmp_path):
    sim = ps.simulate({**baseline, "products": {"files": ["nav"]}})
    sim.write(tmp_path, truth="none")
    again = ps.simulate({**baseline, "space": {"systems": "GE", "nav": str(tmp_path / "baseline.nav")}})
    assert again.first.truth.code["range"] == pytest.approx(sim.first.truth.code["range"], abs=1e-6)


def test_satellite_without_position(tmp_path, precise):
    """A satellite that has no orbit at some epochs is written as zero, as the standard demands."""
    class Partly:
        def state(self, sats, t, dt=0.0, velocity=False):
            p, c, v = precise.world.orbits.state(sats, t, dt, velocity=True)
            if t > np.datetime64("2024-04-09T00:30:00"):
                p[0], c[0] = np.nan, np.nan
            return p, c, v

    epochs = np.datetime64("2024-04-09T00:00:00", "ns") + np.arange(5) * np.timedelta64(15, "m")
    write_sp3(tmp_path / "a.sp3", Partly(), ["G01", "G02"], epochs)
    text = (tmp_path / "a.sp3").read_text()
    assert text.count("PG01      0.000000      0.000000      0.000000 999999.999999") == 2
    assert np.isfinite(io.read_sp3(tmp_path / "a.sp3").pos).all(axis=2).sum() == 8
