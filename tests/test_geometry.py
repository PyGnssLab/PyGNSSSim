"""Distances, directions and rates against independent calculations."""

import numpy as np
import pytest
from pygnsslab.constants import OMEGA_EARTH, C

from pygnsssim.geometry import observe
from pygnsssim.motion.trajectory import Static
from pygnsssim.space.orbits import broadcast, covers, precise, satellites_of


class CircularOrbit:
    """Satellites on circular orbits in an inertial frame: everything is known in closed form."""

    reference_point = "COM"
    radius, rate = 26.56e6, 1.4585e-4

    def __init__(self, n=8):
        self.satellites = [f"G{i + 1:02d}" for i in range(n)]
        self.start = np.datetime64("2024-01-01T00:00:00", "ns")

    def inertial(self, k, seconds):
        a = self.rate * seconds + 0.8 * k
        i, o = np.radians(55.0), 1.1 * k
        x, y = np.cos(a), np.sin(a)
        return self.radius * np.array([x * np.cos(o) - y * np.cos(i) * np.sin(o), x * np.sin(o) + y * np.cos(i) * np.cos(o), y * np.sin(i)])

    def fixed(self, k, seconds):
        c, s = np.cos(OMEGA_EARTH * seconds), np.sin(OMEGA_EARTH * seconds)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ self.inertial(k, seconds)

    def state(self, sats, t0, dt=0.0, velocity=False):
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (len(sats),))
        t = (np.datetime64(t0, "ns") - self.start).astype(np.int64) / 1e9 + dt
        k = [self.satellites.index(s) for s in sats]
        pos = np.array([self.fixed(a, b) for a, b in zip(k, t, strict=True)])
        clk = np.full(len(sats), 1e-4)
        if not velocity:
            return pos, clk
        h = 0.05
        return pos, clk, np.array([(self.fixed(a, b + h) - self.fixed(a, b - h)) / (2 * h) for a, b in zip(k, t, strict=True)])


def _tables(orbit, xyz, n=20, step=300, clock=0.0, mask=0.0):
    epochs = orbit.start + np.arange(n) * np.timedelta64(step, "s")
    seconds = np.arange(n) * float(step)
    clock = np.full(n, clock)
    path = Static(xyz)
    return observe(orbit, orbit.satellites, {"G": ["1C"]}, epochs, clock, lambda s: path.state(seconds - clock + s), "X", mask), seconds


def test_distance_in_the_inertial_frame():
    """The distance does not depend on the frame: here it is computed where nothing rotates."""
    orbit, xyz = CircularOrbit(), np.array([4331296.8, 567556.2, 4633134.2])
    (links, _, _), seconds = _tables(orbit, xyz, clock=3e-4)
    assert len(links) > 40
    for i in range(len(links)):
        t = seconds[links.epoch_index[i]] - 3e-4                              # true time of reception
        c, s = np.cos(OMEGA_EARTH * t), np.sin(OMEGA_EARTH * t)
        ear = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ xyz
        tau = 0.07
        for _ in range(20):
            tau = np.linalg.norm(orbit.inertial(links.sat_index[i], t - tau) - ear) / C
        assert links.distance[i] == pytest.approx(C * tau, abs=1e-6)


def test_rate_of_the_distance():
    orbit, xyz = CircularOrbit(), np.array([4331296.8, 567556.2, 4633134.2])
    (now, before, after), _ = _tables(orbit, xyz, n=40, step=1)
    rate = (after.distance - before.distance) / 0.01
    rows = now.rows_of_satellite(int(now.sat_index[0]))
    assert rows.size == 40
    assert rate[rows][1:-1] == pytest.approx((now.distance[rows][2:] - now.distance[rows][:-2]) / 2.0, abs=2e-5)


def test_mask_and_angles():
    orbit, xyz = CircularOrbit(), np.array([4331296.8, 567556.2, 4633134.2])
    (every, _, _), _ = _tables(orbit, xyz, n=100, mask=0.0)
    (few, before, _), _ = _tables(orbit, xyz, n=100, mask=np.radians(20))
    assert few.elevation.min() >= np.radians(20)
    assert len(few) == np.sum(every.elevation >= np.radians(20))
    assert np.array_equal(before.epoch_index, few.epoch_index)
    from pygnsslab.coords import azimuth_elevation

    az, el = azimuth_elevation(xyz, few.sat_xyz)
    assert few.azimuth == pytest.approx(az, abs=1e-12)
    assert few.elevation == pytest.approx(el, abs=1e-12)
    assert np.linalg.norm(few.direction, axis=1) == pytest.approx(1.0, abs=1e-12)


def test_no_satellite_in_view():
    (links, _, _), _ = _tables(CircularOrbit(1), np.array([0.0, 0.0, -6356752.0]), n=3, mask=np.radians(89))
    assert len(links) == 0 and links.shape == (0, 1)


def test_broadcast_and_precise_sources(data):
    b = broadcast(data / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")
    p = precise(data / "COD0OPSFIN_20241000000_ORB_sample.SP3.gz", data / "COD0OPSFIN_20241000000_CLK_sample.CLK.gz")
    t = np.datetime64("2024-04-09T01:00:00", "ns")
    both = [s for s in satellites_of(p) if s in satellites_of(b)]
    assert len(both) > 25
    x, y = b.state(both, t)[0], p.state(both, t)[0]
    assert np.nanmax(np.linalg.norm(x - y, axis=1)) < 6.0                       # broadcast errors and antenna offsets
    assert covers(b, np.array([t, t]))
    assert not covers(b, np.array([t, t + np.timedelta64(2, "D")]))


def test_relativistic_clock_is_split_off(simulated):
    """-2 r.v / c^2 agrees with F e sqrt(A) sin E of IS-GPS-200, section 20.3.3.3.3.1."""
    truth = simulated.first.truth
    links, table = truth.links, simulated.world.nav["G"]
    for i in np.flatnonzero(links.system == "G")[::97]:
        t = links.epochs[links.epoch_index[i]]
        row = simulated.world.orbits._select(str(links.names[i]), t)
        e, root = table["e"][row], table["sqrta"][row]
        tk = (t - table["toe_time"][row]).astype(np.int64) / 1e9 - links.distance[i] / C
        m = table["m0"][row] + (np.sqrt(3.986005e14) / root**3 + table["dn"][row]) * tk
        ecc = m
        for _ in range(30):
            ecc = m + e * np.sin(ecc)
        # 0.05 ns: the harmonic corrections of the orbit are part of the velocity, but not of the formula
        assert links.sat_clock_relativistic[i] == pytest.approx(-4.442807633e-10 * e * root * np.sin(ecc), abs=5e-11)
