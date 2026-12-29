"""Vehicles, platforms, inertial sensors, and what they do to the observations."""

from pathlib import Path

import numpy as np
import pytest
from pygnsslab.constants import OMEGA_EARTH, C
from pygnsslab.inertial.strapdown import advance, euler_to_matrix, gravity, ned_rotation

import pygnsssim as ps
from pygnsssim.motion.imu import Imu
from pygnsssim.motion.platform import AttitudeFromMotion, AttitudeTable, Platform, ned_axes
from pygnsssim.motion.trajectory import Static, Waypoints
from pygnsssim.motion.vehicles import VEHICLES, Drive, wave_heights

ROUTE = [[41.10, 29.00, 100], [41.105, 29.00, 100], [41.11, 29.00, 102], [41.11, 29.02, 105], [41.125, 29.02, 100]]


def _kinematics(drive, last, step=0.05):
    t = np.arange(0, last, step)
    x, v = drive.state(t)
    return t, x, v, np.gradient(v, t, axis=0)


# ---- vehicles -----------------------------------------------------------------
@pytest.mark.parametrize("name", ["car", "truck", "aircraft", "multicopter"])
def test_limits_of_vehicles(name):
    limits = VEHICLES[name]
    drive = Drive(ROUTE, name, duration=900, stops=[(1, 20)])
    t, x, v, a = _kinematics(drive, 900)
    speed = np.linalg.norm(v, axis=1)
    assert speed.max() < 1.01 * limits.speed
    u = v / np.maximum(speed, 1e-3)[:, None]
    along = np.sum(a * u, axis=1)
    side = np.linalg.norm(a - along[:, None] * u, axis=1)
    moving = speed > 0.5
    assert side[moving].max() < 1.02 * limits.sideways and along.max() < 1.02 * max(limits.acceleration, limits.sideways)
    assert np.abs(np.diff(a, axis=0) / 0.05).max() < 3.0 * max(limits.acceleration + limits.braking, limits.sideways) / limits.jerk            # no jumps
    assert (x[2:] - x[:-2]) / 0.1 == pytest.approx(v[1:-1], abs=5e-3)


def test_route_is_followed():
    from pygnsslab.coords import geodetic_to_ecef

    drive = Drive(ROUTE, "car", duration=900, start=30, stops=[(1, 20)])
    t, x, v, _ = _kinematics(drive, 900, 0.1)
    points = geodetic_to_ecef(*np.radians(np.array(ROUTE)[:, :2]).T, np.array(ROUTE)[:, 2])
    nearest = [np.linalg.norm(x - p, axis=1).min() for p in points]
    assert nearest[0] < 1e-3 and nearest[1] < 1e-3 and nearest[4] < 1e-3 and max(nearest) < 12                       # corners are cut a little
    speed = np.linalg.norm(v, axis=1)
    assert speed[t < 27].max() < 1e-6 and speed[-1] < 1e-6
    waits = (np.linalg.norm(x - points[1], axis=1) < 0.05) & (speed < 0.05)
    assert waits.sum() * 0.1 == pytest.approx(20, abs=3)


def test_attitude_of_vehicles():
    car, plane, copter = (Drive(ROUTE, n, duration=600, start=-20) for n in ("car", "aircraft", "multicopter"))
    for drive, sign in ((car, -1), (plane, 1)):
        t = np.arange(0, 500, 0.1)
        roll, _, heading = drive.attitude(t).T
        turning = np.gradient(heading, t)
        assert np.degrees(heading[0]) == pytest.approx(0, abs=1) and np.degrees(heading).max() == pytest.approx(90, abs=1)
        assert np.corrcoef(roll, sign * turning)[0, 1] > 0.75                                    # the car leans outwards, the aircraft inwards
    # a multicopter: the specific force has no sideways or forward part
    t = np.arange(1, 300, 0.05)
    x, _ = copter.state(t)
    a = np.gradient(np.gradient(copter.state(t)[1], t, axis=0), t, axis=0) * 0 + np.gradient(copter.state(t)[1], t, axis=0)
    ned = np.einsum("nji,nj->ni", ned_axes(x), a) - np.array([0, 0, 9.80665])
    body = np.einsum("nji,nj->ni", np.moveaxis(euler_to_matrix(*copter.attitude(t).T), 2, 0), ned)
    straight = np.abs(np.gradient(copter.attitude(t)[:, 2], t)) < 1e-3
    assert np.abs(body[straight, 0]).max() < 0.1 and np.abs(body[straight, 1]).max() < 0.1


def test_spectrum_of_the_sea(rng):
    """Significant height: four standard deviations; most energy at the peak period."""
    t = np.arange(0, 20000, 0.5)
    z = wave_heights(t, 2.0, 8.0, rng)
    assert 4 * z.std() == pytest.approx(2.0, rel=0.03) and abs(z.mean()) < 0.02
    power = np.abs(np.fft.rfft(z)) ** 2
    f = np.fft.rfftfreq(t.size, 0.5)
    smooth = np.convolve(power, np.ones(81) / 81, "same")
    assert f[np.argmax(smooth)] == pytest.approx(1 / 8, abs=0.015)
    # share of the energy below the peak: exp(-5/4) / exp(-5/64)
    assert power[f < 0.125].sum() / power.sum() == pytest.approx(np.exp(-1.25 + 1.25 / 16), abs=0.03)


def test_ship_and_pedestrian():
    ship = Drive([[*p[:2], 0.0] for p in ROUTE], "ship", duration=600, start=-300, rng=np.random.default_rng(3))
    from pygnsslab.coords import ecef_to_geodetic

    t = np.arange(0, 600, 0.5)
    h = ecef_to_geodetic(ship.state(t)[0])[2]
    angles = np.degrees(ship.attitude(t))
    assert 4 * h.std() == pytest.approx(1.5, rel=0.2)
    assert 2 * angles[:, 0].std() == pytest.approx(4.0, rel=0.25) and 2 * angles[:, 1].std() == pytest.approx(2.0, rel=0.25)
    walk = Drive(ROUTE[:2], "pedestrian", duration=300)
    t = np.arange(20, 200, 0.02)
    h = ecef_to_geodetic(walk.state(t)[0])[2]
    f = np.fft.rfftfreq(t.size, 0.02)
    assert f[np.argmax(np.abs(np.fft.rfft(h - h.mean())))] == pytest.approx(1.9, abs=0.02) and np.ptp(h) == pytest.approx(0.04, rel=0.05)


def test_mistakes_are_explained():
    for arguments, text in (((ROUTE, "sledge"), "available"), ((ROUTE[:1], "car"), "two points"), (([ROUTE[0], ROUTE[0]], "car"), "same")):
        with pytest.raises(ValueError, match=text):
            Drive(*arguments)
    with pytest.raises(ValueError, match="cannot turn while it stands"):
        Drive(ROUTE, "car", stops=[(2, 5)])
    with pytest.raises(ValueError, match="turn back"):
        Drive(ROUTE[:3], "car", repeat="return")
    with pytest.raises(ValueError, match="wheels"):
        Drive(ROUTE, "car", wheels=5)


# ---- platforms ------------------------------------------------------------------
def test_lever_arm():
    drive = Drive(ROUTE, "car", duration=300)
    body = Platform(drive, drive.attitude)
    t = np.arange(0, 100, 0.02)
    lever = np.array([1.2, -0.4, -1.5])
    x, v = body.point(t, lever)
    offset = np.einsum("nji,nj->ni", body.axes(t), x - body.state(t)[0])
    assert offset == pytest.approx(np.tile(lever, (t.size, 1)), abs=1e-9)
    assert (x[2:] - x[:-2]) / 0.04 == pytest.approx(v[1:-1], abs=2e-3)
    axes = body.axes(t)
    assert np.einsum("nji,njk->nik", axes, axes) == pytest.approx(np.tile(np.eye(3), (t.size, 1, 1)), abs=1e-12)


def test_attitude_from_motion():
    t = np.arange(0, 101, 10.0)
    path = Waypoints(t, np.radians(41 + 1e-5 * t), np.radians(29 + 0 * t), 100 + 0.1 * t)
    angles = AttitudeFromMotion(path, 0, 100)(np.array([50.0]))[0]
    north = 1e-5 * np.radians(1) * 6.363e6
    assert angles == pytest.approx([0, np.arctan2(0.1, north), 0], abs=2e-3)
    assert np.degrees(AttitudeTable([[0, 0, 0, 350], [10, 0, 0, 370]])([5.0]))[0, 2] == pytest.approx(360)


# ---- inertial sensors --------------------------------------------------------------
def test_perfect_imu_reproduces_the_motion():
    """Strapdown integration of the perfect measurements gives the trajectory back."""
    drive = Drive(ROUTE, "car", duration=60)
    body = Platform(drive, drive.attitude)
    data, truth = Imu("perfect", rate=200).measure(body, np.datetime64("2024-04-09", "ns"), 60.0, np.random.default_rng(1))
    k = 0
    r, v = truth["xyz"][k].copy(), truth["velocity"][k].copy()
    c = ned_rotation(r).T @ euler_to_matrix(*np.radians(truth["attitude"][k]))
    for i in range(len(data.epochs) - 1):
        dt = 1 / 200
        phi, dv = 0.5 * (data.gyro[i] + data.gyro[i + 1]) * dt, 0.5 * (data.accel[i] + data.accel[i + 1]) * dt
        r, v, c, _ = advance(r, v, c, phi, dv, dt)
    assert np.linalg.norm(r - truth["xyz"][-1]) < 0.05 and np.linalg.norm(v - truth["velocity"][-1]) < 5e-3


def test_imu_at_rest():
    """Specific force: minus gravity; angular rate: that of the Earth."""
    place = np.array([4208830.0, 2334850.0, 4171267.0])
    body = Platform(Static(place), AttitudeTable([0, 0, 30.0]))
    data, _ = Imu("perfect").measure(body, np.datetime64("2024-04-09", "ns"), 10.0, np.random.default_rng(1))
    c = body.axes([0.0])[0]
    assert data.accel.mean(axis=0) == pytest.approx(-c.T @ gravity(place), abs=1e-6)
    assert data.gyro.mean(axis=0) == pytest.approx(c.T @ [0, 0, OMEGA_EARTH], abs=1e-9)


def test_errors_of_an_imu():
    body = Platform(Static([4208830.0, 2334850.0, 4171267.0]), AttitudeTable([0, 0, 0.0]))
    start = np.datetime64("2024-04-09", "ns")
    unit = Imu("tactical", rate=50, accel_scale=1000, gyro_scale=1000, misalignment=0.1, vibration=0.2, vibration_frequency=13.0, time_shift=0.01)
    data, truth = unit.measure(body, start, 200.0, np.random.default_rng(1))
    assert (data.epochs[0] - start) == np.timedelta64(10, "ms") and truth["epochs"][0] == start
    # angle random walk 0.1 deg / sqrt(h), velocity random walk 0.05 m/s / sqrt(h)
    assert data.gyro.std(axis=0) == pytest.approx(np.full(3, np.radians(0.1) / 60 * np.sqrt(50)), rel=0.05)
    assert np.sqrt(data.accel.var(axis=0).mean() - 0.2**2) == pytest.approx(0.05 / 60 * np.sqrt(50), rel=0.5)
    assert np.abs(truth["accel_scale"] - 1).max() < 5e-3 and np.abs(truth["gyro_bias"]).max() > 0


# ---- simulations ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def car():
    from conftest import NAV

    return ps.simulate({
        "scenario": {"name": "car", "start": "2024-04-09T00:15:00", "duration": 420, "interval": 1, "seed": 4},
        "space": {"systems": "GE", "nav": str(NAV)},
        "platform": [{"name": "CAR", "imu": {"grade": "tactical", "rate": 50, "lever_arm": [0.2, 0.1, 0.0]},
                      "motion": {"vehicle": "car", "start": 45, "repeat": "loop",
                                 "route": [[46.880, 7.460, 900], [46.890, 7.460, 905], [46.890, 7.475, 915], [46.880, 7.475, 905]]}}],
        "receiver": [{"name": "BASE", "position": [46.8771, 7.4653, 956.4]}, {"name": "FRNT", "platform": "CAR", "lever_arm": [1.0, 0.0, -1.5]},
                     {"name": "REAR", "platform": "CAR", "lever_arm": [-1.0, 0.0, -1.5]}],
    })


def test_two_antennas_give_the_heading(car):
    from pygnsssim.analysis.closure import close_heading

    result = close_heading(car, "FRNT", "REAR")
    _, attitude = result.rms()
    assert attitude[1] < 0.6 and attitude[2] < 0.2                                              # 3 mm of noise on 2 m
    with pytest.raises(ValueError, match="same platform"):
        close_heading(car, "FRNT", "BASE")


def test_gnss_and_imu(car):
    from pygnsssim.analysis.closure import close_ins

    result = close_ins(car, "FRNT", "BASE")
    position, attitude = result.rms(first=90)
    assert np.all(position < [0.008, 0.008, 0.02]) and np.all(attitude < [0.03, 0.03, 0.1])


def test_doppler_of_a_vehicle(car):
    """The Doppler observation belongs to the velocity of the antenna."""
    r = car["FRNT"]
    links = r.truth.links
    expected = np.sum((links.sat_velocity - links.receiver_velocity[links.epoch_index]) * links.direction, axis=1)
    # what is missing here is the Sagnac term, some cm/s
    assert np.abs(r.truth.rate["range"] - expected).max() < 0.05


def test_files_of_a_platform(car, tmp_path):
    from pygnsslab.io.imu import read_imu

    names = {p.name: p for p in car.write(tmp_path)}
    imu = read_imu(names["car_CAR_imu.csv"])
    assert imu.accel == pytest.approx(car.platforms["CAR"].imu.accel, abs=1e-5)
    # the table of the motion is a trajectory with attitude for another scenario
    from pygnsssim.motion.platform import read_attitude
    from pygnsssim.motion.trajectory import read_trajectory

    path = read_trajectory(names["car_CAR_motion.csv"], car.scenario.start)
    t = np.array([100.0, 250.0])
    assert path.state(t)[0] == pytest.approx(car.platforms["CAR"].body.state(t)[0], abs=1e-3)
    angles = np.degrees(read_attitude(names["car_CAR_motion.csv"], car.scenario.start)(t))
    assert np.exp(1j * np.radians(angles)) == pytest.approx(np.exp(1j * car.platforms["CAR"].body.attitude(t)), abs=1e-5)


def test_turned_antenna(zimm):
    """An antenna turned by 90 degrees: its eccentricity turns as well, and the phase wind-up changes by a quarter of a cycle for all satellites."""
    zimm["scenario"]["duration"] = "10min"
    zimm["effects"] = {"noise": {"enabled": False}}
    level = ps.simulate(zimm).first.truth
    zimm["receiver"][0]["orientation"] = [0, 0, 90.0]
    turned = ps.simulate(zimm).first.truth
    difference = (turned.phase["phase-windup"] - level.phase["phase-windup"]) / level.wavelength
    assert np.abs(difference - np.round(difference - difference[0, 0]) - difference[0, 0]).max() < 1e-9 and abs(difference[0, 0]) == pytest.approx(0.25)
    links = turned.links
    assert np.mod(links.antenna_azimuth - links.azimuth, 2 * np.pi) == pytest.approx(1.5 * np.pi) and links.antenna_elevation == pytest.approx(links.elevation)
    antenna = ps.World(ps.Scenario.from_dict(zimm)).antex.receiver("TRM59800.00     NONE")
    n, e, u = antenna.pco("G01")
    east, north, up = links.enu.T                                                               # mark to the east: north -> east, east -> south
    assert turned.phase["receiver-antenna"][:, 0] - antenna.pcv("G01", np.pi / 2 - links.elevation, links.antenna_azimuth) == pytest.approx(
        -(n * east - e * north + u * up), abs=1e-9)


def test_loop_lags_behind(baseline):
    """A loop of the third order lags by J / w^3; a hard shock breaks the lock."""
    baseline["scenario"].update(interval=0.1, duration=60)
    baseline["space"]["systems"] = "G"
    t = np.arange(-2, 63, 0.5)
    up = 0.5 * np.sin(2 * np.pi * t / 4.0)                                                       # jerk 0.5 (pi/2)^3 = 1.94 m/s^3
    baseline["receiver"] = [{"name": "MOVE", "trajectory": np.column_stack([t, 46.9 + 0 * t, 7.4 + 0 * t, 500 + up]).tolist()}]
    baseline["effects"] = {"noise": {"enabled": False}, "tracking-noise": {"pll": 15}}
    still = ps.simulate({**baseline, "effects": {**baseline["effects"], "tracking-noise": {"pll": 15, "stress": False}}}).first.truth
    moving = ps.simulate(baseline).first.truth
    lag = (moving.phase["tracking-noise"] - still.phase["tracking-noise"])[:, 0]
    sine = np.sin(moving.links.elevation)
    limit = 1.94 / (15 / 0.7845) ** 3
    assert np.abs(lag / sine).max() == pytest.approx(limit, rel=0.1)
    # phase = r - J / w^3 for the range r; upwards the range gets shorter
    jerk_up = -0.5 * (np.pi / 2) ** 3 * np.cos(np.pi / 2 * moving.links.seconds[moving.links.epoch_index])
    assert np.corrcoef(lag / sine, jerk_up)[0, 1] > 0.98
    assert not moving.lost.any()
    baseline["effects"]["tracking-noise"]["pll"] = 3.0                                          # 125 times larger: 35 mm
    assert ps.simulate(baseline).first.truth.lost.any()


def test_third_order_loop():
    """Noise bandwidth 0.7845 w and steady lag J / w^3 of the loop with the damping numbers 1.1 and 2.4."""
    w, dt = 20.0, 1e-4
    s = 1j * 2 * np.pi * np.linspace(0, 2000, 2_000_001)
    transfer = (2.4 * w * s**2 + 1.1 * w**2 * s + w**3) / (s**3 + 2.4 * w * s**2 + 1.1 * w**2 * s + w**3)
    assert np.trapezoid(np.abs(transfer) ** 2, np.imag(s) / (2 * np.pi)) == pytest.approx(0.7845 * w, rel=0.01)
    state, out = np.zeros(2), 0.0
    for k in range(40000):
        error = (k * dt) ** 3 / 6 - out
        state[0] += w**3 * error * dt
        state[1] += (state[0] + 1.1 * w**2 * error) * dt
        out += (state[1] + 2.4 * w * error) * dt
    assert error == pytest.approx(1 / w**3, rel=0.02)
    assert C > 0


def test_wrong_platforms(baseline):
    baseline["receiver"][0] = {"name": "BASE", "platform": "NONE"}
    with pytest.raises(ValueError, match="no platform"):
        ps.simulate(baseline)
    baseline["platform"] = [{"name": "NONE"}]
    with pytest.raises(ValueError, match="motion or trajectory"):
        ps.simulate(baseline)


def test_command_line_closes_a_vehicle(tmp_path, capsys):
    from conftest import NAV

    from pygnsssim.cli import main

    text = (Path(__file__).parents[1] / "examples" / "car.toml").read_text()
    text = text.replace("2026-06-01T06:00:00", "2024-04-09T00:15:00").replace('duration = "15min"', 'duration = "4min"')
    text = text.replace('systems = "GE"', f'systems = "GE"\nnav = "{NAV.as_posix()}"').replace("41.10", "46.88").replace("29.0", "7.4")
    (tmp_path / "car.toml").write_text(text)
    assert main(["close", str(tmp_path / "car.toml"), "--engine", "heading"]) == 0 and "heading" in capsys.readouterr().out
    assert main(["close", str(tmp_path / "car.toml"), "--engine", "ins"]) == 0 and "east" in capsys.readouterr().out
