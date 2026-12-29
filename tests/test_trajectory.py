import numpy as np
import pytest
from pygnsslab.coords import ecef_to_geodetic, geodetic_to_ecef

from pygnsssim.motion.trajectory import CubicSpline, Static, Waypoints, read_trajectory

START = np.datetime64("2024-04-09T00:00:00", "ns")


def test_spline_agrees_with_scipy(rng):
    interpolate = pytest.importorskip("scipy.interpolate")
    x = np.cumsum(rng.uniform(0.5, 3.0, 12))
    y = rng.normal(size=(12, 3))
    t = np.linspace(x[0], x[-1], 200)
    reference = interpolate.CubicSpline(x, y, bc_type="natural")
    value, rate = CubicSpline(x, y)(t)
    assert value == pytest.approx(reference(t), abs=1e-12)
    assert rate == pytest.approx(reference(t, 1), abs=1e-11)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_spline_with_few_points_goes_through_them(n):
    x, y = np.arange(n, dtype=float), np.arange(2.0 * n).reshape(n, 2) ** 2
    assert CubicSpline(x, y)(x)[0] == pytest.approx(y)
    with pytest.raises(ValueError, match="ascending"):
        CubicSpline(x[::-1], y)


def test_velocity_is_the_derivative_of_the_position(rng):
    t = np.arange(0, 100, 10.0)
    w = Waypoints(t, np.radians(47 + 1e-3 * rng.normal(size=10)), np.radians(8 + 1e-3 * rng.normal(size=10)), 500 + 20 * rng.normal(size=10))
    s, h = np.linspace(1, 89, 57), 1e-3
    numeric = (w.state(s + h)[0] - w.state(s - h)[0]) / (2 * h)
    assert w.state(s)[1] == pytest.approx(numeric, abs=2e-5)


def test_ends():
    """The velocity is continuous at the ends, and a path that is too short is an error."""
    w = Waypoints([10.0, 20.0], np.radians([47, 47.001]), np.radians([8, 8]), [0, 0])
    xyz, v = w.state([9.99, 10.0, 10.01])
    assert xyz[2] - xyz[1] == pytest.approx(xyz[1] - xyz[0], abs=1e-6)
    assert v[0] == pytest.approx(v[2], abs=1e-4)
    with pytest.raises(ValueError, match="covers 10 to 20 s"):
        w.state([0.0])
    assert Static([1.0, 2.0, 3.0]).state([1.0, 2.0])[0].shape == (2, 3)


def test_date_line():
    w = Waypoints([0.0, 10.0], np.radians([0, 0]), np.radians([179.999, -179.999]), [0, 0])
    _, lon, _ = ecef_to_geodetic(w.state([5.0])[0])
    assert abs(np.degrees(lon[0])) == pytest.approx(180.0, abs=1e-9)


POINTS = [(0.0, 47.0, 8.0, 500.0), (10.0, 47.001, 8.002, 510.0), (20.0, 47.0015, 8.004, 505.0)]


def _nmea(points):
    out = []
    for s, lat, lon, h in points:
        s -= 18.0                                                                 # GPS time to UTC in 2024
        s %= 86400
        clock = f"{int(s // 3600):02d}{int(s % 3600 // 60):02d}{s % 60:05.2f}"
        place = f"{int(lat):02d}{(lat % 1) * 60:010.7f},N,{int(lon):03d}{(lon % 1) * 60:010.7f},E"
        out.append(f"$GPGGA,{clock},{place},4,12,0.8,{h - 48:.3f},M,48.0,M,1.0,0001*00")
    return "\n".join(out)


def test_files(tmp_path):
    iso = [str((START + np.timedelta64(int(p[0]), "s")).astype("datetime64[s]")) for p in POINTS]
    utc = [str((START + np.timedelta64(int(p[0]) - 18, "s")).astype("datetime64[s]")) + "Z" for p in POINTS]
    xyz = geodetic_to_ecef(*(np.radians([p[i] for p in POINTS]) for i in (1, 2)), np.array([p[3] for p in POINTS]))
    files = {
        "a.csv": "# comment\nseconds,lat,lon,height\n" + "\n".join(",".join(map(str, p)) for p in POINTS),
        "b.csv": "time,x,y,z\n" + "\n".join(f"{t},{a:.6f},{b:.6f},{c:.6f}" for t, (a, b, c) in zip(iso, xyz, strict=True)),
        "c.nmea": _nmea(POINTS),
        "d.gpx": '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>' + "".join(
            f'<trkpt lat="{p[1]}" lon="{p[2]}"><ele>{p[3]}</ele><time>{t}</time></trkpt>' for p, t in zip(POINTS, utc, strict=True))
        + "</trkseg></trk></gpx>",
        "e.kml": '<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2"><gx:Track>' + "".join(
            f"<when>{t}</when>" for t in utc) + "".join(f"<gx:coord>{p[2]} {p[1]} {p[3]}</gx:coord>" for p in POINTS) + "</gx:Track></kml>",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text)
        track = read_trajectory(tmp_path / name, START)
        assert track.state([p[0] for p in POINTS])[0] == pytest.approx(xyz, abs=2e-3), name


def test_wrong_files(tmp_path):
    (tmp_path / "a.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="time"):
        read_trajectory(tmp_path / "a.csv", START)
    (tmp_path / "b.csv").write_text("seconds,b\n1,2\n")
    with pytest.raises(ValueError, match="columns"):
        read_trajectory(tmp_path / "b.csv", START)
    (tmp_path / "c.nmea").write_text("$GPRMC,1\n")
    with pytest.raises(ValueError, match="GGA"):
        read_trajectory(tmp_path / "c.nmea", START)
    with pytest.raises(ValueError, match="unknown kind"):
        read_trajectory(tmp_path / "d.xyz", START)
