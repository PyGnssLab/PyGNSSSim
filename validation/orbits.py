"""Orbits: numerical propagation against real satellites and an independent program, almanac and two-line elements against broadcast ephemerides.

usage: python validation/orbits.py [DATE [TLE_FILE TLE_DATE]]

Downloads the precise orbits (MGEX) and Earth rotation of DATE, the almanac of 2024-04-09 (U.S. Coast Guard Navigation Center) and broadcast ephemerides.  The
independent program is brahe (``pip install brahe``).  TLE_FILE: two-line elements of GPS from celestrak.org, compared with the ephemerides of TLE_DATE.
"""

import re
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.constants import C
from pygnsslab.download import Downloader
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from pygnsslab.orbits.precise import PreciseEphemeris

import pygnsssim as ps
from pygnsssim.space import propagation
from pygnsssim.space.frames import EarthRotation
from pygnsssim.space.propagation import GM, RADIUS, Forces, kepler_state, propagate

ALMANAC = "https://www.navcen.uscg.gov/sites/default/files/gps/almanac/2024/Yuma/100.alm"
HOUR = np.timedelta64(3600, "s")


def real_satellites(date: str) -> str:
    """GPS and Galileo from the first position of the precise orbits, and with adjusted initial states."""
    t0, load = np.datetime64(date, "ns"), Downloader()
    erp = load.erp(t0)
    rotation = EarthRotation(t0, 86400.0, io.read_erp(*(erp if isinstance(erp, list) else [erp])))
    orbit = PreciseEphemeris(io.read_sp3(*load.sp3(t0, campaign="MGX", neighbours=True)))
    sats = [s for s in orbit.sp3.sats if s[0] in "GE" and np.isfinite(orbit.state([s], t0)[0]).all()]
    p, _, v = orbit.state(sats, t0, velocity=True)
    x0, v0 = rotation.to_celestial(np.zeros(len(sats)), p, v)
    truth = np.array([orbit.state(sats, t0 + h * HOUR)[0] for h in range(25)])

    def run(x, v, **forces):
        t, path, _ = propagate(x, v, rotation, 86400.0, 300.0, Forces(**{"degree": 12, "radiation": 0.02, **forces}))
        return np.array([rotation.to_fixed([t[k]] * len(x), path[k]) for k in range(0, 289, 12)])

    first = np.linalg.norm(run(x0, v0) - truth, axis=2)
    x, w = x0.copy(), v0.copy()
    for _ in range(2):
        base, slopes = run(x, w), []
        for j in range(6):
            step = np.zeros((2, 1, 3))
            step[j // 3, 0, j % 3] = (10.0, 1e-3)[j // 3]
            slopes.append((run(x + step[0], w + step[1]) - base) / step.max())
        for s in range(len(sats)):
            a, b = np.array([q[:, s].ravel() for q in slopes]).T, (truth - base)[:, s].ravel()
            ok = np.isfinite(b)
            q = np.linalg.lstsq(a[ok], b[ok], rcond=None)[0]
            x[s], w[s] = x[s] + q[:3], w[s] + q[3:]

    def rms(**forces):
        return np.sqrt(np.nanmean(np.sum((run(x, w, **forces) - truth) ** 2, axis=2)))

    lines = [f"{len(sats)} satellites of GPS and Galileo, {date}, one common coefficient for the sunlight (0.02 m^2/kg)",
             f"  from the first position: median {np.nanmedian(first[6]):.1f} m after 6 h, {np.nanmedian(first[24]):.1f} m after 24 h",
             f"  initial states adjusted: {rms():.1f} m rms over the day"]
    for name, forces in (("without the Moon", {"moon": False}), ("without the Sun", {"sun": False}), ("without sunlight", {"radiation": 0.0}),
                         ("only degree 2 of the gravity field", {"degree": 2}), ("without relativity", {"relativity": False})):
        lines.append(f"    the same {name}: {rms(**forces):.1f} m")
    return "\n".join(lines)


def program(_=None) -> str:
    """One day of three orbits in the same gravity field with brahe, whose C20 is that of the tide-free system."""
    try:
        import brahe as bh
    except ImportError:
        return "brahe is not installed"
    bh.set_global_eop_provider(bh.StaticEOPProvider.from_zero())
    start = np.datetime64("2026-10-12T00:00:18", "ns")                                                     # midnight UTC
    elements = np.array([[RADIUS + 550e3, 0.001, np.radians(53), 1.0, 0.5, 0.3], [RADIUS + 1200e3, 0.001, np.radians(87.9), 2.0, 0.5, 1.3],
                         [26560e3, 0.01, np.radians(55), 2.0, 0.5, 1.3]])
    x, v = kepler_state(elements)
    rotation, epoch = EarthRotation(start, 90000.0), bh.Epoch.from_datetime(2026, 10, 12, 0, 0, 0.0, 0.0, bh.TimeSystem.UTC)
    force = bh.ForceModelConfig(gravity=bh.GravityConfiguration(degree=20, order=20), mass=bh.ParameterSource.value(100.0))
    c20 = bh.GravityModel.from_model_type(bh.GravityModelType.EGM2008_120).get(2, 0)[0]
    other = []
    for i in range(3):
        o = bh.NumericalOrbitPropagator(epoch, np.concatenate([x[i], v[i]]), bh.NumericalPropagationConfig.high_precision(), force, None)
        o.propagate_to(epoch + 86400.0)
        other.append(np.array(o.current_state())[:3])
    load = np.loadtxt

    def same(*args, **options):
        table = load(*args, **options)
        table[0, 2] = c20
        return table

    propagation.np.loadtxt = same
    propagation._field.cache_clear()
    mine = propagate(x, v, rotation, 86400.0, 20.0, Forces(degree=20, sun=False, moon=False, relativity=False))[1][-1]
    propagation.np.loadtxt = load
    propagation._field.cache_clear()
    d = 1e3 * np.linalg.norm(mine - np.array(other), axis=1)
    quiet = Forces(degree=0, sun=False, moon=False, relativity=False)
    drift = np.linalg.norm(propagate(x, v, rotation, 86400.0, 20.0, Forces(degree=0, sun=False, moon=False))[1][-1]
                           - propagate(x, v, rotation, 86400.0, 20.0, quiet)[1][-1], axis=1)[0]
    a = elements[0, 0]
    formula = 2.0 * 3.0 * (GM / C) ** 2 / a**3 * 86400.0 / np.sqrt(GM / a**3)
    return (f"one day, EGM2008 up to degree 20, against brahe: {d[0]:.1f} mm (550 km), {d[1]:.1f} mm (1200 km), {d[2]:.2f} mm (GPS)\n"
            f"drift by the relativistic acceleration, 550 km, one day: {drift:.2f} m, formula for a circular orbit {formula:.2f} m")


def simple(source: str, date: str, kind: str) -> str:
    """Almanac or two-line elements against the broadcast ephemerides of ``date``, 06:00."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "table"
        if source.startswith("https:"):
            with urllib.request.urlopen(urllib.request.Request(source, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as answer:
                path.write_bytes(answer.read())
        else:
            path.write_bytes(Path(source).read_bytes())
        body = {"system": "G", "almanac": str(path)}
        if kind != "almanac":
            body = {"system": "T", "tle": str(path), "signals": [{"band": "1", "mode": "C", "frequency": 1575.42e6}]}
        scenario = ps.Scenario.from_dict({"scenario": {"start": f"{date}T05:30:00", "duration": 3600, "interval": 600}, "space": {"systems": ""},
                                          "constellation": [body], "receiver": [{"position": [0, 0, 0]}]})
        orbit, t = scenario.constellations[0].orbits(scenario), scenario.epochs[3]
        names = orbit.satellites
        if kind != "almanac":
            names = [f"G{int(m[1]):02d}" for m in re.finditer(r"PRN (\d+)", path.read_text())]
        p = orbit.state(orbit.satellites, t)[0]
    q = BroadcastEphemeris(io.read_rinex_nav(Downloader().nav(np.datetime64(date)))).state(names, t)[0]
    d = np.linalg.norm(p - q, axis=1) / 1e3
    return f"{kind} against broadcast ephemerides, {date}, {np.isfinite(d).sum()} satellites of GPS: median {np.nanmedian(d):.1f} km, largest {np.nanmax(d):.1f} km"


def main(date: str = "2026-10-12", tle: str = "", tle_date: str = "") -> None:
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(real_satellites, date), pool.submit(program), pool.submit(simple, ALMANAC, "2024-04-09", "almanac")]
        if tle:
            jobs.append(pool.submit(simple, tle, tle_date, "two-line elements"))
        for job in jobs:
            print(job.result())


if __name__ == "__main__":
    main(*sys.argv[1:])
