"""The monitor of advanced RAIM: protection levels against random errors, against published numbers, and an experiment with random faults.

usage: python validation/integrity.py

1. The risk that the protection levels promise, with raised probabilities of faults, and the worst fault of every hypothesis.
2. GPS alone, 288 places, one day: the share of the time with a vertical protection level below 35 m, which Yan et al. (2026) give as about 86 % for the baseline
   algorithm of solution separation.  The almanac is downloaded.  Their table of the accuracies has no values for the four satellites of GPS III, whose
   treatment the paper does not state: they are left out, or have the mean of the others.
3. GPS and Galileo at a place for a day with the errors of the real broadcast ephemerides, and faults of the clocks that are a thousand times more frequent than stated.
"""

import gzip
import re
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab.coords import enu_rotation, geodetic_to_ecef
from pygnsslab.download import Downloader
from pygnsslab.orbits.broadcast import BroadcastEphemeris

import pygnsssim as ps
from pygnsssim.experiments.integrity import Monitor, Risk, airborne_noise, monitor, troposphere_residual

ALMANAC = "https://www.navcen.uscg.gov/sites/default/files/gps/almanac/2023/Yuma/001.alm"
#: Yan et al. (2026), table 6: standard deviation of the Gaussian bound of the errors of orbits and clocks [m] by satellite vehicle number
ACCURACY = {41: 1.136, 43: 1.113, 44: 4.052, 45: 1.778, 46: 0.818, 47: 0.521, 48: 0.78, 50: 0.574, 51: 2.518, 52: 0.703, 53: 2.245, 55: 0.873, 56: 0.68,
            57: 1.08, 58: 2.998, 59: 0.616, 61: 0.753, 62: 0.694, 63: 3.487, 64: 1.495, 65: 3.57, 66: 3.084, 67: 0.54, 68: 0.977, 69: 3.302, 70: 2.303, 71: 0.934,
            72: 1.548, 73: 3.68, 74: 1.287}


def random_errors(_=None) -> str:
    """Risk with raised probabilities: 14 satellites of two constellations, 400000 draws without a fault, 40000 for every size of every fault."""
    rng, n = np.random.default_rng(4), 14
    az, el = rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(0.1, 0.98, n))
    enu = np.column_stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    names = [f"G{i:02d}" for i in range(1, 8)] + [f"E{i:02d}" for i in range(1, 8)]
    risk = Risk(vertical=1e-3, horizontal=1e-3, alarm_vertical=1e-2, alarm_horizontal=1e-2, satellite=1e-3, constellation=1e-3, rest=2e-4)
    m = Monitor(enu, names, 1.2, 1.0, 0.3, risk)
    level, s0, modes = m.protection, m.solution, m.modes[0]

    def quiet(e):
        return np.all([(np.abs(e @ (s - s0).T) <= limit).all(axis=1) for _, _, s, limit in modes], axis=0)

    alarms = 1.0 - quiet(rng.normal(size=(400000, n))).mean()
    hazard = np.zeros(3)
    for q in range(3):
        e = rng.normal(size=(400000, n)) * 1.2 + 0.3 * np.sign(s0[q])
        hazard[q] += np.mean(np.abs(e @ s0[q]) > level[q])
        for p, gone, s, _ in modes:
            pattern = np.zeros(n)
            # a constellation agrees with itself on a wrong position
            pattern[gone] = np.sign(s0[q][gone]) if len(gone) == 1 else -enu[gone][:, q]
            worst = 0.0
            for size in np.linspace(0, 3, 25):
                e = rng.normal(size=(40000, n)) * 1.2 + 0.3 * np.sign(s[q]) + size * level[q] * pattern / (s0[q] @ pattern)
                worst = max(worst, float(np.mean((np.abs(e @ s0[q]) > level[q]) & quiet(e))))
            hazard[q] += p * worst
    allowed = np.array([risk.horizontal / 2, risk.horizontal / 2, risk.vertical])
    single = Monitor(enu, names, 1.2, 1.0, 0.0, Risk(vertical=1e-3, satellite=1e-12, constellation=0.0, rest=0.0, simultaneous=1))
    e = rng.normal(size=(1000000, n)) * 1.2
    share = np.mean(np.abs(e @ single.solution[2]) > single.protection[2]) / 1e-3
    return ("1. random errors\n"
            f"   false warnings {alarms:.4f}, permitted {risk.alarm_vertical + risk.alarm_horizontal:.4f}\n"
            "   hazard with the worst faults divided by the permitted one: "
            f"east {hazard[0] / allowed[0]:.2f}, north {hazard[1] / allowed[1]:.2f}, up {hazard[2] / allowed[2]:.2f}\n"
            f"   without faults and biases the level is exact: {share:.2f}")


def _numbers(date: str) -> dict[str, int]:
    """Satellite vehicle numbers of GPS from the antenna file."""
    out = {}
    text = gzip.open(Downloader().antex(np.datetime64(date)), "rt", errors="replace").read()
    for block in text.split("START OF ANTENNA")[1:]:
        m = re.search(r"^BLOCK.*?(G\d\d)\s+G(\d{3})\s", block, re.M)
        if m:
            days = ["-".join(f"{int(v):02d}" for v in x) for x in re.findall(r"^\s*(\d{4})\s+(\d+)\s+(\d+).*VALID (?:FROM|UNTIL)", block, re.M)]
            if days[0] <= date and (len(days) == 1 or date <= days[1]):
                out[m[1]] = int(m[2])
    return out


def _levels(almanac: str, missing: float, lat: float) -> list[tuple]:
    scenario = ps.Scenario.from_dict({"scenario": {"start": "2023-01-04T00:00:00", "duration": 85800, "interval": 600}, "space": {"systems": ""},
                                      "constellation": [{"system": "G", "almanac": almanac}], "receiver": [{"position": [0, 0, 0]}]})
    orbit, number = scenario.constellations[0].orbits(scenario), _numbers("2023-01-04")
    names = np.array(orbit.satellites)
    sigma = np.array([ACCURACY.get(number[s], missing) for s in names])
    risk, out = Risk(constellation=0.0, simultaneous=1), []
    for t in scenario.epochs[::4]:
        place = orbit.state(list(names), t)[0]
        for lon in np.arange(-180, 180, 15.0):
            a, b = np.radians(lat), np.radians(lon)
            u = place - geodetic_to_ecef(a, b, 0.0)
            enu = u / np.linalg.norm(u, axis=1)[:, None] @ enu_rotation(a, b).T
            e = np.arcsin(enu[:, 2])
            ok = (e > np.radians(5)) & np.isfinite(sigma)
            s = np.sqrt(sigma[ok] ** 2 + airborne_noise(e[ok]) ** 2 + troposphere_residual(e[ok]) ** 2)
            out.append((lon, Monitor(enu[ok], list(names[ok]), s, s, 0.75, risk).protection[2]))
    return out


def published(pool) -> str:
    text = ["2. GPS alone, 4 January 2023: vertical protection level below 35 m, published about 86 % of the time;",
            "   99.5 % of the time below 50 m, published: not at most places"]
    lats = np.arange(-82.5, 83, 15.0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "almanac.alm"
        with urllib.request.urlopen(urllib.request.Request(ALMANAC, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as answer:
            path.write_bytes(answer.read())
        for name, missing in (("without the four satellites of GPS III", np.nan), ("with the mean accuracy for them", 1.67)):
            rows = list(pool.map(_levels, [str(path)] * lats.size, [missing] * lats.size, lats))
            v = np.array([[x[1] for x in r] for r in rows])
            high = np.mean([np.percentile(r[i::24], 99.5) > 50 for r in v for i in range(24)])
            text.append(f"   {name}: {100 * np.mean(v < 35):.0f} %; above 50 m at {100 * high:.0f} % of the places")
    return "\n".join(text)


def experiment(date: str = "2026-06-01") -> str:
    scenario = {"scenario": {"name": "integrity", "start": f"{date}T00:00:00", "duration": 86100, "interval": 300, "seed": 3, "level": "realistic"},
                "space": {"systems": "GE", "orbits": "precise"},
                "receiver": [{"name": "A", "position": [46.9, 7.4, 500.0], "signals": {"G": ["1W", "2W"], "E": ["1C", "5Q"]}}],
                "effects": {"faults": {"random": {"rate": 1e-2, "length": 3600, "size": [5, 200]}}, "cycle-slips": {"enabled": False}}}
    sim = ps.simulate(scenario)
    orbits = BroadcastEphemeris(sim.products.nav, galileo_msg=("FNAV", "INAV"))

    def noise(e):
        return airborne_noise(e, f2=1227.6e6)

    lines = [f"3. GPS and Galileo, {date}, broadcast ephemerides against precise orbits, faults of clocks (5 to 200 m) with 0.01 per satellite and hour"]
    for name, exclusion in (("detection", False), ("detection and exclusion", True)):
        lines.append(f"   {name}\n      " + monitor(sim.first, orbits, 2.4, 1.0, 0.75, noise=noise, exclusion=exclusion).summary().replace("\n", "\n      "))
    return "\n".join(lines)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        first, third = pool.submit(random_errors), pool.submit(experiment)
        second = published(pool)
        print(first.result(), second, third.result(), sep="\n")
