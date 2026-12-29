"""Simulated against real carrier phases: does the simulation contain everything that a real signal undergoes?

    python validation/real_station.py

Station ZIMM (Zimmerwald), GPS, 2024-04-09, 00:00-02:50, 30 s.  The station is simulated with the precise products of CODE of that day, at the
position of the daily solution of CODE, without noise.  The difference real minus simulated of the ionosphere-free phase must then be
explained by what the simulation cannot know: the receiver clock (one value per epoch), the ambiguities (one constant per pass) and the wet
troposphere of that night (one zenith delay per hour and two gradients).  These are adjusted; the rest is noise, multipath, and errors of the
simulation.  Then single effects are left out of the simulation: if the effect is real and has the right sign, the rest must grow.

The products come from an independent program (Bernese GNSS Software), the observations from a real receiver; the formulas that are tested are
those of this project and of pygnsslab.
"""

import warnings
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.gnss import frequency
from pygnsslab.positioning.ppp import PPPConfig, ppp

import pygnsssim as ps

DATA = Path(__file__).parents[1] / "tests" / "data"
PRODUCT = DATA / "COD0OPSFIN_20241000000_"
#: ZIMM in the daily solution of CODE of 2024-04-09 (IGS20)
MARKER = [4331296.79737151, 567556.224398335, 4633134.15706383]
C = 299792458.0


def scenario(header, clock) -> dict:
    return {
        "scenario": {"name": "zimm", "start": "2024-04-09T00:00:00", "duration": "170min", "interval": 30},
        "space": {"systems": "G", "orbits": "precise", "sp3": f"{PRODUCT}ORB_sample.SP3.gz", "clk": f"{PRODUCT}CLK_sample.CLK.gz",
                  "attitude": f"{PRODUCT}ATT_sample.OBX.gz", "bias": f"{PRODUCT}OSB_GPS_sample.BIA.gz", "erp": f"{PRODUCT}01D_01D_ERP.ERP.gz",
                  "nav": str(DATA / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz"),
                  "antex": [str(DATA / "igs20_sample.atx.gz"), str(DATA / "igs20_2309_satellites_sample.atx.gz")]},
        "receiver": [{"name": "ZIMM", "xyz": MARKER, "antenna": header.antenna_type, "antenna_delta": [float(v) for v in header.antenna_delta],
                      "elevation_mask": 10, "signals": {"G": ["1C", "2W"]}, "clock": {"table": clock}}],
    }


def centred(v: np.ndarray, k: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Values without the weighted mean of their epoch ``k``: this removes one clock per epoch."""
    mean = np.stack([np.bincount(k, w**2 * c) for c in np.atleast_2d(v.T)]) / np.maximum(np.bincount(k, w**2), 1e-12)
    return v - mean[:, k].T.reshape(v.shape)


def residuals(real, truth) -> tuple[np.ndarray, np.ndarray]:
    """Ionosphere-free phase, real minus simulated, after the adjustment [m], and the elevations."""
    f1, f2 = frequency("G", "1"), frequency("G", "2")
    a, b = f1**2 / (f1**2 - f2**2), -f2**2 / (f1**2 - f2**2)
    links = truth.links
    phase = truth.total("phase")
    grid = {c: real.grid("G", c) for c in ("L1C", "L2W")}
    column = {str(s): i for i, s in enumerate(real.systems["G"].sats)}
    epoch = {t: i for i, t in enumerate(real.epochs.astype("datetime64[s]"))}
    y, rows, arcs, last = [], [], [], {}
    for i in range(len(links)):
        k, sat = int(links.epoch_index[i]), str(links.names[i])
        row = epoch.get(links.epochs[k].astype("datetime64[s]"))
        if row is None or sat not in column:
            continue
        l1, l2 = (grid[c][row, column[sat]] * C / f for c, f in (("L1C", f1), ("L2W", f2)))
        if not np.isfinite(l1 + l2):
            continue
        d = a * (l1 - phase[i, 0]) + b * (l2 - phase[i, 1])
        geometry_free = (l1 - l2) - (phase[i, 0] - phase[i, 1])
        before = last.get(sat)
        new = before is None or k - before[0] > 1 or abs(geometry_free - before[1]) > 0.05                           # a gap or a cycle slip
        last[sat] = (k, geometry_free, (before[2] + 1 if before else 0) if new else before[2])
        y.append(d)
        rows.append(i)
        arcs.append(f"{sat}/{last[sat][2]}")
    y, rows = np.array(y), np.array(rows)
    names, arc = np.unique(arcs, return_inverse=True)
    keep = np.bincount(arc)[arc] >= 40                                                                          # passes of 20 minutes
    y, rows, arc = y[keep], rows[keep], np.unique(arc[keep], return_inverse=True)[1]
    el, az, k = links.elevation[rows], links.azimuth[rows], links.epoch_index[rows]
    hours = links.epochs.size / 120.0
    n_zenith = int(np.ceil(hours)) + 1
    design = np.zeros((y.size, n_zenith + 2 + arc.max() + 1))
    node = k / 120.0
    low = np.minimum(node.astype(int), n_zenith - 2)
    m = 1.0 / np.sin(el)
    design[np.arange(y.size), low] = m * (1 - (node - low))
    design[np.arange(y.size), low + 1] = m * (node - low)
    design[:, n_zenith] = m / np.tan(el) * np.cos(az)
    design[:, n_zenith + 1] = m / np.tan(el) * np.sin(az)
    design[np.arange(y.size), n_zenith + 2 + arc] = 1.0
    w = np.sin(el)
    for _ in range(3):
        a, b = centred(design, k, w), centred(y, k, w)
        x, *_ = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)
        r = b - a @ x
        good = np.abs(r * w) < 5 * 1.4826 * np.median(np.abs(r * w))
        y, k, w, design, el = y[good], k[good], w[good], design[good], el[good]
    r = r[good]
    return r, el


def main() -> None:
    warnings.simplefilter("ignore")
    real = io.read_rinex_obs(DATA / "ZIMM00CHE_R_20241000000_03H_30S_MO.rnx.gz")
    world = ps.simulate(scenario(real.header, [[0, 0], [1e5, 0]])).world
    s = ppp(real, world.orbits, antex=world.antex, bias=world.bias, erp=world.erp, attitude=world.attitude, config=PPPConfig(systems="G"))
    seconds = (real.epochs - real.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9
    ok = np.isfinite(s.clock["G"])
    clock = np.column_stack([seconds[ok], s.clock["G"][ok] / C]).tolist()
    print("Station ZIMM, GPS, 2024-04-09 00:00-02:50: ionosphere-free phase, real minus simulated, RMS [mm]")
    print(f"{'left out of the simulation':30s} {'all':>7s} {'10-20°':>7s} {'20-40°':>7s} {'40-90°':>7s}   observations")
    names = ("satellite-antenna", "receiver-antenna", "phase-windup", "solid-earth-tide", "pole-tide", "shapiro", "troposphere")
    for without in [(), *((n,) for n in names)]:
        truth = ps.simulate(scenario(real.header, clock), without=("noise", "receiver-bias", "satellite-bias", *without), world=world).first.truth
        r, el = residuals(real, truth)
        deg = np.degrees(el)
        parts = [np.sqrt(np.mean(r[(deg >= lo) & (deg < hi)] ** 2)) for lo, hi in ((0, 90), (10, 20), (20, 40), (40, 90))]
        print(f"{', '.join(without) or '-':30s} " + " ".join(f"{1e3 * p:7.1f}" for p in parts) + f"   {r.size}")


if __name__ == "__main__":
    main()
