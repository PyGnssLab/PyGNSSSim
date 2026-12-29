"""Noise and multipath of the code at real stations against the simulation of the same stations.

    python validation/receiver_statistics.py            # downloads one day of ten stations (BKG)

For every pass of a satellite the code minus the phases of two bands gives noise plus multipath of the code (the ionosphere is removed, the mean of
the pass is subtracted).  Two numbers describe it in every bin of the elevation: the standard deviation, and the standard deviation of the change from
epoch to epoch divided by the square root of two.  The first contains the slow multipath, the second mainly noise.  From both follows the time in
which the multipath changes.

The simulation has the level "realistic" with the profile "geodetic", with the satellites and signals of that day.  Receivers of Septentrio and Javad
are compared with the profile "geodetic", those of Leica and Trimble with "geodetic-smoothed".  The defaults of ``multipath-random`` were chosen with
five of the stations; the others were not used for it.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from station_data import DAY, STATIONS, code_minus_carrier, load

EDGES = np.array([5, 10, 15, 20, 30, 45, 60, 90.0])
CASES = {"G1C": ("1C", ("1C", "2W")), "G2W": ("2W", ("1C", "2W")), "G5Q": ("5Q", ("1C", "2W")), "E1C": ("1C", ("1C", "5Q")), "E5Q": ("5Q", ("1C", "5Q")),
         "C2I": ("2I", ("2I", "6I")), "C6I": ("6I", ("2I", "6I"))}
CALIBRATION = ("WTZS00DEU", "POTS00DEU", "WTZR00DEU", "ZIM200CHE", "GANP00SVK")
OTHERS = tuple(s for s in STATIONS if s not in CALIBRATION)


def statistics(obs, elevation) -> dict:
    """Case -> (standard deviation, that of the changes) by bin of the elevation [m], and the correlation after 30, 60, 120, 300, 600 s below 30 degrees."""
    out = {}
    for name, (signal, others) in CASES.items():
        if name[0] not in obs.systems:
            continue
        passes = code_minus_carrier(obs, elevation, name[0], signal, others)
        if len(passes) < 8:
            continue
        e = np.degrees(np.concatenate([p[1] for p in passes]))
        v = np.concatenate([p[2] for p in passes])
        change = np.concatenate([np.append(np.diff(p[2]) / np.sqrt(2.0), np.nan) for p in passes])
        step = np.concatenate([np.append(np.diff(p[0]).astype(float), 0.0) for p in passes])
        change[step != 1] = np.nan
        rows = []
        for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
            m = (e >= a) & (e < b)
            rows.append([1.4826 * np.nanmedian(np.abs(x[m])) if np.isfinite(x[m]).sum() > 100 else np.nan for x in (v, change)])
        lags = []
        for lag in (1, 2, 4, 10, 20):
            pairs = [(p[2][:-lag][np.degrees(p[1][:-lag]) < 30], p[2][lag:][np.degrees(p[1][:-lag]) < 30]) for p in passes if p[2].size > 3 * lag]
            x, y = (np.concatenate(q) for q in zip(*pairs, strict=True))
            lags.append(np.mean(x * y) / np.sqrt(np.mean(x**2) * np.mean(y**2)) if x.size > 100 else np.nan)
        out[name] = np.array(rows), np.array(lags)
    return out


def real(station: str) -> dict:
    return statistics(*load(station))


def simulated(station: str) -> dict:
    """The same statistics for a simulation of this station."""
    import warnings

    import pygnsssim as ps

    warnings.simplefilter("ignore")
    obs, _ = load(station)
    p = [float(v) for v in obs.header.approx_position]
    make = "geodetic" if obs.header.receiver_type.startswith(("SEPT", "JAVAD")) else "geodetic-smoothed"
    signals = {"G": ["1C", "2W", "5Q"], "E": ["1C", "5Q"], "C": ["2I", "6I"]}
    sim = ps.simulate({
        "scenario": {"name": "s", "start": DAY + "T00:00:00", "duration": 86370, "interval": 30, "seed": 11, "level": "realistic"},
        "space": {"systems": "GEC", "orbits": "broadcast", "nav": "auto"},
        "receiver": [{"name": station[:4], "xyz": p, "profile": make, "elevation_mask": 5, "signals": signals}],
    }, without=("troposphere", "turbulence", "solid-earth-tide", "pole-tide", "shapiro"))
    links = sim.first.truth.links
    obs = sim.first.observations
    row = {(int(k), str(s)): e for k, s, e in zip(links.epoch_index, links.names, links.elevation, strict=True)}
    elevation = {s: np.array([row[int(k), str(o.sats[j])] for k, j in zip(o.epoch_idx, o.sat_idx, strict=True)]) for s, o in obs.systems.items()}
    return statistics(obs, elevation)


def table(title: str, results: list[dict]) -> dict:
    print(title)
    print("signal  n   " + " ".join(f"{a:5.0f}-{b:2.0f}°" for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)) + "    correlation after 30, 60, 120, 300, 600 s")
    out = {}
    for name in CASES:
        found = [r[name] for r in results if name in r]
        if not found:
            continue
        rows, lags = np.nanmedian([f[0] for f in found], axis=0), np.nanmedian([f[1] for f in found], axis=0)
        out[name] = rows, lags
        print(f"{name}   {len(found):2d}   " + " ".join(f"{100 * v:8.0f}" for v in rows[:, 0]) + "    " + " ".join(f"{v:5.2f}" for v in lags) + "    [cm] all")
        print("           " + " ".join(f"{100 * v:8.0f}" for v in rows[:, 1]) + "                                          change in 30 s")
    return out


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        for title, stations in (("Stations that were used to choose the settings", CALIBRATION), ("Other stations", OTHERS)):
            reality = table(f"\nREAL, {DAY}. {title}: {', '.join(s[:4] for s in stations)}", list(pool.map(real, stations)))
            sim = table("SIMULATED", list(pool.map(simulated, stations)))
            for i, name in enumerate(("noise and multipath", "change in 30 s")):
                ratio = np.concatenate([np.log(sim[k][0][:, i] / reality[k][0][:, i]) for k in sim if k in reality])
                ratio = ratio[np.isfinite(ratio)]
                print(f"simulation / reality, {name}: median {np.exp(np.median(ratio)):.2f}, standard deviation {100 * (np.exp(ratio.std()) - 1):.0f} %")


if __name__ == "__main__":
    main()
