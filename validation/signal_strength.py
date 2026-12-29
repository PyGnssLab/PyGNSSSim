"""Signal strength of all signals at ten real stations: the source of the numbers in ``signals/catalog.py``.

    python validation/signal_strength.py            # downloads one day of ten stations (BKG)

For every signal the medians in bins of the elevation are computed at every station; the curve a + b sin(E) + c sin(E)^2 is fitted to the median of
the stations.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from station_data import DAY, STATIONS, load

EDGES = np.radians([5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90])
MIDDLE = np.degrees(0.5 * (EDGES[1:] + EDGES[:-1]))


def one(station: str):
    obs, elevation = load(station)
    out = {}
    for s in "GREC":
        if s not in obs.systems:
            continue
        o = obs.systems[s]
        for code in o.codes:
            if code[0] != "S":
                continue
            v = o.values[:, o.codes.index(code)]
            ok = np.isfinite(v) & (v > 10)
            line = []
            for a, b in zip(EDGES[:-1], EDGES[1:], strict=True):
                m = ok & (elevation[s] >= a) & (elevation[s] < b)
                line.append(np.median(v[m]) if m.sum() > 60 else np.nan)
            out[s + code[1:]] = line
    return station, obs.header.receiver_type.strip(), obs.header.antenna_type.strip(), out


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(one, STATIONS))
    print(f"Median C/N0 [dB-Hz] in bins of the elevation, {DAY}")
    for station, receiver, antenna, _ in results:
        print(f"  {station}  {receiver:20s} {antenna}")
    print("signal  n  " + " ".join(f"{m:5.0f}°" for m in MIDDLE) + "    spread      5°   zenith    a      b      c   (a + b sin E + c sin^2 E)")
    names = sorted({k for r in results for k in r[3]})
    x = np.sin(np.radians(MIDDLE))
    for name in names:
        table = np.array([r[3][name] for r in results if name in r[3]])
        if len(table) < 2:
            continue
        m = np.nanmedian(table, axis=0)
        ok = np.isfinite(m)
        if ok.sum() < 7:
            continue
        c, b, a = np.polyfit(x[ok], m[ok], 2)
        low = np.sin(np.radians(5))
        spread = np.nanmedian(np.nanstd(table - np.nanmean(table, axis=0), axis=0))
        ends = a + b * low + c * low**2, a + b + c
        print(f"{name:5s} {len(table):3d}  " + " ".join(f"{v:6.1f}" for v in m) + f"   {spread:5.1f}   {ends[0]:6.1f} {ends[1]:6.1f}  {a:6.1f} {b:6.1f} {c:6.1f}")


if __name__ == "__main__":
    main()
