"""Signal strength against the elevation at two real stations: the source of the defaults of the effect ``signal-strength``.

    python validation/signal_strength.py

ZIMM and ZIM2 (Zimmerwald, Trimble NetR9), 2024-04-09, 00:00-02:00, from the test data.  A line in sin(elevation) is adjusted to the
medians of bins of ten degrees.
"""

from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.coords import azimuth_elevation
from pygnsslab.orbits.broadcast import BroadcastEphemeris

DATA = Path(__file__).parents[1] / "tests" / "data"


def main() -> None:
    orbits = BroadcastEphemeris(io.read_rinex_nav(DATA / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz"))
    for name in ("ZIMM00CHE_R_20241000000_03H_30S_MO.rnx.gz", "ZIM200CHE_R_20241000000_03H_30S_GO.rnx.gz"):
        obs = io.read_rinex_obs(DATA / name)
        g = obs.systems["G"]
        elevation = np.full(len(g), np.nan)
        for k, t in enumerate(obs.epochs):
            rows = np.flatnonzero(g.epoch_idx == k)
            xyz, _ = orbits.state([str(g.sats[i]) for i in g.sat_idx[rows]], t, -0.075)
            elevation[rows] = azimuth_elevation(np.array(obs.header.approx_position), xyz)[1]
        print(f"{name[:4]}  {obs.header.receiver_type}, {obs.header.antenna_type}")
        for code in ("S1C", "S2W", "S2X", "S5X"):
            if code not in g.codes:
                continue
            value = g.values[:, g.codes.index(code)]
            ok = np.isfinite(value) & np.isfinite(elevation)
            deg = np.degrees(elevation[ok])
            middle, median = [], []
            for a in range(0, 90, 10):
                inside = (deg >= a) & (deg < a + 10)
                if inside.sum() > 20:
                    middle.append(np.median(deg[inside]))
                    median.append(np.median(value[ok][inside]))
            x = np.sin(np.radians(middle))
            slope, level = np.polyfit(x, median, 1)
            rms = np.sqrt(np.mean((np.polyval([slope, level], x) - median) ** 2))
            print(f"  {code}: horizon {level:5.1f}, zenith {level + slope:5.1f} dB-Hz, deviation of the line {rms:.1f} dB;  medians "
                  + " ".join(f"{m:.0f}°:{v:.1f}" for m, v in zip(middle, median, strict=True)))


if __name__ == "__main__":
    main()
