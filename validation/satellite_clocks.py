"""Stability of the real satellite clocks: the source of the noise levels in ``space/clocks.py``.

    python validation/satellite_clocks.py        # downloads the clocks of CODE of one day (MGEX solution, 30 s)

For every satellite the Allan deviation is computed at eight averaging times; the median of each type of satellite is printed with the two-state
model (white noise and random walk of the frequency) that fits it best in the logarithm.  The clocks of the product contain the noise of
the solution, some picoseconds, which dominates at the shortest times.
"""

import numpy as np
from pygnsslab import io
from pygnsslab.download import Downloader

DAY = "2026-10-13"
TIMES = (30, 60, 120, 300, 900, 1800, 3600, 10800)


def allan(x: np.ndarray, m: int, step: float) -> float:
    d = x[2 * m:] - 2.0 * x[m:-m] + x[:-2 * m]
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d**2) / 2.0) / (m * step)) if d.size > 100 else np.nan


def fit(tau: np.ndarray, sigma: np.ndarray) -> tuple[float, float, float]:
    """h0, h-2 and the largest ratio between model and data."""
    best = None
    for a in np.geomspace(1e-26, 1e-20, 241):
        for b in np.concatenate([[0.0], np.geomspace(1e-36, 1e-28, 161)]):
            model = np.sqrt(a / (2 * tau) + 2 * np.pi**2 * b * tau / 3)
            r = np.log(model / sigma)
            cost = np.sum(r**2)
            if best is None or cost < best[0]:
                best = cost, a, b, np.exp(np.abs(r).max())
    return best[1:]


def main() -> None:
    loader = Downloader()
    clocks = io.read_rinex_clk(loader.clk(DAY, campaign="MGX"))
    antennas = io.read_antex(loader.antex(DAY))
    step = clocks.interval
    groups: dict[str, list] = {}
    for i, sat in enumerate(clocks.sats):
        a = antennas.satellite(str(sat), clocks.epochs[0])
        if a is not None:
            groups.setdefault(f"{sat[0]} {a.type.strip()}", []).append([allan(clocks.bias[:, i], round(t / step), step) for t in TIMES])
    tau = np.array(TIMES, dtype=float)
    print(f"CODE MGEX clocks of {DAY}, {step:.0f} s; median Allan deviation of every type of satellite")
    print(f"{'type':24s} {'n':>3s} " + " ".join(f"{t:>7d}s" for t in TIMES) + "      h0        h-2     largest ratio")
    for name, values in sorted(groups.items()):
        sigma = np.nanmedian(np.array(values), axis=0)
        if np.isfinite(sigma).all():
            h0, h2, ratio = fit(tau, sigma)
            print(f"{name:24s} {len(values):3d} " + " ".join(f"{s:8.1e}" for s in sigma) + f"  {h0:8.1e}  {h2:8.1e}  {ratio:5.2f}")


if __name__ == "__main__":
    main()
