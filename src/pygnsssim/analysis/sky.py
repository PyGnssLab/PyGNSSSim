"""Which satellites are visible, and how good is their geometry?

The dilution of precision (DOP) is the ratio between the standard deviation of a result and that of the pseudoranges, for equally accurate
observations: the square roots of the diagonal of (A^T A)^-1, with the unit vectors to the satellites and the clock in the design matrix A.

References
----------
* Odijk (2017): positioning model, dilution of precision

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..links import Links


@dataclass
class Sky:
    """Visibility by epoch (E,)."""

    epochs: np.ndarray
    #: number of satellites by constellation and in total
    satellites: dict[str, np.ndarray]
    total: np.ndarray
    gdop: np.ndarray
    pdop: np.ndarray
    hdop: np.ndarray
    vdop: np.ndarray
    tdop: np.ndarray

    def best_time(self, minutes: float) -> tuple[np.datetime64, np.datetime64, float]:
        """The session of the given length with the smallest mean PDOP: begin, end, mean PDOP."""
        step = float(np.median(np.diff(self.epochs)).astype("timedelta64[ns]").astype(np.int64)) / 60e9
        n = max(1, round(minutes / step) + 1)
        if n > self.epochs.size:
            raise ValueError("the session is longer than the scenario")
        total = np.convolve(np.where(np.isfinite(self.pdop), self.pdop, 1e6), np.ones(n), "valid") / n
        k = int(np.argmin(total))
        return self.epochs[k], self.epochs[k + n - 1], float(total[k])


def sky(links: Links, clocks: str = "one") -> Sky:
    """Numbers of satellites and DOP values.

    ``clocks``: ``"one"`` receiver clock for all constellations, or one for ``"each"`` of them.
    """
    e, n = links.epochs.size, np.zeros(links.epochs.size, dtype=int)
    letters = sorted(set(links.system))
    count = {s: np.zeros(e, dtype=int) for s in letters}
    dop = np.full((e, 5), np.nan)
    for k, rows in enumerate(links.rows_of_epoch):
        system = links.system[rows]
        n[k] = system.size
        for s in letters:
            count[s][k] = np.sum(system == s)
        present = sorted(set(system)) if clocks == "each" else ["*"]
        if n[k] < 3 + len(present):
            continue
        clock = np.array([[1.0 if p in ("*", s) else 0.0 for p in present] for s in system])
        a = np.column_stack([-links.enu[rows], clock])
        normal = a.T @ a
        if np.linalg.cond(normal) > 1e12:
            continue
        q = np.diag(np.linalg.inv(normal))
        dop[k] = np.sqrt([q[:4].sum(), q[:3].sum(), q[:2].sum(), q[2], q[3]])
    return Sky(links.epochs, count, n, *dop.T)


def format_sky(result: Sky, lines: int = 24) -> str:
    """A table with about ``lines`` epochs."""
    step = max(1, result.epochs.size // lines)
    letters = list(result.satellites)
    out = ["time (GPS)            " + " ".join(f"{s:>3s}" for s in letters) + "  all   GDOP   PDOP   HDOP   VDOP"]
    for k in range(0, result.epochs.size, step):
        out.append(f"{np.datetime_as_string(result.epochs[k], unit='s')}   " + " ".join(f"{result.satellites[s][k]:3d}" for s in letters)
                   + f"  {result.total[k]:3d} {result.gdop[k]:6.2f} {result.pdop[k]:6.2f} {result.hdop[k]:6.2f} {result.vdop[k]:6.2f}")
    return "\n".join(out)
