"""Error budget: how large is every effect, and what would it do to the position?

The effect on the position is found by weighted least squares at every epoch: the values of one component are taken as errors of
the pseudorange (or the phase), and the position with one clock per constellation is adjusted to them.  This is what a receiver
would get that ignores the effect and has no other errors.  The part that is common to all satellites goes into the clock.

References
----------
* Odijk (2017): positioning model, position and clock by least squares

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab.coords import enu_rotation

from ..truth import Truth

#: parts of the observation equation that are not errors
_GEOMETRY = ("range", "receiver-clock", "satellite-clock", "relativistic-clock")


@dataclass
class BudgetLine:
    """One effect: statistics of the observations [m] and of the position east, north, up [m]."""

    name: str
    mean: float
    std: float
    largest: float
    position_mean: np.ndarray
    position_std: np.ndarray

    @property
    def position_rms(self) -> np.ndarray:
        return np.sqrt(self.position_mean**2 + self.position_std**2)


def position_effect(truth: Truth, values: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Position error east, north, up [m] by epoch that errors ``values`` (n,) of the observations cause (E, 3)."""
    links = truth.links
    out = np.full((links.epochs.size, 3), np.nan)
    lat, lon, _ = links.geodetic
    letters = sorted(set(links.system))
    group = np.array([letters.index(s) for s in links.system])
    for k, rows in enumerate(links.rows_of_epoch):
        i = np.arange(rows.start, rows.stop)[usable[rows]]
        present = np.unique(group[i])
        if i.size < 3 + present.size:
            continue
        a = np.zeros((i.size, 3 + present.size))
        a[:, :3] = -links.direction[i]
        a[np.arange(i.size), 3 + np.searchsorted(present, group[i])] = 1.0
        w = np.sin(links.elevation[i])                                       # square root of the weight sin^2(E)
        x, *_ = np.linalg.lstsq(a * w[:, None], values[i] * w, rcond=None)
        out[k] = enu_rotation(float(lat[k]), float(lon[k])) @ x[:3]
    return out


def budget(truth: Truth, kind: str = "code", column: int = 0) -> list[BudgetLine]:
    """Budget of the signal number ``column`` of every constellation; ``kind`` is ``"code"`` or ``"phase"``."""
    usable = ~truth.lost[:, column]
    out = []
    for name, v in truth.table(kind).items():
        if name in _GEOMETRY:
            continue
        x = np.where(usable, v[:, column], 0.0)
        p = position_effect(truth, x, usable)
        x = x[usable]
        out.append(BudgetLine(name, float(x.mean()), float(x.std()), float(np.abs(x).max()), np.nanmean(p, axis=0), np.nanstd(p, axis=0)))
    return out


def format_budget(lines: list[BudgetLine], title: str = "") -> str:
    """The budget as a text table."""
    out = [title] if title else []
    out += [f"{'effect':20s} {'mean':>9s} {'std':>9s} {'max':>9s}   {'position mean E / N / U':>29s}   {'position std E / N / U':>29s}   [m]"]
    for b in lines:
        out.append(f"{b.name:20s} {b.mean:9.4f} {b.std:9.4f} {b.largest:9.4f}   " + " ".join(f"{v:9.4f}" for v in b.position_mean) + "   "
                   + " ".join(f"{v:9.4f}" for v in b.position_std))
    return "\n".join(out)
