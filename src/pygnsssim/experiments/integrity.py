"""Integrity: does a receiver notice a faulty satellite, and how wrong can a position be without a warning?

Errors of the pseudoranges are propagated into the position with the geometry of every epoch (weighted least squares), so that no positioning program is needed, and
many repetitions are fast.  Two monitors:

residuals
    The weighted sum of the squared residuals against its chi-square distribution.
solution separation
    The monitor of advanced RAIM.  For every fault hypothesis k (one satellite, one constellation, two satellites, ...) the position without the satellites
    concerned is compared with the one of all satellites.  Their difference has the standard deviation ``s_ss,k``; a warning is given above
    ``T_k = K s_ss,k``, where K follows from the permitted probability of false alarms, divided equally among the hypotheses.  The protection level PL is
    the solution of ::

        2 Q((PL - b0) / s0) + sum over k of p_k Q((PL - T_k - b_k) / s_k) = R (1 - p_rest / R_total)

    with the standard deviations s0 and s_k of the positions, their biases ``b = sum |S| b_nom``, the probability p_k of each hypothesis, the probability
    p_rest of those that are not looked at, and the permitted risk R of the coordinate; Q is the tail of the normal distribution, one for negative
    arguments.  It holds because without a warning the position is at most T_k away from the one that is free of the fault.

The accuracy of the ranges for the permitted risk (``ura``) is larger than the one that is expected (``ure``), as in the integrity support message.

References
----------
* Yan et al. (2026): open description of the baseline algorithm of advanced RAIM, equations (25) to (40), and its parameters, table 3
* Blanch et al. (2015): origin of this algorithm; not consulted itself
* GMV (2012): quotes the multipath and the noise of receivers on aircraft from the standards of RTCA

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from statistics import NormalDist

import numpy as np
from pygnsslab.constants import C

_NORMAL = NormalDist()


def tail(x) -> np.ndarray:
    """Q(x), probability of a normally distributed number above x."""
    from math import erfc

    x = np.asarray(x, dtype=float)
    return 0.5 * np.vectorize(erfc, otypes=[float])(x / np.sqrt(2.0))


def _quantile(p: float) -> float:
    return -_NORMAL.inv_cdf(p)


@dataclass
class Risk:
    """Permitted probabilities of the vertical and the horizontal coordinate, and prior probabilities of faults (Yan et al., 2026, table 3)."""

    vertical: float = 9.8e-8
    horizontal: float = 2e-9
    alarm_vertical: float = 3.9e-6
    alarm_horizontal: float = 9e-8
    satellite: float = 1e-5
    constellation: float = 1e-4
    #: hypotheses are left out as long as their probabilities together stay below this value
    rest: float = 9e-8
    #: largest number of independent faults at the same time
    simultaneous: int = 2


@dataclass
class Epoch:
    """Result of one epoch: errors and protection levels east, north, up [m]."""

    error: np.ndarray
    protection: np.ndarray
    #: largest ratio of a separation to its threshold; a warning is given above one
    ratio: float
    #: weighted sum of the squared residuals, and its limit
    residuals: float
    residual_limit: float
    #: standard deviations east, north, up of the position [m]
    sigma: np.ndarray
    #: satellites that were left out after a warning
    excluded: tuple = ()

    @property
    def alarm(self) -> bool:
        return bool(self.ratio > 1.0)

    @property
    def horizontal(self) -> tuple[float, float]:
        """Horizontal error and protection level [m]."""
        return float(np.hypot(*self.error[:2])), float(np.hypot(*self.protection[:2]))


def hypotheses(names: list[str], risk: Risk) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Fault hypotheses (probability, satellites that are left out), and the probability of all others."""
    n = len(names)
    systems = np.array([s[0] for s in names])
    single = [(risk.satellite, frozenset([i])) for i in range(n)]
    single += [(risk.constellation, frozenset(np.flatnonzero(systems == s).tolist())) for s in dict.fromkeys(systems)] if risk.constellation else []
    out: dict[frozenset, float] = {}
    for number in range(1, max(risk.simultaneous, 1) + 1):
        for group in combinations(single, number):
            p = float(np.prod([g[0] for g in group]))
            key = frozenset().union(*(g[1] for g in group))
            out[key] = out.get(key, 0.0) + p
    # more faults at the same time than looked at: P(N >= n) <= (sum of all p)^n / n!
    rest, more = 1.0, max(risk.simultaneous, 1) + 1
    for i in range(1, more + 1):
        rest *= sum(p for p, _ in single) / i
    order = sorted(out.items(), key=lambda x: x[1])
    while order and len(order[0][0]) != 1 and rest + order[0][1] <= risk.rest:
        rest += order.pop(0)[1]
    return [(p, np.array(sorted(k), dtype=int)) for k, p in reversed(order)], rest


@dataclass
class Monitor:
    """Monitor for one epoch: geometry and the assumed quality of the ranges.

    ``enu``: unit vectors to the satellites (n, 3); ``names`` of the satellites; ``ura``, ``ure``: standard deviations [m] of the ranges for integrity and for accuracy
    (n,), with the errors of satellites, atmosphere and receiver; ``bias``: largest nominal bias [m].
    """

    enu: np.ndarray
    names: list[str]
    ura: np.ndarray
    ure: np.ndarray
    bias: float = 0.75
    risk: Risk = field(default_factory=Risk)

    def __post_init__(self):
        n = len(self.names)
        self.ura, self.ure = np.broadcast_to(np.asarray(self.ura, dtype=float), (n,)), np.broadcast_to(np.asarray(self.ure, dtype=float), (n,))
        systems = [s[0] for s in self.names]
        self._clocks = list(dict.fromkeys(systems))
        self.design = np.column_stack([-self.enu, np.array([[float(s == c) for c in self._clocks] for s in systems])])
        self.solution = self._solve(np.ones(n, dtype=bool))
        self._modes = None

    def _solve(self, used: np.ndarray) -> np.ndarray | None:
        """Matrix (3, n) from the ranges to east, north, up without the unused satellites; None if they do not suffice."""
        columns = np.concatenate([[True] * 3, [np.any(used & (self.design[:, 3 + i] > 0)) for i in range(len(self._clocks))]])
        a = self.design[used][:, columns] / self.ura[used, None]
        if a.shape[0] < a.shape[1] or np.linalg.matrix_rank(a, tol=1e-6) < a.shape[1]:
            return None
        out = np.zeros((3, used.size))
        out[:, used] = np.linalg.pinv(a)[:3] / self.ura[used]
        return out

    @property
    def modes(self) -> list[tuple]:
        """(probability, satellites left out, solution matrix, thresholds) of all hypotheses that can be tested, and the probability of the others."""
        if self._modes is None:
            found, rest = hypotheses(self.names, self.risk)
            out = []
            alarm = np.array([self.risk.alarm_horizontal / 2, self.risk.alarm_horizontal / 2, self.risk.alarm_vertical])
            limits = np.array([_quantile(a / (2 * len(found))) for a in alarm]) if found else np.zeros(3)
            for p, gone in found:
                used = np.ones(len(self.names), dtype=bool)
                used[gone] = False
                s = self._solve(used)
                if s is None:
                    rest += p                                                             # the position cannot be computed without these satellites
                    continue
                out.append((p, gone, s, limits * np.sqrt(np.sum(((s - self.solution) * self.ure) ** 2, axis=1))))
            self._modes = out, rest
        return self._modes

    @property
    def protection(self) -> np.ndarray:
        """Protection levels east, north, up [m]; infinite where the permitted risk cannot be met."""
        modes, rest = self.modes
        budget = np.array([self.risk.horizontal / 2, self.risk.horizontal / 2, self.risk.vertical]) * (1.0 - rest / (self.risk.horizontal + self.risk.vertical))
        s0, b0 = np.sqrt(np.sum((self.solution * self.ura) ** 2, axis=1)), np.sum(np.abs(self.solution), axis=1) * self.bias
        p = np.array([m[0] for m in modes])
        sk = np.array([np.sqrt(np.sum((m[2] * self.ura) ** 2, axis=1)) for m in modes]).reshape(-1, 3)
        shift = np.array([m[3] + np.sum(np.abs(m[2]), axis=1) * self.bias for m in modes]).reshape(-1, 3)
        out = np.full(3, np.inf)
        for q in range(3):
            if budget[q] <= 0:
                continue

            def excess(level, q=q):
                fault = np.where(level > shift[:, q], tail((level - shift[:, q]) / sk[:, q]), 1.0)
                return 2.0 * (tail((level - b0[q]) / s0[q]) if level > b0[q] else 1.0) + float(np.sum(p * fault)) - budget[q]

            low, high = 0.0, 1e5
            if excess(high) > 0:
                continue
            for _ in range(60):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if excess(middle) > 0 else (low, middle)
            out[q] = high
        return out

    def test(self, error) -> Epoch:
        """Position error, monitors and protection levels for errors of the ranges [m] (n,)."""
        e = np.asarray(error, dtype=float)
        position = self.solution @ e
        ratio = 0.0
        for _, _, s, limit in self.modes[0]:
            ratio = max(ratio, float(np.max(np.abs((s - self.solution) @ e) / np.maximum(limit, 1e-9))))
        a = self.design / self.ure[:, None]
        r = e / self.ure
        rest = r - a @ np.linalg.lstsq(a, r, rcond=None)[0]
        freedom = len(e) - np.linalg.matrix_rank(a)
        return Epoch(position, self.protection, ratio, float(rest @ rest), chi_square_limit(1.0 - self.risk.alarm_vertical, freedom),
                     np.sqrt(np.sum((self.solution * self.ure) ** 2, axis=1)))

    def exclude(self, error) -> Epoch:
        """As :meth:`test`; after a warning the hypothesis with the largest separation is left out, if the rest passes the test."""
        first = self.test(error)
        if not first.alarm:
            return first
        e = np.asarray(error, dtype=float)
        order = sorted(self.modes[0], key=lambda m: -np.max(np.abs((m[2] - self.solution) @ e) / np.maximum(m[3], 1e-9)))
        for _, gone, _, _ in order[:5]:
            keep = np.setdiff1d(np.arange(len(self.names)), gone)
            try:
                other = Monitor(self.enu[keep], [self.names[i] for i in keep], self.ura[keep], self.ure[keep], self.bias, self.risk)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if other.solution is None:
                continue
            result = other.test(e[keep])
            if not result.alarm:
                result.excluded = tuple(self.names[i] for i in gone)
                return result
        return first


def chi_square_limit(probability: float, freedom: int) -> float:
    """Quantile of the chi-square distribution (series and continued fraction of the incomplete gamma function, and bisection)."""
    if freedom < 1:
        return np.inf
    low, high = 0.0, 1000.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if _upper_gamma(0.5 * freedom, 0.5 * middle) > 1.0 - probability else (low, middle)
    return high


def _upper_gamma(a: float, x: float) -> float:
    """Regularised upper incomplete gamma function."""
    from math import exp, lgamma, log

    if x <= 0:
        return 1.0
    front = exp(-x + a * log(x) - lgamma(a))
    if x < a + 1.0:
        term = total = 1.0 / a
        n = a
        while abs(term) > 1e-16 * abs(total):
            n += 1.0
            term *= x / n
            total += term
        return 1.0 - front * total
    b, c = x + 1.0 - a, 1e300
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = 1.0 / (an * d + b)
        c = b + an / c
        step = d * c
        h *= step
        if abs(step - 1.0) < 1e-15:
            break
    return front * h


def airborne_noise(elevation, f1: float = 1575.42e6, f2: float = 1176.45e6) -> np.ndarray:
    """Standard deviation [m] of multipath and noise of a smoothed ionosphere-free pseudorange on an aircraft; ``elevation`` [rad]."""
    e = np.degrees(np.asarray(elevation, dtype=float))
    multipath, noise = 0.13 + 0.53 * np.exp(-e / 10.0), 0.15 + 0.43 * np.exp(-e / 6.9)
    return np.sqrt((f1**4 + f2**4) / (f1**2 - f2**2) ** 2) * np.hypot(multipath, noise)


def troposphere_residual(elevation) -> np.ndarray:
    """Standard deviation [m] of what a model of the troposphere leaves over: Yan et al. (2026), equation (65), after the standard of RTCA."""
    return 0.12 * 1.001 / np.sqrt(0.002001 + np.sin(np.asarray(elevation, dtype=float)) ** 2)


# ---- from a simulation ---------------------------------------------------------------------------
def range_errors(data, orbits=None, signals: dict | None = None, corrected: tuple = ("troposphere",)) -> np.ndarray:
    """Errors [m] (n,) that remain in the ionosphere-free pseudoranges after the corrections of the user, up to the clock of the receiver.

    ``orbits``: orbits and clocks that the user has, for example ``BroadcastEphemeris(sim.products.nav)``; default: those of the simulation.  ``signals``:
    system -> two signals; default: the first two.  With broadcast ephemerides they must be those to which the clocks refer, because group delays are not
    corrected: 1W and 2W for GPS, 1C and 7Q (or 5Q with F/NAV) for Galileo.  ``corrected``: components of the truth that the user corrects completely.
    """
    truth, k = data.truth, data.truth.links
    code = truth.total("code") - truth.code["receiver-clock"].reshape(len(k), -1)
    for name in corrected:
        if name in truth.code:
            code = code - np.broadcast_to(truth.code[name].reshape(len(k), -1), k.shape)
    out = np.full(len(k), np.nan)
    for letter, names in k.signals.items():
        pair = [names.index(s) for s in (signals or {}).get(letter, names[:2])]
        if len(pair) < 2:
            raise ValueError(f"integrity: two signals are needed for the constellation {letter}")
        rows = np.flatnonzero(k.system == letter)
        f1, f2 = (k.frequency[rows, i] ** 2 for i in pair)
        out[rows] = (f1 * code[rows, pair[0]] - f2 * code[rows, pair[1]]) / (f1 - f2)
        out[rows[truth.lost[rows][:, pair].any(axis=1)]] = np.nan
    if orbits is None:
        user = k.distance - C * (k.sat_clock + k.sat_clock_relativistic)
    else:
        user = np.full(len(k), np.nan)
        for e, rows in enumerate(k.rows_of_epoch):
            sats = [k.satellites[j] for j in k.sat_index[rows]]
            if not sats:
                continue
            sent = float(k.time_offset[e]) - k.distance[rows] / C
            place, clock = orbits.state(sats, k.epochs[e], sent)[:2]                                    # with the relativistic term
            # the Earth turns while the signal is on its way
            angle = 7.2921151467e-5 * k.distance[rows] / C
            turned = np.column_stack([place[:, 0] + angle * place[:, 1], place[:, 1] - angle * place[:, 0], place[:, 2]])
            user[rows] = np.linalg.norm(turned - k.receiver_xyz[e], axis=1) - C * clock
    return out - user


@dataclass
class IntegrityResult:
    """Results of all epochs."""

    epochs: list[Epoch]
    #: whether a satellite in use was faulty
    faulty: np.ndarray

    def table(self) -> dict[str, np.ndarray]:
        """Columns: vertical and horizontal errors and protection levels [m], warnings, faults."""
        e = self.epochs
        return {"vertical_error": np.array([abs(x.error[2]) for x in e]), "vertical_level": np.array([x.protection[2] for x in e]),
                "horizontal_error": np.array([x.horizontal[0] for x in e]), "horizontal_level": np.array([x.horizontal[1] for x in e]),
                "alarm": np.array([x.alarm for x in e]), "residual_alarm": np.array([x.residuals > x.residual_limit for x in e]), "faulty": self.faulty}

    def summary(self, vertical_limit: float = 35.0, horizontal_limit: float = 40.0) -> str:
        t = self.table()
        ok = ~t["alarm"]
        ready = ok & (t["vertical_level"] <= vertical_limit) & (t["horizontal_level"] <= horizontal_limit)
        wrong = ok & ((t["vertical_error"] > t["vertical_level"]) | (t["horizontal_error"] > t["horizontal_level"]))
        n = max(len(ok), 1)
        return (f"epochs {len(ok)}, with a faulty satellite {int(t['faulty'].sum())}\n"
                f"available (levels below {vertical_limit:g} m vertically, {horizontal_limit:g} m horizontally, no warning): {100 * ready.sum() / n:.1f} %\n"
                f"warnings: {int((t['alarm'] & t['faulty']).sum())} with a fault, {int((t['alarm'] & ~t['faulty']).sum())} without\n"
                f"error above the protection level without a warning: {int(wrong.sum())}")


def monitor(data, orbits=None, ura: float = 1.0, ure: float = 2.0 / 3.0, bias: float = 0.75, risk: Risk | None = None, signals: dict | None = None, noise=airborne_noise,
            mask: float = 5.0, exclusion: bool = False, step: int = 1) -> IntegrityResult:
    """Apply the monitor to the epochs of a simulated receiver.

    ``ura``, ``ure`` [m]: standard deviations of the errors of satellites, for integrity and accuracy; ``noise``: function of the elevation [rad] for the receiver;
    ``mask`` [deg]; ``step``: every so many epochs.
    """
    k, risk = data.truth.links, risk or Risk()
    errors = range_errors(data, orbits, signals)
    fault = np.asarray(k.notes.get("fault", np.zeros(len(k), dtype=bool)))
    out, faulty = [], []
    for rows in k.rows_of_epoch[::step]:
        rows = np.arange(rows.start, rows.stop)
        rows = rows[np.isfinite(errors[rows]) & (k.elevation[rows] >= np.radians(mask))]
        names = [str(s) for s in k.names[rows]]
        if len(names) < 3 + len({s[0] for s in names}):
            continue
        e = k.elevation[rows]
        own = noise(e) ** 2 + troposphere_residual(e) ** 2
        try:
            m = Monitor(k.enu[rows], names, np.sqrt(ura**2 + own), np.sqrt(ure**2 + own), bias, risk)
        except np.linalg.LinAlgError:
            continue
        if m.solution is None:
            continue
        out.append(m.exclude(errors[rows]) if exclusion else m.test(errors[rows]))
        faulty.append(bool(fault[rows].any()))
    return IntegrityResult(out, np.array(faulty, dtype=bool))
