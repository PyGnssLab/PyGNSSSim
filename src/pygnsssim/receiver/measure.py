"""Properties of a receiver, its antenna and its site, measured from its observations.

The same function is used for the files of a real receiver and for simulated ones, so that both can be compared, and so that a simulation can be adjusted until it
shows the same numbers (:mod:`pygnsssim.receiver.fit`).  Only the observations of a receiver at rest and broadcast ephemerides are needed.

Strength
    Middle of the reported carrier-to-noise density in bins of the elevation; differences between satellites; changes within a pass; strength at which rising satellites
    are received for the first time and setting ones for the last time, and the elevations of both.
Code
    The code minus the phases of two bands in the combination without ionosphere (or, with one band only, code minus phase) is noise plus multipath plus a constant.
Phase
    The difference of the phases of two bands contains the noise of both and the ionosphere, which is smooth: a third difference in time removes it.

Changes over the time ``t`` separate what is new at every epoch from what changes slowly.  With white noise of the variance ``n^2`` and a process with the variance
``m^2`` and the correlation time T, half of the mean squared change is ::

    D(t) = n^2 + m^2 (1 - exp(-t / T))

and one twentieth of the mean squared third difference ``x(0) - 3 x(t) + 3 x(2 t) - x(3 t)``, which has no trace of a parabola, ::

    D3(t) = n^2 + m^2 (1 - 1.5 r + 0.6 r^2 - 0.1 r^3),   r = exp(-t / T)

These numbers are collected here; :mod:`pygnsssim.receiver.fit` interprets them.

The sizes of code and phase are standard deviations without outliers: without the values beyond five times 1.4826 times the median of the absolute values.  The errors of
real receivers have longer tails than a normal distribution at low elevations; the median alone would make them too small, and with them the errors of positions.

References
----------
* Braasch (2017): code minus carrier as a measure of multipath
* Estey and Meertens (1999): multipath from the code and the phases of two bands
* Gelb (1974): Gauss-Markov process

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab import gnss
from pygnsslab.constants import C
from pygnsslab.coords import azimuth_elevation, ecef_to_geodetic
from pygnsslab.models.troposphere import zenith_delays
from pygnsslab.orbits.broadcast import BroadcastEphemeris

#: bins of the elevation [deg] and their middle; narrow ones near the horizon, where the strength changes quickly
EDGES = np.array([0.0, 1.5, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 75.0, 90.0])
MIDDLE = 0.5 * (EDGES[1:] + EDGES[:-1])
#: a bin with fewer values is empty
LEAST = 50
#: longest time over which changes are formed [s], and shortest pass that is used
LONGEST, SHORTEST = 1000.0, 1200.0


def robust(x) -> float:
    """1.4826 times the median of the absolute values: the standard deviation of normally distributed numbers around zero."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x))) if x.size >= LEAST else np.nan


def deviation(x) -> float:
    """Standard deviation around zero without the values beyond five times :func:`robust`."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size < LEAST:
        return np.nan
    return float(np.sqrt(np.mean(x[np.abs(x) <= 5.0 * robust(x)] ** 2)))


def spread(x) -> float:
    """Standard deviation around zero without the values beyond four times itself, but at least 3 dB; for strengths in coarse steps, where a median fails."""
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if x.size < LEAST:
        return np.nan
    size = np.sqrt(np.mean(x**2))
    return float(np.sqrt(np.mean(x[np.abs(x) <= max(4.0 * size, 3.0)] ** 2)))


@dataclass
class SignalMeasures:
    """One signal; the last axis of the arrays stands for the bins of the elevation (:data:`MIDDLE`)."""

    #: number of observations, middle of the strength [dB-Hz], share of the epochs in which a satellite that sends the signal is received
    number: np.ndarray
    strength: np.ndarray
    received: np.ndarray
    #: square roots of D(t) of the strength within a pass [dB], one row for every time of :attr:`Measures.lags`
    strength_change: np.ndarray
    #: differences between satellites [dB], steps in which the strength is written [dB]
    satellites: float
    resolution: float
    #: first observation of rising satellites: strength that nine of ten have [dB-Hz], median of the elevation [deg]
    begin: float
    begin_elevation: float
    #: last observation of setting ones: medians of the strength [dB-Hz] and of the elevation [deg]
    end: float
    end_elevation: float
    #: square roots of D(t) of the code [m], and its standard deviation within a pass [m]; None if there is no phase to compare it with
    code_change: np.ndarray | None = None
    code_all: np.ndarray | None = None
    #: square roots of D3(t) of the phase [m]; None for a receiver with one band
    phase_change: np.ndarray | None = None
    #: per satellite and hour above 20 degrees: interruptions, and their mean length [s]; jumps of the phase without an interruption
    gaps: float = 0.0
    gap_length: float = 0.0
    slips: float = 0.0


@dataclass
class Measures:
    """Everything that was found for a receiver."""

    #: Earth-fixed position [m], time between observations [s], first epoch, number of epochs
    xyz: np.ndarray
    interval: float
    start: np.datetime64
    epochs: int
    #: name such as "G1C" -> numbers
    signals: dict[str, SignalMeasures]
    #: times t of the changes [s]
    lags: np.ndarray
    #: rows [azimuth, elevation] [deg]: below this line hardly a satellite is ever received
    horizon: list
    #: offset of the clock [s] at the epochs, as a positioning program sees it, and how it is kept small: "none", "millisecond" or "continuous"
    clock: np.ndarray
    steering: str
    #: largest number of satellites at one epoch
    most: int

    def systems(self) -> str:
        """Letters of the constellations."""
        return "".join(dict.fromkeys(n[0] for n in self.signals))


def position_of(obs, nav) -> np.ndarray:
    """Median of a point positioning, for files without a position."""
    from pygnsslab.positioning.spp import SPPConfig, spp

    systems = "".join(s for s in "GEC" if s in obs.systems) or "".join(obs.systems)
    step = max(obs.n_epochs // 200, 1)
    few = obs.select(epochs=np.arange(0, obs.n_epochs, step)) if "epochs" in obs.select.__code__.co_varnames else obs
    result = spp(few, BroadcastEphemeris(nav), nav=nav, config=SPPConfig(systems=systems))
    return np.nanmedian(np.asarray(result.xyz), axis=0)


def _directions(orbits, sats, epochs, xyz, every: float = 300.0) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth and elevation [rad] of the satellites (epochs, satellites), NaN without an ephemeris."""
    seconds = (epochs - epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9
    nodes = np.arange(0.0, seconds[-1] + every, every)
    unit = np.full((nodes.size, len(sats), 3), np.nan)
    for k, t in enumerate(nodes):
        p, _ = orbits.state(list(sats), epochs[0] + np.timedelta64(int(round(t * 1e9)), "ns"), -0.075)
        a, e = azimuth_elevation(xyz, p)
        unit[k] = np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], axis=-1)
    k = np.clip(np.searchsorted(nodes, seconds, side="right") - 1, 0, nodes.size - 2)
    w = ((seconds - nodes[k]) / every)[:, None, None]
    v = (1.0 - w) * unit[k] + w * unit[k + 1]
    v = v / np.linalg.norm(v, axis=2, keepdims=True)
    return np.arctan2(v[..., 0], v[..., 1]) % (2.0 * np.pi), np.arcsin(np.clip(v[..., 2], -1.0, 1.0))


def _arcs(ok: np.ndarray, broken: np.ndarray, longest: int) -> np.ndarray:
    """Number of the uninterrupted stretch by epoch and satellite, -1 outside; ``broken``: a new one begins here; up to ``longest`` missing epochs are allowed."""
    out = np.full(ok.shape, -1)
    number = 0
    for j in range(ok.shape[1]):
        k = np.flatnonzero(ok[:, j])
        if not k.size:
            continue
        new = np.concatenate([[True], (np.diff(k) > longest + 1) | broken[k[1:], j]])
        out[k, j] = number + np.cumsum(new) - 1
        number = out[k[-1], j] + 1
    return out


def _since(values: np.ndarray) -> np.ndarray:
    """Change against the last observation before, also across missing epochs; NaN where there is none."""
    out = np.full(values.shape, np.nan)
    for j in range(values.shape[1]):
        k = np.flatnonzero(np.isfinite(values[:, j]))
        out[k[1:], j] = np.diff(values[k, j])
    return out


def _long(arcs: np.ndarray, least: int) -> np.ndarray:
    """The same without stretches of less than ``least`` observations."""
    size = np.bincount(arcs[arcs >= 0], minlength=1)
    out = arcs.copy()
    inside = arcs >= 0
    out[inside] = np.where(size[arcs[inside]] >= least, arcs[inside], -1)
    return out


def _centred(values: np.ndarray, arcs: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """``values`` minus the weighted mean of every stretch."""
    inside = (arcs >= 0) & np.isfinite(values)
    out = np.full(values.shape, np.nan)
    if not inside.any():
        return out
    w = np.ones(int(inside.sum())) if weight is None else weight[inside]
    a = arcs[inside]
    mean = np.bincount(a, w * values[inside]) / np.maximum(np.bincount(a, w), 1e-30)
    out[inside] = values[inside] - mean[a]
    return out


def _lags(step: float, epochs: int) -> np.ndarray:
    """Numbers of epochs over which changes are formed: 1, 2, 4, ..."""
    return np.array([k for k in 2 ** np.arange(12) if k == 1 or (k * step <= LONGEST and k < epochs)])


def changes(values: np.ndarray, arcs: np.ndarray, bins: np.ndarray, lags: np.ndarray, size=deviation, order: int = 1) -> np.ndarray:
    """Square roots of D(t) (``order`` 1) or D3(t) (``order`` 3) by time and bin."""
    out = np.full((lags.size, MIDDLE.size), np.nan)
    for i, k in enumerate(lags):
        n = order * k
        if n >= values.shape[0]:
            break
        if order == 1:
            change = (values[k:] - values[:-k]) / np.sqrt(2.0)
        else:
            change = (values[: -n] - 3.0 * values[k: k - n] + 3.0 * values[2 * k: 2 * k - n or None] - values[n:]) / np.sqrt(20.0)
        change = np.where((arcs[n:] == arcs[:-n]) & (arcs[n:] >= 0), change, np.nan)
        out[i] = _binned(change, bins[n // 2: n // 2 - n], size)
    return out


def _binned(values: np.ndarray, bins: np.ndarray, what) -> np.ndarray:
    return np.array([what(values[bins == b]) for b in range(MIDDLE.size)])


def _phase_metres(obs, system: str, signal: str, channels: dict) -> tuple[np.ndarray, np.ndarray]:
    """Phase [m] and frequency [Hz] (epochs, satellites), (satellites)."""
    sats = [str(s) for s in obs.systems[system].sats]
    f = np.array([gnss.frequency(system, signal[0], channels.get(s)) if system == "R" and s in channels
                  else np.nan if system == "R" and signal[0] in "12" else gnss.frequency(system, signal[0]) for s in sats])
    return obs.grid(system, "L" + signal) * C / f, f


def measure(obs, nav, xyz=None) -> Measures:
    """The properties of the receiver that recorded ``obs`` (observations as read by pygnsslab) with the broadcast ephemerides ``nav``."""
    if xyz is None:
        xyz = obs.header.approx_position
    if xyz is None or np.linalg.norm(xyz) < 6.0e6:
        xyz = position_of(obs, nav)
    xyz = np.asarray(xyz, dtype=float)
    orbits = BroadcastEphemeris(nav)
    index = np.round((obs.epochs - obs.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9 / (step := _interval(obs.epochs))).astype(int)
    if np.any(np.diff(index) < 1):
        raise ValueError("the epochs of the observations are not in order")
    allowed = int(round(30.0 / step)) if step < 30.0 else 1                                                  # missing epochs within a stretch
    channels = {**nav.glonass_channels(), **(getattr(obs.header, "glonass_slots", None) or {})}
    signals: dict[str, SignalMeasures] = {}
    lowest, clocks, count = [], [], np.zeros(obs.n_epochs, dtype=int)
    for system, table in obs.systems.items():
        if system not in "GRECJI":
            continue
        sats = [str(s) for s in table.sats]
        known = [orbits.has(s) for s in sats]
        azimuth, elevation = _directions(orbits, sats, obs.epochs, xyz)
        degrees = np.degrees(elevation)
        bins = np.where(np.isfinite(degrees) & (degrees >= 0.0), np.searchsorted(EDGES, np.nan_to_num(degrees), side="right") - 1, -1)
        names = [c[1:] for c in table.codes if c[0] == "C" and "S" + c[1:] in table.codes]
        phases = {n: _phase_metres(obs, system, n, channels) for n in names if "L" + n in table.codes}
        got = np.zeros(degrees.shape, dtype=bool)
        for name in names:
            code, strength = obs.grid(system, "C" + name), obs.grid(system, "S" + name)
            strength[strength <= 0.0] = np.nan
            if np.isfinite(strength).sum() < 10 * LEAST or not any(known):
                continue
            got |= np.isfinite(code)
            signals[system + name] = _signal(system, name, code, strength, phases, bins, elevation, step, allowed, known)
        count += got.sum(axis=1)
        lowest.append((np.degrees(azimuth), degrees, got, np.array(known) & got.any(axis=0)))
        if names and system in "GEC":
            clocks.append(_clock(obs, orbits, sats, xyz, names[0], elevation))
    if not signals:
        raise ValueError("no signal with code and strength was found in the observations")
    _phase_noise(signals, obs, xyz, orbits, channels, step)
    clock = np.nanmedian(np.array(clocks), axis=0) if clocks else np.zeros(obs.n_epochs)
    return Measures(xyz, step, obs.epochs[0], obs.n_epochs, signals, step * _lags(step, obs.n_epochs), _horizon(lowest), clock, _steering(clock), int(count.max()))


def _interval(epochs) -> float:
    step = np.diff(epochs).astype("timedelta64[ns]").astype(np.int64) / 1e9
    return float(np.round(np.median(step), 2)) if step.size else 1.0


def _signal(system, name, code, strength, phases, bins, elevation, step, allowed, known) -> SignalMeasures:
    """Numbers of one signal from its code and strength, with the phases of all signals of the constellation."""
    seen = np.isfinite(strength) & (bins >= 0)
    used = seen.any(axis=0) & np.array(known)
    number = np.array([np.sum(seen & (bins == b)) for b in range(MIDDLE.size)])
    possible = np.array([np.sum(bins[:, used] == b) for b in range(MIDDLE.size)])
    level = _binned(strength, bins, _middle)
    ok = np.isfinite(level)
    curve = np.interp(np.degrees(elevation), MIDDLE[ok], level[ok])
    rest = np.where(seen, strength - curve, np.nan)
    means = np.array([np.nanmean(rest[:, j]) for j in range(rest.shape[1]) if seen[:, j].sum() >= LEAST])
    values = np.unique(np.round(strength[np.isfinite(strength)], 3))
    steps = np.diff(values)
    resolution = float(np.median(steps)) if steps.size > 10 else 0.0
    least = max(int(SHORTEST / step), 20)
    arcs = _long(_arcs(seen, np.zeros_like(seen), allowed), least)
    lags = _lags(step, code.shape[0])
    out = SignalMeasures(number, level, np.divide(number, possible, out=np.full(MIDDLE.size, np.nan), where=possible >= LEAST), changes(rest, arcs, bins, lags, spread),
                         1.4826 * float(np.median(np.abs(means - np.median(means)))) if means.size >= 5 else np.nan,
                         resolution if resolution >= 0.05 else 0.0, *_ends(strength, seen, np.degrees(elevation), step))
    if name not in phases:
        return out
    own, f0 = phases[name]
    # partner: another band with the most common observations
    others = [(np.sum(np.isfinite(own) & np.isfinite(p)), n) for n, (p, _) in phases.items() if n[0] != name[0]]
    partner = max(others)[1] if others and max(others)[0] > 10 * LEAST else None
    if partner is not None:
        other, f1 = phases[partner]
        free = own - other
        # code minus the phase combination that has the same ionosphere as the code: P - L0 - 2 I0, with I0 from the two phases
        ionosphere = (other - own) / (1.0 / f0**2 - 1.0 / f1**2) / f0**2
        value = code - own - 2.0 * ionosphere
        limit = max(0.04, 6.0 * robust(np.diff(free, 2, axis=0)))
        jump = np.abs(_since(np.where(np.isfinite(value), free, np.nan))) > limit
    else:
        value = code - own
        jump = np.zeros(value.shape, dtype=bool)
    ok = np.isfinite(value) & (bins >= 0)
    jump |= np.abs(_since(value)) > max(10.0 * robust(np.diff(value, axis=0)), 5.0)
    every = _arcs(ok, jump, allowed)
    arcs = _long(every, least)
    if partner is None:                                                                                       # the ionosphere is still there: twenty minutes at most
        arcs, value = _pieces(value, arcs, max(int(1200.0 / step), 20))
    centred = _centred(value, arcs, np.sin(np.clip(elevation, 0.02, None)))
    out.code_change, out.code_all = changes(centred, arcs, bins, lags), _binned(centred, bins, deviation)
    # interruptions and slips
    high = np.degrees(elevation) > 20.0
    hours = np.sum(ok & high) * step / 3600.0
    lengths, slips = [], 0
    for j in range(ok.shape[1]):
        k = np.flatnonzero(ok[:, j])
        if k.size < 2:
            continue
        inside = high[k[1:], j] & high[k[:-1], j]
        d = np.diff(k)
        lengths += list(step * (d[inside & (d > 1) & (d * step < 3600.0)] - 1))
        slips += int(np.sum(jump[k[1:], j] & inside & (d == 1)))
    if hours > 1.0:
        out.gaps, out.gap_length, out.slips = len(lengths) / hours, float(np.mean(lengths)) if lengths else 0.0, slips / hours
    return out


def _middle(x) -> float:
    """Mean of the values within 10 dB of the median: finer than the median if the values come in coarse steps."""
    x = x[np.isfinite(x)]
    return float(np.mean(x[np.abs(x - np.median(x)) <= 10.0])) if x.size >= LEAST else np.nan


def _ends(strength, seen, degrees, step) -> tuple[float, float, float, float]:
    """Strength and elevation at the beginning of rising passes and at the end of setting ones, below 25 degrees."""
    first, last = [], []
    away = max(int(1200.0 / step), 2)
    near = max(int(300.0 / step), 1)
    for j in range(seen.shape[1]):
        k = np.flatnonzero(seen[:, j])
        if k.size < 10:
            continue
        for part in np.split(k, np.flatnonzero(np.diff(k) > away) + 1):
            if part.size * step < SHORTEST / 2.0:
                continue
            a, b = part[0], part[-1]
            if a > near and degrees[a, j] < 25.0 and degrees[min(a + near, seen.shape[0] - 1), j] > degrees[a, j]:
                first.append((strength[a, j], degrees[a, j]))
            if b < seen.shape[0] - 1 - near and degrees[b, j] < 25.0 and degrees[b - near, j] > degrees[b, j]:
                last.append((strength[b, j], degrees[b, j]))
    begin = (float(np.percentile([s for s, _ in first], 10)), float(np.median([e for _, e in first]))) if len(first) >= 5 else (np.nan, np.nan)
    end = (float(np.median([s for s, _ in last])), float(np.median([e for _, e in last]))) if len(last) >= 5 else (float(np.nanpercentile(strength, 0.5)), np.nan)
    return *begin, *end


def _pieces(value, arcs, length) -> tuple[np.ndarray, np.ndarray]:
    """Stretches cut into pieces of ``length`` epochs, each without its straight line."""
    out, new, number = np.full(value.shape, np.nan), np.full(arcs.shape, -1), 0
    for j in range(arcs.shape[1]):
        for a in np.unique(arcs[arcs[:, j] >= 0, j]):
            k = np.flatnonzero(arcs[:, j] == a)
            for part in np.array_split(k, max(k.size // length, 1)):
                x = part - part.mean()
                out[part, j] = value[part, j] - np.polyval(np.polyfit(x, value[part, j], 1), x)
                new[part, j] = number
                number += 1
    return new, out


def _phase_noise(signals, obs, xyz, orbits, channels, step) -> None:
    """Third differences in time of the differences between the phases of two bands, shared out among the signals.

    With three bands the three differences give the noise of every signal.  With two the sum is known only; it is shared out like thermal noise, whose variance is
    proportional to the square of the wavelength and to the inverse of the carrier-to-noise density."""
    for system in dict.fromkeys(n[0] for n in signals):
        names = [n[1:] for n in signals if n[0] == system and "L" + n[1:] in obs.systems[system].codes]
        pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if a[0] != b[0]]
        if not pairs:
            continue
        _, elevation = _directions(orbits, [str(s) for s in obs.systems[system].sats], obs.epochs, xyz)
        degrees = np.nan_to_num(np.degrees(elevation), nan=-1.0)
        bins = np.where(degrees >= 0.0, np.searchsorted(EDGES, degrees, side="right") - 1, -1)
        phases = {n: _phase_metres(obs, system, n, channels)[0] for n in names}
        lags = _lags(step, obs.n_epochs)
        tables = []
        for a, b in pairs:
            d = phases[a] - phases[b]
            jump = np.zeros(d.shape, dtype=bool)
            second = np.abs(np.diff(d, 2, axis=0))
            jump[2:] = second > max(0.04, 6.0 * robust(second))
            tables.append(changes(d, _arcs(np.isfinite(d) & (bins >= 0), jump, 0), bins, lags, order=3) ** 2)
        involved = [n for n in names if any(n in p for p in pairs)]
        found = np.full((len(involved), lags.size, MIDDLE.size), np.nan)
        for i, k in np.ndindex(lags.size, MIDDLE.size):
            use = [(p, r[i, k]) for p, r in zip(pairs, tables, strict=True) if np.isfinite(r[i, k])]
            if not use:
                continue
            present = [n for n in involved if any(n in p for p, _ in use)]
            thermal = np.array([gnss.wavelength(system, n[0], 0) ** 2 * 10.0 ** (-np.nan_to_num(signals[system + n].strength[k], nan=40.0) / 10.0) for n in present])
            a = np.array([[float(n in p) for n in present] for p, _ in use])
            y = np.array([v for _, v in use])
            expected = thermal * np.mean(y) / np.mean(a @ thermal)
            # variance of a pair = sum of the variances of both; weakly held at the expected ones
            weight = 0.03 * np.mean(expected) / expected
            v = np.linalg.lstsq(np.vstack([a, np.diag(weight)]), np.append(y, weight * expected), rcond=None)[0]
            for n, x, e in zip(present, v, expected, strict=True):
                found[involved.index(n), i, k] = np.sqrt(max(x, 0.1 * e))
        for n, table in zip(involved, found, strict=True):
            signals[system + n].phase_change = table


def _horizon(tables) -> list:
    """For sectors of 15 degrees the elevation above which a fifth of the satellites is received: the lowest line that the receiver looks across.  That some satellites
    are received later is a property of the receiver, not of the horizon."""
    edges = np.arange(0.0, 90.5, 1.0)
    out = []
    for middle in np.arange(0.0, 360.0, 15.0):
        there, seen = np.zeros(edges.size - 1), np.zeros(edges.size - 1)
        for azimuth, degrees, got, used in tables:
            near = (np.abs((azimuth - middle + 180.0) % 360.0 - 180.0) <= 10.0) & used[None] & (degrees > 0.0)
            there += np.histogram(degrees[near], edges)[0]
            seen += np.histogram(degrees[near & got], edges)[0]
        share = np.divide(seen, there, out=np.full(there.size, np.nan), where=there >= 20)
        good = np.flatnonzero(share > 0.2)
        out.append([float(middle), float(edges[good[0]]) if good.size else np.nan])
    known = np.array([r for r in out if np.isfinite(r[1])])
    if not known.size:
        return []
    return [[a, float(np.interp(a, known[:, 0], known[:, 1], period=360.0)) if not np.isfinite(e) else e] for a, e in out]


def _clock(obs, orbits, sats, xyz, name, elevation) -> np.ndarray:
    """Offset of the clock of the receiver [s]: median over the satellites of the code less the geometry."""
    system = sats[0][0]
    code = obs.grid(system, "C" + name)
    lat, _, height = ecef_to_geodetic(xyz)
    zenith = float(np.sum(zenith_delays(float(lat), float(height))))
    out = np.full(obs.n_epochs, np.nan)
    turn = 7.2921151467e-5
    every = max(int(round(30.0 / _interval(obs.epochs))), 1)
    nodes = np.unique(np.concatenate([np.arange(0, obs.n_epochs, every), [obs.n_epochs - 1]]))
    for k in nodes:
        ok = np.flatnonzero(np.isfinite(code[k]) & (elevation[k] > np.radians(15.0)))
        if ok.size < 3:
            continue
        p, dt = orbits.state([sats[j] for j in ok], obs.epochs[k], -code[k, ok] / C)
        angle = turn * np.linalg.norm(p - xyz, axis=1) / C
        c, s = np.cos(angle), np.sin(angle)
        p = np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]])
        out[k] = np.nanmedian(code[k, ok] - np.linalg.norm(p - xyz, axis=1) + C * dt - zenith / np.sin(elevation[k, ok])) / C
    return out


def _steering(clock) -> str:
    """How the receiver keeps its clock near the time of GPS."""
    x = clock[np.isfinite(clock)]
    if x.size < 10:
        return "none"
    if np.sum(np.abs(np.abs(np.diff(x)) - 1e-3) < 2e-4) >= 1:
        return "millisecond"
    return "continuous" if np.percentile(x, 95) - np.percentile(x, 5) < 1e-6 else "none"
