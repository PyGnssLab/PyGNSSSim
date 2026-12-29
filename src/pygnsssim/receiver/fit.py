"""Adjusting a simulated receiver to a real one.

From the observations of a receiver at rest its properties are measured (:mod:`pygnsssim.receiver.measure`) and turned into the settings of the effects
``signal-strength``, ``tracking-noise``, ``multipath-random``, ``cycle-slips``, ``data-gaps`` and of the clock: a *profile*.  Then the same day is simulated with this
profile, the simulated observations are measured in the same way, and the settings are corrected by the difference of what was found in the real and in the simulated
data.  What the measurement distorts (the mean of a pass that is subtracted, the ionosphere, the interval of the observations) is the same on both sides and cancels.
This is the idea of indirect inference (Gouriéroux et al., 1993).

Code and strength
    Half of the mean squared change over the time t is described by white noise, whose size depends on the strength S, and by a slow process, whose size depends on
    the elevation E::

        D(t) = n^2 10^(-b (S - 45) / 10) + m(E)^2 (1 - exp(-t / T))

    n, b, T and the table m(E) follow from the smallest sum of squared relative errors.  The first part goes to the tracking noise, the second one to the multipath.
    With one receiver these names are a convention: white is what is new at every epoch of *this* file.  A receiver that smooths its code has noise that lasts for
    several seconds; at an interval of one second it belongs to the slow part, at 30 seconds to the white one.  A profile is therefore meant for simulations with about
    the same interval as the file.  At 30 seconds the two parts are hard to tell apart, because reflections change within a minute as well; their sum is reliable.  If the
    noise is known from a zero baseline (two receivers at one antenna), it can be given, and only the rest is adjusted.
Phase
    The same with third differences.  The two signals of a receiver with two bands cannot be told apart; their sum is shared out like thermal noise.

References
----------
* Gouriéroux et al. (1993): indirect inference
* Zucca and Tavella (2005): the clock model whose Allan variance is adjusted

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..signals.catalog import of_signal
from .measure import EDGES, MIDDLE, Measures, measure
from .profiles import Profile, write_toml
from .profiles import profile as find

#: what the simulation of a comparison leaves out: it cancels in the measured numbers
WITHOUT = ("troposphere", "turbulence", "solid-earth-tide", "pole-tide", "shapiro", "phase-windup")
#: longest time over which third differences of the phase are used [s]: later the ionosphere is larger than the noise
PHASE_SPAN = 60.0
#: change of the time of the search for one degree of elevation at which satellites are found [s], roughly; only a step size on the way to the best settings
PER_DEGREE = 400.0
#: upper limit of the time of the search [s]
LONGEST_SEARCH = 2400.0


@dataclass
class Parts:
    """White and slow part of an error: ``white`` at 45 dB-Hz, its ``slope`` with the strength, ``slow`` by elevation, correlation ``time`` [s] of the slow part."""

    white: float
    slope: float
    slow: np.ndarray
    time: float


def explain(table: np.ndarray, lags: np.ndarray, strength: np.ndarray, order: int = 1, time: float | None = None, slope: float | None = None,
            white: float | None = None) -> Parts | None:
    """White and slow part from the square roots of D(t) (``order`` 1) or D3(t) (``order`` 3) by time and bin; ``time``, ``slope`` and ``white`` can be given."""
    use = np.isfinite(table).sum(axis=0) >= min(2, lags.size)
    use &= np.isfinite(strength) & (np.nan_to_num(np.nanmin(np.where(np.isfinite(table), table, np.inf), axis=0), posinf=0.0) > 0)
    if not use.any():
        return None
    d, s = table[:, use] ** 2, strength[use]
    weight = np.where(np.isfinite(d), 1.0 / np.where(np.isfinite(d), d, 1.0), 0.0)
    d = np.nan_to_num(d)
    top = float(np.max(np.where(weight > 0, d, 0.0)))
    best = (np.inf, 0.0, 0.0, np.zeros(s.size), 1.0)

    def search(whites, slopes, times) -> None:
        nonlocal best
        for b in slopes:
            shape = 10.0 ** (-b * (s - 45.0) / 10.0)
            for t in times:
                r = np.exp(-lags / t)
                g = (1.0 - r if order == 1 else 1.0 - 1.5 * r + 0.6 * r**2 - 0.1 * r**3)[:, None]
                scale = np.maximum(np.sum((weight * g) ** 2, axis=0), 1e-30)
                left = d[None] - whites[:, None, None] * shape[None, None]
                parts = np.maximum(np.sum(weight**2 * g * left, axis=1) / scale, 0.0)                      # best table for every size of the white part
                cost = np.sum((weight * (left - g * parts[:, None])) ** 2, axis=(1, 2))
                i = int(np.argmin(cost))
                if cost[i] < best[0] * (1.0 - 1e-6):
                    best = float(cost[i]), float(whites[i]), float(b), parts[i], float(t)

    known = None if white is None else np.array([white**2])
    search(np.concatenate([[0.0], np.geomspace(1e-5 * top, 2.0 * top, 60)]) if known is None else known, np.arange(0.0, 2.01, 0.2) if slope is None else (float(slope),),
           np.geomspace(max(lags[0], 2.0), 500.0, 20) if time is None else (float(time),))
    for step in (1.0, 0.25):                                                                               # finer around the best values
        _, size, b, _, t = best
        slopes = np.clip(b + 0.2 * step * np.linspace(-1.0, 1.0, 5), 0.0, 2.0) if slope is None else (float(slope),)
        search(size * np.exp(0.25 * step * np.linspace(-1.0, 1.0, 21)) if known is None else known, slopes,
               t * np.exp(0.3 * step * np.linspace(-1.0, 1.0, 5)) if time is None else (float(time),))
    out = np.full(MIDDLE.size, np.nan)
    out[use] = np.sqrt(best[3])
    return Parts(float(np.sqrt(best[1])), best[2], out, best[4])


def _filled(values: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Empty bins get the value of the nearest ones."""
    ok = np.isfinite(values)
    return np.interp(MIDDLE, MIDDLE[ok], values[ok]) if ok.any() else np.zeros(MIDDLE.size)


@dataclass
class SignalFit:
    """Settings of one signal."""

    strength: np.ndarray
    #: slow changes of the strength [dB] by elevation, their time [s], white error of the reported strength [dB]
    slow: np.ndarray
    slow_time: float
    noise: float
    #: strengths below which the signal is lost, and which a rising satellite needs [dB-Hz], and the time of a round of the search [s]
    threshold: float
    acquisition: float
    search: float
    code: Parts | None = None
    phase: Parts | None = None


@dataclass
class Fit:
    """A receiver as it was found, and the comparison of the real with the simulated observations."""

    real: Measures
    signals: dict[str, SignalFit]
    clock: dict
    #: measures of the simulation with the final settings; None before the first one
    simulated: Measures | None = None
    title: str = ""
    #: further settings of [space] for the simulations, such as local antenna files
    space: dict = field(default_factory=dict)
    #: options of the effect ``tracking-noise`` that are known and not adjusted
    noise: dict = field(default_factory=dict)

    # ---- settings ------------------------------------------------------
    @property
    def profile(self) -> Profile:
        """The settings of the effects."""
        m = self.real
        strength, noise, wave = {}, {}, {}
        elevation = [float(v) for v in MIDDLE]
        for name, s in self.signals.items():
            strength[name] = {"elevation": elevation, "strength": _list(s.strength, 2), "slow": _list(s.slow, 3)}
            strength[name].update({"time": round(s.slow_time, 1), "noise": round(s.noise, 3)})
            noise[name] = {"threshold": round(s.threshold, 1), "acquisition": round(s.acquisition, 1), "search": round(s.search, 1)}
            if s.code is not None:
                noise[name].update({"code": _digits(s.code.white), "code_slope": round(s.code.slope, 3)})
                wave[name] = {"elevation": elevation, "code": _list(s.code.slow, 4), "time": round(s.code.time, 1)}
            if s.phase is not None:
                noise[name].update({"phase": _digits(s.phase.white), "phase_slope": round(s.phase.slope, 3)})
                wave.setdefault(name, {"elevation": elevation, "time": round(s.phase.time, 1)})["phase"] = _list(s.phase.slow, 6)
        found = [m.signals[n] for n in self.signals]
        between = np.nanmedian([s.satellites for s in found]) if any(np.isfinite(s.satellites) for s in found) else 0.0
        resolution = round(max(s.resolution for s in found), 3)
        effects = {
            "signal-strength": {"model": "geodetic", "satellite_sigma": round(float(between), 2), "resolution": resolution, "signals": strength},
            "tracking-noise": {**{k: v for k, v in self.noise.items() if k != "signals"}, "signals": noise},
            "multipath-random": {"signals": wave},
        }
        slips = float(np.mean([s.slips for s in found]))
        if slips > 0.005:
            effects["cycle-slips"] = {"rate": round(slips, 3), "flagged": 0.0}
        gaps = [s for s in found if s.gaps > 0]
        if gaps and np.mean([s.gaps for s in found]) > 0.005:
            effects["data-gaps"] = {"rate": round(float(np.mean([s.gaps for s in found])), 3), "length": round(float(np.mean([s.gap_length for s in gaps])), 1)}
        signals: dict[str, list] = {}
        for name in self.signals:
            signals.setdefault(name[0], []).append(name[1:])
        return Profile(clock=self.clock, effects=effects, signals=signals)

    def scenario(self, profile, nav="auto", name: str = "again", seed: int = 1, duration: float | None = None, antenna: str = "") -> dict:
        """The same receiver at the same place on the same day; ``profile``: a :class:`Profile` or the name of its file."""
        m = self.real
        receiver = {"name": "FIT", "xyz": [round(float(v), 3) for v in m.xyz], "elevation_mask": 0.0, "profile": profile}
        if m.horizon:
            receiver["effects"] = {"horizon": {"profile": m.horizon}}
        if antenna:
            receiver["antenna"] = antenna
        length = (m.epochs - 1) * m.interval
        head = {"name": name, "start": str(m.start), "duration": float(min(length, duration or length)), "interval": m.interval, "seed": seed, "level": "realistic"}
        return {"scenario": head,
                "space": {"systems": m.systems(), "orbits": "broadcast", "nav": nav, **self.space}, "receiver": [receiver]}

    # ---- report --------------------------------------------------------
    def __str__(self) -> str:
        lines = [self.title] if self.title else []
        m, s = self.real, self.simulated
        lines.append(f"{m.epochs} epochs, every {m.interval:g} s; clock: {m.steering}; at most {m.most} satellites")
        head = "elevation [deg]         " + " ".join(f"{a:3.3g}-{b:<3.3g}"[-6:].rjust(6) for a, b in zip(EDGES[:-1], EDGES[1:], strict=True))
        short = int(np.argmin(np.abs(m.lags - m.interval)))
        far = int(np.argmin(np.abs(m.lags - 300.0)))
        rows = (("strength [dB-Hz]", lambda x: x.strength, 1.0, 1), ("received [%]", lambda x: x.received, 100.0, 0),
                (f"strength, change in {m.lags[short]:.0f} s [dB]", lambda x: x.strength_change[short], 1.0, 2),
                (f"strength, change in {m.lags[far]:.0f} s [dB]", lambda x: x.strength_change[far], 1.0, 2),
                (f"code, change in {m.lags[short]:.0f} s [cm]", lambda x: None if x.code_change is None else x.code_change[short], 100.0, 1),
                (f"code, change in {m.lags[far]:.0f} s [cm]", lambda x: None if x.code_change is None else x.code_change[far], 100.0, 1),
                (f"phase, change in {m.lags[short]:.0f} s [mm]", lambda x: None if x.phase_change is None else x.phase_change[short], 1000.0, 2))
        for name in self.signals:
            r = m.signals[name]
            q = s.signals.get(name) if s is not None else None
            lines += ["", f"{name}: strength in steps of {r.resolution:g} dB, {r.satellites:.1f} dB between satellites; "
                          f"above 20 degrees {r.slips:.2f} slips and {r.gaps:.2f} gaps per hour"]
            for source, x in (("real", r), ("simulated", q)):
                if x is not None:
                    lines.append(f"  {source}: rising satellites are received from {x.begin_elevation:.1f} degrees on (median) and with at least {x.begin:.1f} dB-Hz, "
                                 f"setting ones down to {x.end_elevation:.1f} degrees and {x.end:.1f} dB-Hz")
            lines.append(head)
            for label, get, scale, digits in rows:
                for x, source in ((r, "real"), (q, "simulated")):
                    v = get(x) if x is not None else None
                    if v is not None:
                        lines.append(f"{label if source == 'real' else '':34s}"[:34] + f"{source:>10s} " + " ".join(f"{scale * y:6.{digits}f}" for y in v))
        if s is not None:
            lines += ["", self.summary()]
        return "\n".join(lines)

    def ratios(self) -> dict[str, np.ndarray]:
        """Simulated divided by real numbers (strength: difference [dB]; time with a signal: difference [%]) of all signals, bins, and the times up to 300 s."""
        out: dict[str, list] = {"strength": [], "received": [], "strength, changes": [], "code, changes": [], "phase, changes": []}
        if self.simulated is None:
            return {}
        m = self.real
        for name in self.signals:
            r, s = m.signals[name], self.simulated.signals.get(name)
            if s is None:
                continue
            many = (r.number > 200) & (s.number > 200)
            near = m.lags[: s.strength_change.shape[0]] <= 300.0
            out["strength"].append((s.strength - r.strength)[many & (r.received > 0.95)])
            out["received"].append(100.0 * (s.received - r.received)[np.isfinite(r.received) & np.isfinite(s.received)])
            out["strength, changes"].append((s.strength_change / r.strength_change)[near][:, many].ravel())
            if r.code_change is not None and s.code_change is not None:
                out["code, changes"].append((s.code_change / r.code_change)[near][:, many].ravel())
            if r.phase_change is not None and s.phase_change is not None:
                out["phase, changes"].append((s.phase_change / r.phase_change)[m.lags <= PHASE_SPAN][:, many].ravel())
        return {k: np.concatenate(v)[np.isfinite(np.concatenate(v))] for k, v in out.items() if v}

    def summary(self) -> str:
        """The comparison in a few lines."""
        lines = ["simulated against real observations, all signals and elevations"]
        for name, v in self.ratios().items():
            if not v.size:
                continue
            if name == "strength":
                lines.append(f"  {name:20s} difference {np.median(v):+.2f} dB, standard deviation {np.std(v):.2f} dB")
            elif name == "received":
                lines.append(f"  {name:20s} difference {np.mean(v):+.1f} % of the time, standard deviation {np.std(v):.1f} %")
            else:
                x = np.log(np.maximum(v, 1e-3))
                lines.append(f"  {name:20s} ratio {np.exp(np.median(x)):.2f}, standard deviation {100 * (np.exp(np.std(x)) - 1):.0f} %")
        return "\n".join(lines)

    def write(self, folder, nav="auto") -> list[Path]:
        """``profile.toml`` for scenarios, ``again.toml``, which simulates the same day, and ``report.txt``."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        notes = [f"fitted with pygnsssim to: {self.title}", 'use: level = "realistic", and profile = "profile.toml" for a receiver',
                 f"interval of the observations: {self.real.interval:g} s"]
        out = [self.profile.write(folder / "profile.toml", notes)]
        out.append(write_toml(folder / "again.toml", self.scenario("profile.toml", nav), ["the receiver and the day of the observations again"]))
        path = folder / "report.txt"
        path.write_text(str(self) + "\n", encoding="utf-8")
        return [*out, path]


def _list(values, digits: int) -> list:
    return [round(float(v), digits) for v in values]


def _digits(value: float) -> float:
    return float(f"{value:.3g}")


def first(m: Measures, noise: dict | None = None) -> Fit:
    """Settings straight from the measured numbers; ``noise``: options of ``tracking-noise`` that are known."""
    noise = noise or {}
    out = {}
    for name, s in m.signals.items():
        parts = explain(s.strength_change, m.lags, s.strength, slope=0.0)
        if parts is None or not np.isfinite(s.strength).any():
            continue
        begin = s.begin if np.isfinite(s.begin) else s.end
        late = max(float(np.nan_to_num(s.begin_elevation - s.end_elevation)), 0.0)
        fit = SignalFit(_filled(s.strength), _filled(parts.slow), parts.time, parts.white, s.end, max(begin, s.end), late * PER_DEGREE)
        if s.code_change is not None:
            known = of_signal(noise.get("signals", {}), name)
            fit.code = explain(s.code_change, m.lags, s.strength, white=known.get("code"), slope=known.get("code_slope", 1.0) if "code" in known else None)
            if fit.code is not None:
                fit.code.slow = _filled(fit.code.slow)
        if s.phase_change is not None:
            near = m.lags <= max(PHASE_SPAN, m.interval)
            fit.phase = explain(s.phase_change[near], m.lags[near], s.strength, 3, time=fit.code.time if fit.code is not None else None)
            if fit.phase is not None:
                fit.phase.slow = _filled(fit.phase.slow)
        out[name] = fit
    return Fit(m, out, clock_settings(m), noise=noise)


def improve(fit: Fit, seen: Measures) -> None:
    """Correct the settings by what the same measurement finds in the simulation."""
    m = fit.real
    many = {n: (m.signals[n].number > 200) & (seen.signals[n].number > 200) for n in fit.signals if n in seen.signals}
    for name, ok in many.items():
        s, r, q = fit.signals[name], m.signals[name], seen.signals[name]
        s.strength = s.strength + np.where(ok, np.nan_to_num(r.strength - q.strength), 0.0)
        a, b = (explain(x.strength_change, k.lags, x.strength, slope=0.0, time=s.slow_time) for x, k in ((r, m), (q, seen)))
        if a is not None and b is not None:
            s.noise = float(np.sqrt(max(s.noise**2 + a.white**2 - b.white**2, 0.0)))
            s.slow = _corrected(s.slow, a.slow, b.slow, ok)
        # not far below what was seen: if the horizon hides the satellites before, the simulated strengths stay higher
        if np.isfinite(q.end):
            s.threshold = max(s.threshold + float(np.clip(r.end - q.end, -5.0, 5.0)), r.end - 3.0)
        if np.isfinite(r.begin) and np.isfinite(q.begin):
            s.acquisition = max(s.acquisition + float(np.clip(r.begin - q.begin, -5.0, 5.0)), s.threshold, r.begin - 3.0)
            s.search = float(np.clip(s.search + PER_DEGREE * (r.begin_elevation - q.begin_elevation), 0.0, LONGEST_SEARCH))
        for part, order in (("code", 1), ("phase", 3)):
            p, x, y = getattr(s, part), getattr(r, part + "_change"), getattr(q, part + "_change")
            if p is None or x is None or y is None:
                continue
            near = m.lags <= (max(PHASE_SPAN, m.interval) if order == 3 else np.inf)
            la, lb = m.lags[near], seen.lags[seen.lags <= m.lags[near][-1]]
            known = part == "code" and "code" in of_signal(fit.noise.get("signals", {}), name)
            fixed = p.white if known else None
            a, b = explain(x[near], la, r.strength, order, p.time, p.slope, fixed), explain(y[: lb.size], lb, q.strength, order, p.time, p.slope, fixed)
            if a is None or b is None:
                continue
            if not known:
                p.white = float(np.sqrt(max(p.white**2 + a.white**2 - b.white**2, 0.0)))
            p.slow = _corrected(p.slow, a.slow, b.slow, ok)


def _corrected(old, real, simulated, ok) -> np.ndarray:
    """``old`` with the difference of the variances of both; not more than twice or less than half of it at once."""
    new = np.sqrt(np.maximum(old**2 + np.nan_to_num(real) ** 2 - np.nan_to_num(simulated) ** 2, 0.0))
    limits = 0.5 * old, np.maximum(2.0 * old, 0.3 * np.nan_to_num(real))
    return np.where(ok & np.isfinite(real) & np.isfinite(simulated), np.clip(new, *limits), old)


def clock_settings(m: Measures) -> dict:
    """Settings of the clock: how it is kept near GPS time and, if it runs freely in between, the noise of its oscillator from the Allan variance."""
    if m.steering == "continuous":
        return {"oscillator": "tcxo", "steering": "continuous"}
    ok = np.flatnonzero(np.isfinite(m.clock))
    if ok.size < 20:
        return {"oscillator": "tcxo", "steering": m.steering}
    t, x = ok * m.interval, m.clock[ok]
    if m.steering == "millisecond":
        x = x - 1e-3 * np.concatenate([[0.0], np.cumsum(np.round(np.diff(x) / 1e-3))])
    step = float(np.median(np.diff(t)))
    grid = np.arange(t[0], t[-1] + 0.5 * step, step)
    x = np.interp(grid, t, x)
    drift = float((x[-1] - x[0]) / (grid[-1] - grid[0]))
    rows, seen = [], []
    for k in 2 ** np.arange(12):
        if 2 * k >= x.size // 4:
            break
        tau = k * step
        second = x[2 * k:] - 2.0 * x[k:-k] + x[: -2 * k]
        seen.append(float(np.median(second**2)) / 0.4549 / (2.0 * tau**2))                                 # median of chi-square with one degree of freedom
        rows.append([1.0 / tau, tau / 3.0, 3.0 / tau**2])
    out = {"steering": m.steering, "offset": float(f"{x[0]:.4g}") if m.steering == "none" else 0.0, "drift": float(f"{drift:.4g}")}
    if len(seen) < 3:
        return {"oscillator": "tcxo", **out}
    a, y = np.array(rows), np.array(seen)
    q = _positive(a / y[:, None], np.ones(y.size))
    return {"oscillator": {"h0": float(f"{2.0 * q[0]:.3g}"), "h2": float(f"{q[1] / (2.0 * np.pi**2):.3g}"), "source": "fitted"}, **out}


def _positive(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares without negative unknowns; for a few unknowns all sets of zeros are tried."""
    best, out = np.inf, np.zeros(a.shape[1])
    for mask in range(1, 2 ** a.shape[1]):
        use = [i for i in range(a.shape[1]) if mask >> i & 1]
        x = np.linalg.lstsq(a[:, use], y, rcond=None)[0]
        if np.all(x >= 0):
            cost = float(np.sum((a[:, use] @ x - y) ** 2))
            if cost < best:
                best, out = cost, np.zeros(a.shape[1])
                out[use] = x
    return out


class _Remembered:
    """Orbits that keep what was computed: the repeated simulations have the same geometry."""

    def __init__(self, orbits):
        self._orbits, self._known = orbits, {}

    def state(self, sats, t0, dt=0.0, velocity: bool = False):
        key = tuple(sats), np.datetime64(t0, "ns").astype(np.int64).item(), np.asarray(dt, dtype=float).tobytes(), velocity
        if key not in self._known:
            self._known[key] = self._orbits.state(sats, t0, dt, velocity=velocity)
        return tuple(np.copy(v) for v in self._known[key])

    def __getattr__(self, name):
        return getattr(self._orbits, name)


def fit(observations, nav="auto", xyz=None, rounds: int = 3, longest: float | None = None, space: dict | None = None,
        noise: dict | None = None) -> Fit:
    """Adjust a receiver to its observations.

    Parameters
    ----------
    observations : a RINEX file, or observations as read by pygnsslab; the receiver must be at rest
    nav : file with the broadcast ephemerides of the day, or ``"auto"``: download
    xyz : Earth-fixed position [m]; default: that of the file, or a point positioning if it has none.  Some metres are good enough
    rounds : how often the settings are corrected after a simulation
    longest : length of the simulated time [s]; default: that of the observations, but not more than 6000 epochs
    space : settings of the section [space] of the simulations, for example ``{"antex": "igs20.atx"}``
    noise : options of the effect ``tracking-noise`` that are known, for example from a zero baseline: ``{"signals": {"G1": {"code": 0.12, "code_slope": 0.3}}}``
    """
    out, paths, messages = _begin(observations, nav, xyz, space, noise)
    best = None
    simulated = _Repeated(out, paths, messages, longest)
    for k in range(rounds + 1):
        out.simulated = simulated(out.profile)
        scale = {"strength": 10.0, "received": 100.0}
        score = sum(float(np.mean(np.abs(v) / scale[n] if n in scale else np.abs(np.log(np.clip(v, 0.05, 20.0))))) for n, v in out.ratios().items() if v.size)
        if best is None or score < best[0]:
            best = score, copy.deepcopy(out)
        if k < rounds:
            improve(out, out.simulated)
    return best[1]


def compare(observations, profile, nav="auto", xyz=None, longest: float | None = None, seed: int = 1, space: dict | None = None) -> Fit:
    """Observations against a simulation with settings that are known already: ``profile`` is the name of a profile, a file, or a :class:`Profile`.

    With observations that were not used for the settings this is a test of them.
    """
    out, paths, messages = _begin(observations, nav, xyz, space)
    out.simulated = _Repeated(out, paths, messages, longest)(find(profile), seed)
    return out


def _begin(observations, nav, xyz, space, noise=None) -> tuple[Fit, list, object]:
    """Measured numbers and first settings, files and messages of the navigation data."""
    from pygnsslab import io

    obs = io.read_rinex_obs(observations) if isinstance(observations, (str, Path)) else observations
    if nav == "auto":
        from pygnsslab.download import Downloader

        paths = [str(Downloader().nav(d)) for d in np.unique(obs.epochs.astype("datetime64[D]"))]
    else:
        paths = [str(Path(p).resolve()) for p in ([nav] if isinstance(nav, (str, Path)) else nav)]
    messages = io.read_rinex_nav(*paths)
    out = first(measure(obs, messages, xyz), noise)
    out.space = dict(space or {})
    if out.real.interval * (out.real.epochs - 1) < 3600.0:
        raise ValueError("at least one hour of observations is needed")
    h = obs.header
    out.title = " ".join(str(v).strip() for v in (h.marker_name, h.receiver_type, h.antenna_type, str(obs.epochs[0])[:10]) if v and str(v).strip())
    return out, paths, messages


class _Repeated:
    """Simulations of the same day with different settings, measured like the real observations."""

    def __init__(self, fit: Fit, paths: list, messages, longest: float | None):
        self.fit, self.paths, self.messages, self.world = fit, paths, messages, None
        self.longest = longest or 6000 * fit.real.interval

    def __call__(self, profile: Profile, seed: int = 1) -> Measures:
        from ..engine import simulate
        from ..scenario.config import Scenario
        from ..world import World

        given = {s: [n[1:] for n in self.fit.signals if n[0] == s] for s in self.fit.real.systems()}
        data = self.fit.scenario(Profile(profile.clock, profile.effects, given), self.paths, duration=self.longest, seed=seed)
        scenario = Scenario.from_dict(data)
        if self.world is None:
            self.world = World(scenario)
            self.world.orbits = _Remembered(self.world.orbits)
        self.world.scenario = scenario
        result = simulate(scenario, without=WITHOUT, world=self.world)
        return measure(result.first.observations, self.messages, self.fit.real.xyz)
