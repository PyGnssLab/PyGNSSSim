"""Pictures of the stages of a simulation, made from its truth.

Every function takes a :class:`~pygnsssim.engine.Simulation` (or the result for one receiver) and returns a figure of matplotlib, which can be changed, shown in a
notebook, or saved.  :func:`pygnsssim.pictures.show` puts all of them on one page.
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from .. import effects
from ..analysis.budget import budget
from ..analysis.sky import sky as _sky
from .style import AXIS, BOTH, CODE, COLOURS, INK, PALE, PAPER, PHASE, SOFT, calm, canvas, clock, colour_of, legend, logarithmic, look, name_of, unit

#: parts of the observation that no effect makes, and where they belong
_OWN = {"range": "geometry", "satellite-clock": "space", "relativistic-clock": "space", "receiver-clock": "receiver", "smoothing": "receiver"}
STAGES = ("geometry", "space", "propagation", "environment", "antenna", "receiver")
WHERE = {
    "geometry": "distance",
    "space": "at the satellite",
    "propagation": "on the way",
    "environment": "around the antenna",
    "antenna": "at the antennas",
    "receiver": "in the receiver",
}


def stage_of(component: str) -> str:
    """The stage at which a component of the truth arises."""
    return _OWN.get(component) or effects.get(component).stage


def components(truth) -> list[str]:
    """Names of all components of code and phase in the order of the stages."""
    names = list(dict.fromkeys([*truth.code, *truth.phase]))
    return sorted(names, key=lambda n: (STAGES.index(stage_of(n)), n != "range", list(_OWN).index(n) if n in _OWN else len(_OWN)))


def best_satellite(truth, column: int = 0) -> str:
    """The satellite whose pass shows most: long, and from low to high elevations."""
    k, best, name = truth.links, -1.0, ""
    for j, sat in enumerate(k.satellites):
        rows = k.rows_of_satellite(j)
        rows = rows[~truth.lost[rows, column]]
        if rows.size:
            value = rows.size * (1.0 + np.degrees(np.ptp(k.elevation[rows])))
            if value > best:
                best, name = value, sat
    if not name:
        raise ValueError("no satellite was received")
    return name


def _rows(truth, satellite: str) -> np.ndarray:
    k = truth.links
    if satellite not in k.satellites:
        raise ValueError(f"satellite {satellite!r} was not visible; there are {', '.join(k.satellites)}")
    return k.rows_of_satellite(k.satellites.index(satellite))


def _pass(truth, satellite: str, column: int) -> np.ndarray:
    """The rows of the longest pass of a satellite."""
    k = truth.links
    rows = _rows(truth, satellite)
    parts = np.split(rows, np.flatnonzero(np.diff(k.epoch_index[rows]) > max(k.epochs.size // 100, 1)) + 1)
    return max(parts, key=lambda p: int(np.sum(~truth.lost[p, column])))


def _line(links, rows, values) -> tuple[np.ndarray, np.ndarray]:
    """Times and values of one satellite over all epochs, with gaps where it was not there."""
    out = np.full(links.epochs.size, np.nan)
    out[links.epoch_index[rows]] = values
    return links.epochs, out


@look
def sky(data, column: int = 0):
    """Ways of the satellites over the sky, a panel for every constellation."""
    truth, k = data.truth, data.truth.links
    letters = [s for s in dict.fromkeys(k.system)]
    letters.sort(key=lambda s: "GERCJIS".find(s) % 99)
    per_row = min(len(letters), 4)
    lines = int(np.ceil(len(letters) / per_row))
    fig = canvas(9.0 if per_row > 2 else 4.4 * per_row, (9.0 / max(per_row, 3) + 0.9) * lines)
    for n, letter in enumerate(letters, 1):
        ax = fig.add_subplot(lines, per_row, n, projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        mine = [j for j, s in enumerate(k.satellites) if s[0] == letter and np.any(k.sat_index == j)]
        for j in mine:
            rows = k.rows_of_satellite(j)
            _, a = _line(k, rows, np.unwrap(k.azimuth[rows]))
            _, r = _line(k, rows, 90.0 - np.degrees(k.elevation[rows]))
            _, gone = _line(k, rows, truth.lost[rows, column].astype(float))
            ax.plot(a, np.where(gone > 0.0, r, np.nan), color=PALE, linewidth=1.6)
            ax.plot(a, np.where(gone > 0.0, np.nan, r), color=colour_of(letter), linewidth=1.6)
            if k.epochs.size == 1:
                ax.plot(a, r, "o", color=colour_of(letter), markersize=5)
            seen = np.flatnonzero(np.isfinite(r))
            if len(mine) <= 16:
                ax.plot(a[seen[-1]], r[seen[-1]], "o", color=PALE if gone[seen[-1]] else colour_of(letter), markersize=5, markeredgecolor=PAPER, markeredgewidth=1.0)
                ax.annotate(k.satellites[j], (a[seen[-1]], r[seen[-1]]), (4, 3), textcoords="offset points", fontsize=7.5, color=SOFT)
        ax.set_rlim(0, 90)
        ax.set_rgrids([30, 60, 90], ["60°", "30°", ""], angle=22.5, fontsize=7.5, color=SOFT)
        ax.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"], color=SOFT)
        ax.spines["polar"].set_color(AXIS)
        ax.set_title(f"{name_of(letter)}: {len(mine)} satellites", loc="center", pad=12)
    if np.any(truth.lost[:, column] & np.isfinite(k.frequency[:, column])):
        legend(fig, [Line2D([], [], color=PALE, linewidth=2.0, label="above the horizon, but not received")])
    return fig


@look
def visibility(data, column: int = 0):
    """When every satellite is received, their number, and the DOP value."""
    truth, k = data.truth, data.truth.links
    order = sorted((s for j, s in enumerate(k.satellites) if np.any(k.sat_index == j)), key=lambda s: ("GERCJIS".find(s[0]) % 99, s))
    fig = canvas(9.0, 3.1 + 0.135 * len(order))
    count, dop, rows_ = fig.subplots(3, 1, sharex=True, height_ratios=[1.0, 1.0, max(0.135 * len(order), 0.8)])
    got = ~truth.lost[:, column] & np.isfinite(k.frequency[:, column])
    number = np.bincount(k.epoch_index[got], minlength=k.epochs.size)
    count.plot(k.epochs, number, color=INK, drawstyle="steps-mid")
    count.set_title("Number of satellites received")
    count.set_ylim(0, max(number.max() * 1.15, 1))
    pdop = _sky(k).pdop
    dop.plot(k.epochs, pdop, color=INK)
    dop.set_title("PDOP: how much errors of the distances grow in the position")
    dop.set_ylim(0, float(np.nanpercentile(pdop, 99)) * 1.25 if np.isfinite(pdop).any() else 1.0)
    for ax in (count, dop):
        calm(ax, 3)
    for y, sat in enumerate(order):
        rows = _rows(truth, sat)
        _, there = _line(k, rows, np.zeros(rows.size) + y)
        _, gone = _line(k, rows, (~got[rows]).astype(float))
        rows_.plot(k.epochs, np.where(gone > 0.0, there, np.nan), color=PALE, linewidth=4.0, solid_capstyle="butt")
        rows_.plot(k.epochs, np.where(gone > 0.0, np.nan, there), color=colour_of(sat[0]), linewidth=4.0, solid_capstyle="butt")
        slips = rows[(truth.slip[rows, column] != 0) & got[rows]]
        rows_.plot(k.epochs[k.epoch_index[slips]], np.zeros(slips.size) + y, "|", color=INK, markersize=7, markeredgewidth=1.3)
    rows_.set_yticks(range(len(order)), order, fontsize=7.0)
    rows_.set_ylim(len(order) - 0.3, -0.7)
    rows_.grid(axis="y", visible=False)
    rows_.set_title("When every satellite is received")
    clock(rows_, k.epochs)
    letters = list(dict.fromkeys(s[0] for s in order))
    marks = [Line2D([], [], color=colour_of(s), linewidth=4.0, label=name_of(s)) for s in letters]
    if np.any(~got & np.isfinite(k.frequency[:, column])):
        marks.append(Line2D([], [], color=PALE, linewidth=4.0, label="visible, not received"))
    if np.any(truth.slip[:, column] != 0):
        marks.append(Line2D([], [], color=INK, marker="|", linestyle="", markersize=8, label="cycle slip"))
    legend(fig, marks)
    return fig


def _pair(truth, name: str, rows, column: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """What a component adds to the code and to the phase [m]."""
    out = []
    for table in (truth.code, truth.phase):
        v = table.get(name)
        out.append(None if v is None else np.where(truth.lost[rows, column], np.nan, (v if v.ndim == 1 else v[:, min(column, v.shape[1] - 1)])[rows]))
    return out[0], out[1]


def _same(code, phase) -> bool:
    return code is not None and phase is not None and np.allclose(code, phase, atol=1e-7, equal_nan=True)


def _code_phase(both: bool = True) -> list:
    marks = [Line2D([], [], color=CODE, linewidth=2.2, label="code"), Line2D([], [], color=PHASE, linewidth=2.2, label="phase")]
    return marks + ([Line2D([], [], color=BOTH, linewidth=2.2, label="the same on code and phase")] if both else [])


@look
def journey(data, satellite: str | None = None, column: int = 0):
    """What every step adds to the signal of one satellite during its pass, a panel for each."""
    truth, k = data.truth, data.truth.links
    satellite = satellite or best_satellite(truth, column)
    rows = _pass(truth, satellite, column)
    names = [n for n in components(truth) if any(v is not None and np.nanmax(np.abs(v), initial=0.0) > 1e-6 for v in _pair(truth, n, rows, column))]
    across = 4
    lines = int(np.ceil(len(names) / across))
    fig = canvas(9.0, 1.7 * lines + 0.7)
    axes = np.atleast_2d(fig.subplots(lines, across, sharex=True, squeeze=False))
    present = k.epoch_index[rows]
    span = k.epochs[[present[0], present[-1]]]
    for n, ax in enumerate(axes.flat):
        if n >= len(names):
            ax.set_axis_off()
            continue
        code, phase = _pair(truth, names[n], rows, column)
        factor, word = unit(max(np.nanmax(np.abs(v), initial=0.0) for v in (code, phase) if v is not None))
        lines_ = [(code, BOTH)] if _same(code, phase) else [(v, c) for v, c in ((code, CODE), (phase, PHASE)) if v is not None]
        for v, colour in lines_:
            t, y = _line(k, rows, v * factor)
            ax.plot(t, y, color=colour, linewidth=1.6, marker="o" if rows.size == 1 else "")
        ax.set_title(f"{names[n]} [{word}]", fontsize=8.5)
        ax.annotate(WHERE[stage_of(names[n])], (0.0, 1.0), (0, 17), xycoords="axes fraction", textcoords="offset points", fontsize=7.5, color=SOFT)
        calm(ax, 3)
        low, high = ax.get_ylim()
        if high - low < 1e-3 * max(abs(low), abs(high)):  # a constant is shown as one, not with its rounding errors
            middle = 0.5 * (low + high)
            ax.set_ylim(middle - 0.1 * abs(middle), middle + 0.1 * abs(middle))
        ax.margins(y=0.25)
        clock(ax, span, label=n + across >= len(names), most=4)
        if n + across >= len(names):
            ax.tick_params(labelbottom=True)
    legend(fig, _code_phase())
    return fig


@look
def sizes(data, column: int = 0):
    """Typical size of every component on one logarithmic scale."""
    truth = data.truth
    use = ~truth.lost[:, column]
    entries = []
    for name in components(truth):
        pair = []
        for table in (truth.code, truth.phase):
            v = table.get(name)
            pair.append(0.0 if v is None else float(np.sqrt(np.nanmean((v if v.ndim == 1 else v[:, min(column, v.shape[1] - 1)])[use] ** 2))))
        if max(pair) > 1e-5:
            entries.append((name, *pair))
    fig = canvas(9.0, 0.24 * (len(entries) + len({stage_of(e[0]) for e in entries})) + 1.2)
    ax = fig.subplots()
    y, ticks, before = 0.0, [], None
    for name, code, phase in entries:
        stage = stage_of(name)
        if stage != before:
            ax.annotate(
                WHERE[stage],
                (0.0, y + 0.15),
                (-6, 0),
                xycoords=("axes fraction", "data"),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=INK,
                annotation_clip=False,
            )
            y, before = y + 1.0, stage
        ticks.append((y, name))
        same = abs(code - phase) <= 0.02 * max(code, phase)
        shown = [(v, c) for v, c in ((code, CODE), (phase, PHASE)) if v > 1e-5]
        if len(shown) == 2 and not same:
            ax.plot([code, phase], [y, y], color=AXIS, linewidth=1.2, zorder=1)
        for v, c in [(code, BOTH)] if same else shown:
            ax.plot(v, y, "o", color=c, markersize=7.5, markeredgecolor=PAPER, markeredgewidth=1.2, zorder=3)
        y += 1.0
    ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    ax.set_ylim(y - 0.4, -0.6)
    largest = max(max(e[1:]) for e in entries)
    logarithmic(ax, 1e-5, largest)
    ax.set_xlabel("RMS over all satellites and epochs")
    dot = {"linestyle": "", "marker": "o", "markersize": 7}
    legend(fig, [Line2D([], [], color=c, label=n, **dot) for c, n in ((CODE, "code"), (PHASE, "phase"), (BOTH, "the same size on both"))])
    return fig


def account(data, satellite: str | None = None, column: int = 0) -> dict:
    """One observation as an account: what every step adds to the code and the phase, and the numbers that are written into the file.

    Returned are ``satellite``, ``signal``, ``epoch``, ``elevation`` [deg], ``steps`` (stage, name, code [m], phase [m]), ``code`` [m] and ``phase`` [cycles] as
    they are written, the ``ambiguity`` [cycles], the ``wavelength`` [m], ``strength`` [dB-Hz] and ``row``, the number of the link.
    """
    truth, k = data.truth, data.truth.links
    satellite = satellite or best_satellite(truth, column)
    rows = _pass(truth, satellite, column)
    rows = rows[~truth.phase_lost[rows, column]]
    if not rows.size:
        raise ValueError(f"satellite {satellite} was not received")
    r = int(rows[np.argmin(np.abs(k.elevation[rows] - np.radians(30.0)))])
    steps = []
    for name in components(truth):
        code, phase = (0.0 if v is None else float(v[0]) for v in _pair(truth, name, np.array([r]), column))
        if any(np.any(np.nan_to_num(table[name])) for table in (truth.code, truth.phase) if name in table):  # it may be zero at this epoch
            steps.append((stage_of(name), name, code, phase))
    wavelength = float(truth.wavelength[r, column])
    total = sum(s[3] for s in steps)
    return {
        "satellite": satellite,
        "signal": str(k.signals[satellite[0]][column]),
        "epoch": k.epochs[k.epoch_index[r]],
        "elevation": float(np.degrees(k.elevation[r])),
        "steps": steps,
        "code": sum(s[2] for s in steps),
        "phase": total / wavelength + float(truth.ambiguity[r, column]),
        "ambiguity": float(truth.ambiguity[r, column]),
        "wavelength": wavelength,
        "strength": float(truth.reported_strength[r, column]),
        "row": r,
    }


@look
def strength(data):
    """Strength of the signals by elevation: median, and the range of the middle 80 %."""
    truth, k = data.truth, data.truth.links
    letters = sorted((s for s in k.signals if np.any(k.system == s)), key=lambda s: "GERCJIS".find(s) % 99)
    across = min(len(letters), 3)
    lines = int(np.ceil(len(letters) / across))
    fig = canvas(9.0, 2.7 * lines)
    axes = fig.subplots(lines, across, sharex=True, sharey=True, squeeze=False)
    e, edges = np.degrees(k.elevation), np.arange(0.0, 90.1, 3.0)
    value = truth.reported_strength
    for ax, letter in zip(axes.flat, letters, strict=False):
        for i, signal in enumerate(k.signals[letter]):
            use = (k.system == letter) & ~truth.lost[:, i] & np.isfinite(k.frequency[:, i])
            which = np.digitize(e[use], edges)
            middle = [(edges[b - 1] + 1.5, *np.percentile(value[use, i][which == b], [10, 50, 90])) for b in np.unique(which) if np.sum(which == b) >= 5]
            if not middle:
                continue
            x, low, centre, high = np.array(middle).T
            ax.fill_between(x, low, high, color=COLOURS[i % 8], alpha=0.12, linewidth=0)
            ax.plot(x, centre, color=COLOURS[i % 8], linewidth=max(4.2 - 1.2 * i, 1.6), label=signal)  # equal curves stay visible below each other
        ax.set_title(name_of(letter))
        ax.set_xlim(0, 90)
        ax.legend(loc="lower right", title="signal", title_fontsize=8, ncols=2)
        ax.set_xlabel("elevation [deg]")
    for ax in list(axes.flat)[len(letters) :]:
        ax.set_axis_off()
    for ax in axes[:, 0]:
        ax.set_ylabel("C/N0 [dB-Hz]")
    return fig


def random_part(truth, kind: str, column: int = 0) -> np.ndarray:
    """Sum of the random errors [m] that arise around the antenna and in the receiver, for ``kind`` "code" or "phase"."""
    out = np.zeros(len(truth.links))
    for effect, v in getattr(truth, kind).items():
        if effect not in _OWN and not effects.get(effect).deterministic and stage_of(effect) != "propagation":
            out = out + (v if v.ndim == 1 else v[:, min(column, v.shape[1] - 1)])
    return out


@look
def receiver(data, column: int = 0):
    """What the receiver does: its clock, and the random errors of code and phase by elevation."""
    truth, k = data.truth, data.truth.links
    fig = canvas(9.0, 2.9)
    a, b, c = fig.subplots(1, 3)
    offset = truth.clock
    word, factor = ("µs", 1e6) if np.ptp(offset) < 2e-3 and np.abs(offset).max() < 2e-3 else ("ms", 1e3)
    a.plot(k.epochs, offset * factor, color=INK, linewidth=1.5)
    a.set_title(f"Error of its clock [{word}]")
    clock(a, k.epochs)
    e = np.degrees(k.elevation)
    use = ~truth.lost[:, column]
    for ax, name, colour in ((b, "code", CODE), (c, "phase", PHASE)):
        total = random_part(truth, name, column)
        factor, word = unit(float(np.percentile(np.abs(total[use]), 95)) if use.any() else 1.0)
        some = np.flatnonzero(use)
        some = some[:: max(some.size // 4000, 1)]
        ax.plot(e[some], total[some] * factor, ".", color=colour, markersize=3.0, alpha=0.45, markeredgewidth=0)
        ax.set_title(f"Random errors of the {name} [{word}]")
        ax.set_xlim(0, 90)
        ax.set_xlabel("elevation [deg]")
    for ax in (a, b, c):
        calm(ax, 5)
    return fig


@look
def observations(data, satellite: str | None = None, column: int = 0):
    """The four observations of one satellite as they stand in the file."""
    truth, k = data.truth, data.truth.links
    satellite = satellite or best_satellite(truth, column)
    signal, obs = k.signals[satellite[0]][column], data.observations
    fig = canvas(9.0, 3.6)
    axes = fig.subplots(2, 2, sharex=True)
    names = (
        ("C", "Code: distance with all errors [km]", 1e-3),
        ("L", "Phase: the same in waves [million cycles]", 1e-6),
        ("D", "Doppler: how fast the phase changes [Hz]", 1.0),
        ("S", "Strength of the signal, C/N0 [dB-Hz]", 1.0),
    )
    rows = _pass(truth, satellite, column)
    span = k.epochs[k.epoch_index[rows[[0, -1]]]]
    for ax, (letter, title, factor) in zip(axes.flat, names, strict=True):
        during = (obs.epochs >= span[0]) & (obs.epochs <= span[1])
        ax.plot(obs.epochs[during], obs.series(satellite, letter + signal)[during] * factor, color=colour_of(satellite[0]), linewidth=1.5)
        ax.set_title(f"{letter + signal}   {title}", fontsize=9)
        calm(ax, 4)
        clock(ax, span, label=ax in axes[1])
    return fig


@look
def errors(closure):
    """Differences between the computed and the true position, east, north, up."""
    fig = canvas(9.0, 2.6)
    axes = fig.subplots(1, 3, sharey=True)
    v = closure.epochs
    t = closure.solution.epochs
    factor, word = unit(float(np.nanpercentile(np.abs(v), 90)))
    for i, (ax, name) in enumerate(zip(axes, ("East", "North", "Up"), strict=True)):
        ax.axhline(0.0, color=AXIS, linewidth=1.0)
        ax.plot(t, v[:, i] * factor, ".", color=COLOURS[0], markersize=4.0, alpha=0.7, markeredgewidth=0)
        ax.set_title(f"{name}: RMS {np.sqrt(np.nanmean(v[:, i] ** 2)) * factor:.2f} {word}")
        clock(ax, t)
    limit = float(np.nanpercentile(np.abs(v), 99.5)) * factor * 1.2
    axes[0].set_ylim(-limit, limit)
    axes[0].set_ylabel(f"computed less true [{word}]")
    return fig


@look
def influence(data, column: int = 0):
    """What every effect would do to the height if nobody corrected it."""
    lines = [b for b in budget(data.truth, "code", column) if np.isfinite(b.position_rms).all() and b.position_rms.max() > 1e-6]
    order = components(data.truth)
    lines.sort(key=lambda b: order.index(b.name))
    fig = canvas(9.0, 0.25 * len(lines) + 1.0)
    ax = fig.subplots()
    for y, b in enumerate(lines):
        flat = float(np.hypot(*b.position_rms[:2]))
        ax.plot([flat, b.position_rms[2]], [y, y], color=AXIS, linewidth=1.2, zorder=1)
        ax.plot(flat, y, "o", color=COLOURS[2], markersize=7.5, markeredgecolor=PAPER, markeredgewidth=1.2)
        ax.plot(b.position_rms[2], y, "o", color=COLOURS[6], markersize=7.5, markeredgecolor=PAPER, markeredgewidth=1.2)
    ax.set_yticks(range(len(lines)), [b.name for b in lines])
    ax.set_ylim(len(lines) - 0.4, -0.6)
    values = [v for b in lines for v in (float(np.hypot(*b.position_rms[:2])), b.position_rms[2])]
    logarithmic(ax, 10.0 ** np.floor(np.log10(max(min(values), 1e-6))), max(values))
    ax.set_xlabel("RMS of the error of the position that the code alone would give")
    dot = {"linestyle": "", "marker": "o", "markersize": 7}
    legend(fig, [Line2D([], [], color=COLOURS[2], label="horizontal", **dot), Line2D([], [], color=COLOURS[6], label="height", **dot)])
    return fig


@look
def places(simulation):
    """Map of the receivers and of their ways, east and north of the first one; for moving ones also speed and height."""
    from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic

    receivers = [d for d in simulation if d.config.orbit is None]
    if not receivers:
        raise ValueError("there is no receiver on the ground")
    first = receivers[0].truth.links.receiver_xyz[0]
    lat, lon, h = ecef_to_geodetic(first)
    ways = [(d.config.name, d.truth.links.epochs, ecef_to_enu(d.truth.links.receiver_xyz - first, float(lat), float(lon)), d.truth.links) for d in receivers]
    moving = [w for w in ways if np.ptp(w[2], axis=0).max() > 1.0]
    size = max(np.ptp(np.concatenate([w[2][:, :2] for w in ways]), axis=0).max(), 1.0)
    factor, word = (1e-3, "km") if size > 5e3 else (1.0, "m")
    fig = canvas(9.0, 4.2 if moving else 3.6)
    if moving:
        grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0])
        ax, speed, height = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    else:
        ax = fig.subplots()
    shown = []
    for n, (name, epochs, enu, links) in enumerate(ways):
        e, u = enu[:, 0] * factor, enu[:, 1] * factor
        if np.ptp(enu, axis=0).max() > 1.0:
            ax.plot(e, u, color=COLOURS[n % 8], linewidth=max(4.2 - 1.2 * n, 1.8))  # ways on top of each other stay visible
            ax.plot(e[0], u[0], "o", color=COLOURS[n % 8], markersize=8, markeredgecolor=PAPER, markeredgewidth=1.5)
            speed.plot(epochs, np.linalg.norm(links.receiver_velocity, axis=1), color=COLOURS[n % 8], linewidth=max(4.0 - 1.2 * n, 1.5))
            height.plot(epochs, links.geodetic[2], color=COLOURS[n % 8], linewidth=max(4.0 - 1.2 * n, 1.5))
        else:
            ax.plot(e[0], u[0], "^", color=COLOURS[n % 8], markersize=9, markeredgecolor=PAPER, markeredgewidth=1.2)
        spot = np.array([e[0], u[0]])
        close = sum(np.hypot(*(spot - s)) < 0.04 * size * factor for s in shown)
        shown.append(spot)
        ax.annotate(name, spot, (7, 5 + 11 * close), textcoords="offset points", color=INK, fontsize=8.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.12)
    ax.set_xlabel(f"east [{word}]")
    ax.set_ylabel(f"north [{word}]")
    if moving:
        ax.set_title("Way, with a point at its beginning")
        speed.set_title("Speed [m/s]")
        height.set_title("Height above the ellipsoid [m]")
        speed.set_ylim(0.0, max(1.1 * speed.get_ylim()[1], 1.0))
        low, high = height.get_ylim()
        if high - low < 1.0:  # movements of millimetres are not the subject here
            height.set_ylim(0.5 * (low + high) - 0.5, 0.5 * (low + high) + 0.5)
        for x in (speed, height):
            clock(x, ways[0][1])
            calm(x, 4)
    else:
        ax.set_title("Receivers")
    if moving and len(ways) > 1:
        legend(fig, [Line2D([], [], color=COLOURS[n % 8], linewidth=2.2, label=w[0]) for n, w in enumerate(ways)])
    return fig
