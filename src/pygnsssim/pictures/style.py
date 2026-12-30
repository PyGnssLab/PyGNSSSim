"""Common look of all pictures: colours, units, axes."""

from __future__ import annotations

import functools

import numpy as np

try:
    import matplotlib
    from matplotlib import dates as mdates
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator
except ImportError as e:  # the simulation itself does not need it
    raise ImportError("the pictures need matplotlib: pip install matplotlib") from e

INK, SOFT, GRID, AXIS, PAPER, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#d9d9d9"
#: fixed order, tested for colour-blind readers
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
#: light to dark, for ordered values
RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
CODE, PHASE, BOTH = COLOURS[0], COLOURS[1], "#4a4a4a"
SYSTEMS = {"G": "GPS", "E": "Galileo", "R": "GLONASS", "C": "BeiDou", "J": "QZSS", "I": "NavIC", "S": "SBAS"}
_LOOK = {
    "font.size": 9.0,
    "font.family": "sans-serif",
    "text.color": INK,
    "axes.labelcolor": SOFT,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": SOFT,
    "ytick.labelcolor": SOFT,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "legend.labelcolor": INK,
    "legend.handlelength": 1.4,
    "savefig.dpi": 160,
    "figure.dpi": 100,
}


def look(function):
    """Decorator: draw with the common settings, whatever those of the user are."""

    @functools.wraps(function)
    def drawn(*args, **settings):
        with matplotlib.rc_context(_LOOK):
            return function(*args, **settings)

    return drawn


def colour_of(system: str) -> str:
    """Colour of a constellation, the same in every picture."""
    order = "GERCJIS"
    return COLOURS[order.index(system)] if system in order else COLOURS[7]


def name_of(system: str) -> str:
    return SYSTEMS.get(system, f"Constellation {system}")


def unit(largest: float) -> tuple[float, str]:
    """Factor and name of the unit [m] in which a length is read best."""
    for limit, factor, name in ((2e4, 1e-3, "km"), (0.5, 1.0, "m"), (0.02, 1e2, "cm"), (5e-5, 1e3, "mm")):
        if largest >= limit:
            return factor, name
    return 1e6, "µm"


def length(value: float) -> str:
    """A length [m] as text with a sign and about three digits."""
    if value == 0.0 or not np.isfinite(value):
        return "0" if value == 0.0 else "-"
    factor, name = unit(abs(value))
    x = value * factor
    digits = 0 if abs(x) >= 1000 else 1 if abs(x) >= 100 else 2 if abs(x) >= 1 else 3
    return f"{x:+,.{digits}f} {name}".replace("-", "\N{MINUS SIGN}")


def canvas(width: float = 9.0, height: float = 4.0) -> Figure:
    """An empty figure [inches], 9 wide unless there is a reason."""
    return Figure(figsize=(width, height), layout="constrained")


def clock(axis, epochs, label: bool = True, most: int = 7) -> None:
    """GPS time along the horizontal axis, with at most so many ticks."""
    locator = mdates.AutoDateLocator(minticks=2, maxticks=most)
    axis.xaxis.set_major_locator(locator)
    long = (epochs[-1] - epochs[0]) > np.timedelta64(49, "h")
    whole = ["", "%b", "%d %b", "%d %b", "%H:%M", "%H:%M"]
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b") if long else mdates.ConciseDateFormatter(locator, zero_formats=whole, show_offset=False))
    axis.set_xlim(epochs[0], epochs[-1] if epochs.size > 1 else epochs[0] + np.timedelta64(1, "s"))
    if label:
        axis.set_xlabel("date" if long else "GPS time")


def logarithmic(axis, low: float, high: float) -> None:
    """Lengths [m] on a logarithmic horizontal axis that ends a little above ``high``, a tick for every power of ten."""
    axis.set_xscale("log")
    axis.set_xlim(low, 2.5 * high)
    axis.xaxis.set_major_locator(LogLocator(10.0, numticks=20))
    axis.xaxis.set_minor_locator(LogLocator(10.0, subs=()))
    names = {
        1e-5: "10 µm",
        1e-4: "0.1 mm",
        1e-3: "1 mm",
        1e-2: "1 cm",
        1e-1: "10 cm",
        1.0: "1 m",
        1e1: "10 m",
        1e2: "100 m",
        1e3: "1 km",
        1e4: "10 km",
        1e5: "100 km",
        1e6: "1,000 km",
        1e7: "10,000 km",
        1e8: "100,000 km",
    }
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: names.get(float(f"{v:.0e}"), "")))


def calm(axis, ticks: int = 4) -> None:
    """Few ticks on the vertical axis, with a comma for thousands."""
    axis.yaxis.set_major_locator(MaxNLocator(ticks))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}".replace("-", "\N{MINUS SIGN}")))


def legend(figure, handles, columns: int | None = None) -> None:
    """One legend above all panels of a figure."""
    figure.legend(handles=handles, loc="outside upper left", ncols=columns or len(handles))
