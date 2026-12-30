"""Pictures of what is around the antenna, and of what its reflections do to the strength of the signals.

Zones of reflection: the waves that arrive at most half a wavelength later than the one reflected at the point of reflection (first Fresnel zone).  On a level surface
at the depth h below the antenna the places with the detour d are an ellipse in the direction of the satellite with the elevation e ::

    centre        (h + d / sin e) / tan e
    half axes     b = sqrt(2 d h / sin e + (d / sin e)^2)  across,   b / sin e  along

which follows from the geometry; the test compares the detours of its points.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LightSource, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pygnsslab.constants import C

from .. import effects
from ..analysis.reflectometry import _arcs, _periodogram, reflector_heights
from ..environment.ground_reflection import bending
from ..environment.relief import reach
from .style import AXIS, BOTH, COLOURS, INK, PAPER, RAMP, SOFT, calm, canvas, clock, legend, look, name_of

#: colours of materials: (picture, name)
WATER, LAND, PLANTS, SNOW, ICE, HARD = "#8dbdee", "#d8c7a6", "#8fc48b", "#eef2f7", "#c9dcec", "#c4c4c4"
NAMES = {
    "antenna_height": ("Antenna above its foot", "m"),
    "water_level": ("Water level, against the foot of the antenna", "m"),
    "wave_height": ("Significant height of the waves", "m"),
    "wave_period": ("Period of the waves", "s"),
    "wind": ("Wind", "m/s"),
    "snow_depth": ("Depth of the snow", "m"),
    "snow_density": ("Density of the dry snow", "kg/m³"),
    "snow_wetness": ("Liquid water in the snow", "share"),
    "snow_water": ("Water in the snow, all forms", "kg/m²"),
    "ice_thickness": ("Thickness of the ice", "m"),
    "ice_share": ("Share of the water with ice", ""),
    "ice_snow": ("Snow on the ice", "m"),
    "moisture": ("Moisture of the soil", "m³/m³"),
    "canopy_height": ("Height of the plants", "m"),
    "canopy_water": ("Water in the plants", "kg/m²"),
}


def zone(height: float, elevation: float, wavelength: float = 0.19, number: int = 73) -> tuple[np.ndarray, np.ndarray]:
    """Outline of the first zone of reflection: distances [m] along and across the direction of the satellite; ``elevation`` [rad]."""
    d, s = 0.5 * wavelength, np.sin(elevation)
    b = np.sqrt(2.0 * d * height / s + (d / s) ** 2)
    a = np.linspace(0.0, 2.0 * np.pi, number)
    return (height + d / s) / np.tan(elevation) + b / s * np.cos(a), b * np.sin(a)


def landscape_of(simulation, receiver: str | None = None):
    """The effect ``landscape`` of a receiver, ready for questions about its surface; None if there is none."""
    config = (simulation[receiver] if receiver else simulation.first).config
    options = simulation.scenario.effect_options(config)
    if "landscape" not in options:
        return None
    land = effects.create("landscape", options["landscape"])
    land.prepare(simulation.world, config)
    return land


class _Ground:
    """Heights and materials of a landscape at one moment."""

    def __init__(self, land, seconds: float):
        self.land, self.seconds = land, np.array([float(seconds)])
        self.level = float(land._level(self.seconds)[0])
        self.antenna = float(land.table(self.seconds)["antenna_height"][0])
        self.snow = float(land._rise(self.seconds)[0])
        ice = land.water.ice if land.water is not None else None
        self.frozen = ice is not None and float(np.mean(land.water.covered(self.seconds))) > 0.5

    def at(self, east, north) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
        """Height [m] of the surface, number of its material, and the materials (colour, name)."""
        land = self.land
        z = land.relief(east, north)
        kinds, which = [], np.zeros(np.shape(east), dtype=int)
        for n, g in enumerate([land.ground, *(p.ground for p in land.patches)]):
            plants = g["canopy"] is not None and float(g["canopy"].height(self.seconds)[0]) > 0.05
            soil = getattr(g["surface"], "moisture", None) is not None or "soil" in str(g["surface"].surface)
            own = g["surface"].surface if isinstance(g["surface"].surface, str) else "ground"
            name = "snow" if self.snow > 0.005 else "plants" if plants else "soil" if soil else own
            kinds.append(({"snow": SNOW, "plants": PLANTS, "soil": LAND}.get(name, HARD), name))
            if n:
                which = np.where(land.patches[n - 1].inside(east, north), n, which)
        z = z + self.snow
        if land.water is not None:
            wet = land.wet(east, north, self.level) > 0.0
            kinds.append((ICE, "ice") if self.frozen else (WATER, "water"))
            z, which = np.where(wet, self.level, z), np.where(wet, len(kinds) - 1, which)
        return z, which, kinds

    def boxes(self) -> list[tuple[np.ndarray, float, float]]:
        """Corners (4, 2), lower and upper side of the structures that are there."""
        out = []
        for b in self.land.structures:
            if not bool(b.exists(self.seconds)[0]):
                continue
            place, along, low, high = b.pose(self.seconds, np.array([self.level]))
            across = np.array([along[0, 1], -along[0, 0]])
            half = [0.5 * b.size[0] * along[0], 0.5 * b.size[1] * across]
            out.append((np.array([place[0] + i * half[0] + j * half[1] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), float(low[0]), float(high[0])))
        return out


def _moment(simulation, data, seconds: float | None) -> float:
    """Seconds since the beginning of the campaign; default: the middle of the scenario."""
    scenario = simulation.scenario
    begun = float((scenario.start - scenario.origin).astype("timedelta64[ns]").astype(np.int64)) / 1e9
    return begun + (0.5 * float(data.truth.links.seconds[-1]) if seconds is None else seconds)


def _wavelength(k, column: int) -> float:
    return C / float(np.nanmedian(k.frequency[:, column]))


@look
def relief(simulation, receiver: str | None = None, seconds: float | None = None):
    """The surface around the antenna in three dimensions, with water, snow, ships and buildings; ``seconds`` since the beginning of the scenario."""
    data, land = simulation[receiver] if receiver else simulation.first, landscape_of(simulation, receiver)
    if land is None:
        raise ValueError("the scenario has no effect 'landscape'")
    g = _Ground(land, _moment(simulation, data, seconds))
    boxes = g.boxes()
    above = max(g.antenna - g.level, 0.5) if np.isfinite(g.level) else g.antenna
    far = 0.6 * reach(above, np.radians(8.0), _wavelength(data.truth.links, 0), 1.0)
    if boxes:
        far = max(far, min(1.15 * max(float(np.abs(c).max()) for c, *_ in boxes), 6.0 * far))
    x, y = np.meshgrid(np.linspace(-far, far, 181), np.linspace(-far, far, 181))
    z, which, kinds = g.at(x, y)
    top = max([g.antenna, *(high for *_, high in boxes)])
    low = min(float(z.min()), 0.0)
    if low < 0.0 and np.ptp(z) > 0.0:  # the edge of a quay is a wall down to the water
        low = float(z.min())
    colour = np.array([to_rgb(c) for c, _ in kinds])[which]
    steep = LightSource(315, 50).hillshade(z, vert_exag=2.0, dx=x[0, 1] - x[0, 0], dy=x[0, 1] - x[0, 0])
    shade = np.clip(1.0 + 0.55 * (steep - np.median(steep)), 0.55, 1.12)
    fig = canvas(9.0, 5.0)
    fig.set_layout_engine("none")
    ax = fig.add_axes((0.0, 0.0, 1.0, 0.95), projection="3d", computed_zorder=False)
    surface = ax.plot_surface(
        x, y, z, facecolors=np.clip(colour * shade[..., None], 0.0, 1.0), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1
    )
    surface.set_clip_on(False)  # the box of the axes is narrower than the picture
    for corners, bottom, high in boxes:
        lower, upper = (np.column_stack([corners, np.full(4, v)]) for v in (bottom, high))
        sides = [[lower[i], lower[(i + 1) % 4], upper[(i + 1) % 4], upper[i]] for i in range(4)]
        tones = ["#8c8c8c", "#a6a6a6", "#8c8c8c", "#a6a6a6"]
        ax.add_collection3d(Poly3DCollection([*sides, upper], facecolors=[*tones, "#c0c0c0"], edgecolors=PAPER, linewidths=0.6, zorder=2))
    foot = float(g.at(np.zeros((1, 1)), np.zeros((1, 1)))[0][0, 0])
    ax.plot([0, 0], [0, 0], [foot, g.antenna], color=INK, linewidth=2.2, zorder=3)
    ax.plot([0], [0], [g.antenna], "o", color=COLOURS[7], markersize=8, markeredgecolor=PAPER, markeredgewidth=1.2, zorder=4)
    ax.text(0, 0, g.antenna + 0.06 * (top - low), "antenna", color=INK, fontsize=9, ha="center", zorder=5, path_effects=[withStroke(linewidth=2.5, foreground=PAPER)])
    tall = max(top - low, 1e-3)
    stretch = float(np.clip(0.22 * 2.0 * far / tall, 1.0, 10.0))
    ax.set_box_aspect((1.0, 1.0, min(tall * stretch / (2.0 * far), 0.6)), zoom=1.45)
    ax.set_xlim(-far, far)
    ax.set_ylim(-far, far)
    ax.set_zlim(low, low + tall * 1.08)
    ax.view_init(elev=26, azim=-62)
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_zlabel("height [m]")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor(AXIS)
        axis._axinfo["grid"].update(color="#ececec", linewidth=0.6)
    ax.zaxis.set_major_locator(MaxNLocator(4))
    seen = dict.fromkeys(kinds[i] for i in np.unique(which))
    marks = [Patch(facecolor=c, edgecolor=AXIS, linewidth=0.5, label=n) for c, n in seen]
    if boxes:
        marks.append(Patch(facecolor="#a6a6a6", label="structure"))
    fig.legend(handles=marks, loc="upper left", ncols=len(marks))
    fig.text(0.985, 0.02, f"heights drawn {stretch:.0f} times larger" if stretch >= 1.5 else "heights to scale", ha="right", fontsize=8, color=SOFT)
    return fig


def passes(truth, elevation: tuple[float, float] = (5.0, 25.0)) -> list[tuple[str, np.ndarray]]:
    """Rows of all rising and setting satellites between two elevations [deg], once for each satellite."""
    k = truth.links
    out, seen = [], set()
    for sat, _, _, rows in _arcs(truth, k.elevation, elevation, 10):
        key = sat, int(k.epoch_index[rows[0]]) // 40
        if key not in seen:
            seen.add(key)
            out.append((sat, rows))
    return out


@look
def footprints(simulation, receiver: str | None = None, seconds: float | None = None, column: int = 0):
    """Plan of the surroundings with the places from which the waves of low satellites are reflected, one for every 10 degrees of direction."""
    data, land = simulation[receiver] if receiver else simulation.first, landscape_of(simulation, receiver)
    truth, k = data.truth, data.truth.links
    height = k.notes.get("reflector-height")
    if height is None:
        raise ValueError("no effect of the scenario has reflections from a surface below the antenna")
    wavelength, levels = _wavelength(k, column), (5.0, 10.0, 15.0, 20.0)
    typical = float(np.nanmedian(height))
    far = 1.02 * reach(typical, np.radians(5.0), wavelength, 1.0)
    fig = canvas(6.4, 6.6)
    ax = fig.subplots()
    marks = []
    if land is not None:
        g = _Ground(land, _moment(simulation, data, seconds))
        x, y = np.meshgrid(np.linspace(-far, far, 301), np.linspace(-far, far, 301))
        z, which, kinds = g.at(x, y)
        light = 1.0 - 0.55 * (1.0 - np.array([to_rgb(c) for c, _ in kinds]))
        ax.imshow(light[which], extent=(-far, far, -far, far), origin="lower", interpolation="nearest", zorder=0)
        dry = np.where(np.array([n in ("water", "ice") for _, n in kinds])[which], np.nan, z)
        if np.nanmax(dry, initial=-np.inf) - np.nanmin(dry, initial=np.inf) > 0.05:
            lines = ax.contour(x, y, dry, 7, colors="#9a8f7a", linewidths=0.6, zorder=1)
            ax.clabel(lines, fontsize=7, fmt="%.2g m")
        for corners, *_ in g.boxes():
            ax.fill(*corners.T, color="#8c8c8c", zorder=2)
        marks = [Patch(facecolor=light[i], edgecolor=AXIS, linewidth=0.5, label=kinds[i][1]) for i in np.unique(which)]
    drawn = set()
    for _, rows in passes(truth, (4.0, 25.0)):
        e = np.degrees(k.elevation[rows])
        for level, colour in zip(levels, RAMP, strict=True):
            i = int(np.argmin(np.abs(e - level)))
            if abs(e[i] - level) > 1.0 or not np.isfinite(height[rows[i]]) or height[rows[i]] <= 0.05:
                continue
            a = k.azimuth[rows[i]]
            if (level, int(np.degrees(a) // 10.0)) in drawn:
                continue
            drawn.add((level, int(np.degrees(a) // 10.0)))
            along, across = zone(float(height[rows[i]]), np.radians(level), wavelength)
            ax.plot(along * np.sin(a) + across * np.cos(a), along * np.cos(a) - across * np.sin(a), color=colour, linewidth=1.3, zorder=3)
    ax.plot(0, 0, "o", color=COLOURS[7], markersize=9, markeredgecolor=PAPER, markeredgewidth=1.5, zorder=5)
    ax.annotate("antenna", (0, 0), (8, 6), textcoords="offset points", fontsize=8.5, zorder=6, path_effects=[withStroke(linewidth=2.5, foreground=PAPER)])
    ax.set_xlim(-far, far)
    ax.set_ylim(-far, far)
    ax.set_aspect("equal")
    ax.grid(visible=False)
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    degrees = [f"elevation {e:.0f}°" if e == levels[0] else f"{e:.0f}°" for e in levels]
    legend(fig, marks + [Line2D([], [], color=c, linewidth=1.8, label=n) for n, c in zip(degrees, RAMP, strict=True)])
    return fig


@look
def section(simulation, receiver: str | None = None, seconds: float | None = None, azimuth: float | None = None, elevation: float = 10.0):
    """Cut through the surroundings: how the direct and the reflected wave arrive; ``azimuth`` and ``elevation`` [deg] of the satellite."""
    data, land = simulation[receiver] if receiver else simulation.first, landscape_of(simulation, receiver)
    if land is None:
        raise ValueError("the scenario has no effect 'landscape'")
    g = _Ground(land, _moment(simulation, data, seconds))
    if azimuth is None:
        coast = land.water.coast if land.water is not None else None
        rows = passes(data.truth)
        sky = np.concatenate([data.truth.links.azimuth[r] for _, r in rows]) if rows else np.zeros(1)
        azimuth = float(np.degrees(np.arctan2(coast.line[0], coast.line[1]))) if coast is not None and coast.line is not None else float(np.degrees(np.median(sky)))
    a, e = np.radians(azimuth), np.radians(elevation)
    r = np.linspace(0.0, 400.0, 20001)
    z, *_ = g.at(r * np.sin(a), r * np.cos(a))
    hit = int(np.argmin(np.abs((g.antenna - r * np.tan(e)) - z)))  # where the wave towards the antenna meets the surface
    deep, place = float(z[hit]), float(r[hit])
    h = g.antenna - deep
    near, far = -0.35 * place, 2.1 * place
    s = np.linspace(near, far, 1400)
    x, y = s * np.sin(a), s * np.cos(a)
    z, which, kinds = g.at(x, y)
    bed = np.where(np.array([n in ("water", "ice") for _, n in kinds])[which], np.nan, z)
    low = min(float(z.min()), deep) - 0.28 * h
    fig = canvas(9.0, 3.7)
    ax = fig.subplots()
    leaves = [None if ground["canopy"] is None else float(ground["canopy"].height(g.seconds)[0]) for ground in land._grounds()]
    marks = {}
    for i in np.unique(which):
        colour, name = kinds[i]
        if name == "plants":  # a layer above the soil
            ax.fill_between(s, z, np.where(which == i, z + leaves[i], np.nan), color=PLANTS, alpha=0.75, linewidth=0, zorder=1)
            marks["plants"], colour, name = PLANTS, LAND, "soil"
        ax.fill_between(s, low, np.where(which == i, z, np.nan), color=colour, linewidth=0, zorder=1)
        marks[name] = colour
    ax.plot(s, z, color="#8a8a8a", linewidth=0.9, zorder=2)
    if g.snow > 0.005:
        ax.fill_between(s, low, bed - g.snow, color=LAND, linewidth=0, zorder=1.5)
        ax.plot(s, bed - g.snow, color="#8a7a5a", linewidth=1.1, zorder=2)
        ax.annotate(
            "soil below the snow", (0.8 * far, float(np.interp(0.8 * far, s, np.nan_to_num(bed) - g.snow))), (0, -11), textcoords="offset points", fontsize=8, color=SOFT
        )
    top, wave = g.antenna + 0.85 * h, {"arrowstyle": "-|>", "linewidth": 1.6, "shrinkA": 0}
    for (x0, z0), colour in (((0.0, g.antenna), INK), ((place, deep), COLOURS[0])):
        length = min((top - z0) / np.tan(e), far - x0)
        ax.annotate("", (x0, z0), (x0 + length, z0 + length * np.tan(e)), arrowprops={**wave, "color": colour, "shrinkB": 6 if x0 == 0.0 else 0}, zorder=4)
    ax.annotate("", (0.0, g.antenna), (place, deep), arrowprops={**wave, "color": COLOURS[0], "shrinkB": 6}, zorder=4)
    foot = float(np.interp(0.0, s, z))
    ax.plot([0, 0], [foot, g.antenna], color=INK, linewidth=2.4, zorder=3)
    ax.plot(0, g.antenna, "o", color=COLOURS[7], markersize=9, markeredgecolor=PAPER, markeredgewidth=1.5, zorder=5)
    back = 0.55 * near
    ax.annotate("", (back, g.antenna), (back, deep), arrowprops={"arrowstyle": "<->", "color": SOFT, "linewidth": 1.0, "shrinkA": 0, "shrinkB": 0}, zorder=4)
    ax.plot([back, 0], [g.antenna, g.antenna], color=SOFT, linewidth=0.7, zorder=3)
    ax.plot([near, place], [deep, deep], color=SOFT, linewidth=0.7, linestyle=(0, (6, 4)), zorder=3)
    halo = [withStroke(linewidth=2.5, foreground=PAPER)]
    ax.text(
        back, 0.5 * (g.antenna + deep), f" H = {h:.2f} m ", ha="center", va="center", fontsize=9, zorder=6, bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 1.5}
    )
    ax.text(0.42 * place, g.antenna + 0.42 * place * np.tan(e) + 0.10 * h, "direct wave", fontsize=9, ha="right", path_effects=halo, zorder=6)
    ax.text(1.42 * place, deep + 0.42 * place * np.tan(e) - 0.17 * h, "wave that is reflected", fontsize=9, ha="left", path_effects=halo, zorder=6)
    ax.set_xlim(near, far)
    ax.set_ylim(low, top)
    ax.set_xlabel(f"distance from the antenna in the direction {azimuth % 360.0:.0f}° [m]; satellite {elevation:.0f}° above the horizon")
    ax.set_ylabel("height [m]")
    ax.grid(visible=False)
    legend(fig, [Patch(facecolor=c, edgecolor=AXIS, linewidth=0.5, label=n) for n, c in marks.items()])
    return fig


@look
def changes(simulation, receiver: str | None = None, whole: tuple | None = None):
    """What changes around the antenna, over the whole campaign; the simulated time is marked.  ``whole``: start and duration [s] of the campaign."""
    data, land = simulation[receiver] if receiver else simulation.first, landscape_of(simulation, receiver)
    if land is None:
        raise ValueError("the scenario has no effect 'landscape'")
    scenario = simulation.scenario
    start, duration = whole or (scenario.origin, float((data.truth.links.epochs[-1] - scenario.origin).astype("timedelta64[ns]").astype(np.int64)) / 1e9)
    seconds = np.linspace(0.0, max(duration, 1.0), 1500)
    table = {n: v for n, v in land.table(seconds).items() if np.ptp(v) > 1e-6}
    if not table:
        raise ValueError("nothing changes around the antenna")
    epochs = np.datetime64(start, "ns") + (seconds * 1e9).astype("timedelta64[ns]")
    across = 1 if len(table) == 1 else 2
    lines = int(np.ceil(len(table) / across))
    fig = canvas(9.0, 1.65 * lines + 0.4)
    axes = fig.subplots(lines, across, sharex=True, squeeze=False)
    shown = data.truth.links.epochs[[0, -1]]
    for n, ax in enumerate(axes.flat):
        if n >= len(table):
            ax.set_axis_off()
            continue
        name = list(table)[n]
        stem = next((s for s in ("moisture", "canopy_height", "canopy_water") if name.startswith(s + "_")), None)
        title, word = NAMES.get(stem or name, (name, ""))
        place = name[len(stem) + 1 :] if stem else ""
        place = "" if place in ("", "ground") else f", {place.replace('patch', 'patch ')}"
        if shown[1] - shown[0] < 0.9 * (epochs[-1] - epochs[0]):
            ax.axvspan(shown[0], shown[1], color=COLOURS[3], alpha=0.25, linewidth=0)
        ax.plot(epochs, table[name], color=COLOURS[0], linewidth=1.6)
        ax.set_title(f"{title}{place}" + (f" [{word}]" if word else ""), fontsize=9)
        calm(ax, 4)
        clock(ax, epochs, label=n + across >= len(table))
        if n + across >= len(table):
            ax.tick_params(labelbottom=True)
    if shown[1] - shown[0] < 0.9 * (epochs[-1] - epochs[0]):
        legend(fig, [Patch(facecolor=COLOURS[3], alpha=0.25, label="time of the other pictures")])
    return fig


def _range(truth) -> tuple[float, float]:
    """Heights [m] between which reflections are searched, around the true ones."""
    h = truth.links.notes["apparent-height"]
    low, high = np.nanpercentile(h, [2, 98])
    return max(0.5, 0.6 * float(low)), 1.5 * float(high) + 1.0


def _wet(truth, rows) -> np.ndarray:
    """Which of these rows are reflected by the water of a landscape."""
    k = truth.links
    table = k.notes.get("environment") or {}
    if "water_level" not in table:
        return np.zeros(len(rows), dtype=bool)
    surface = (table["antenna_height"] - table["water_level"])[k.epoch_index[rows]]
    return np.abs(k.notes["reflector-height"][rows] - surface) < 1e-6


def _best_arc(truth, elevation: tuple[float, float]):
    """(satellite, signal, column, rows) of the arc whose oscillation is clearest near the true height."""
    k, best, found = truth.links, -1.0, None
    h, limits = k.notes["apparent-height"], _range(truth)
    air = bending(k.elevation, 1010.0, 10.0)
    for sat, signal, i, ok in _arcs(truth, k.elevation + air, elevation, 20):
        if not np.isfinite(h[ok]).mean() > 0.9:
            continue
        x, y, grid, spectrum = _steps(truth, ok, i, limits)[-4:]
        peak = grid[int(np.argmax(spectrum))]
        value = float(spectrum.max() / spectrum.mean()) * (1.0 if abs(peak - np.nanmedian(h[ok])) < 0.3 + 0.05 * peak else 0.2) * np.ptp(x)
        value *= 3.0 if np.mean(_wet(truth, ok)) > 0.5 else 1.0
        if value > best:
            best, found = value, (sat, signal, i, ok)
    if found is None:
        raise ValueError("no satellite rose or set while the reflections could be seen")
    return found


def _steps(truth, ok, column: int, limits) -> tuple:
    """Apparent elevation [deg], strength [dB-Hz], trend [volts], sine, oscillation [volts], heights [m] and their spectrum of one arc."""
    k = truth.links
    e = k.elevation[ok] + bending(k.elevation[ok], 1010.0, 10.0)
    value = truth.reported_strength[ok, column]
    x, y = np.sin(e), 10.0 ** (value / 20.0)
    trend = np.polyval(np.polyfit(x - x.mean(), y, 4), x - x.mean())
    grid = np.arange(limits[0], limits[1], 0.005)
    return np.degrees(e), value, trend, x, y - trend, grid, _periodogram(x, y - trend, 2.0 * grid * k.frequency[ok[0], column] / C)


@look
def oscillation(data, elevation: tuple[float, float] = (5.0, 25.0)):
    """From the strength of one satellite to the height of the antenna above the surface, in three steps."""
    truth, k = data.truth, data.truth.links
    limits = _range(truth)
    sat, signal, i, ok = _best_arc(truth, elevation)
    e, value, trend, x, y, grid, spectrum = _steps(truth, ok, i, limits)
    order = np.argsort(x)
    fig = canvas(9.0, 3.1)
    a, b, c = fig.subplots(1, 3)
    a.plot(e[order], value[order], color=COLOURS[0], linewidth=1.5, label="strength")
    a.plot(e[order], 20.0 * np.log10(trend[order]), color=SOFT, linewidth=1.4, linestyle=(0, (6, 4)), label="its trend")
    a.set_title("1. Strength of the signal [dB-Hz]")
    a.set_xlabel("elevation [deg]")
    a.legend(loc="lower right")
    b.axhline(0.0, color=AXIS, linewidth=1.0)
    b.plot(x[order], y[order], color=COLOURS[0], linewidth=1.5)
    b.set_title("2. Without the trend, linear")
    b.set_xlabel("sine of the elevation")
    best = float(grid[int(np.argmax(spectrum))])
    true = float(np.nanmedian(k.notes["apparent-height"][ok]))
    c.plot(grid, spectrum, color=COLOURS[0], linewidth=1.5)
    c.axvline(true, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    c.plot(best, spectrum.max(), "o", color=COLOURS[0], markersize=8, markeredgecolor=PAPER, markeredgewidth=1.5)
    side = -1 if best > 0.6 * limits[1] else 1
    c.annotate(
        f"found {best:.2f} m\ntrue {true:.2f} m",
        (best, spectrum.max()),
        (8 * side, -4),
        textcoords="offset points",
        ha="left" if side > 0 else "right",
        va="top",
        fontsize=8.5,
        path_effects=[withStroke(linewidth=2.5, foreground=PAPER)],
    )
    c.set_ylim(0, spectrum.max() * 1.12)
    c.set_title("3. Frequency gives the height")
    c.set_xlabel("height above the surface [m]")
    for ax in (a, b, c):
        calm(ax, 5)
    begin, end = (str(k.epochs[k.epoch_index[ok[i]]])[11:16] for i in (0, -1))
    fig.suptitle(f"{name_of(sat[0])} {sat}, signal {signal}, {begin} to {end} GPS time", x=0.01, ha="left", fontsize=8.5, color=SOFT)
    return fig


def _common(truth) -> np.ndarray | None:
    """True height by epoch if it is the same for all satellites, None if it depends on the direction."""
    k = truth.links
    value = k.notes["apparent-height"]
    out = np.full(k.epochs.size, np.nan)
    for n, rows in enumerate(k.rows_of_epoch):
        v = value[rows][np.isfinite(value[rows])]
        if v.size:
            out[n] = np.median(v)
            if np.ptp(v) > 2e-3:
                return None
    return out


def arcs_with_truth(truth, elevation: tuple[float, float] = (5.0, 25.0)) -> list[tuple]:
    """(result, true height [m], whether it is above water) of every rising or setting satellite whose oscillation is clear."""
    k, limits = truth.links, _range(truth)
    rows_of = {}
    air = bending(k.elevation, 1010.0, 10.0)
    for sat, signal, _, ok in _arcs(truth, k.elevation + air, elevation, 20):
        rows_of[sat, signal, k.epochs[k.epoch_index[ok[ok.size // 2]]]] = ok
    out = []
    for a in reflector_heights(truth, elevation, limits, reported=True):
        rows = rows_of[a.satellite, a.signal, a.time]
        true = k.notes["apparent-height"][rows]
        if a.peak > 3.0 and a.height > limits[0] + 0.05 and np.isfinite(true).mean() > 0.8:
            wet = _wet(truth, rows)
            water = bool(np.mean(wet) > 0.5)
            out.append((a, float(np.nanmean(true[wet == water])), water))
    return out


@look
def heights(data, elevation: tuple[float, float] = (5.0, 25.0)):
    """Heights from all rising and setting satellites against the true ones, by the kind of the surface."""
    truth, k = data.truth, data.truth.links
    arcs = arcs_with_truth(truth, elevation)
    if not arcs:
        raise ValueError("no satellite rose or set while the reflections could be seen")
    table = k.notes.get("environment") or {}
    fig = canvas(9.0, 3.3)
    ax = fig.subplots()
    kinds = [(True, "water", COLOURS[0]), (False, "land" if "water_level" in table else "the surface", COLOURS[1])]
    kinds = [v for v in kinds if any(w == v[0] for *_, w in arcs)]
    kinds = [(*v[:2], c) for v, c in zip(kinds, COLOURS, strict=False)]
    marks = []
    for water, name, colour in kinds:
        mine = [(a, t) for a, t, w in arcs if w == water]
        if water:
            ax.plot(k.epochs, table["antenna_height"] - table["water_level"], color=BOTH, linewidth=1.6, zorder=1)
        elif (common := _common(truth)) is not None:
            ax.plot(k.epochs, common, color=BOTH, linewidth=1.6, zorder=1)
        else:  # it depends on the direction
            ax.plot([a.time for a, _ in mine], [t for _, t in mine], "_", color=BOTH, markersize=9, markeredgewidth=1.6, zorder=1)
        ax.plot([a.time for a, _ in mine], [a.height for a, _ in mine], "o", color=colour, markersize=5.5, markeredgecolor=PAPER, markeredgewidth=0.7, zorder=2)
        marks.append(Line2D([], [], color=colour, linestyle="", marker="o", markersize=7, label=f"found above {name}"))
    values = np.array([v for a, t, _ in arcs for v in (a.height, t)])
    low, high = np.percentile(values, [1, 99])
    ax.set_ylim(low - 0.15 * (high - low) - 0.05, high + 0.15 * (high - low) + 0.05)
    ax.set_ylabel("antenna above the surface [m]")
    clock(ax, k.epochs)
    legend(fig, [Line2D([], [], color=BOTH, linewidth=2.0, label="true"), *marks])
    return fig


@look
def street(simulation, receiver: str | None = None, epoch: int | None = None):
    """Buildings of the effect ``scene`` with the rays to the satellites at one ``epoch``, and the sky as the antenna sees it."""
    data = simulation[receiver] if receiver else simulation.first
    k = data.truth.links
    options = simulation.scenario.effect_options(data.config)
    if "scene" not in options:
        raise ValueError("the scenario has no effect 'scene'")
    effect = effects.create("scene", options["scene"])
    effect.prepare(simulation.world, data.config)
    s = effect.scene
    epoch = k.epochs.size // 2 if epoch is None else epoch
    way = s.local(k.receiver_xyz)
    rows = k.rows_of_epoch[epoch]
    here, u = way[epoch], s.local(s._xyz + k.direction[rows])
    hidden = k.notes["nlos"]
    faces = [np.asarray(f) for f, o in zip(s.faces, s.owner, strict=True) if o not in s._flat]
    near = [f for f in faces if np.linalg.norm(f[:, :2].mean(axis=0) - here[:2]) < 150.0]
    fig = canvas(9.0, 4.6)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0])
    ax = fig.add_subplot(grid[0], projection="3d")
    size = max([20.0, *(float(np.abs(f[:, :2] - here[:2]).max()) for f in near)])
    size = min(size, 90.0)
    if near:
        sun = np.array([0.55, -0.62, 0.56])
        tone = [0.62 + 0.3 * abs(float(np.cross(f[1] - f[0], f[2] - f[1]) @ sun / max(np.linalg.norm(np.cross(f[1] - f[0], f[2] - f[1])), 1e-9))) for f in near]
        ax.add_collection3d(Poly3DCollection(near, facecolors=[(t, t, t, 0.82) for t in tone], edgecolors=PAPER, linewidths=0.6))
    tall = max([10.0, *(float(f[:, 2].max()) for f in near)])
    if np.ptp(way, axis=0).max() > 1.0:
        ax.plot(*way.T, color=INK, linewidth=2.0)
    for j, d in enumerate(u):
        length = min(1.6 * tall / max(d[2], 0.05), 0.9 * size / max(np.hypot(d[0], d[1]), 1e-3)) * (1.0 - 0.14 * (j % 3))
        end, gone = here + length * d, hidden[rows][j]
        ax.plot(*np.array([here, end]).T, color=COLOURS[1] if gone else COLOURS[0], linewidth=1.4)
        ax.text(*end, k.names[rows][j], fontsize=7.5, color=SOFT)
    ax.plot(*here[:, None], "o", color=COLOURS[7], markersize=7, markeredgecolor=PAPER, markeredgewidth=1.0)
    ax.set_xlim(here[0] - size, here[0] + size)
    ax.set_ylim(here[1] - size, here[1] + size)
    ax.set_zlim(0, 1.6 * tall)
    ax.set_box_aspect((1, 1, 0.8 * tall / size), zoom=1.15)
    ax.view_init(elev=34, azim=-58)
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor(AXIS)
        axis._axinfo["grid"].update(color="#ececec", linewidth=0.6)
    ax.set_title(f"At {str(k.epochs[epoch])[11:19]} GPS time")
    sky = fig.add_subplot(grid[1], projection="polar")
    sky.set_theta_zero_location("N")
    sky.set_theta_direction(-1)
    r = 90.0 - np.degrees(k.elevation)
    for gone, colour in ((False, COLOURS[0]), (True, COLOURS[1])):
        sky.plot(k.azimuth[hidden == gone], r[hidden == gone], ".", color=colour, markersize=5, markeredgewidth=0)
    sky.set_rlim(0, 90)
    sky.set_rgrids([30, 60, 90], ["60°", "30°", ""], angle=22.5, fontsize=7.5, color=SOFT)
    sky.set_thetagrids([0, 90, 180, 270], ["N", "E", "S", "W"], color=SOFT)
    sky.spines["polar"].set_color(AXIS)
    sky.set_title("All epochs", loc="center", pad=12)
    legend(fig, [Line2D([], [], color=c, linewidth=2.2, label=n) for c, n in ((COLOURS[0], "satellite in view"), (COLOURS[1], "hidden behind a building"))])
    return fig
