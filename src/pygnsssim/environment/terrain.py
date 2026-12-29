"""Terrain and soil around an antenna: heights from a slope, a file, random undulation or furrows, and soil whose moisture changes with time and depth.

Undulation
    A random surface with the standard deviation s and the correlation length L: a sum of plane waves with random directions and phases, whose wave numbers follow from
    the spectrum of the correlation function, ``exp(-(x / L)^2)`` ("gaussian") or ``exp(-x / L)`` ("exponential", rougher at small scales).
Moisture
    After rain the upper soil dries exponentially (McColl et al., 2017)::

        w(t) = mean + sum over the rains of  size exp(-(t - t0) / decay)

    With depth it changes from the value at the surface to that of the soil below, ``w(z) = deep + (w - deep) exp(-z / scale)``.  The waves reflected from all depths add
    up; the coefficient of the profile follows from many thin layers, from the lowest one upwards (Zavorotny et al., 2010).

References
----------
* McColl et al. (2017): drying of the soil after rain
* Zavorotny et al. (2010): reflection from soil whose moisture changes with depth
* Olson (2021): surfaces with Gaussian and exponential correlation
* ITU-R P.527 (2021): permittivity of soils, in :mod:`pygnsssim.environment.surfaces`

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pygnsslab.constants import C

from .multipath import fresnel
from .surfaces import permittivity

DAY = 86400.0
#: sines of the grazing angle in the tables of coefficients, and steps of the moisture
SINES = np.sin(np.radians(np.concatenate([np.arange(0.0, 45.0, 0.25), np.arange(45.0, 90.5, 0.5)])))
STEP = 0.0005


def later(value):
    """The part of an amount that is known before the scenario: without a file and tidal constituents, see :func:`pygnsssim.environment.water.resolve`."""
    return {k: v for k, v in value.items() if k not in ("file", "constituents")} if isinstance(value, dict) else value


def amount(value, seconds) -> np.ndarray:
    """A number that may change with time.

    ``value``: a number; rows [seconds, value], linear in between; or a table with ``mean``, ``tides``, rows [amplitude, period [h], phase [deg]] of cosines,
    ``pulses``, rows [seconds, size, decay [days]] of jumps that decay exponentially, ``storms``, rows [seconds of the peak, size, duration [h] at half of the size]
    with the shape of a bell, ``growth``, rows [seconds at half of the size, size, days from a tenth to nine tenths of it] of logistic curves (a negative size: harvest,
    withering), and ``rows`` [seconds, value], which are added up.
    """
    s = np.asarray(seconds, dtype=float)
    if isinstance(value, dict):
        wrong = set(value) - {"mean", "tides", "pulses", "storms", "growth", "rows"}
        if wrong:
            raise ValueError(f"a value that changes with time has mean, tides, pulses, storms, growth and rows, not {wrong.pop()!r}")
        out = np.full(s.shape, float(value.get("mean", 0.0)))
        for size, period, phase in value.get("tides", []):
            out = out + float(size) * np.cos(2.0 * np.pi * s / (3600.0 * float(period)) - np.radians(float(phase)))
        for start, size, decay in value.get("pulses", []):
            age = s - float(start)
            out = out + np.where(age >= 0.0, float(size) * np.exp(-np.maximum(age, 0.0) / (DAY * float(decay))), 0.0)
        for middle, size, duration in value.get("storms", []):
            out = out + float(size) * np.exp(-4.0 * np.log(2.0) * ((s - float(middle)) / (3600.0 * float(duration))) ** 2)
        for middle, size, days in value.get("growth", []):
            out = out + float(size) / (1.0 + np.exp(np.clip(-2.0 * np.log(9.0) * (s - float(middle)) / (DAY * float(days)), -500.0, 500.0)))
        if value.get("rows"):
            out = out + amount(value["rows"], s)
        return out
    if np.ndim(value) == 2:
        table = np.asarray(value, dtype=float)
        return np.interp(s, table[:, 0], table[:, 1])
    return np.full(s.shape, float(value))


# ---- heights ---------------------------------------------------------------------------------------
class Terrain:
    """Height [m] against the foot of the antenna as a function of east and north [m].

    ``slope`` [%] with the direction ``aspect`` [deg] in which it falls; ``undulation``: ``{rms, length, correlation, seed}``; ``furrows``: ``{depth, spacing, azimuth}``
    [m, m, deg], cosine waves whose rows run in the direction ``azimuth``; ``file``: a digital elevation model, see :func:`read_heights`, with ``origin``, its
    coordinates of the antenna (default: its middle; geographic models: the position of the receiver).
    """

    def __init__(self, slope: float = 0.0, aspect: float = 180.0, undulation: dict | None = None, furrows: dict | None = None, file=None, origin: list | None = None,
                 place: tuple[float, float] | None = None):
        a = np.radians(float(aspect))
        self.tilt = -0.01 * float(slope) * np.array([np.sin(a), np.cos(a)])
        self.details: list[tuple[float, float]] = []
        self._waves = self._furrows = self._model = None
        if undulation:
            u = {"rms": 0.05, "length": 5.0, "correlation": "gaussian", "seed": 1, **undulation}
            _known(u, {"rms", "length", "correlation", "seed"}, "undulation")
            self._waves = _random_waves(float(u["rms"]), float(u["length"]), str(u["correlation"]), int(u["seed"]))
            self.details.append((float(u["length"]), float(u["rms"])))
        if furrows:
            f = {"depth": 0.1, "spacing": 0.75, "azimuth": 0.0, **furrows}
            _known(f, {"depth", "spacing", "azimuth"}, "furrows")
            a = np.radians(float(f["azimuth"]))
            self._furrows = 0.5 * float(f["depth"]), 2.0 * np.pi / float(f["spacing"]) * np.array([np.cos(a), -np.sin(a)])
            self.details.append((0.6 * float(f["spacing"]), 0.35 * float(f["depth"])))
        if file is not None:
            self._model = Heights(*read_heights(file), origin, place)
            self.details.append((5.0 * self._model.step, max(self._model.texture, 1e-3)))
        self._zero = 0.0
        self._zero = float(self(np.zeros(1), np.zeros(1))[0])

    @property
    def level(self) -> bool:
        """Whether the terrain is a plane."""
        return self._waves is None and self._furrows is None and self._model is None

    def __call__(self, east, north) -> np.ndarray:
        x, y = np.asarray(east, dtype=float), np.asarray(north, dtype=float)
        z = self.tilt[0] * x + self.tilt[1] * y - self._zero
        if self._waves is not None:
            z = z + _sum_of_waves(x, y, *self._waves)
        if self._furrows is not None:
            size, k = self._furrows
            z = z + size * np.cos(k[0] * x + k[1] * y)
        if self._model is not None:
            z = z + self._model(x, y)
        return z

    def plane(self, antenna: float, azimuth: float, width: float = 0.35, lowest: float = 0.08, highest: float = 0.6, dry=None) -> tuple[float, float, float]:
        """Plane (height at the foot, slopes to the east and north) near the terrain where satellites in the direction ``azimuth`` [rad] are reflected.

        ``dry(x, y)``: weight of the places, for land that ends at a shore.
        """
        if self.level:
            return (0.0, float(self.tilt[0]), float(self.tilt[1]))
        out = (0.0, 0.0, 0.0)
        for _ in range(3):                                                                    # the region depends on the height above the plane
            h = max(antenna - out[0], 0.3 * antenna, 0.1)
            r = np.geomspace(h / np.tan(highest), h / np.tan(lowest), 24)[:, None]
            a = azimuth + np.linspace(-width, width, 13)
            x, y = (r * np.sin(a)).ravel(), (r * np.cos(a)).ravel()
            z = self(x, y)
            w = 1.0 / np.broadcast_to(r, (24, 13)).ravel()
            if dry is not None:
                w = w * (dry(x, y) + 1e-6)
            m = np.column_stack([np.ones(x.size), x, y]) * w[:, None]
            scale = np.diag([0.0, 0.02 * h, 0.02 * h])                                        # a weak hold on small slopes, for models that end nearby
            fit = np.linalg.lstsq(np.vstack([m, scale]), np.append(z * w, np.zeros(3)), rcond=None)[0]
            out = tuple(float(v) for v in fit)
        return out


def _known(options: dict, names: set, what: str) -> None:
    wrong = set(options) - names
    if wrong:
        raise ValueError(f"{what}: unknown setting {wrong.pop()!r}; available: {', '.join(sorted(names))}")


def _random_waves(rms: float, length: float, correlation: str, seed: int, number: int = 240) -> tuple:
    """Wave numbers (n, 2), phases and amplitude of a random surface."""
    rng = np.random.default_rng([seed, 5])
    if correlation == "gaussian":
        k = rng.normal(0.0, np.sqrt(2.0) / length, size=(number, 2))
    elif correlation == "exponential":
        # share of the variance with smaller wave numbers: 1 - (1 + (k L)^2)^(-1/2); structures below a tenth of the length are left to the roughness
        size = np.minimum(np.sqrt(rng.uniform(size=number) ** -2.0 - 1.0), 20.0) / length
        turn = rng.uniform(0.0, 2.0 * np.pi, size=number)
        k = np.column_stack([size * np.cos(turn), size * np.sin(turn)])
    else:
        raise ValueError(f"undulation: unknown correlation {correlation!r}; 'gaussian' or 'exponential'")
    return k, rng.uniform(0.0, 2.0 * np.pi, size=number), rms * np.sqrt(2.0 / number)


def _sum_of_waves(x, y, k, phase, size) -> np.ndarray:
    out = np.zeros(np.broadcast(x, y).shape)
    for (a, b), p in zip(k, phase, strict=True):
        out += np.cos(a * x + b * y + p)
    return size * out


class Heights:
    """Heights on a regular grid, linear in between and constant outside."""

    def __init__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, origin=None, place=None):
        geographic = np.max(np.abs(x)) <= 360.0 and np.max(np.abs(y)) <= 90.0 and np.median(np.diff(x)) < 0.05
        if origin is None:
            origin = (place[1], place[0]) if geographic and place is not None else (0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1]))
        if not (x[0] <= origin[0] <= x[-1] and y[0] <= origin[1] <= y[-1]):
            raise ValueError(f"the antenna at {origin[0]:g}, {origin[1]:g} is outside the elevation model ({x[0]:g} to {x[-1]:g}, {y[0]:g} to {y[-1]:g})")
        scale = (np.radians(1.0) * 6378137.0 * np.cos(np.radians(origin[1])), np.radians(1.0) * 6371000.0) if geographic else (1.0, 1.0)
        self.x, self.y, self.z = (x - origin[0]) * scale[0], (y - origin[1]) * scale[1], z
        self.step = float(min(np.median(np.diff(self.x)), np.median(np.diff(self.y))))
        self.texture = float(np.nanstd(np.diff(z, 2, axis=0))) / np.sqrt(6.0) if z.shape[0] > 2 else 0.0

    def __call__(self, east, north) -> np.ndarray:
        x, y = np.clip(east, self.x[0], self.x[-1]), np.clip(north, self.y[0], self.y[-1])
        i = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, self.x.size - 2)
        j = np.clip(np.searchsorted(self.y, y, side="right") - 1, 0, self.y.size - 2)
        u, v = (x - self.x[i]) / (self.x[i + 1] - self.x[i]), (y - self.y[j]) / (self.y[j + 1] - self.y[j])
        z = self.z
        return (1 - v) * ((1 - u) * z[j, i] + u * z[j, i + 1]) + v * ((1 - u) * z[j + 1, i] + u * z[j + 1, i + 1])


def read_heights(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A digital elevation model: coordinates of the columns (ascending), of the rows (ascending), and heights [m] (rows, columns).

    ESRI ASCII grid (``.asc``), points on a regular grid (``.xyz``, ``.csv``, ``.txt``: three columns x, y, z), or a NumPy archive (``.npz`` with x, y, z).  Other
    formats, such as GeoTIFF, are converted with ``gdal_translate -of AAIGrid model.tif model.asc``.
    """
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as data:
            x, y, z = data["x"], data["y"], data["z"]
    elif path.suffix == ".asc":
        head, lines = {}, path.read_text(encoding="ascii").split("\n")
        while lines and lines[0].split() and lines[0].split()[0][0].isalpha():
            key, value = lines.pop(0).split()[:2]
            head[key.lower()] = float(value)
        z = np.array(" ".join(lines).split(), dtype=float).reshape(int(head["nrows"]), int(head["ncols"]))
        dx, dy = head.get("dx", head.get("cellsize")), head.get("dy", head.get("cellsize"))
        x0, y0 = (head[f"{a}llcenter"] if f"{a}llcenter" in head else head[f"{a}llcorner"] + 0.5 * d for a, d in (("x", dx), ("y", dy)))
        z = np.where(z == head.get("nodata_value", -9999.0), np.nan, z)[::-1]
        x, y = x0 + dx * np.arange(z.shape[1]), y0 + dy * np.arange(z.shape[0])
    elif path.suffix in (".xyz", ".csv", ".txt"):
        rows = np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None, comments="#", ndmin=2)
        x, y = np.unique(rows[:, 0]), np.unique(rows[:, 1])
        z = np.full((y.size, x.size), np.nan)
        z[np.searchsorted(y, rows[:, 1]), np.searchsorted(x, rows[:, 0])] = rows[:, 2]
    else:
        raise ValueError(f"{path.name}: unknown format of an elevation model; .asc, .xyz, .csv, .txt or .npz (GeoTIFF: gdal_translate -of AAIGrid)")
    if z.shape[0] < 2 or z.shape[1] < 2:
        raise ValueError(f"{path.name}: an elevation model needs at least two rows and columns")
    if np.isnan(z).any():
        raise ValueError(f"{path.name}: {np.isnan(z).sum()} heights are missing; fill the gaps or cut the model")
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)


# ---- surface ---------------------------------------------------------------------------------------
def stack(sine, wavelength: float, layers: list[tuple], below) -> tuple[np.ndarray, np.ndarray]:
    """Reflection coefficients (horizontal, vertical) of ``layers``, pairs (permittivity, thickness [m]) from the top, on a medium with the permittivity ``below``.

    A pair (along the surface, across it) in place of a permittivity describes a medium with vertical structures.  A third number of a layer is the standard deviation of
    its thickness [m] from place to place: what comes from below loses a part of its regular wave.
    """
    s = np.asarray(sine, dtype=float)
    k, square = 2.0 * np.pi / wavelength, 1.0 - s**2

    def root(along, across, vertical):
        z = np.sqrt(along - square * (along / across if vertical else 1.0) + 0j)
        return np.where(z.imag > 0, -z, z)                                                    # the wave decays downwards: exp(+i omega t)

    media = [(m[0] if isinstance(m[0], tuple) else (m[0], m[0]), m[1], m[2] if len(m) > 2 else 0.0) for m in [(1.0, None), *layers, (below, None)]]
    out = []
    for vertical in (False, True):
        z = [s + 0j] + [root(*m[0], vertical) for m in media[1:]]
        total = None
        for i in range(len(media) - 2, -1, -1):
            a, b = media[i][0][0], media[i + 1][0][0]
            r = (b * z[i] - a * z[i + 1]) / (b * z[i] + a * z[i + 1]) if vertical else (z[i] - z[i + 1]) / (z[i] + z[i + 1])
            if total is not None:
                p = total * np.exp(-2j * k * z[i + 1] * media[i + 1][1] - 0.5 * (2.0 * k * z[i + 1].real * media[i + 1][2]) ** 2)
                r = (r + p) / (1.0 + r * p)
            total = r
        out.append(total)
    return out[0], out[1]


class Ground:
    """Reflection coefficients of a surface that may change with time.

    ``surface``: as for the effect ``multipath``.  Soil, ``{kind = "soil"}``, has besides ``texture`` and ``temperature``: ``moisture`` [m^3/m^3] at the surface, in all
    forms of :func:`amount`; ``deep``: moisture of the soil below, in the same forms (default: as at the surface), and ``scale`` [m], depth in which it is approached;
    ``temperature`` [deg C] is an amount as well: below zero the soil freezes.
    """

    #: moistures are limited to this range
    LIMITS = 0.01, 0.55

    def __init__(self, surface="wet soil"):
        self.surface, self.moisture = surface, None
        if isinstance(surface, dict) and surface.get("kind") == "soil":
            options = dict(surface)
            self.moisture, self.deep, self.scale = options.pop("moisture", 0.15), options.pop("deep", None), float(options.pop("scale", 0.05))
            self.temperature = options.pop("temperature", 15.0)
            self.options = options
            if self.scale <= 0.0:
                raise ValueError("soil: the scale of the depth must be positive")
        self._known: dict = {}
        if self.moisture is None or all(later(v) == v for v in (self.moisture, self.deep, self.temperature)):
            self.coefficients(np.array([0.5]), 0.19, np.zeros(1))                              # explains mistakes at once

    def prepare(self, scenario, files: dict | None = None) -> None:
        """Reads the files of moisture and temperature."""
        from .water import resolve

        if self.moisture is not None:
            self.moisture, self.deep, self.temperature = (resolve(v, scenario, files) for v in (self.moisture, self.deep, self.temperature))

    def water(self, seconds) -> np.ndarray | None:
        """Moisture at the surface [m^3/m^3], None for other surfaces than soil."""
        return None if self.moisture is None else np.clip(amount(self.moisture, seconds), *self.LIMITS)

    def coefficients(self, sine, wavelength: float, time) -> tuple[np.ndarray, np.ndarray]:
        """Both coefficients for arrays (n,) of the sine of the grazing angle and of the time [s]."""
        f = C / wavelength
        if self.moisture is None:
            key = round(f)
            if key not in self._known:
                self._known[key] = complex(permittivity(self.surface, f))
            return fresnel(sine, self._known[key])
        # moistures in steps of 0.0005, tables for each of them
        sine, time = np.asarray(sine, dtype=float), np.broadcast_to(time, np.shape(sine))
        times, back = np.unique(time, return_inverse=True)
        top = np.round(self.water(times) / STEP).astype(int)
        deep = top if self.deep is None else np.round(np.clip(amount(self.deep, times), *self.LIMITS) / STEP).astype(int)
        warm = np.round(10.0 * amount(self.temperature, times)).astype(int)
        kinds, kind = np.unique(np.column_stack([top, deep, warm]), axis=0, return_inverse=True)
        horizontal, vertical = np.empty(sine.size, dtype=complex), np.empty(sine.size, dtype=complex)
        which = kind.ravel()[back.ravel()]
        for n, (a, b, c) in enumerate(kinds):
            use = which == n
            h, v = self._table(int(a), int(b), int(c), f)
            horizontal[use], vertical[use] = np.interp(sine[use], SINES, h), np.interp(sine[use], SINES, v)
        return horizontal, vertical

    def _table(self, top: int, deep: int, warm: int, f: float) -> tuple[np.ndarray, np.ndarray]:
        """Coefficients at the sines :data:`SINES` for moistures in steps of :data:`STEP` and temperatures in tenths of degrees."""
        key = top, deep, warm, round(f)
        if key not in self._known:
            layers, below = self._soil(top, deep, warm, f)
            self._known[key] = stack(SINES, C / f, layers, below) if layers else fresnel(SINES, below)
        return self._known[key]

    def _soil(self, top: int, deep: int, warm: int, f: float) -> tuple[list[tuple], complex]:
        if top == deep:
            return [], self._permittivity(top * STEP, 0.1 * warm, f)
        step = 0.004
        depth = np.arange(0.5 * step, 4.0 * self.scale, step)
        water = STEP * (deep + (top - deep) * np.exp(-depth / self.scale))
        return [(self._permittivity(float(w), 0.1 * warm, f), step) for w in water], self._permittivity(deep * STEP, 0.1 * warm, f)

    def profile(self, wavelength: float, seconds: float) -> tuple[list[tuple], complex]:
        """Layers (permittivity, thickness) of the ground from the surface downwards, and the permittivity below them."""
        f = C / wavelength
        if self.moisture is None:
            return [], complex(permittivity(self.surface, f))
        t = np.asarray(float(seconds))
        top = int(np.round(self.water(t) / STEP))
        deep = top if self.deep is None else int(np.round(np.clip(amount(self.deep, t), *self.LIMITS) / STEP))
        return self._soil(top, deep, int(np.round(10.0 * amount(self.temperature, t))), f)

    def _permittivity(self, water: float, temperature: float, f: float) -> complex:
        return complex(permittivity({**self.options, "kind": "soil", "moisture": water, "temperature": temperature}, f))
