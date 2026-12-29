"""The surroundings of an antenna in three dimensions, and what their reflections do to the observations: ground-based reflectometry (GNSS-IR).

A relief (:mod:`pygnsssim.environment.terrain`) carries covers: the ground, and patches with another surface, roughness or height.  The reflected wave is the sum over all
cells of the surface (:mod:`pygnsssim.environment.relief`), and is combined with the direct wave as in the effect ``multipath``.  On a plane with one smooth or
slightly rough cover the reflection at this plane is used directly, which is the same and faster.

The wave is computed at nodes along the path of every satellite.  Without the turns that belong to the detour at a plane near the surface it changes slowly; between the
nodes it is interpolated with cubic polynomials.  Above the elevation ``highest`` only the plane counts, because the zones of reflection are small and near the antenna.

Antenna
    Above bare soil the phase of the oscillation of the strength follows the moisture of the soil; the program gnssrefl uses 1.48 % of the volume for one degree.
    With an ideal turnstile the simulation has no such change.  The reflection coefficients of soil are nearly real; but the parts of right- and
    left-handed waves in the reflection change with the moisture, because the angle of Brewster does, and if the antenna receives left-handed waves with another phase,
    the phase of the sum changes.  With a quarter of a turn (``turn = -90``) the simulation follows the relation; this is the default.  It is a choice that fits a
    published result, not the measured property of an antenna; set ``turn`` or ``gain`` if you have one.

Everything that changes with time counts from the beginning of the campaign (``[scenario] origin``), so that the days of a long campaign can be computed one by one.

References
----------
* Nievinski and Larson (2014b): model of the strength
* Zavorotny et al. (2010): soil
* Bennett (1982): bending; its use in reflectometry: Santamaría-Gómez and Watson (2017)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from .ground_reflection import bending
from .multipath import Antenna, combine, reflect
from .relief import Cover, Grid, Horizon, Reflector, reach
from .terrain import Ground, Terrain, amount

#: distance of the nodes: change of the sine of the elevation, and of the azimuth [rad] at the horizon
NODE = 0.006, 0.02
#: longest time between two nodes [s]
PAUSE = 1800.0


class Patch:
    """An area with another surface: ``circle = [east, north, radius]``, ``polygon = [[east, north], ...]`` or ``sector = [from, to, nearest, farthest]`` [deg, m]."""

    def __init__(self, options: dict):
        options = dict(options)
        shapes = [k for k in ("circle", "polygon", "sector") if k in options]
        if len(shapes) != 1:
            raise ValueError("landscape: a patch needs one of circle, polygon and sector")
        self.kind, self.shape = shapes[0], np.asarray(options.pop(shapes[0]), dtype=float)
        right = {"circle": self.shape.shape == (3,), "sector": self.shape.shape == (4,), "polygon": self.shape.ndim == 2 and self.shape.shape[0] >= 3}
        if not right[self.kind]:
            raise ValueError(f"landscape: the {self.kind} of a patch has the wrong numbers")
        self.step = float(options.pop("step", 0.0))
        self.ground = _ground(options)

    def inside(self, x, y) -> np.ndarray:
        if self.kind == "circle":
            return np.hypot(x - self.shape[0], y - self.shape[1]) <= self.shape[2]
        if self.kind == "sector":
            a, r = np.degrees(np.arctan2(x, y)), np.hypot(x, y)
            return (np.mod(a - self.shape[0], 360.0) <= np.mod(self.shape[1] - self.shape[0], 360.0)) & (r >= self.shape[2]) & (r <= self.shape[3])
        out = np.zeros(np.shape(x), dtype=bool)
        for (x1, y1), (x2, y2) in zip(self.shape, np.roll(self.shape, -1, axis=0), strict=True):
            crosses = (y1 > y) != (y2 > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                out ^= crosses & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
        return out


def _ground(options: dict) -> dict:
    """Surface, roughness and correlation length of a cover."""
    options = {"surface": "wet soil", "roughness": 0.0, "length": 0.1, **options}
    wrong = set(options) - {"surface", "roughness", "length"}
    if wrong:
        raise ValueError(f"landscape: a surface has no setting {wrong.pop()!r}; available: length, roughness, surface")
    if float(options["length"]) <= 0.0:
        raise ValueError("landscape: the correlation length of the roughness must be positive")
    return {"surface": Ground(options["surface"]), "roughness": float(options["roughness"]), "length": float(options["length"])}


@register("landscape")
class Landscape(Effect):
    """Reflections from a surface in three dimensions around the antenna.

    ``height`` [m] of the antenna above the ground at its foot, in the forms of :func:`pygnsssim.environment.terrain.amount`; ``terrain``: slope, undulation, furrows
    or an elevation model, see :class:`pygnsssim.environment.terrain.Terrain`; ``ground``: ``{surface, roughness, length}`` with the surface as for
    :class:`pygnsssim.environment.terrain.Ground`, standard deviation and correlation length [m] of what is smaller than some centimetres; ``patches``: list of areas with
    other grounds, see :class:`Patch`; ``scattered``: with the random waves of the roughness; ``bending`` of the waves in the atmosphere with ``pressure`` [hPa] and
    ``temperature`` [deg C]; ``highest`` [deg]: elevation up to which the surface is looked at in detail; ``pattern``, ``shielding``, ``transition``, ``turn``, ``gain``:
    antenna, see :class:`pygnsssim.environment.multipath.Antenna` (``gain`` is its table); ``spacing``, ``bandwidth``: as for the effect ``multipath``; ``seed`` of the
    roughness.
    """

    stage = "environment"

    def __init__(self, height=2.0, terrain: dict | None = None, ground: dict | None = None, patches: list | None = None, scattered: bool = True, bending: bool = True,
                 pressure: float = 1010.0, temperature: float = 10.0, highest: float = 40.0, pattern: float = 1.0, shielding: float = 10.0, transition: float = 15.0,
                 turn: float = -90.0, gain: list | None = None, spacing: float = 5e-8, bandwidth: float = 4e7, seed: int = 1):
        self.height, self.options, self.ground = height, dict(terrain or {}), _ground(ground or {})
        self.patches = [Patch(p) for p in patches or []]
        self.scattered, self.bending, self.pressure, self.temperature = bool(scattered), bool(bending), float(pressure), float(temperature)
        self.highest, self.seed = float(highest), int(seed)
        table = None if gain is None else tuple(tuple(float(v) for v in row) for row in gain)
        self.antenna = Antenna(float(pattern), float(shielding), float(transition), table, float(turn))
        self.spacing, self.bandwidth = float(spacing), float(bandwidth)
        if np.any(amount(height, 0.0) <= 0):
            raise ValueError("landscape: the height of the antenna above the ground must be positive")
        self._shape = None
        self._known: dict = {}

    def prepare(self, world, receiver) -> None:
        options, place = dict(self.options), None
        if options.get("file") is not None:
            options["file"] = world.scenario.path(options["file"])
            marker = receiver.marker()
            if marker is not None:
                from pygnsslab.coords import ecef_to_geodetic

                place = tuple(float(np.degrees(v)) for v in ecef_to_geodetic(marker)[:2])
            world.files[options["file"].name] = _checksum(options["file"])
        self._shape = Terrain(**options, place=place)
        self._begin = float((world.scenario.start - world.scenario.origin).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        self._reflector = None
        self._known = {}

    # ---- the surface ---------------------------------------------------
    def relief(self, east, north) -> np.ndarray:
        """Height [m] of the surface with the steps of the patches."""
        z = self._shape(east, north)
        for p in self.patches:
            if p.step != 0.0:
                z = z + np.where(p.inside(east, north), p.step, 0.0)
        return z

    @property
    def simple(self) -> bool:
        """One plane with one cover and without scattered waves."""
        return self._shape.level and not self.patches and not (self.scattered and self.ground["roughness"] > 0.0)

    def _build(self, height: float) -> Reflector:
        """Cells and covers for an antenna at ``height`` above its foot."""
        far = reach(height, np.radians(3.0))
        details = list(self._shape.details)
        grid = Grid.around(height, far, details)
        grid.shape(self.relief)
        covers = [self.ground] + [p.ground for p in self.patches]
        if self.patches:
            grid.cover = np.zeros(grid.ring.size, dtype=int)
            for n, p in enumerate(self.patches, 1):
                grid.cover[p.inside(grid.east, grid.north)] = n
        level = self._shape.level and not any(p.step for p in self.patches)
        self._horizon = None if level else Horizon(self.relief, far, 0.25 * height)
        return Reflector(grid, [Cover(c["surface"].coefficients, c["roughness"], c["length"]) for c in covers], self.antenna, self._horizon, self.seed)

    def _plane_wave(self, enu, height, wavelength, time, plane, frame) -> np.ndarray:
        """Wave reflected at the plane, relative to the direct one and without the detour at a horizontal plane at ``height - plane[0]``."""
        normal = np.array([-plane[1], -plane[2], 1.0]) / np.sqrt(1.0 + plane[1] ** 2 + plane[2] ** 2)
        sine = enu @ normal
        out = np.zeros(len(enu), dtype=complex)
        above = height - plane[0]
        ok = np.flatnonzero((sine > 1e-3) & (above > 0.0))
        if ok.size:
            wave = reflect(enu[ok], [(normal, lambda s: self.ground["surface"].coefficients(s, float(wavelength), time[ok]))], np.full(ok.size, wavelength),
                           self.antenna, None if frame is None else frame[ok])
            rough = np.exp(-0.5 * (4.0 * np.pi * self.ground["roughness"] * sine[ok] / wavelength) ** 2)
            more = 2.0 * above[ok] * (normal[2] * sine[ok] - enu[ok, 2])
            out[ok] = wave * rough * np.exp(-2j * np.pi / wavelength * more)
        return out

    # ---- along the paths of the satellites -----------------------------
    def _waves(self, elevation, azimuth, seconds, height, wavelength, frame) -> tuple[np.ndarray, tuple]:
        """Slowly changing wave at the epochs of one pass, and the plane that it refers to."""
        middle = np.angle(np.mean(np.exp(1j * azimuth)))
        plane = self._shape.plane(float(np.median(height)), float(middle))
        enu = np.column_stack([np.cos(elevation) * np.sin(azimuth), np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])
        way = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(np.sin(elevation)) / NODE[0], np.angle(np.exp(1j * np.diff(azimuth))) * np.cos(elevation[1:]) / NODE[1])
                                               + np.diff(seconds) / PAUSE)])
        nodes = np.unique(np.searchsorted(way, np.linspace(0.0, way[-1], max(int(np.ceil(way[-1])) + 1, 2))).clip(0, way.size - 1))
        nodes = np.unique(np.concatenate([[0], nodes, [way.size - 1]]))
        flat = self._plane_wave(enu[nodes], height[nodes], wavelength, seconds[nodes], plane, None if frame is None else frame[nodes])
        if not self.simple:
            if self._reflector is None:
                self._reflector = self._build(float(np.median(height)))
            top = np.radians(self.highest)
            share = np.clip((elevation[nodes] - top) / np.radians(5.0) + 1.0, 0.0, 1.0)                  # of the plane: from five degrees below the limit
            low = np.flatnonzero(share < 1.0)
            if low.size:
                n = nodes[low]
                v = self._reflector.fields(elevation[n], azimuth[n], height[n], float(wavelength), seconds[n], plane, self.scattered, None if frame is None else frame[n])
                flat[low] = share[low] * flat[low] + (1.0 - share[low]) * v
        return _cubic(way[nodes], flat, way), plane

    def __call__(self, links, random) -> Contribution:
        code, phase, cn0 = (np.zeros(links.shape) for _ in range(3))
        begun = links.seconds + self._begin
        seconds = begun[links.epoch_index] + links.shift
        height = amount(self.height, seconds)
        e = links.elevation + (bending(links.elevation, self.pressure, self.temperature) if self.bending else 0.0)
        s = np.sin(e)
        lost = np.zeros(len(links), dtype=bool)
        if links.shift == 0.0:
            self._known = {}
            above = np.full(len(links), np.nan)
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            rows = rows[s[rows] > 1e-3]
            if not rows.size:
                continue
            for n, part in enumerate(np.split(rows, np.flatnonzero(np.diff(links.epoch_index[rows]) > max(1, 120.0 / _step(links.seconds))) + 1)):
                if part.size < 2:
                    continue
                frame = None if links.antenna_frame is None else links.antenna_frame[part]
                for i, signal in enumerate(links.signals[sat[0]]):
                    f = links.frequency[part[0], i]
                    if not np.isfinite(f):
                        continue
                    key = sat, n, round(f)
                    if key not in self._known:                                                         # a moment before and after the epoch the slow part is the same
                        self._known[key] = self._waves(e[part], links.azimuth[part], seconds[part], height[part], C / f, frame)
                    wave, plane = self._known[key]
                    if wave.size != part.size:                                                          # a satellite rises or sets within these milliseconds
                        continue
                    detour = 2.0 * (height[part] - plane[0]) * s[part]
                    code[part, i], phase[part, i], cn0[part, i] = combine(detour[:, None], wave[:, None], np.full(part.size, C / f), modulation(sat[0], signal),
                                                                          self.spacing, self.bandwidth)
                if links.shift == 0.0:
                    r = np.minimum((height[part] - plane[0]) / np.tan(e[part]), 1e4)
                    a = links.azimuth[part]
                    above[part] = height[part] - self.relief(r * np.sin(a), r * np.cos(a))
        if not self.simple and self._reflector is not None and self._horizon is not None:
            line = self._horizon.sky(float(np.median(height)))
            lost = e < line[np.round(links.azimuth / (2.0 * np.pi) * line.size).astype(int) % line.size]
        if links.shift == 0.0:
            links.notes["reflector-height"] = np.where(e < np.radians(90.0), above, np.nan)
            table = {"antenna_height": amount(self.height, begun)}
            for name, g in [("ground", self.ground)] + [(f"patch{n}", p.ground) for n, p in enumerate(self.patches, 1)]:
                water = g["surface"].water(begun)
                if water is not None:
                    table[f"moisture_{name}"] = water
            links.notes["environment"] = table
        return Contribution(code=code, phase=phase, cn0=cn0, lost=lost)


def _step(seconds: np.ndarray) -> float:
    return float(np.median(np.diff(seconds))) if seconds.size > 1 else 1.0


def _checksum(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cubic(x: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Interpolation with cubic polynomials whose slopes at the nodes come from the neighbours."""
    if x.size < 3:
        return np.interp(at, x, y.real) + 1j * np.interp(at, x, y.imag)
    slope = np.gradient(y, x)
    k = np.clip(np.searchsorted(x, at, side="right") - 1, 0, x.size - 2)
    h = x[k + 1] - x[k]
    u = (at - x[k]) / h
    return ((1 + 2 * u) * (1 - u) ** 2 * y[k] + u * (1 - u) ** 2 * h * slope[k] + u**2 * (3 - 2 * u) * y[k + 1] + u**2 * (u - 1) * h * slope[k + 1])
