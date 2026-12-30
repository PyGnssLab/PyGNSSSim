"""The surroundings of an antenna in three dimensions, and what their reflections do to the observations: ground-based reflectometry (GNSS-IR).

A relief (:mod:`pygnsssim.environment.terrain`) carries covers: the ground, and patches with another surface, roughness or height.  The reflected wave is the sum over all
cells of the surface (:mod:`pygnsssim.environment.relief`), and is combined with the direct wave as in the effect ``multipath``.  On a plane with one smooth or
slightly rough cover the reflection at this plane is used directly, which is the same and faster.

Water (:mod:`pygnsssim.environment.water`) covers all places that are lower than its level.  Land and water are two sums with their own planes of reference, so that both
reflections at a shore are right; a cell at the shore belongs to both by its share under water, which moves with the tide.  Waves weaken the reflection from the water and
let it fluctuate.  Ships, piers and buildings (:mod:`pygnsssim.environment.structures`) hide parts of the surface and direct waves, and reflect themselves.

The wave is computed at nodes along the path of every satellite.  Without the turns that belong to the detour at a plane near the surface it changes slowly; between the
nodes it is interpolated with cubic polynomials.  Above the elevation ``highest`` only the plane counts, because the zones of reflection are small and near the antenna.

Antenna
    What the moisture of the soil does to the oscillation of the strength, and how far the height that it gives is from the true one, depends on the response of the
    antenna to waves from below, for both polarisations and with their phases.  The default ``antenna = "geodetic"`` was computed from the construction of a geodetic
    antenna, see ``validation/antennas.py``, and not adjusted to relations of reflectometry.  Its phases above the horizon agree with a
    calibration; heights above the sea are probably moved too far.  ``"patch-10"``, ``"patch-15"`` and ``"patch-20"`` are small antennas on metal plates with these
    diameters in centimetres; for them even the sign of the relation between moisture and phase depends on the plate.  ``"turnstile"`` is the ideal antenna of older
    versions with its settings.  ``gain`` takes measured responses.

Everything that changes with time counts from the beginning of the campaign (``[scenario] origin``), so that the days of a long campaign can be computed one by one.

References
----------
* Nievinski and Larson (2014b): model of the strength
* Zavorotny et al. (2010): soil
* Bennett (1982): bending; its use in reflectometry: Santamaría-Gómez and Watson (2017)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import inspect

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from .ground_reflection import bending
from .layers import Canopy, Covering, Snow
from .multipath import antenna_of, combine, reflect
from .relief import Cover, Grid, Horizon, Reflector, reach, zones_for
from .structures import Box
from .terrain import Ground, Terrain, amount, later
from .water import Water, glitter, resolve

#: distance of the nodes: change of the sine of the elevation, and of the azimuth [rad] at the horizon
NODE = 0.006, 0.02
#: longest time between two nodes [s]
PAUSE = 1800.0
#: change of the strength [dB] at which a signal behind a structure is lost
LEAST = -25.0


class Shape:
    """An area: ``circle = [east, north, radius]``, ``polygon = [[east, north], ...]`` or ``sector = [from, to, nearest, farthest]`` [deg, m]; taken from ``options``."""

    def __init__(self, options: dict, what: str = "patch"):
        shapes = [k for k in ("circle", "polygon", "sector") if k in options]
        if len(shapes) != 1:
            raise ValueError(f"landscape: a {what} needs one of circle, polygon and sector")
        self.kind, self.shape = shapes[0], np.asarray(options.pop(shapes[0]), dtype=float)
        right = {"circle": self.shape.shape == (3,), "sector": self.shape.shape == (4,), "polygon": self.shape.ndim == 2 and self.shape.shape[0] >= 3}
        if not right[self.kind]:
            raise ValueError(f"landscape: the {self.kind} of a {what} has the wrong numbers")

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


class Patch(Shape):
    """An area, see :class:`Shape`, with another ``surface``, ``roughness``, ``length`` and ``canopy``, and a ``step`` [m] of its height."""

    def __init__(self, options: dict):
        options = dict(options)
        super().__init__(options)
        self.step = float(options.pop("step", 0.0))
        self.ground = _ground(options)


def _ground(options: dict) -> dict:
    """Surface, roughness and correlation length of a cover, and the plants on it."""
    options = {"surface": "wet soil", "roughness": 0.0, "length": 0.1, "canopy": None, **options}
    wrong = set(options) - {"surface", "roughness", "length", "canopy"}
    if wrong:
        raise ValueError(f"landscape: a surface has no setting {wrong.pop()!r}; available: canopy, length, roughness, surface")
    if float(options["length"]) <= 0.0:
        raise ValueError("landscape: the correlation length of the roughness must be positive")
    canopy = None if options["canopy"] is None else _made(Canopy, options["canopy"], "canopy")
    return {"surface": Ground(options["surface"]), "roughness": float(options["roughness"]), "length": float(options["length"]), "canopy": canopy}


@register("landscape")
class Landscape(Effect):
    """Reflections from a surface in three dimensions around the antenna.

    ``height`` [m] of the antenna above the ground at its foot, in the forms of :func:`pygnsssim.environment.terrain.amount`; ``terrain``: slope, undulation, furrows
    or an elevation model, see :class:`pygnsssim.environment.terrain.Terrain`; ``ground``: ``{surface, roughness, length, canopy}`` with the surface as for
    :class:`pygnsssim.environment.terrain.Ground`, standard deviation and correlation length [m] of what is smaller than some centimetres, and plants, see
    :class:`pygnsssim.environment.layers.Canopy`; ``patches``: list of areas with other grounds, see :class:`Patch`; ``snow`` on all land, see
    :class:`pygnsssim.environment.layers.Snow`; ``water``: sea or lake with tides, surges, waves and a coast, see :class:`pygnsssim.environment.water.Water`;
    ``structures``: list of ships, piers and buildings, see :class:`pygnsssim.environment.structures.Box`; ``scattered``: with the random waves of the roughness and of
    the sea; ``bending`` of the waves in the atmosphere with ``pressure`` [hPa] and ``temperature`` [deg C]; ``highest`` [deg]: elevation up to which land without
    water and structures is
    looked at in detail; ``antenna``: ``"geodetic"``, ``"patch-10"``, ``"patch-15"``, ``"patch-20"`` or ``"turnstile"``; ``pattern``, ``shielding``,
    ``transition``, ``turn``: settings of the turnstile, which select it; ``gain``: table of a measured antenna, see
    :class:`pygnsssim.environment.multipath.Antenna`; ``spacing``, ``bandwidth``: as for the effect ``multipath``; ``seed`` of the roughness.
    """

    stage = "environment"

    def __init__(self, height=2.0, terrain: dict | None = None, ground: dict | None = None, patches: list | None = None, snow: dict | None = None,
                 water: dict | None = None, structures: list | None = None, scattered: bool = True, bending: bool = True, pressure: float = 1010.0,
                 temperature: float = 10.0, highest: float = 40.0, antenna: str | None = None, pattern: float | None = None, shielding: float | None = None,
                 transition: float | None = None, turn: float | None = None, gain: list | None = None, spacing: float = 5e-8, bandwidth: float = 4e7, seed: int = 1):
        self.height, self.options, self.ground = height, dict(terrain or {}), _ground(ground or {})
        self.patches = [Patch(p) for p in patches or []]
        self.snow = None if snow is None else _made(Snow, snow, "snow")
        for g in self._grounds():
            g["cover"] = Covering(g["surface"], g["canopy"], self.snow)
        self.water = None if water is None else _made(Water, water, "water")
        self.structures = [_made(Box, b, "structures") for b in structures or []]
        self.scattered, self.bending, self.pressure, self.temperature = bool(scattered), bool(bending), float(pressure), float(temperature)
        self.highest, self.seed = float(highest), int(seed)
        ideal = antenna == "turnstile" or (antenna is None and any(v is not None for v in (pattern, shielding, turn)))
        if ideal and gain is None and transition is None:
            transition = 15.0                                                                          # a sudden change at the horizon disturbs the sum over the cells
        self.antenna = antenna_of(antenna, "geodetic", pattern, shielding, transition, turn, gain)
        self.spacing, self.bandwidth = float(spacing), float(bandwidth)
        if np.any(amount(later(height), 0.0) <= 0):
            raise ValueError("landscape: the height of the antenna above the ground must be positive")
        if any(b.base == "water" for b in self.structures) and self.water is None:
            raise ValueError("landscape: a structure with base = 'water' needs water")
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
        self.height = resolve(self.height, world.scenario, world.files)
        for g in self._grounds():
            g["surface"].prepare(world.scenario, world.files)
            if g["canopy"] is not None:
                g["canopy"].prepare(world.scenario, world.files)
        if self.snow is not None:
            self.snow.prepare(world.scenario, world.files)
        if self.water is not None:
            self.water.prepare(world.scenario, world.files)
        for b in self.structures:
            middle = b.center if b.center is not None else b.track[:, 1:].mean(axis=0)
            b.floor = float(self.relief(np.array([middle[0]]), np.array([middle[1]]))[0])
        self._reflector = self._horizon = self._over = None
        self._seas: dict = {}
        self._known = {}

    def _grounds(self) -> list[dict]:
        return [self.ground] + [p.ground for p in self.patches]

    def _rise(self, seconds) -> np.ndarray:
        """Height [m] of the snow on the land."""
        return np.zeros(np.shape(seconds)) if self.snow is None else self.snow.depth(seconds)

    # ---- the surface ---------------------------------------------------
    def relief(self, east, north) -> np.ndarray:
        """Height [m] of the land with the steps of the patches and the beach, also below the water."""
        z = self._shape(east, north)
        for p in self.patches:
            if p.step != 0.0:
                z = z + np.where(p.inside(east, north), p.step, 0.0)
        if self.water is not None and self.water.coast is not None:
            z = z - self.water.coast.fall(east, north)
        return z

    def _bed(self, east, north) -> np.ndarray:
        """As :meth:`relief`, with the bottom of the water behind vertical shores."""
        z = self.relief(east, north)
        if self.water is not None and self.water.coast is not None:
            z = z - self.water.coast.depth * self.water.coast.share(east, north)
        return z

    def wet(self, east, north, level) -> np.ndarray:
        """1 where places are covered by water at this ``level``, else 0."""
        if self.water is None:
            return np.zeros(np.broadcast(east, level).shape)
        return np.ones(np.broadcast(east, level).shape) if self.open else (self._bed(east, north) < level).astype(float)

    @property
    def simple(self) -> bool:
        """One plane with one cover and without scattered waves."""
        return (self._shape.level and not self.patches and self.water is None and not self.structures and not (self.scattered and self.ground["roughness"] > 0.0))

    @property
    def open(self) -> bool:
        """Water everywhere."""
        return self.water is not None and self.water.coast is None and self._shape.level and not np.any(self._shape.tilt) and not self.patches

    def _level(self, seconds) -> np.ndarray:
        return np.full(np.shape(seconds), -np.inf) if self.water is None else self.water.level(seconds)

    def _look(self, height: float, far: float, level: float) -> None:
        """Horizons: of the land with the bottom of the water, and of what is above the water."""
        if self._horizon is not None or self.open or (self._shape.level and self.water is None and not any(p.step for p in self.patches)):
            return
        first = 0.25 * height if self.water is None else min(0.25 * height, 0.5)
        self._horizon = Horizon(self._bed, far, first)
        if self.water is not None:
            self._over = Horizon(lambda x, y: np.maximum(self._bed(x, y), level), far, first)

    def _build(self, height: float, level: float) -> Reflector:
        """Cells and covers of the land for an antenna at ``height`` above its foot."""
        details = list(self._shape.details)
        beach = 0.0 if self.water is None or self.water.coast is None else self.water.coast.beach
        zones = zones_for(details + ([(np.sqrt(2.0), beach)] if beach else []))
        far = reach(height, np.radians(3.0), zones=zones[1])
        grid = Grid.around(height, far, details)
        grid.shape(self.relief)
        covers = [self.ground] + [p.ground for p in self.patches]
        if self.patches:
            grid.cover = np.zeros(grid.ring.size, dtype=int)
            for n, p in enumerate(self.patches, 1):
                grid.cover[p.inside(grid.east, grid.north)] = n
        self._look(height, far, level)
        out = Reflector(grid, [Cover(c["cover"].coefficients, c["roughness"], c["length"]) for c in covers], self.antenna, self._horizon, self.seed, zones)
        out.shore = self._shore(grid)
        return out

    def _shore(self, grid: Grid) -> tuple:
        """For every cell: height, change of the height within it, and its share behind a vertical shore."""
        change = np.maximum(np.abs(grid.outward) * grid.depth + np.abs(grid.sideward) * grid.breadth, 1e-3)
        share = np.zeros(grid.ring.size)
        if self.water is not None and self.water.coast is not None:
            sine, cosine = np.sin(grid.azimuth), np.cos(grid.azimuth)
            for a in (-1.0 / 3.0, 0.0, 1.0 / 3.0):
                for b in (-1.0 / 3.0, 0.0, 1.0 / 3.0):
                    x = grid.east + a * grid.depth * sine + b * grid.breadth * cosine
                    share += self.water.coast.share(x, grid.north + a * grid.depth * cosine - b * grid.breadth * sine) / 9.0
        return grid.height.copy(), change, share

    def _sea(self, height: float, level: float) -> Reflector:
        """Cells of a level water surface ``height`` below the antenna; grids are shared by heights that differ by some percent."""
        key = int(round(np.log(max(height, 0.05)) / np.log(1.12)))
        if key not in self._seas:
            h = 1.12**key
            far = 5.0 * h if self.open and not self.structures else reach(1.06 * h, np.radians(3.0))
            grid = Grid.around(h, far)
            grid.shape(self.relief if not self.open else lambda x, y: 0.0 * x)
            shore = self._shore(grid)
            grid.height, grid.outward, grid.sideward = (np.zeros(grid.ring.size) for _ in range(3))
            self._look(height + level, max(far, 50.0), level)
            out = Reflector(grid, [Cover(self.water.ground.coefficients)], self.antenna)
            out.ice = Reflector(grid, [Cover(self._ice)], self.antenna) if self.water.ice is not None else None
            out.shore = shore
            out.after = None if self._over is None else self._over.outwards(grid)
            self._seas[key] = out
        return self._seas[key]

    def _ice(self, sine, wavelength, time) -> tuple[np.ndarray, np.ndarray]:
        return self.water.ice.coefficients(sine, wavelength, time, self.water.ground)

    @staticmethod
    def _covered(shore: tuple, i, level) -> np.ndarray:
        """Share of the cells ``i`` that is below water."""
        z, change, share = (v[i] for v in shore)
        return share + (1.0 - share) * np.clip(0.5 + (level - z) / change, 0.0, 1.0)

    def _hidden(self, which, points, enu, height, seconds, level) -> np.ndarray:
        out = np.zeros(len(points), dtype=bool)
        for b in self.structures:
            out |= b.hides(which, points, enu, height, seconds, level)
        return out

    def _plane_wave(self, enu, height, wavelength, time, plane, frame, coefficients=None, roughness: float = 0.0) -> np.ndarray:
        """Wave reflected at the plane, relative to the direct one and without the detour at a horizontal plane at ``height - plane[0]``."""
        normal = np.array([-plane[1], -plane[2], 1.0]) / np.sqrt(1.0 + plane[1] ** 2 + plane[2] ** 2)
        sine = enu @ normal
        out = np.zeros(len(enu), dtype=complex)
        above = height - plane[0]
        ok = np.flatnonzero((sine > 1e-3) & (above > 0.0))
        if ok.size:
            wave = reflect(enu[ok], [(normal, lambda s: coefficients(s, float(wavelength), time[ok]))], np.full(ok.size, wavelength),
                           self.antenna, None if frame is None else frame[ok])
            rough = np.exp(-0.5 * (4.0 * np.pi * roughness * sine[ok] / wavelength) ** 2)
            more = 2.0 * above[ok] * (normal[2] * sine[ok] - enu[ok, 2])
            out[ok] = wave * rough * np.exp(-2j * np.pi / wavelength * more)
        return out

    # ---- along the paths of the satellites -----------------------------
    def _nodes(self, elevation, azimuth, seconds, height) -> tuple[np.ndarray, np.ndarray]:
        """Way along the path in units of the distance of the nodes, and the epochs at which waves are computed."""
        way = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(np.sin(elevation)) / NODE[0], np.angle(np.exp(1j * np.diff(azimuth))) * np.cos(elevation[1:]) / NODE[1])
                                               + np.diff(seconds) / PAUSE)])
        nodes = np.unique(np.searchsorted(way, np.linspace(0.0, way[-1], max(int(np.ceil(way[-1])) + 1, 2))).clip(0, way.size - 1))
        close, more = np.zeros(way.size, dtype=bool), []
        for b in self.structures:
            if b.present is not None:
                more.append(np.flatnonzero(np.diff(b.exists(seconds).astype(int))))
            if b.moves:                                                         # every epoch while something moves near the direction
                place = b.pose(seconds, np.zeros(way.size))[0]
                apart = np.abs(np.angle(np.exp(1j * (np.arctan2(place[:, 0], place[:, 1]) - azimuth))))
                far = np.hypot(place[:, 0], place[:, 1])
                close |= b.exists(seconds) & ((apart < np.radians(15.0) + b.size[0] / np.maximum(far, 1.0)) | (far < b.size[0] + 3.0 * height))
        edge = np.concatenate([*more, np.flatnonzero(np.diff(close.astype(int)))]).astype(int)
        # four epochs around every sudden change, so that no other epoch is interpolated across it
        nodes = np.concatenate([[0], nodes, np.flatnonzero(close), edge - 1, edge, edge + 1, edge + 2, [way.size - 1]])
        return way, np.unique(nodes.clip(0, way.size - 1))

    def _waves(self, elevation, azimuth, seconds, height, wavelength, frame) -> list[tuple]:
        """Slowly changing waves at the epochs of one pass: (kind, wave, height of the plane that it refers to, power of the scattered waves of water or None)."""
        middle = float(np.angle(np.mean(np.exp(1j * azimuth))))
        enu = np.column_stack([np.cos(elevation) * np.sin(azimuth), np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])
        way, nodes = self._nodes(elevation, azimuth, seconds, height)
        level = self._level(seconds)
        u, h, t, w = enu[nodes], height[nodes], seconds[nodes], level[nodes]
        frames = None if frame is None else frame[nodes]
        out = []
        if not self.open:
            snow = self._rise(seconds)
            low_, rise = height - snow, snow[nodes]                                                     # the antenna above ground that is raised by the snow
            g = low_[nodes]
            usual = float(max(np.median(low_), 0.1))
            dry = None if self.water is None else (lambda x, y: 1.0 - self.wet(x, y, float(np.median(level))))
            plane = self._shape.plane(usual, middle, dry=dry)
            flat = self._plane_wave(u, g, wavelength, t, plane, frames, self.ground["cover"].coefficients, self.ground["roughness"])
            if not self.simple:
                if self._reflector is None:
                    self._reflector = self._build(usual, float(np.median(level)))
                # share of the plane: from five degrees below the limit
                share = np.clip((elevation[nodes] - np.radians(self.highest)) / np.radians(5.0) + 1.0, 0.0, 1.0)
                if self.water is not None or self.structures:
                    share = np.zeros(nodes.size)
                low = np.flatnonzero(share < 1.0)
                if low.size:
                    r = self._reflector

                    def land(m, i):
                        weight = np.ones(i.size) if self.water is None else 1.0 - self._covered(r.shore, i, w[low[m]])
                        if self.structures:
                            points = np.column_stack([r.x[i], r.y[i], r.grid.height[i] + rise[low[m]]])
                            weight = np.where(self._hidden(low[m], points, u, h, t, w), 0.0, weight)
                        return weight

                    r.mask = land if self.water is not None or self.structures else None
                    v = r.fields(elevation[nodes][low], azimuth[nodes][low], g[low], float(wavelength), t[low], plane, self.scattered,
                                 None if frames is None else frames[low])
                    flat[low] = share[low] * flat[low] + (1.0 - share[low]) * v
            out.append(("land", _cubic(way[nodes], flat, way), plane[0] + snow, None))
        if self.water is not None:
            above = h - w
            power = np.zeros(nodes.size)
            usual = float(np.median(above))
            if usual <= 0.05:
                return out                                                                      # the antenna is under water
            sea = self._sea(usual, float(np.median(level)))
            antenna = round(float(np.median(h)), 2)

            def seen(m, x, y, before, beyond, covered):
                """Weight of places on the water for the directions ``m``."""
                weight = covered
                if self._horizon is not None:
                    r = np.maximum(np.hypot(x, y), 1e-3)
                    weight = weight * ((w[m] - h[m]) / r >= before - 1e-6) * (beyond <= np.tan(elevation[nodes][m]))
                if self.structures:
                    ok = np.flatnonzero(weight > 0.0)
                    points = np.column_stack([x[ok], y[ok], w[m][ok]])
                    weight = weight.copy()
                    weight[ok[self._hidden(m[ok], points, u, h, t, w)]] = 0.0
                return weight

            frozen = self.water.ice is not None and bool(np.any(self.water.covered(seconds) > 0.0))
            if self.open and not self.structures:
                flat = self._plane_wave(u, above, wavelength, t, (0.0, 0.0, 0.0), frames, self.water.ground.coefficients)
                solid = self._plane_wave(u, above, wavelength, t, (0.0, 0.0, 0.0), frames, self._ice) if frozen else None
            else:
                before = None if self._horizon is None else self._horizon.before(antenna, sea.grid.ring, sea.grid.azimuth)

                def cells(m, i):
                    covered = np.ones(i.size) if self.open else self._covered(sea.shore, i, w[m])
                    return seen(m, sea.x[i], sea.y[i], None if before is None else before[i], None if sea.after is None else sea.after[i], covered)

                sea.mask = cells
                flat = sea.fields(elevation[nodes], azimuth[nodes], above, float(wavelength), t, (0.0, 0.0, 0.0), False, frames)
                solid = None
                if frozen:
                    sea.ice.mask = cells
                    solid = sea.ice.fields(elevation[nodes], azimuth[nodes], above, float(wavelength), t, (0.0, 0.0, 0.0), False, frames)
            if solid is not None:
                out.append(("ice", _cubic(way[nodes], solid, way), level, None))
            rms, slope = self.water.state(t, float(wavelength))
            if self.scattered and np.any(rms > 1e-6):
                def places(j, x, y):
                    m = np.full(x.size, j)
                    if self._horizon is None:
                        return seen(m, x, y, None, None, np.ones(x.size))
                    ring, direction = np.hypot(x, y), np.arctan2(x, y)
                    covered = (self._horizon.surface(x, y) < w[j]).astype(float)
                    return seen(m, x, y, self._horizon.before(antenna, ring, direction), self._over._at(self._over.beyond, ring, direction), covered)

                # the power changes slowly: some nodes are enough
                few = np.unique(np.concatenate([np.arange(0, nodes.size, max(1, nodes.size // 24)), [nodes.size - 1]]))
                part = glitter(sea, elevation[nodes][few], azimuth[nodes][few], above[few], float(wavelength), rms[few], np.maximum(slope[few], 1e-6),
                               lambda j, x, y: places(few[j], x, y))
                power = np.interp(np.arange(nodes.size), few, part)
            out.append(("water", _cubic(way[nodes], flat, way), level, np.interp(way, way[nodes], power)))
        return out

    def _below(self, box, wavelength: float, seconds, level):
        """Reflection coefficients of the surface around a structure, zero on places that are not of its kind."""
        def coefficients(rows, x, y, sine):
            wet = self.wet(x, y, level[rows])
            if box.base == "water":
                covered = self.water.covered(seconds[rows])
                horizontal, vertical = self.water.ground.coefficients(sine, wavelength, seconds[rows])
                share = wet * np.exp(-0.5 * (4.0 * np.pi / wavelength * self.water.state(seconds[rows], wavelength)[0] * sine) ** 2) * (1.0 - covered)
                if np.any(covered > 0.0):
                    solid = self._ice(sine, wavelength, seconds[rows])
                    return horizontal * share + solid[0] * wet * covered, vertical * share + solid[1] * wet * covered
            else:
                horizontal, vertical = self.ground["cover"].coefficients(sine, wavelength, seconds[rows])
                share = (1.0 - wet) * np.exp(-0.5 * (4.0 * np.pi / wavelength * self.ground["roughness"] * sine) ** 2)
            return horizontal * share, vertical * share

        return coefficients

    def __call__(self, links, random) -> Contribution:
        code, phase, cn0 = (np.zeros(links.shape) for _ in range(3))
        begun = links.seconds + self._begin
        seconds = begun[links.epoch_index] + links.shift
        height, level, snow = amount(self.height, seconds), self._level(seconds), self._rise(seconds)
        if links.shift == 0.0:
            tall = max([float(np.max(g["canopy"].height(begun))) for g in self._grounds() if g["canopy"] is not None], default=0.0)
            if tall >= np.min(amount(self.height, begun)):
                raise ValueError(f"landscape: the plants grow to {tall:.2f} m, up to the antenna")
        e = links.elevation + (bending(links.elevation, self.pressure, self.temperature) if self.bending else 0.0)
        s = np.sin(e)
        enu = np.column_stack([np.cos(e) * np.sin(links.azimuth), np.cos(e) * np.cos(links.azimuth), s])
        lost = np.zeros(len(links), dtype=bool)
        if links.shift == 0.0:
            self._known = {}
            above, apparent = np.full(len(links), np.nan), np.full(len(links), np.nan)
        for j, sat in enumerate(links.satellites):
            rows = links.rows_of_satellite(j)
            rows = rows[s[rows] > 1e-3]
            if not rows.size:
                continue
            for n, part in enumerate(np.split(rows, np.flatnonzero(np.diff(links.epoch_index[rows]) > max(1, 120.0 / _step(links.seconds))) + 1)):
                if part.size < 2:
                    continue
                frame = None if links.antenna_frame is None else links.antenna_frame[part]
                eta, extra = None, {}
                if self.water is not None and self.scattered:
                    if (sat, n) not in self._known:
                        self._known[sat, n] = self.water.waves.surface(random(sat, "waves", str(n)))
                    eta = self.water.sway(self._known[sat, n], seconds[part])
                for i, signal in enumerate(links.signals[sat[0]]):
                    f = links.frequency[part[0], i]
                    if not np.isfinite(f):
                        continue
                    key = sat, n, round(f)
                    if key not in self._known:                                                         # a moment before and after the epoch the slow part is the same
                        self._known[key] = self._waves(e[part], links.azimuth[part], seconds[part], height[part], C / f, frame)
                    if any(wave.size != part.size for _, wave, *_ in self._known[key]):                    # a satellite rises or sets within these milliseconds
                        continue
                    if round(f) not in extra:
                        extra[round(f)] = self._everything(self._known[key], part, enu, s, height, seconds, level, C / f, frame, eta)
                    detour, wave, direct = extra[round(f)]
                    code[part, i], phase[part, i], cn0[part, i] = combine(detour, wave / direct[:, None], np.full(part.size, C / f), modulation(sat[0], signal),
                                                                          self.spacing, self.bandwidth)
                    if self.structures:
                        cn0[part, i] += 20.0 * np.log10(np.abs(direct))
                        phase[part, i] -= C / f / (2.0 * np.pi) * np.angle(direct)
                if links.shift == 0.0:
                    a, h = links.azimuth[part], height[part]
                    if not self.open:
                        plane = self._shape.plane(float(np.median(h)), float(np.angle(np.mean(np.exp(1j * a)))))
                        r = np.clip((h - snow[part] - plane[0]) / np.tan(e[part]), 0.0, 1e4)
                        x, y = r * np.sin(a), r * np.cos(a)
                        dry = self.wet(x, y, level[part]) == 0.0
                        above[part] = np.where(dry, h - snow[part] - self.relief(x, y), np.nan)
                        # the detour at a plane is 2 d sin(angle against the plane); its rate over sin(e) is twice this height
                        away = -(plane[1] * np.sin(a) + plane[2] * np.cos(a))
                        rest = self.relief(x, y) - self._shape(x, y)                                            # steps of patches, a beach
                        tilt = (1.0 - away * np.tan(e[part])) / (1.0 + plane[1] ** 2 + plane[2] ** 2)
                        apparent[part] = np.where(dry, (h - snow[part] - plane[0] - rest) * tilt, np.nan)
                    if self.water is not None:
                        r = np.clip((h - level[part]) / np.tan(e[part]), 0.0, 1e4)
                        wet = self.wet(r * np.sin(a), r * np.cos(a), level[part]) > 0.0
                        above[part], apparent[part] = (np.where(wet, h - level[part], v[part]) for v in (above, apparent))
        if self._horizon is not None:
            line = self._horizon.sky(float(np.median(height)))
            lost = e < line[np.round(links.azimuth / (2.0 * np.pi) * line.size).astype(int) % line.size]
        if self.structures:
            if links.shift == 0.0:
                self._phase, self._weak = phase.copy(), cn0 < LEAST
            else:                                                                                       # the same whole number of turns before and after the epoch
                turn = np.nan_to_num(C / links.frequency)
                phase += turn * np.round((self._phase - phase) / np.where(turn > 0.0, turn, 1.0))
            lost = lost[:, None] | self._weak
        if links.shift == 0.0:
            links.notes["reflector-height"], links.notes["apparent-height"] = above, apparent
            links.notes["environment"] = self.table(begun)
        return Contribution(code=code, phase=phase, cn0=cn0, lost=lost)

    def table(self, seconds) -> dict[str, np.ndarray]:
        """What changes around the antenna, at ``seconds`` since the beginning of the campaign: heights [m], moisture, ..."""
        out = {"antenna_height": amount(self.height, seconds)}
        if self.water is not None:
            out.update(self.water.table(seconds))
        if self.snow is not None and not self.open:
            out.update({f"snow_{name}": v for name, v in self.snow.table(seconds).items()})
        for name, g in [("ground", self.ground)] + [(f"patch{n}", p.ground) for n, p in enumerate(self.patches, 1)]:
            water = g["surface"].water(seconds)
            if water is not None and not self.open:
                out[f"moisture_{name}"] = water
            if g["canopy"] is not None:
                out[f"canopy_height_{name}"], out[f"canopy_water_{name}"] = g["canopy"].height(seconds), g["canopy"].water(seconds)
        return out

    def _everything(self, parts, rows, enu, sine, height, seconds, level, wavelength: float, frame, eta) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detours and waves (n, r) at the epochs, relative to the free direct wave, and the direct wave (n,)."""
        detours, waves, direct = [], [], np.ones(rows.size, dtype=complex)
        covered = self.water.covered(seconds[rows]) if self.water is not None else 0.0
        for kind, wave, base, power in parts:
            detours.append(2.0 * (height[rows] - (level[rows] if kind != "land" else base)) * sine[rows])
            if kind == "ice":
                wave = wave * covered
            if kind == "water":
                wave, power = wave * (1.0 - covered), power * (1.0 - covered) ** 2
                state = self.water.state(seconds[rows], wavelength)[0]
                if eta is None:
                    wave = wave * np.exp(-0.5 * (4.0 * np.pi / wavelength * state * sine[rows]) ** 2)
                else:
                    wave = self.water.moving(wave, power, sine[rows], wavelength, seconds[rows], eta)
            waves.append(wave)
        for b in self.structures:
            if not b.exists(seconds[rows]).any():
                continue
            direct = direct * b.screen(enu[rows], wavelength, seconds[rows], level[rows], height[rows])
            d, w = b.waves(enu[rows], wavelength, seconds[rows], level[rows], height[rows], self.antenna, frame, self._below(b, wavelength, seconds[rows], level[rows]))
            use = np.flatnonzero(np.any(np.abs(w) > 1e-4, axis=0))
            detours.extend(d[:, use].T)
            waves.extend(w[:, use].T)
        size = np.abs(direct)
        direct = np.where(size > 1e-3, direct, 1e-3 * np.where(size > 0.0, direct / np.maximum(size, 1e-30), 1.0))
        if not waves:
            return np.zeros((rows.size, 1)), np.zeros((rows.size, 1), dtype=complex), direct
        return np.column_stack(detours), np.column_stack(waves), direct


def _made(kind, options: dict, name: str):
    """An object from a table of the scenario, with an explanation of unknown settings."""
    known = inspect.signature(kind.__init__).parameters
    wrong = set(options) - set(known) | ({"self"} & set(options))
    if wrong:
        raise ValueError(f"landscape: {name} has no setting {wrong.pop()!r}; available: {', '.join(k for k in known if k != 'self')}")
    return kind(**options)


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
