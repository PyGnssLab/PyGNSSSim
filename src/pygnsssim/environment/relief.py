"""Shape and cover of the surface around an antenna, and the wave that it reflects.

The surface is divided into cells, in rings around the foot of the antenna: height, slope, and which cover lies where.  The reflected wave is the sum of the waves of
all cells (approximation of Kirchhoff: every cell reflects like a plane with its local slope)::

    E / E0 = j k / (4 pi)  sum  a (q . n) dA / r  exp(-j k D)

with the wave number k, the distance r between cell and antenna, the detour ``D = r - s . v`` for the direction s to the satellite and the vector v from the antenna to
the cell, ``q = s - v / r``, the normal n of the cell, and the response a of the antenna to a right-handed wave that is reflected from s towards the antenna (Fresnel's
coefficients for both polarisations at the angle between s and q).  On a horizontal plane the sum is the reflection at this plane.

Only cells near the point of reflection matter.  The sum is limited to detours that are at most some half wavelengths longer than the shortest one (Fresnel zones), with a
smooth edge, so that the cut itself gives no wave.  Within a cell the phase changes nearly linearly, which is integrated exactly, its curvature to the first order.

Roughness smaller than the cells has the standard deviation s and the correlation length L.  With ``g = (k |q| s)^2`` it weakens the regular wave by ``exp(-g / 2)``, and
what is missing goes in random directions.  A cell of the area A sends a random wave of the variance ::

    A pi L^2 exp(-g)  sum over m of  g^m / (m! m) exp(-(k t L)^2 / (4 m))

with the part t of q along the surface.  The random numbers belong to the cells: the same place gives the same wave on every day.

Cells that the relief hides from the antenna or from the satellite are left out.

References
----------
* Olson (2021): Kirchhoff integral for rough surfaces with a Gaussian correlation, equation (37)
* Thorsos (1988): validity of the approximation
* Nievinski and Larson (2014b): zones, response of the antenna

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .multipath import Antenna

#: Fresnel zones (half wavelengths of additional detour) with full weight, and at which the weight is zero; one even and one odd number, because then the small waves from
#: both ends of the smooth edge cancel
ZONES = (1.0, 8.0)
#: size of the cells in parts of the radius of a Fresnel zone, sqrt(wavelength x distance)
FINENESS = 0.2
#: largest number of cells
MOST = 4_000_000


@dataclass
class Grid:
    """Cells around the foot of the antenna, in rings; all arrays have one number for every cell."""

    ring: np.ndarray
    azimuth: np.ndarray
    #: size outwards and along the ring [m]
    depth: np.ndarray
    breadth: np.ndarray
    #: height [m] against the foot of the antenna, slopes outwards and to the right (towards larger azimuths)
    height: np.ndarray = None
    outward: np.ndarray = None
    sideward: np.ndarray = None
    #: number of the cover
    cover: np.ndarray = None

    @classmethod
    def around(cls, antenna: float, reach: float, details: list[tuple[float, float]] | None = None, wavelength: float = 0.19) -> Grid:
        """Cells for an antenna at the height ``antenna`` [m] up to the distance ``reach`` [m].

        ``details``: (size, standard deviation of the height) [m] of the structures of the relief.  Cells have a fifth of the size of a structure up to the distance
        where it changes the phase of the waves by less than half a radian, because they arrive at small angles there; from there on the cells may grow.
        """
        rows, begin = [], 0.0
        while begin < reach:
            r = float(np.hypot(begin, antenna))
            zone = FINENESS * np.sqrt(wavelength * r)
            detail = min((0.2 * size * max(1.0, begin / (8.0 * np.pi / wavelength * rms * antenna + 1e-9)) ** 2 for size, rms in details or []), default=np.inf)
            depth = min(zone * r / antenna, 0.12 * r, detail)
            middle = begin + 0.5 * depth
            number = max(int(np.ceil(2.0 * np.pi * middle / min(zone, detail))), 12)
            rows.append((middle, depth, number))
            begin += depth
            if sum(n for *_, n in rows) > MOST:
                raise ValueError(f"the relief needs more than {MOST} cells: its structures are too small for this height of the antenna; describe them as roughness")
        ring, depth, number = (np.repeat(v, [n for *_, n in rows]) for v in np.array(rows).T)
        azimuth = np.concatenate([(np.arange(n) + 0.5) * 2.0 * np.pi / n for *_, n in rows])
        return cls(ring, azimuth, depth, 2.0 * np.pi * ring / number)

    @property
    def east(self) -> np.ndarray:
        return self.ring * np.sin(self.azimuth)

    @property
    def north(self) -> np.ndarray:
        return self.ring * np.cos(self.azimuth)

    def shape(self, relief) -> None:
        """Heights and slopes of ``relief(east, north)``, which returns the height; the slopes are differences over a cell."""
        x, y, sine, cosine = self.east, self.north, np.sin(self.azimuth), np.cos(self.azimuth)
        out, side = 0.5 * self.depth, 0.5 * self.breadth
        a, b = relief(x + out * sine, y + out * cosine), relief(x - out * sine, y - out * cosine)
        c, d = relief(x + side * cosine, y - side * sine), relief(x - side * cosine, y + side * sine)
        self.height = 0.25 * (a + b + c + d)
        self.outward, self.sideward = (a - b) / self.depth, (c - d) / self.breadth


def zones_for(details: list[tuple[float, float]] | None) -> tuple[float, float]:
    """Zones that count above a relief with these structures (size, standard deviation of the height).

    Slopes send waves to the antenna from places far away from the point of reflection.  Eight zones are enough for planes; compared with 50 zones the numbers chosen here
    leave an error of about a tenth of the reflected wave (tests with undulation of 2 to 30 cm).
    """
    slope = np.sqrt(sum((np.sqrt(2.0) * rms / size) ** 2 for size, rms in details or []))
    return ZONES[0], float(min(2.0 * np.ceil(0.5 * (ZONES[1] + 400.0 * slope)), 40.0))


def reach(antenna: float, elevation: float, wavelength: float = 0.2, zones: float = ZONES[1]) -> float:
    """Distance [m] of the far end of so many Fresnel zones around the point of reflection on a level plane, for the lowest ``elevation`` [rad]."""
    more, s = 0.5 * zones * wavelength, np.sin(elevation)
    return float((antenna + more / s) / np.tan(elevation) + np.sqrt(2.0 * more * antenna / s + (more / s) ** 2) / s)


class Horizon:
    """What the relief hides, from heights along 720 rays."""

    def __init__(self, relief, reach: float, first: float = 0.5, number: int = 720):
        steps = np.concatenate([np.arange(0.0, 20.0 * first, first), np.geomspace(20.0 * first, max(reach, 21.0 * first), 200)])
        self.ring = np.unique(steps)[1:]
        self.azimuth = np.arange(number) * 2.0 * np.pi / number
        self.height = relief(self.ring[:, None] * np.sin(self.azimuth), self.ring[:, None] * np.cos(self.azimuth))
        # steepest view outwards from every point
        self.beyond = np.full(self.height.shape, -np.inf)
        for i in range(self.ring.size - 1):
            self.beyond[i] = np.max((self.height[i + 1:] - self.height[i]) / (self.ring[i + 1:, None] - self.ring[i]), axis=0)
        self._inner: tuple | None = None

    def sky(self, antenna: float) -> np.ndarray:
        """Elevation [rad] below which the sky is hidden for an antenna at the height ``antenna`` above its foot, by azimuth."""
        return np.arctan(np.max((self.height - antenna) / self.ring[:, None], axis=0))

    def _at(self, table, ring, azimuth) -> np.ndarray:
        i = np.clip(np.searchsorted(self.ring, ring), 0, self.ring.size - 1)
        return table[i, np.round(azimuth / (2.0 * np.pi) * self.azimuth.size).astype(int) % self.azimuth.size]

    def outwards(self, grid: Grid) -> np.ndarray:
        """Tangent of the elevation that a satellite needs, to be seen from every cell of the grid in the direction away from the antenna."""
        return self._at(self.beyond, grid.ring, grid.azimuth)

    def before(self, antenna: float, ring, azimuth) -> np.ndarray:
        """Steepest view (tangent) from the antenna to the relief on the way to places at the distance ``ring`` in the direction ``azimuth``: what is lower is hidden."""
        if self._inner is None or self._inner[0] != antenna:
            rise = (self.height - antenna) / self.ring[:, None]
            self._inner = antenna, np.vstack([np.full(rise.shape[1], -np.inf), np.maximum.accumulate(rise, axis=0)[:-1]])
        return self._at(self._inner[1], ring, azimuth)

    def inwards(self, grid: Grid, antenna: float) -> np.ndarray:
        """Whether every cell of the grid sees the antenna."""
        return (grid.height - antenna) / grid.ring >= self.before(antenna, grid.ring, grid.azimuth) - 0.5 * grid.depth / grid.ring * np.abs(grid.outward) - 1e-6

    def surface(self, x, y) -> np.ndarray:
        """Height of the relief at places, from the nearest point of the rays."""
        return self._at(self.height, np.hypot(x, y), np.arctan2(x, y))


@dataclass
class Cover:
    """What lies on the surface: ``coefficients(sine, wavelength, time)`` returns both reflection coefficients for arrays of sines and times; ``roughness`` and its
    correlation ``length`` [m]."""

    coefficients: object
    roughness: float = 0.0
    length: float = 0.1


class Reflector:
    """The sum over the cells of a grid."""

    def __init__(self, grid: Grid, covers: list[Cover], antenna: Antenna, horizon: Horizon | None = None, seed: int = 1, zones: tuple[float, float] = ZONES):
        self.grid, self.covers, self.antenna, self.horizon, self.zones = grid, covers, antenna, horizon, zones
        self.rough = any(c.roughness > 0.0 for c in covers)
        if self.rough:
            rng = np.random.default_rng([int(seed), 11])
            size = grid.ring.size
            self.random = (rng.normal(size=size) + 1j * rng.normal(size=size)) / np.sqrt(2.0)
            self.place = rng.uniform(-0.5, 0.5, size=(2, size))
        self.sine, self.cosine = np.sin(grid.azimuth), np.cos(grid.azimuth)
        self.x, self.y = grid.ring * self.sine, grid.ring * self.cosine
        # smooth end of the grid
        end = np.clip((grid.ring / grid.ring[-1] - 0.5) / 0.5, 0.0, 1.0)
        self.end = np.cos(0.5 * np.pi * end) ** 2
        self.beyond = None if horizon is None else horizon.outwards(grid)
        #: weight of the cells for each direction, a function of the number of the direction and of the cell
        self.mask = None
        self._visible: tuple | None = None

    def field(self, elevation: float, azimuth: float, height: float, wavelength: float, time: float = 0.0, plane: tuple[float, float, float] = (0.0, 0.0, 0.0),
              scattered: bool = True, frame: np.ndarray | None = None) -> complex:
        """As :meth:`fields` for one direction."""
        frames = None if frame is None else np.asarray(frame)[None]
        return complex(self.fields(np.array([elevation]), np.array([azimuth]), np.array([height]), wavelength, np.array([time]), plane, scattered, frames)[0])

    def fields(self, elevation, azimuth, height, wavelength: float, time, plane: tuple[float, float, float] = (0.0, 0.0, 0.0), scattered: bool = True,
               frame: np.ndarray | None = None, together: int = 64) -> np.ndarray:
        """Reflected waves (m,) relative to the direct ones, without the factor ``exp(-j k 2 h sin e)`` of a horizontal plane at the distance ``h = height - plane[0]``.

        ``elevation``, ``azimuth`` [rad] of the satellite, ``height`` [m] of the antenna above its foot, and ``time`` [s]: arrays (m,).  ``plane``: height [m] at the foot
        and slopes to the east and north of a plane near the surface, whose point of reflection is the middle of the zones.  ``scattered``: with the random waves of
        the roughness; ``frame``: axes of the antenna (mark, right, down) as columns (m, 3, 3), default: level.
        """
        out = np.zeros(len(elevation), dtype=complex)
        for a in range(0, len(elevation), together):
            part = slice(a, a + together)
            self._first = a
            out[part] = self._sum(elevation[part], azimuth[part], height[part], wavelength, time[part], plane, scattered, None if frame is None else frame[part])
        return out

    def _cells(self, s, height, plane, wavelength) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cells in the zones of every direction: number of the direction, number of the cell, and weight."""
        g = self.grid
        normal = np.array([-plane[1], -plane[2], 1.0]) / np.sqrt(1.0 + plane[1] ** 2 + plane[2] ** 2)
        who, which, weights = [], [], []
        limit = self.zones[1] * 0.5 * wavelength
        for m in range(len(s)):
            away, sine = (height[m] - plane[0]) * normal[2], float(s[m] @ normal)
            if sine <= 1e-3 or away <= 0.0:
                continue
            # the zones end before this distance: the detour of a point at the distance r in the direction of the satellite is at least r (1 - cos of the angle)
            angle = np.arcsin(sine)
            far = np.searchsorted(g.ring, (away + limit / sine) / np.tan(angle) + np.sqrt(2.0 * limit * away / sine + (limit / sine) ** 2) / sine + 1.0)
            x, y = self.x[:far], self.y[:far]
            z = plane[0] - height[m] + plane[1] * x + plane[2] * y
            excess = np.sqrt(x * x + y * y + z * z) - s[m, 0] * x - s[m, 1] * y - s[m, 2] * z - 2.0 * away * sine
            i = np.flatnonzero(excess < limit)
            if self.horizon is not None:
                h = round(float(height[m]), 2)
                if self._visible is None or self._visible[0] != h:
                    self._visible = h, self.horizon.inwards(g, h)
                i = i[self._visible[1][i] & (self.beyond[i] <= s[m, 2] / np.hypot(s[m, 0], s[m, 1]))]
            u = np.maximum(excess[i] / (0.5 * wavelength) - self.zones[0], 0.0) / (self.zones[1] - self.zones[0])
            who.append(np.full(i.size, m))
            which.append(i)
            weights.append(np.cos(0.5 * np.pi * u) ** 2 * self.end[i])
        if not who:
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int), np.zeros(0)
        return np.concatenate(who), np.concatenate(which), np.concatenate(weights)

    def _sum(self, elevation, azimuth, height, wavelength, time, plane, scattered, frame) -> np.ndarray:
        g, k = self.grid, 2.0 * np.pi / wavelength
        s = np.column_stack([np.cos(elevation) * np.sin(azimuth), np.cos(elevation) * np.cos(azimuth), np.sin(elevation)])
        m, i, weight = self._cells(s, height, plane, wavelength)
        if self.mask is not None and i.size:
            weight = weight * self.mask(self._first + m, i)
            keep = weight > 0.0
            m, i, weight = m[keep], i[keep], weight[keep]
        if not i.size:
            return np.zeros(len(s), dtype=complex)
        ring, sn, cs, a, b = g.ring[i], self.sine[i], self.cosine[i], g.outward[i], g.sideward[i]
        v = np.column_stack([self.x[i], self.y[i], g.height[i] - height[m]])
        r = np.sqrt(np.sum(v * v, axis=1))
        back = -v / r[:, None]                                                                              # direction of the reflected wave
        to = s[m]
        q = to + back
        out, side = q[:, 0] * sn + q[:, 1] * cs, q[:, 0] * cs - q[:, 1] * sn
        facing = q[:, 2] - a * out - b * side                                                              # q . n dA over the area on the map
        # changes of the detour along the cell, and their curvature
        along, across = -out - q[:, 2] * a, -side - q[:, 2] * b
        dr, dt = g.depth[i], g.breadth[i]
        area = dr * dt
        bend_out, bend_side = (1.0 - (back[:, 0] * sn + back[:, 1] * cs) ** 2) / r, (1.0 - (back[:, 0] * cs - back[:, 1] * sn) ** 2) / r - along / ring
        # integral over the cell: exact for a phase that changes linearly, its curvature to the first order
        one, first = _edge(0.5 * k * along * dr)
        two, second = _edge(0.5 * k * across * dt)
        whole = area * (one * two - 0.5j * k * (bend_out * dr**2 * first * two + bend_side * dt**2 * one * second))
        size = np.sqrt(np.sum(q * q, axis=1))
        cover = np.zeros(i.size, dtype=int) if g.cover is None else g.cover[i]
        response = self._response(s, m, back, q / size[:, None], wavelength, time, cover, frame)
        phase = r - np.sum(to * v, axis=1) - 2.0 * (height[m] - plane[0]) * to[:, 2]
        front = 1j * k / (4.0 * np.pi) * response * facing / r * weight * np.exp(-1j * k * phase)
        if self.rough:
            rms, length = np.array([c.roughness for c in self.covers])[cover], np.array([c.length for c in self.covers])[cover]
            lost = (k * size * rms) ** 2
            whole = whole * np.exp(-0.5 * lost)
            if scattered:
                tangent = np.sqrt(np.maximum(size**2 - (facing / np.sqrt(1.0 + a * a + b * b)) ** 2, 0.0))
                shift = np.exp(-1j * k * (along * self.place[0, i] * dr + across * self.place[1, i] * dt))
                whole = whole + np.sqrt(area * _scattered(lost, (k * tangent * length) ** 2) * np.pi * length**2) * self.random[i] * shift
        wave = front * whole
        return np.bincount(m, wave.real, len(s)) + 1j * np.bincount(m, wave.imag, len(s))

    def response_to(self, to, back, bisector, wavelength: float) -> np.ndarray:
        """Response of a level antenna to the waves from the direction ``to`` (3,) that places of the first cover reflect with the normal ``bisector`` into ``back``."""
        n = len(back)
        return self._response(np.asarray(to)[None], np.zeros(n, dtype=int), back, bisector, wavelength, np.zeros(1), np.zeros(n, dtype=int), None)

    def _response(self, s, m, back, bisector, wavelength, time, cover, frame) -> np.ndarray:
        """Response of the antenna to the wave that every cell reflects towards it, relative to the direct wave of its direction ``m``."""
        # the direct right-handed waves
        side = np.column_stack([s[:, 1], -s[:, 0], np.zeros(len(s))]) / np.maximum(np.hypot(s[:, 0], s[:, 1]), 1e-12)[:, None]
        wave = (side - 1j * _cross(-s, side)) / np.sqrt(2.0)
        straight = self.antenna.response(wave, -s, frame, wavelength)
        # their parts across the plane of incidence and within it
        travel, field_ = -s[m], wave[m]
        across = _cross(travel, bisector)
        across /= np.maximum(np.sqrt(np.sum(across * across, axis=1)), 1e-12)[:, None]
        one, two = np.sum(across * field_, axis=1), np.sum(_cross(across, travel) * field_, axis=1)
        sine = np.sum(s[m] * bisector, axis=1)
        horizontal, vertical = np.empty(sine.size, dtype=complex), np.empty(sine.size, dtype=complex)
        for n in np.unique(cover):
            use = cover == n
            horizontal[use], vertical[use] = self.covers[n].coefficients(sine[use], wavelength, time[m[use]])
        reflected = (horizontal * one)[:, None] * across + (vertical * two)[:, None] * _cross(across, back)
        return self.antenna.response(reflected, back, None if frame is None else frame[m], wavelength) / straight[m]


def _cross(a, b) -> np.ndarray:
    """Vector product of rows; faster than the general one."""
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def _edge(u) -> tuple[np.ndarray, np.ndarray]:
    """Mean of exp(-2 j u x) and of x^2 exp(-2 j u x) over x from -1/2 to 1/2."""
    small = np.abs(u) < 0.05
    w = np.where(small, 1.0, u)
    sinc, cosine = np.sin(w) / w, np.cos(w)
    return (np.where(small, 1.0 - u * u / 6.0, sinc), np.where(small, 1.0 / 12.0 - u * u / 40.0, 0.25 * sinc * (1.0 - 2.0 / w**2) + 0.5 * cosine / w**2))


def _scattered(lost, bragg) -> np.ndarray:
    """exp(-g) times the sum over m of g^m / (m! m) exp(-b / (4 m)) for g = ``lost`` and b = ``bragg``; from g = 20 on its limit exp(-b / (4 g)) / g."""
    very = lost > 20.0
    if np.any(very):
        out = np.exp(-bragg / (4.0 * np.maximum(lost, 1.0))) / np.maximum(lost, 1.0)
        if not np.all(very):
            out = np.where(very, out, 0.0)
            out[~very] = _scattered(lost[~very], bragg[~very])
        return out
    out, term = np.zeros_like(lost), np.exp(-lost)
    for m in range(1, 60):
        term = term * lost / m
        out += term / m * np.exp(-bragg / (4.0 * m))
        if m > max(3.0, np.max(lost, initial=0.0)) and np.max(term, initial=0.0) < 1e-6:
            break
    return out
