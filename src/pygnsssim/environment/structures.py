"""Ships, piers, buildings and other boxes near an antenna: what they hide, and what they reflect.

Hidden direct waves
    A box is replaced by the rectangle that surrounds its outline as seen in the direction of the satellite.  The wave behind it is what a rectangular screen leaves over
    (Babinet), with the field F(v) behind a knife edge::

        E / E0 = 1 - [F(x1) - F(x2)] [F(z1) - F(z2)],     v = h sqrt(2 / (lambda d))

    for the distances h of the ray from the four edges and the distance d of the box.  Boxes that stand on the ground or in the water have no lower edge.
Hidden places on the surface
    Cells of the ground and of the water that do not see the antenna or the satellite because of a box are left out of the sum.
Reflections
    Every side and the top reflect like a plane, seen through an opening of the size of the face: the reflection at the infinite plane (Fresnel's equations) times
    ``[F(x1) - F(x2)] [F(z1) - F(z2)]`` with the distances of the edges from the point of reflection, whose zone has the size that belongs to the oblique incidence.  At
    the sides there are three ways: directly; from the water (or the ground) to the side and then to the antenna; and from the side to the water and then to the antenna.
    The two with two reflections have the same detour, and for most satellites one of them exists: the corner of hull and water works like a mirror of two planes.

Not included: waves between two boxes, waves around a box that is hidden by another one, and the curved parts of a hull.

References
----------
* ITU-R P.526 (2019): knife edge and screens of finite size
* Braasch (2017): sum of the waves in the receiver
* Nievinski and Larson (2014b): response of the antenna

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from .multipath import fresnel, reflect
from .surfaces import permittivity
from .terrain import amount


def knife_edge(v) -> np.ndarray:
    """See :func:`pygnsssim.environment.scene.knife_edge`; limits for infinite arguments."""
    from .scene import knife_edge as field

    v = np.asarray(v, dtype=float)
    return np.where(np.isposinf(v), 0.0, np.where(np.isneginf(v), 1.0, field(np.where(np.isfinite(v), v, 0.0))))


class Box:
    """A box, in rest or on its way.

    ``center`` = [east, north] and ``size`` = [length, breadth, height] [m]; ``heading`` [deg] of its length; ``base``: ``"ground"`` or ``"water"``, on which it stands or
    floats (it follows the water); ``bottom`` [m]: height of its lower side above this, for a deck or a bridge with free space below; ``surface``: as for the effect
    ``multipath``; ``roughness`` [m] of its faces.  ``track``: rows [seconds, east, north] of a box that moves, which exists between the first and the last time and heads
    along its way unless there is a ``heading``.  ``present`` = [from, to] [s]: a ship that is moored for some time.
    """

    def __init__(self, size, center=None, heading: float | None = None, base: str = "ground", bottom=0.0, surface="metal", roughness: float = 0.0, track=None,
                 present=None):
        self.size = np.asarray(size, dtype=float)
        if self.size.shape != (3,) or np.any(self.size <= 0.0):
            raise ValueError("structures: size = [length, breadth, height] with positive numbers")
        if (center is None) == (track is None):
            raise ValueError("structures: a box needs either its center or a track")
        if base not in ("ground", "water"):
            raise ValueError(f"structures: base {base!r}; 'ground' or 'water'")
        self.center = None if center is None else np.asarray(center, dtype=float)
        self.track = None if track is None else np.asarray(track, dtype=float)
        if self.track is not None and (self.track.ndim != 2 or self.track.shape[1] != 3 or len(self.track) < 2 or np.any(np.diff(self.track[:, 0]) <= 0.0)):
            raise ValueError("structures: a track needs at least two rows [seconds, east, north] with ascending times")
        if self.center is not None and self.center.shape != (2,):
            raise ValueError("structures: center = [east, north]")
        self.heading, self.base, self.bottom, self.surface, self.roughness = heading, base, bottom, surface, float(roughness)
        self.present = None if present is None else (float(present[0]), float(present[1]))
        self.floor = 0.0                                                                       # height of the ground below it, set by the landscape
        permittivity(surface, 1.5e9)

    @property
    def raised(self) -> bool:
        """Whether there is a free space below the box."""
        return self.bottom != 0.0

    @property
    def moves(self) -> bool:
        return self.track is not None

    def exists(self, seconds) -> np.ndarray:
        s = np.asarray(seconds, dtype=float)
        out = np.ones(s.shape, dtype=bool)
        if self.track is not None:
            out &= (s >= self.track[0, 0]) & (s <= self.track[-1, 0])
        if self.present is not None:
            out &= (s >= self.present[0]) & (s <= self.present[1])
        return out

    def pose(self, seconds, level) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Centre (m, 2), direction of the length (m, 2), heights of lower and upper side (m,) [m] against the foot of the antenna; ``level`` (m,) of the water."""
        s = np.asarray(seconds, dtype=float)
        if self.track is None:
            place = np.broadcast_to(self.center, (s.size, 2))
            a = np.full(s.size, np.radians(float(self.heading or 0.0)))
        else:
            t = self.track
            place = np.column_stack([np.interp(s, t[:, 0], t[:, i]) for i in (1, 2)])
            k = np.clip(np.searchsorted(t[:, 0], s, side="right") - 1, 0, len(t) - 2)
            a = np.arctan2(t[k + 1, 1] - t[k, 1], t[k + 1, 2] - t[k, 2]) if self.heading is None else np.full(s.size, np.radians(float(self.heading)))
        low = (np.asarray(level, dtype=float) if self.base == "water" else np.full(s.size, self.floor)) + amount(self.bottom, s)
        return place, np.column_stack([np.sin(a), np.cos(a)]), low, low + self.size[2]

    # ---- direct wave ---------------------------------------------------
    def screen(self, enu, wavelength, seconds, level, height) -> np.ndarray:
        """Direct wave (m,) relative to the free one, for unit vectors ``enu`` (m, 3) to the satellites and the antenna at the ``height`` (m,) above its foot."""
        out = np.ones(len(enu), dtype=complex)
        place, along, low, high = self.pose(seconds, level)
        across = np.column_stack([along[:, 1], -along[:, 0]])
        flat = np.maximum(np.hypot(enu[:, 0], enu[:, 1]), 1e-9)
        ahead = enu[:, :2] / flat[:, None]
        side = np.column_stack([ahead[:, 1], -ahead[:, 0]])
        corners = place[:, None] + np.array([[a, b] for a in (-0.5, 0.5) for b in (-0.5, 0.5)])[None] @ np.stack([along * self.size[0], across * self.size[1]], axis=1)
        x, y = np.einsum("mci,mi->mc", corners, side), np.einsum("mci,mi->mc", corners, ahead)
        near, far = np.min(y, axis=1), np.max(y, axis=1)
        distance = np.maximum(near, 0.25 * (far - near)) / flat                                 # an antenna above or beside a long box looks along it
        ok = np.flatnonzero(self.exists(seconds) & (far > 0.0))
        if not ok.size:
            return out
        scale = np.sqrt(2.0 / (np.broadcast_to(wavelength, near.shape)[ok] * np.maximum(distance[ok], 0.1)))
        # height of the outline above the ray, measured across it: the nearest edge hides most of the upper side, the farthest one most of the lower one
        up, forward = enu[ok, 2], flat[ok]
        top = np.maximum((high - height)[ok] * forward - np.maximum(near[ok], 0.0) * up, (high - height)[ok] * forward - far[ok] * up)
        under = np.minimum((low - height)[ok] * forward - np.maximum(near[ok], 0.0) * up, (low - height)[ok] * forward - far[ok] * up)
        lower = under * scale if self.raised else np.full(ok.size, -np.inf)
        wide = knife_edge(np.min(x[ok], axis=1) * scale) - knife_edge(np.max(x[ok], axis=1) * scale)
        tall = knife_edge(lower) - knife_edge(top * scale)
        out[ok] = 1.0 - wide * tall
        return out

    # ---- places on the surface ------------------------------------------
    def hides(self, which, points, enu, height, seconds, level) -> np.ndarray:
        """Whether the box is between the ``points`` (n, 3) and the antenna, or between them and the satellites; ``which`` (n,): number of the direction of each point."""
        place, along, low, high = self.pose(seconds, level)
        here = self.exists(seconds)
        out = np.zeros(len(points), dtype=bool)
        use = np.flatnonzero(here[which])
        if not use.size:
            return out
        w = which[use]
        half = 0.5 * self.size[:2]
        d = points[use, :2] - place[w]
        across = np.column_stack([along[:, 1], -along[:, 0]])
        start = np.column_stack([np.sum(d * along[w], axis=1), np.sum(d * across[w], axis=1), points[use, 2] - 0.5 * (low + high)[w]])
        size = np.column_stack([np.full(use.size, half[0]), np.full(use.size, half[1]), 0.5 * (high - low)[w] + 1e-3])
        to = -np.column_stack([points[use, 0], points[use, 1], points[use, 2] - height[w]])
        hidden = np.zeros(use.size, dtype=bool)
        for ray, end in ((to, 1.0), (enu[w], np.inf)):
            turned = np.column_stack([np.sum(ray[:, :2] * along[w], axis=1), np.sum(ray[:, :2] * across[w], axis=1), ray[:, 2]])
            with np.errstate(divide="ignore", invalid="ignore"):
                a, b = (-size - start) / turned, (size - start) / turned
            first, last = np.nanmax(np.minimum(a, b), axis=1), np.nanmin(np.maximum(a, b), axis=1)
            beside = np.any((np.abs(turned) < 1e-12) & (np.abs(start) > size), axis=1)
            hidden |= (last > np.maximum(first, 0.0)) & (first < end) & ~beside
        out[use] = hidden
        return out

    # ---- reflections ---------------------------------------------------
    def waves(self, enu, wavelength: float, seconds, level, height, antenna, frame, below) -> tuple[np.ndarray, np.ndarray]:
        """Detours [m] and amplitudes (m, 9) of the waves from the four sides, the top, and by way of the surface below.

        ``below(which, x, y, sine)``: both reflection coefficients of the surface on which the box stands, at the places (x, y), with its losses.
        """
        n = len(enu)
        place, along, low, high = self.pose(seconds, level)
        across = np.column_stack([along[:, 1], -along[:, 0]])
        here = self.exists(seconds)
        floor = (np.asarray(level, dtype=float) if self.base == "water" else np.full(n, self.floor)) - height          # of the surface, against the antenna
        detour, amplitude = np.zeros((n, 9)), np.zeros((n, 9), dtype=complex)
        up = np.array([0.0, 0.0, 1.0])
        faces = [(s * along, across, 0.5 * self.size[0], self.size[1]) for s in (1.0, -1.0)]
        faces += [(s * across, along, 0.5 * self.size[1], self.size[0]) for s in (1.0, -1.0)]
        material = {"n": None}

        def own(sine):
            if material["n"] is None:
                material["n"] = complex(permittivity(self.surface, C / wavelength))
            return fresnel(sine, material["n"])

        def opening(ray, reach, hit, middle, axes, sizes):
            """Share of the wave of an infinite plane that a rectangle around ``middle`` gives, for a ray from an image at the distance ``reach`` through ``hit``."""
            total = np.ones(len(ray), dtype=complex)
            for axis, size in zip(axes, sizes, strict=True):
                scale = np.sqrt(2.0 * np.maximum(1.0 - np.sum(ray * axis, axis=1) ** 2, 1e-6) / (wavelength * reach))
                x = np.sum((middle - hit) * axis, axis=1)
                total = total * (knife_edge((x - 0.5 * size) * scale) - knife_edge((x + 0.5 * size) * scale))
            return total

        for i, (flat, wide, off, breadth) in enumerate(faces):
            normal = np.column_stack([flat, np.zeros(n)])
            axis = np.column_stack([wide, np.zeros(n)])
            middle = np.column_stack([place + off * flat, 0.5 * (low + high) - height])
            distance = -np.sum(middle * normal, axis=1)                                         # of the antenna before the face
            sine = np.sum(enu * normal, axis=1)
            rows = np.flatnonzero(here & (distance > 0.05) & (sine > 1e-3))
            if not rows.size:
                continue
            s, nn, d, reach = enu[rows], normal[rows], distance[rows], distance[rows] / sine[rows]
            axes, sizes = (axis[rows], np.broadcast_to(up, s.shape)), (np.full(rows.size, breadth), (high - low)[rows])
            image = -2.0 * d[:, None] * nn
            rough = np.exp(-0.5 * (4.0 * np.pi * self.roughness * sine[rows] / wavelength) ** 2)
            own_frame = None if frame is None else frame[rows]
            size = opening(s, reach, image + reach[:, None] * s, middle[rows], axes, sizes)
            detour[rows, i] = -np.sum(s * image, axis=1)
            amplitude[rows, i] = size * rough * reflect(s, [(nn, own)], np.full(rows.size, wavelength), antenna, own_frame)
            if self.raised:
                continue
            # by way of the surface: first there and then at the side, and the other way round
            deep = floor[rows]
            down = s * [1.0, 1.0, -1.0]
            lower = np.column_stack([np.zeros(rows.size), np.zeros(rows.size), 2.0 * deep])      # image of the antenna in the surface
            first = image + reach[:, None] * down
            second = lower + image + reach[:, None] * s
            size1, size2 = opening(down, reach, first, middle[rows], axes, sizes), opening(s, reach, second, middle[rows], axes, sizes)
            slope = s[:, :2] / s[:, 2:]
            spot1 = first[:, :2] + np.maximum(first[:, 2] - deep, 0.0)[:, None] * slope
            rise = np.maximum(second[:, 2] - deep, 0.0)
            spot2 = second[:, :2] * (-deep / np.maximum(rise - deep, 1e-6))[:, None]
            f = np.full(rows.size, wavelength)

            def surface_at(spot, rows=rows):
                return lambda x: below(rows, spot[:, 0], spot[:, 1], x)

            wave = size1 * reflect(s, [(up, surface_at(spot1)), (nn, own)], f, antenna, own_frame)
            wave += size2 * reflect(s, [(nn, own), (up, surface_at(spot2))], f, antenna, own_frame)
            detour[rows, 5 + i] = -np.sum(s * (image + lower), axis=1)
            amplitude[rows, 5 + i] = rough * wave
        # the top
        away = height - high
        rows = np.flatnonzero(here & (away > 0.05) & (enu[:, 2] > 1e-3))
        if rows.size:
            s, d = enu[rows], away[rows]
            reach = d / s[:, 2]
            image = np.column_stack([np.zeros(rows.size), np.zeros(rows.size), -2.0 * d])
            middle = np.column_stack([place[rows], -d])
            level_ = np.zeros((rows.size, 1))
            size = opening(s, reach, image + reach[:, None] * s, middle, (np.hstack([along[rows], level_]), np.hstack([across[rows], level_])),
                           (np.full(rows.size, self.size[0]), np.full(rows.size, self.size[1])))
            rough = np.exp(-0.5 * (4.0 * np.pi * self.roughness * s[:, 2] / wavelength) ** 2)
            detour[rows, 4] = 2.0 * d * s[:, 2]
            amplitude[rows, 4] = size * rough * reflect(s, [(up, own)], np.full(rows.size, wavelength), antenna, None if frame is None else frame[rows])
        return detour, amplitude
