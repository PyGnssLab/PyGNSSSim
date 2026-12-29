"""Signals between buildings and trees: a three-dimensional scene with plane faces.

For every satellite the rays from the antenna are followed (all rays to a satellite are parallel):

direct ray
    Free, or blocked by a face.  At the edge of a building the wave is diffracted: near the shadow line the direct signal fades gradually, and behind the edge
    a weak signal remains.  The edge of the outline that disturbs the ray most is taken as a knife edge (ITU-R P.526)::

        F(v) = (1 + j) / 2  integral from v to infinity of exp(-j pi t^2 / 2) dt,     v = h sqrt(2 / (lambda d))

    with the distance h of the ray from the edge, positive if the ray is blocked, and the distance d of the edge from the antenna.

reflections
    The antenna is mirrored at a face; the ray from the image to the satellite must pass through the face, and neither part of the way may be blocked.  Two
    reflections one after another are possible (``order = 2``).  Strength and polarisation follow from Fresnel's equations, as for the planes of
    :mod:`pygnsssim.environment.multipath`.  A face is supposed to be large against the zone of the reflection, some metres.

trees
    Ellipsoids that weaken the signal by ``A = Am (1 - exp(-g s / Am))`` for the way s through the leaves (ITU-R P.833).

The receiver adds up all waves.  If the direct one is missing, it follows the strongest reflection, and the range is too long by its detour (NLOS).

Scenes come from lists of buildings, from OpenStreetMap (``.osm``), GeoJSON, CityGML (``.gml``) or OBJ files.

References
----------
* ITU-R P.526 (2019): knife edge, 4.1
* ITU-R P.833 (2021): attenuation by leaves, 2.1
* Braasch (2017): sum of the waves in the receiver
* Abramowitz and Stegun (1964): Fresnel integrals, 7.3.9 to 7.3.33

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from pygnsslab.constants import C
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic, geodetic_to_ecef

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from .multipath import antenna_of, combine, reflect
from .surfaces import permittivity


def knife_edge(v) -> np.ndarray:
    """Complex field behind a knife edge relative to the free field; ``v`` > 0: the straight line is blocked.  Error below 0.003."""
    v = np.asarray(v, dtype=float)
    x = np.abs(v)
    f, g = (1.0 + 0.926 * x) / (2.0 + 1.792 * x + 3.104 * x**2), 1.0 / (2.0 + 4.142 * x + 3.492 * x**2 + 6.670 * x**3)
    s, c = np.sin(0.5 * np.pi * x**2), np.cos(0.5 * np.pi * x**2)
    rest = (g * c - f * s) - 1j * (f * c + g * s)                                                    # integral from |v| to infinity
    whole = 1.0 - 1.0j
    return 0.5 * (1.0 + 1.0j) * np.where(v >= 0.0, rest, whole - rest)


class Scene:
    """Plane faces and trees in local coordinates (east, north, up [m]) about an ``origin`` (latitude, longitude [deg], ellipsoidal height [m])."""

    def __init__(self, origin):
        lat, lon, h = (float(v) for v in origin)
        self._lat, self._lon = np.radians(lat), np.radians(lon)
        self._xyz = geodetic_to_ecef(self._lat, self._lon, h)
        #: faces: corners (k, 3), counter-clockwise seen from outside
        self.faces: list[np.ndarray] = []
        self.surfaces: list = []
        self.owner: list[int] = []
        #: owners whose faces lie on the ground and have no edges of their own
        self._flat: set[int] = set()
        #: trees: centre (3,), half axes (3,)
        self.trees: list[tuple[np.ndarray, np.ndarray]] = []
        self._count = 0

    # ---- building the scene ------------------------------------------------------
    def local(self, xyz: np.ndarray) -> np.ndarray:
        """Earth-fixed positions (n, 3) in the axes of the scene."""
        return np.atleast_2d(ecef_to_enu(np.atleast_2d(xyz) - self._xyz, float(self._lat), float(self._lon)))

    def from_degrees(self, lat, lon) -> np.ndarray:
        """East and north [m] of points on the ellipsoid (n, 2)."""
        lat, lon = np.radians(np.atleast_1d(lat)), np.radians(np.atleast_1d(lon))
        _, _, h = ecef_to_geodetic(self._xyz)
        return self.local(geodetic_to_ecef(lat, lon, np.full(lat.size, float(h))))[:, :2]

    def _face(self, corners, surface, owner: int) -> None:
        corners = np.asarray(corners, dtype=float)
        self.faces.append(corners)
        self.surfaces.append(surface)
        self.owner.append(owner)

    def add_building(self, footprint, height: float, base: float = 0.0, surface="concrete", roof=None) -> None:
        """Vertical walls on the ``footprint`` [[east, north], ...] [m] from ``base`` to ``base + height``, and a flat roof."""
        p = np.asarray(footprint, dtype=float)
        if len(p) > 1 and np.allclose(p[0], p[-1]):
            p = p[:-1]
        if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or height <= 0:
            raise ValueError("a building needs a footprint of at least three points [east, north] and a positive height")
        permittivity(surface, 1.5e9)
        area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
        if area < 0:
            p = p[::-1]
        top, k = base + height, self._count
        for a, b in zip(p, np.roll(p, -1, axis=0), strict=True):
            self._face([[*a, base], [*b, base], [*b, top], [*a, top]], surface, k)
        self._face(np.column_stack([p, np.full(len(p), top)]), roof or surface, k)
        if base > 0.0:
            self._face(np.column_stack([p, np.full(len(p), base)])[::-1], surface, k)
        self._count += 1

    def add_ground(self, height: float = 0.0, surface="concrete", size: float = 2000.0) -> None:
        """A horizontal square of ground."""
        s = 0.5 * size
        self._face([[-s, -s, height], [s, -s, height], [s, s, height], [-s, s, height]], surface, self._count)
        self._flat.add(self._count)
        self._count += 1

    def add_tree(self, position, radius: float = 3.0, bottom: float = 2.0, top: float = 9.0) -> None:
        """A canopy between the heights ``bottom`` and ``top``."""
        self.trees.append((np.array([*position, 0.5 * (bottom + top)], dtype=float), np.array([radius, radius, 0.5 * (top - bottom)], dtype=float)))

    def add_geojson(self, path, height: float = 10.0, surface="concrete") -> int:
        """Buildings from the polygons of a GeoJSON file.  Their height is taken from the properties ``height`` [m] or ``building:levels`` (3 m each), else ``height``."""
        data, before = json.loads(Path(path).read_text(encoding="utf-8")), self._count
        for feature in data.get("features", []):
            geometry, properties = feature.get("geometry") or {}, feature.get("properties") or {}
            parts = {"Polygon": lambda c: [c], "MultiPolygon": lambda c: c}.get(geometry.get("type"))
            if parts is None:
                continue
            h, low = _number(properties.get("height")) or 3.0 * _number(properties.get("building:levels")) or height, _number(properties.get("min_height"))
            if h <= low:
                continue
            for rings in parts(geometry["coordinates"]):
                lon, lat = np.array([c[:2] for c in rings[0]], dtype=float).T                       # courts inside of buildings are filled
                self.add_building(self.from_degrees(lat, lon), h - low, low, surface)
        return self._count - before

    def add_osm(self, path, height: float = 10.0, surface="concrete") -> int:
        """Buildings of an OpenStreetMap file (``.osm``): closed ways with the tag ``building``.  Height as for GeoJSON; relations of several ways are left out."""
        root, before = _tree(path), self._count
        nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node") if n.get("lat") is not None}
        for way in root.iter("way"):
            tags = {t.get("k"): t.get("v") for t in way.iter("tag")}
            refs = [n.get("ref") for n in way.iter("nd")]
            if tags.get("building", "no") == "no" or len(refs) < 4 or refs[0] != refs[-1] or any(r not in nodes for r in refs):
                continue
            lat, lon = np.array([nodes[r] for r in refs]).T
            h = _number(tags.get("height")) or 3.0 * _number(tags.get("building:levels")) or height
            low = _number(tags.get("min_height"))
            if h > low:
                self.add_building(self.from_degrees(lat, lon), h - low, low, surface)
        return self._count - before

    def add_citygml(self, path, zero, turn: float = 0.0, surface="concrete") -> int:
        """Outer rings of all polygons of the buildings in a CityGML file.

        The coordinates are those of a map projection: ``zero`` is its easting, northing [m] and height of the zero point of the scene, ``turn`` [deg] the
        direction of its north axis, clockwise from true north (the convergence of the meridians with the opposite sign).
        """
        c, s, count = np.cos(np.radians(turn)), np.sin(np.radians(turn)), 0
        zero = np.asarray(zero, dtype=float)
        for body in _tree(path).iter():
            if _name(body) != "Building":
                continue
            seen = set()
            for polygon in body.iter():
                if _name(polygon) != "Polygon":
                    continue
                ring = next((r for x in polygon if _name(x) == "exterior" for r in x.iter() if _name(r) in ("posList", "pos")), None)
                if ring is None:
                    continue
                texts = [r.text for r in polygon.iter() if _name(r) == "pos"] if _name(ring) == "pos" else [ring.text]
                numbers = [float(v) for text in texts for v in text.split()]
                p = np.array(numbers).reshape(-1, 3) - zero
                if len(p) > 3 and np.allclose(p[0], p[-1]):
                    p = p[:-1]
                key = tuple(sorted(tuple(np.round(q, 2)) for q in p))
                if len(p) < 3 or key in seen or np.linalg.norm(np.sum(np.cross(p - p[0], np.roll(p, -1, axis=0) - p[0]), axis=0)) < 1e-3:
                    continue                                                                    # the same face may belong to two levels of detail
                seen.add(key)
                self._face(np.column_stack([p[:, 0] * c + p[:, 1] * s, p[:, 1] * c - p[:, 0] * s, p[:, 2]]), surface, self._count)
                count += 1
            self._count += 1
        return count

    def add_obj(self, path, surface="concrete") -> int:
        """Faces of a Wavefront OBJ file: x east, y north, z up [m], corners counter-clockwise seen from outside.  Names of materials that are known are used."""
        points, now, count = [], surface, 0
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            f = line.split()
            if not f:
                continue
            if f[0] == "v":
                points.append([float(v) for v in f[1:4]])
            elif f[0] == "usemtl":
                try:
                    permittivity(f[1], 1.5e9)
                    now = f[1]
                except ValueError:
                    now = surface
            elif f[0] in ("o", "g"):
                self._count += 1
            elif f[0] == "f":
                index = [int(v.split("/")[0]) for v in f[1:]]
                corners = np.array([points[i - 1 if i > 0 else i] for i in index])
                self._face(corners, now, self._count)
                count += 1
        self._count += 1
        return count

    # ---- geometry --------------------------------------------------------------------
    def prepare(self) -> None:
        """Arrays of all faces for the intersections."""
        n = len(self.faces)
        m = max((len(f) for f in self.faces), default=3)
        self.normal, self.offset = np.zeros((n, 3)), np.zeros(n)
        self._axes, self._corners, self._size = np.zeros((n, 2, 3)), np.zeros((n, m, 2)), np.zeros(n, dtype=int)
        self.centre, self.reach = np.zeros((n, 3)), np.zeros(n)
        for i, f in enumerate(self.faces):
            normal = np.sum(np.cross(f - f[0], np.roll(f, -1, axis=0) - f[0]), axis=0)               # of any plane polygon
            size = np.linalg.norm(normal)
            if size < 1e-9:
                raise ValueError("a face of the scene has no area")
            normal /= size
            if np.abs((f - f[0]) @ normal).max() > 0.05:
                raise ValueError("a face of the scene is not plane")
            one = f[1] - f[0]
            one = one / np.linalg.norm(one)
            axes = np.array([one, np.cross(normal, one)])
            self.normal[i], self.offset[i], self._axes[i] = normal, f[0] @ normal, axes
            self._corners[i, : len(f)], self._size[i] = f @ axes.T, len(f)
            self._corners[i, len(f):] = self._corners[i, len(f) - 1]
            self.centre[i] = f.mean(axis=0)
            self.reach[i] = np.linalg.norm(f - self.centre[i], axis=1).max()
        self.owners = np.array(self.owner, dtype=int)
        self._find_edges()

    def _find_edges(self) -> None:
        """Convex edges of the bodies with the two faces at each of them; an edge of a single face gets -1, and is left out on the ground."""
        found: dict[tuple, list] = {}
        for i, f in enumerate(self.faces):
            if self.owner[i] in self._flat:
                continue
            for a, b in zip(f, np.roll(f, -1, axis=0), strict=True):
                key = tuple(sorted((tuple(np.round(a, 3)), tuple(np.round(b, 3)))))
                if key[0] != key[1]:
                    found.setdefault((self.owner[i], *key), []).append((i, a, b))
        #: edges: start, unit vector, length, owner, faces at it
        self.edges: list[tuple] = []
        for (owner, *_), users in found.items():
            i, a, b = users[0]
            size = float(np.linalg.norm(b - a))
            e = (b - a) / size
            if len(users) == 1:
                if max(a[2], b[2]) > 0.05:
                    self.edges.append((a, e, size, owner, i, -1))
            elif np.cross(self.normal[i], self.normal[users[1][0]]) @ e > 1e-3:
                self.edges.append((a, e, size, owner, i, users[1][0]))

    def _inside(self, point: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """Whether points (..., 3) in the planes of the ``faces`` (...) are inside their polygons."""
        q = np.einsum("...ij,...j->...i", self._axes[faces], point)
        c = self._corners[faces]
        nxt = np.roll(c, -1, axis=-2)
        x, y = q[..., None, 0], q[..., None, 1]
        crosses = (c[..., 1] > y) != (nxt[..., 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = c[..., 0] + (y - c[..., 1]) * (nxt[..., 0] - c[..., 0]) / (nxt[..., 1] - c[..., 1])
        return np.sum(crosses & (x < at), axis=-1) % 2 == 1

    def hits(self, start: np.ndarray, direction: np.ndarray, length=None, faces=None) -> tuple[np.ndarray, np.ndarray]:
        """Numbers of rays and faces that meet: rays (n,) from ``start`` in the unit ``direction`` (n, 3), up to ``length`` (n,) [m] or without end."""
        faces = np.arange(len(self.faces)) if faces is None else faces
        rays, met = [np.zeros(0, dtype=int)], [np.zeros(0, dtype=int)]
        for i in range(0, len(start) if faces.size else 0, 2000):
            s = slice(i, i + 2000)
            speed = direction[s] @ self.normal[faces].T
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (self.offset[faces] - start[s] @ self.normal[faces].T) / speed
            ok = np.isfinite(t) & (t > 1e-3)
            if length is not None:
                ok &= t < np.asarray(length)[s][:, None] - 1e-3
            a, b = np.nonzero(ok)
            hit = self._inside(start[s][a] + t[a, b][:, None] * direction[s][a], faces[b])
            rays.append(i + a[hit])
            met.append(faces[b[hit]])
        return np.concatenate(rays), np.concatenate(met)

    def blocked(self, start: np.ndarray, direction: np.ndarray, length=None, faces=None) -> np.ndarray:
        """Whether something is on the way of each ray (n,)."""
        out = np.zeros(len(start), dtype=bool)
        out[self.hits(start, direction, length, faces)[0]] = True
        return out

    def leaves(self, start: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Way of the rays through the canopies of all trees [m] (n,)."""
        out = np.zeros(len(start))
        for centre, half in self.trees:
            o, d = (start - centre) / half, direction / half
            a, b, c = np.sum(d * d, axis=1), np.sum(o * d, axis=1), np.sum(o * o, axis=1) - 1.0
            root = b * b - a * c
            ok = root > 0
            r = np.sqrt(np.maximum(root, 0.0))
            out += np.where(ok, np.maximum((-b + r) / a, 0.0) - np.maximum((-b - r) / a, 0.0), 0.0)
        return out

    def edge_parameter(self, start: np.ndarray, direction: np.ndarray, blockers: np.ndarray, limit: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
        """Distance h [m] of the rays from the edge that matters, and the distance d [m] of this edge from the start.

        Only edges on the outline of a body as seen from the start count: one face looks at it, the other one does not.  ``blockers``: pairs (ray, body)
        of the bodies in the way.  A blocked ray takes the shortest way around each of its blockers, and the blocker with the largest detour counts.  A free
        ray has the edge with the smallest h / sqrt(d); beyond ``limit`` [sqrt(m)] nothing disturbs it, and h is infinite.
        """
        n = len(start)
        free = np.ones(n, dtype=bool)
        free[blockers[:, 0]] = False
        out_v, out_h, out_d = np.where(free, np.inf, -np.inf), np.full(n, np.inf), np.ones(n)
        side = (start @ self.normal.T - self.offset > 0.0) if self.edges else None
        by_owner: dict[int, list] = {}
        for edge in self.edges:
            by_owner.setdefault(edge[3], []).append(edge)
        for owner, edges in by_owner.items():
            mine = np.zeros(n, dtype=bool)
            mine[blockers[blockers[:, 1] == owner, 0]] = True
            rows = np.flatnonzero(mine | free)
            if not rows.size:
                continue
            best, best_h, best_d = np.full(rows.size, np.inf), np.full(rows.size, np.inf), np.ones(rows.size)
            x, u = start[rows], direction[rows]
            for a, e, size, _, i, j in edges:
                outline = np.ones(rows.size, dtype=bool) if j < 0 else side[rows, i] != side[rows, j]
                if not outline.any():
                    continue
                w = x - a
                k, along_ray, along_edge = u @ e, np.sum(w * u, axis=1), w @ e
                den = 1.0 - k**2
                t = np.where(den > 1e-9, (k * along_edge - along_ray) / np.maximum(den, 1e-9), -along_ray)
                point = a + np.clip(along_edge + t * k, 0.0, size)[:, None] * e                                    # of the edge, nearest to the ray
                t = np.sum((point - x) * u, axis=1)
                h = np.linalg.norm(x + t[:, None] * u - point, axis=1)
                v = np.where(outline & (t > 0.1), h / np.sqrt(np.maximum(t, 0.1)), np.inf)
                closer = v < best
                best, best_h, best_d = np.where(closer, v, best), np.where(closer, h, best_h), np.where(closer, t, best_d)
            blocked = mine[rows]
            take = np.where(blocked, best > out_v[rows], (best < out_v[rows]) & (best < limit))
            out_v[rows[take]], out_h[rows[take]], out_d[rows[take]] = best[take], best_h[take], best_d[take]
        return out_h, out_d


def _tree(path):
    """Root of an XML file.  Files with own entities are refused: they can expand without limit."""
    data = Path(path).read_bytes()
    if b"<!ENTITY" in data:
        raise ValueError(f"{path}: entities are not allowed in files of buildings")
    return ElementTree.fromstring(data)


def _name(element) -> str:
    """Name of an element without its namespace."""
    return element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""


def _number(value) -> float:
    """The number at the beginning of a text such as ``"12 m"``; 0 if there is none."""
    try:
        return float(str(value).split()[0].rstrip("m"))
    except (ValueError, IndexError):
        return 0.0


@register("scene")
class SceneEffect(Effect):
    """Buildings, ground and trees around the antenna: blocked, diffracted and reflected signals.

    ``origin``: latitude, longitude [deg] and height [m] of the zero point of the scene, its height is that of the ground; default: the first receiver,
    1.5 m below.  ``buildings``: tables ``{footprint = [[east, north], ...], height, base, surface, roof}`` in metres, or with ``corners`` in degrees
    [[latitude, longitude], ...]; ``file``: OpenStreetMap, GeoJSON, CityGML (with ``zero`` and ``turn``, see :meth:`Scene.add_citygml`) or OBJ;
    ``height`` [m] of its buildings that have none of their own; ``surface`` of all buildings; ``trees``: tables ``{position = [east, north], radius,
    bottom, top}``; ``ground``: surface of the ground, or ``"none"``; ``order`` of the reflections, 0 to 2; ``diffraction``; ``distance`` [m]: buildings
    farther away are not looked at; ``leaves``: attenuation of leaves [dB/m], and ``leaves_most`` [dB]; ``antenna``, ``pattern``, ``shielding``, ``spacing``,
    ``bandwidth``: as for the effect ``multipath``; signals weakened below ``least`` [dB] are lost.
    """

    stage = "environment"

    def __init__(self, origin: list | None = None, buildings: list | None = None, file: str = "", trees: list | None = None, ground: str = "concrete", order: int = 1,
                 diffraction: bool = True, distance: float = 300.0, height: float = 10.0, surface: str = "concrete", leaves: float = 0.25, leaves_most: float = 28.0,
                 pattern: float | None = None, shielding: float | None = None, spacing: float = 5e-8, bandwidth: float = 4e7,
                 least: float = -30.0, zero: list | None = None, turn: float = 0.0, antenna: str | None = None):
        self.origin, self.buildings, self.file, self.trees = origin, list(buildings or []), file, list(trees or [])
        self.ground, self.order, self.diffraction, self.distance = ground, int(order), bool(diffraction), float(distance)
        self.height, self.surface, self.leaves, self.leaves_most = float(height), surface, float(leaves), float(leaves_most)
        self.antenna, self.spacing, self.bandwidth = antenna_of(antenna, "turnstile", pattern, shielding), float(spacing), float(bandwidth)
        self.least, self.zero, self.turn = float(least), zero, float(turn)
        if self.order not in (0, 1, 2):
            raise ValueError("scene: the order of the reflections must be 0, 1 or 2")

    def prepare(self, world, receiver) -> None:
        origin = self.origin
        if origin is None:
            first = world.scenario.receivers[0].marker()
            if first is None:
                raise ValueError("scene: the origin is needed, because the first receiver moves")
            lat, lon, h = ecef_to_geodetic(first)
            origin = [np.degrees(lat), np.degrees(lon), h - 1.5]
        scene = Scene(origin)
        for b in self.buildings:
            b = dict(b)
            if "corners" in b:
                lat, lon = np.array(b.pop("corners"), dtype=float).T
                b["footprint"] = scene.from_degrees(lat, lon)
            scene.add_building(**{"surface": self.surface, **b})
        if self.file:
            path = world.scenario.path(self.file)
            kind = path.suffix.lower()
            if kind == ".obj":
                scene.add_obj(path, self.surface)
            elif kind == ".osm":
                scene.add_osm(path, self.height, self.surface)
            elif kind in (".gml", ".citygml"):
                if self.zero is None:
                    raise ValueError("scene: a CityGML file needs zero = [easting, northing, height] of the origin in its projection")
                scene.add_citygml(path, self.zero, self.turn, self.surface)
            elif kind in (".geojson", ".json"):
                scene.add_geojson(path, self.height, self.surface)
            else:
                raise ValueError(f"{path.name}: unknown kind of scene file; .osm, .geojson, .gml or .obj")
        for t in self.trees:
            scene.add_tree(**t)
        if self.ground != "none":
            scene.add_ground(0.0, self.ground)
        scene.prepare()
        self.scene, self._paths = scene, None

    # ---- rays ---------------------------------------------------------------------
    def _trace(self, place: np.ndarray, u: np.ndarray) -> dict:
        """Which rays exist for antennas at ``place`` (n, 3) and the directions ``u`` (n, 3) to the satellites."""
        s = self.scene
        near = np.arange(len(s.faces))
        middle = 0.5 * (place.min(axis=0) + place.max(axis=0))
        spread = np.linalg.norm(place - middle, axis=1).max()
        near = near[np.linalg.norm(s.centre - middle, axis=1) - s.reach < self.distance + spread]
        ray, face = s.hits(place, u, faces=near)
        blockers = np.unique(np.column_stack([ray, s.owners[face]]), axis=0) if ray.size else np.zeros((0, 2), dtype=int)
        rays: list[tuple] = []
        front = place @ s.normal[near].T - s.offset[near]                                                   # distance of the antenna from every face
        slope = u @ s.normal[near].T
        if self.order >= 1:
            a, b = np.nonzero((front > 1e-3) & (slope > 1e-3))
            f = near[b]
            d, k = front[a, b], slope[a, b]
            image = place[a] - 2.0 * d[:, None] * s.normal[f]
            point = image + (d / k)[:, None] * u[a]
            ok = s._inside(point, f)
            a, f, point = a[ok], f[ok], point[ok]
            way = point - place[a]
            length = np.linalg.norm(way, axis=1)
            ok = ~s.blocked(place[a], way / length[:, None], length, near) & ~s.blocked(point, u[a], None, near)
            rays.append((a[ok], np.column_stack([f[ok], np.full(ok.sum(), -1)])))
        if self.order == 2 and near.size:
            rays.append(self._twice(place, u, near, front))
        index = np.concatenate([r[0] for r in rays]) if rays else np.zeros(0, dtype=int)
        faces = np.concatenate([r[1] for r in rays]) if rays else np.zeros((0, 2), dtype=int)
        return {"blockers": blockers, "index": index, "faces": faces}

    def _twice(self, place, u, near, front) -> tuple[np.ndarray, np.ndarray]:
        """Rays with two reflections: from the satellite to the face g, then to f, then to the antenna."""
        s, found, faces = self.scene, [], []
        for g in near:
            k = u @ s.normal[g]
            lit = k > 1e-3
            if not lit.any():
                continue
            turned = u - 2.0 * k[:, None] * s.normal[g]                                                       # direction from f towards g, reversed ray
            for j, f in enumerate(near):
                if f == g:
                    continue
                q = turned @ s.normal[f]
                rows = np.flatnonzero(lit & (front[:, j] > 1e-3) & (q > 1e-3))
                if not rows.size:
                    continue
                d = front[rows, j]
                one = place[rows] - 2.0 * d[:, None] * s.normal[f] + (d / q[rows])[:, None] * turned[rows]       # point on f
                rows, one = (x[s._inside(one, np.full(rows.size, f))] for x in (rows, one))
                speed = turned[rows] @ s.normal[g]                                                                # negative: towards g
                height = one @ s.normal[g] - s.offset[g]
                ok = (height > 1e-3) & (speed < -1e-3)
                rows, one, t = rows[ok], one[ok], -height[ok] / speed[ok]
                two = one + t[:, None] * turned[rows]
                ok = s._inside(two, np.full(rows.size, g))
                rows, one, two, t = rows[ok], one[ok], two[ok], t[ok]
                if not rows.size:
                    continue
                way = one - place[rows]
                length = np.linalg.norm(way, axis=1)
                ok = (~s.blocked(place[rows], way / length[:, None], length, near) & ~s.blocked(one, turned[rows], t, near) & ~s.blocked(two, u[rows], None, near))
                found.append(rows[ok])
                faces.append(np.column_stack([np.full(ok.sum(), f), np.full(ok.sum(), g)]))
        if not found:
            return np.zeros(0, dtype=int), np.zeros((0, 2), dtype=int)
        return np.concatenate(found), np.concatenate(faces)

    def __call__(self, links, random) -> Contribution:
        s = self.scene
        if not len(links):
            return Contribution()
        place = s.local(links.receiver_xyz)[links.epoch_index]
        u = s.local(s._xyz + links.direction)
        if links.shift == 0.0:
            chunks = [slice(i, min(i + 3000, len(links))) for i in range(0, len(links), 3000)]
            parts = [self._trace(place[c], u[c]) for c in chunks]
            self._paths = {"blockers": np.concatenate([p["blockers"] + [c.start, 0] for p, c in zip(parts, chunks, strict=True)]),
                           "index": np.concatenate([p["index"] + c.start for p, c in zip(parts, chunks, strict=True)]),
                           "faces": np.concatenate([p["faces"] for p in parts])}
        rays = self._paths
        hidden = np.zeros(len(links), dtype=bool)
        hidden[rays["blockers"][:, 0]] = True
        links.notes["nlos"] = hidden
        h, d = np.full(len(links), np.inf), np.ones(len(links))
        if self.diffraction:
            h, d = s.edge_parameter(place, u, rays["blockers"])
        around = np.where(hidden & np.isfinite(h), 0.5 * np.where(np.isfinite(h), h, 0.0) ** 2 / d, 0.0)                    # detour of the diffracted ray
        through = s.leaves(place, u) if s.trees else np.zeros(len(links))
        damping = 10.0 ** (-self.leaves_most * (1.0 - np.exp(-self.leaves * through / self.leaves_most)) / 20.0)
        # reflections as a table (n, r): number of the ray in its link
        index, faces = rays["index"], rays["faces"]
        order = np.argsort(index, kind="stable")
        index, faces = index[order], faces[order]
        number = np.arange(index.size) - np.searchsorted(index, index)
        most = int(number.max()) + 1 if index.size else 0
        detour = self._detour(place[index], u[index], faces)
        code, phase, cn0, angle = (np.zeros(links.shape) for _ in range(4))
        which = np.zeros(links.shape, dtype=int)
        frame = links.antenna_frame
        for letter, signals in links.signals.items():
            rows = np.flatnonzero(links.system == letter)
            if not rows.size:
                continue
            for i, signal in enumerate(signals):
                f = links.frequency[rows, i]
                ok = rows[np.isfinite(f)]
                if not ok.size:
                    continue
                wavelength = np.full(len(links), np.nan)
                wavelength[ok] = C / links.frequency[ok, i]
                v = np.where(hidden, 1.0, -1.0) * np.where(np.isfinite(h), h, 0.0) * np.sqrt(2.0 / (np.where(np.isnan(wavelength), 1.0, wavelength) * d))
                direct = np.where(np.isfinite(h), knife_edge(v) * np.where(hidden, np.exp(0.5j * np.pi * v**2), 1.0), np.where(hidden, 0.0, 1.0)) * damping
                mine = np.isin(index, ok)
                wave = self._amplitude(u[index[mine]], faces[mine], wavelength[index[mine]], None if frame is None else frame[index[mine]])
                table, way = np.zeros((len(links), most + 1), dtype=complex), np.zeros((len(links), most + 1))
                table[:, 0], way[:, 0] = direct, around
                table[index[mine], number[mine] + 1], way[index[mine], number[mine] + 1] = wave, detour[mine]
                if links.shift == 0.0:
                    which[ok, i] = np.argmax(np.abs(table[ok]), axis=1)
                else:
                    which[ok, i] = self._which[ok, i]
                k = which[ok, i]
                main, base = table[ok, k], way[ok, k]
                weak = np.abs(main) < 1e-6
                relative = np.where(weak[:, None], 0.0, table[ok] / np.where(weak, 1.0, main)[:, None])
                relative[np.arange(ok.size), k] = 0.0
                a, b, c = combine(way[ok] - base[:, None], relative, wavelength[ok], modulation(letter, signal), self.spacing, self.bandwidth)
                angle[ok, i] = np.angle(np.where(weak, 1.0, main))
                code[ok, i], phase[ok, i] = base + a, base + b
                cn0[ok, i] = np.where(weak, -80.0, 20.0 * np.log10(np.maximum(np.abs(main), 1e-9)) + c)
        # the phase of the reflection itself, without jumps from one epoch to the next or between the moments around an epoch
        if links.shift == 0.0:
            for j in range(len(links.satellites)):
                rows = links.rows_of_satellite(j)
                angle[rows] = np.unwrap(angle[rows], axis=0)
            self._angle, self._which = angle, which
        else:
            angle += 2.0 * np.pi * np.round((self._angle - angle) / (2.0 * np.pi))
        phase -= np.nan_to_num(C / links.frequency) / (2.0 * np.pi) * angle
        if links.shift != 0.0:
            return Contribution(code=code, phase=phase)
        return Contribution(code=code, phase=phase, cn0=cn0, lost=cn0 < self.least, slip=self._changes(links, which))

    def _detour(self, place, u, faces) -> np.ndarray:
        """Detour of the reflected rays [m]: the path is that from the image of the antenna, mirrored at the last face and, with two of them, at the first."""
        s = self.scene
        f, g = faces.T if len(faces) else (np.zeros(0, dtype=int),) * 2
        two = g >= 0
        d = np.sum(place * s.normal[f], axis=1) - s.offset[f]
        image = place - 2.0 * d[:, None] * s.normal[f]
        e = np.where(two, np.sum(image * s.normal[np.maximum(g, 0)], axis=1) - s.offset[np.maximum(g, 0)], 0.0)
        last = image - 2.0 * e[:, None] * s.normal[np.maximum(g, 0)] * two[:, None]
        return np.sum((place - last) * u, axis=1)

    def _amplitude(self, u, faces, wavelength, frame) -> np.ndarray:
        """Complex amplitudes of the reflected rays relative to the direct wave without obstacles."""
        s, out = self.scene, np.zeros(len(u), dtype=complex)
        if not len(u):
            return out
        f, g = faces.T
        surface = np.array([str(x) for x in s.surfaces], dtype=object)
        for a in np.unique(np.column_stack([surface[f], np.where(g >= 0, surface[np.maximum(g, 0)], "")]).astype(str), axis=0):
            rows = np.flatnonzero((surface[f] == a[0]) & (np.where(g >= 0, surface[np.maximum(g, 0)], "") == a[1]))
            chain = []
            if a[1]:
                chain.append((s.normal[g[rows]], s.surfaces[g[rows[0]]]))
            chain.append((s.normal[f[rows]], s.surfaces[f[rows[0]]]))
            out[rows] = reflect(u[rows], chain, wavelength[rows], self.antenna, None if frame is None else frame[rows])
        return out

    @staticmethod
    def _changes(links, which) -> np.ndarray:
        """A slip where the receiver begins to follow another ray: the phase starts anew."""
        slip = np.zeros(which.shape)
        for j in range(len(links.satellites)):
            rows = links.rows_of_satellite(j)
            if rows.size > 1:
                step = np.diff(which[rows], axis=0) != 0
                slip[rows[1:]] = np.where(step, 1.0 + rows[1:, None] % 7, 0.0)
        return slip

