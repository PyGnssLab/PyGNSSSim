"""Own constellations: satellites that do not exist yet, satellites from two-line elements, and the almanac of GPS.

Walker constellation
    ``i: T/P/F``: T satellites in P planes with the inclination i; the planes are spread evenly over 360 degrees of right ascension (``"delta"``) or over 180
    degrees (``"star"``, for polar orbits); the satellites of neighbouring planes are shifted by F 360 / T degrees along the orbit.

Motion
    ``"numerical"``: integration with the forces of :mod:`pygnsssim.space.propagation`; ``"j2"``: ellipse with the mean rates of node, perigee and anomaly that
    follow from the flattening of the Earth; ``"kepler"``: unperturbed ellipse.  Two-line elements are propagated with SGP4, for which the package ``sgp4`` is
    needed.

References
----------
* Walker (1984): constellations
* Montenbruck and Gill (2000): secular perturbations
* IS-GPS-200N (2022), 20.3.3.5.2.1: almanac
* Vallado et al. (2006): SGP4 and its frame

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import OMEGA_EARTH, C

from .frames import EarthRotation
from .propagation import GM, RADIUS, Forces, kepler_state, propagate, secular_rates


class OrbitTable:
    """Orbits from a table of Earth-fixed positions with equal steps; the interface of the other orbit sources.

    ``xyz`` (k, n, 3) [m] at ``start + k step``; positions in between by polynomials of the ninth degree through ten points.  ``clock`` (n, 2): offset [s] and rate.
    """

    reference_point = "APC"                                                 # own satellites have no antenna calibration
    points = 10

    def __init__(self, satellites: list[str], start, step: float, xyz: np.ndarray, clock: np.ndarray | None = None):
        self.satellites, self.start, self.step, self.xyz = list(satellites), np.datetime64(start, "ns"), float(step), np.asarray(xyz, dtype=float)
        self.clock = np.zeros((len(satellites), 2)) if clock is None else np.asarray(clock, dtype=float)
        self._index = {s: i for i, s in enumerate(self.satellites)}
        if len(self.xyz) < self.points:
            raise ValueError("a table of orbits needs at least ten epochs")
        x = np.arange(self.points, dtype=float)
        self._weight = np.array([1.0 / np.prod([a - b for b in x if b != a]) for a in x])

    def has(self, sat: str) -> bool:
        return str(sat) in self._index

    def state(self, sats, t0, dt=0.0, velocity: bool = False):
        s = (float((np.datetime64(t0, "ns") - self.start).astype(np.int64)) / 1e9 + np.broadcast_to(np.asarray(dt, dtype=float), (len(sats),))) / self.step
        k = np.array([self._index.get(str(x), -1) for x in sats])
        ok = (k >= 0) & (s >= 0.0) & (s <= len(self.xyz) - 1)
        first = np.clip(np.floor(s).astype(int) - self.points // 2 + 1, 0, len(self.xyz) - self.points)
        u = (s - first)[:, None] - np.arange(self.points)
        # Lagrange polynomials and their derivatives, as products without one or two factors
        n = self.points
        value, slope = np.empty(u.shape), np.zeros(u.shape)
        for j in range(n):
            others = [i for i in range(n) if i != j]
            value[:, j] = self._weight[j] * np.prod(u[:, others], axis=1)
            for i in others:
                slope[:, j] += self._weight[j] * np.prod(u[:, [m for m in others if m != i]], axis=1)
        nodes = self.xyz[first[:, None] + np.arange(n), np.maximum(k, 0)[:, None]]
        pos = np.where(ok[:, None], np.einsum("nj,nji->ni", value, nodes), np.nan)
        vel = np.where(ok[:, None], np.einsum("nj,nji->ni", slope, nodes) / self.step, np.nan)
        clk = self.clock[np.maximum(k, 0), 0] + self.clock[np.maximum(k, 0), 1] * s * self.step - 2.0 * np.sum(pos * vel, axis=1) / C**2
        return (pos, clk, vel) if velocity else (pos, clk)


class CombinedOrbits:
    """Several orbit sources with different satellites, for example those of GPS and an own constellation."""

    def __init__(self, sources: list):
        from .orbits import satellites_of

        self.sources = sources
        self._of = {s: i for i, source in enumerate(sources) for s in satellites_of(source)}
        self.satellites = sorted(self._of)

    @property
    def reference_point(self) -> str:
        """That of the first source; own satellites have no antenna in the antenna file, so nothing is added for them."""
        return getattr(self.sources[0], "reference_point", "COM")

    def __getattr__(self, name):
        if name.startswith("__") or "sources" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.sources[0], name)

    def has(self, sat: str) -> bool:
        return str(sat) in self._of

    def state(self, sats, t0, dt=0.0, velocity: bool = False):
        n = len(sats)
        dt = np.broadcast_to(np.asarray(dt, dtype=float), (n,))
        pos, clk, vel = np.full((n, 3), np.nan), np.full(n, np.nan), np.full((n, 3), np.nan)
        which = np.array([self._of.get(str(s), -1) for s in sats])
        for i, source in enumerate(self.sources):
            rows = np.flatnonzero(which == i)
            if rows.size:
                pos[rows], clk[rows], vel[rows] = source.state([str(sats[r]) for r in rows], t0, dt[rows], velocity=True)
        return (pos, clk, vel) if velocity else (pos, clk)


@dataclass
class Constellation:
    """An own constellation.  Exactly one of ``walker``, ``elements``, ``tle`` and ``almanac`` is needed."""

    #: letter of the constellation in the names of the satellites, e.g. "L"; for more than 99 satellites several letters, "LMN"
    system: str = "L"
    name: str = "own"
    #: ``{total, planes, phasing, inclination [deg], altitude [m], pattern = "delta" or "star", eccentricity, perigee [deg], node [deg], anomaly [deg]}``
    walker: dict | None = None
    #: rows [semi-major axis [m], eccentricity, inclination, node, perigee, mean anomaly [deg]]
    elements: list | None = None
    #: file with two-line elements (with or without lines of names); ``select``: numbers of the catalogue or parts of names, default: all
    tle: str | None = None
    #: file with an almanac in the YUMA format
    almanac: str | None = None
    select: list = field(default_factory=list)
    #: epoch of the elements, GPS time; default: start of the scenario
    epoch: str | None = None
    motion: str = "numerical"
    #: settings of :class:`pygnsssim.space.propagation.Forces`
    forces: dict = field(default_factory=dict)
    #: type of the clocks, a name of :data:`pygnsssim.space.clocks.SATELLITE_OSCILLATORS`, ``{h0, h2}``, or "none"
    clock: str | dict = "GALILEO-2"
    #: signals: rows of settings, see :mod:`pygnsssim.signals.custom`
    signals: list = field(default_factory=list)

    def __post_init__(self):
        given = [k for k in ("walker", "elements", "tle", "almanac") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError(f"constellation {self.name!r}: exactly one of walker, elements, tle and almanac is needed, not {given or 'none'}")
        if not re.fullmatch(r"[A-Z]+", self.system) or len(set(self.system)) < len(self.system):
            raise ValueError(f"constellation {self.name!r}: system must be a capital letter, or several different ones")
        if self.motion not in ("numerical", "j2", "kepler"):
            raise ValueError(f"constellation {self.name!r}: unknown motion {self.motion!r}; 'numerical', 'j2' or 'kepler'")

    # ---- elements ------------------------------------------------------------
    def table(self) -> np.ndarray:
        """Elements (n, 6) [m, rad]."""
        if self.elements is not None:
            e = np.atleast_2d(np.array(self.elements, dtype=float))
            if e.shape[1] != 6:
                raise ValueError(f"constellation {self.name!r}: rows of elements need six numbers")
            return np.column_stack([e[:, :2], np.radians(e[:, 2:])])
        return walker(**self.walker)

    def names(self, number: int) -> list[str]:
        """L01, L02, ... L99, M01, ...: the file formats of the IGS have two digits."""
        if number > 99 * len(self.system):
            raise ValueError(f"constellation {self.name!r}: {number} satellites need {-(-number // 99)} letters, for example system = \"LMN\"")
        return [f"{self.system[k // 99]}{k % 99 + 1:02d}" for k in range(number)]

    # ---- orbits ----------------------------------------------------------------
    def orbits(self, scenario, erp=None) -> OrbitTable:
        """The table of positions for a scenario, with some minutes of margin."""
        epochs, margin = scenario.epochs, 900.0
        start = np.datetime64(epochs[0], "ns")
        span = float((epochs[-1] - start).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        if self.tle is not None:
            return self._from_tle(scenario.path(self.tle), start, span, margin, erp)
        if self.almanac is not None:
            return self._from_almanac(scenario.path(self.almanac), start, span, margin)
        elements = self.table()
        when = np.datetime64(self.epoch, "ns") if self.epoch else start
        ahead = float((start - when).astype(np.int64)) / 1e9                                                   # scenario after the epoch of the elements
        period = 2.0 * np.pi * np.sqrt(elements[:, 0].min() ** 3 / GM)
        step = float(np.clip(10.0 * np.floor(period / 2000.0), 10.0, 300.0))
        rotation = EarthRotation(when, max(ahead + span + margin, 0.0) + step, erp) if ahead - margin > -40000.0 else None
        if rotation is None:
            raise ValueError(f"constellation {self.name!r}: the scenario begins more than ten hours before the epoch of the elements")
        # the elements refer to the true equator of their epoch, as if the frame stood still from then on
        first, last = ahead - margin, ahead + span + margin
        number = int(np.ceil((last - first) / step)) + 1
        times = first + step * np.arange(number)
        if self.motion == "numerical":
            x, v = self._celestial(rotation, *kepler_state(elements))
            forces = Forces(**self.forces)
            xyz = np.empty((number, len(x), 3))
            if first < 0:
                back = propagate(x, v, rotation, first, step, forces)
                begin = back[1][-1], back[2][-1]
                times = back[0][-1] + step * np.arange(number + 1)
            else:
                k = int(np.floor(first / step))
                if k > 0:
                    there = propagate(x, v, rotation, k * step, step, forces)
                    begin = there[1][-1], there[2][-1]
                else:
                    begin = x, v
                times = k * step + step * np.arange(number + 1)
            _, path, _ = propagate(*begin, rotation, times[-1], step, forces, first=times[0])
            matrices = rotation.matrices(times)
            xyz = np.einsum("kij,knj->kni", matrices, path[: times.size])
        else:
            rates = secular_rates(elements) if self.motion == "j2" else np.zeros((len(elements), 3))
            matrices = rotation.matrices(times)
            frame = self._frame(rotation)
            xyz = np.empty((times.size, len(elements), 3))
            for k, t in enumerate(times):
                moved = elements.copy()
                moved[:, 3:] += rates * t
                xyz[k] = kepler_state(moved, t)[0] @ (matrices[k] @ frame).T
        return OrbitTable(self.names(len(elements)), when + np.timedelta64(round(times[0] * 1e9), "ns"), step, xyz)

    @staticmethod
    def _frame(rotation: EarthRotation) -> np.ndarray:
        """Matrix from the frame of the elements (true equator of their epoch, x axis towards the equinox) to the celestial frame."""
        import erfa

        _, _, tt = rotation._dates(0.0)
        return erfa.pnm06a(2400000.5, tt).T

    def _celestial(self, rotation, position, velocity) -> tuple[np.ndarray, np.ndarray]:
        m = self._frame(rotation)
        return position @ m.T, velocity @ m.T

    def _from_tle(self, path: Path, start, span: float, margin: float, erp) -> OrbitTable:
        try:
            from sgp4.api import SGP4_ERRORS, Satrec
        except ImportError as e:
            raise ValueError("two-line elements need the package sgp4: pip install sgp4") from e
        found, name = [], ""
        lines = path.read_text(encoding="ascii", errors="replace").splitlines()
        for i, line in enumerate(lines):
            if line.startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
                number = line[2:7].strip()
                if not self.select or any(str(s) == number.lstrip("0") or str(s).upper() in name.upper() for s in self.select):
                    found.append(Satrec.twoline2rv(line, lines[i + 1]))
                name = ""
            elif not line.startswith("2 "):
                name = line.strip().removeprefix("0 ")
        if not found:
            raise ValueError(f"constellation {self.name!r}: {path.name} has no such satellites")
        step = 20.0
        times = -margin + step * np.arange(int(np.ceil((span + 2.0 * margin) / step)) + 1)
        rotation = EarthRotation(start, span + margin, erp)
        import erfa

        dates = [rotation._dates(t) for t in times]
        jd, fr = np.array([2400000.5 + d[0] for d in dates]), np.array([d[1] for d in dates])
        utc = fr - (np.array([float(erp.at(start + np.timedelta64(round(t * 1e9), "ns"))[2]) for t in times]) / 86400.0 if erp is not None else 0.0)
        angle = np.array([erfa.gmst82(a, b) for a, b in zip(jd, fr, strict=True)])
        c, s = np.cos(angle), np.sin(angle)
        xyz = np.empty((times.size, len(found), 3))
        for i, satellite in enumerate(found):
            error, r, _ = satellite.sgp4_array(jd, utc)
            if error.any():
                raise ValueError(f"satellite {satellite.satnum}: {SGP4_ERRORS[int(error.max())]}")
            x, y, z = 1e3 * r.T
            xyz[:, i] = np.column_stack([c * x + s * y, -s * x + c * y, z])                                         # TEME to the pseudo Earth-fixed frame
        if erp is not None:
            pole = np.array([erp.at(start + np.timedelta64(round(t * 1e9), "ns"))[:2] for t in times])
            xyz = np.einsum("kij,knj->kni", erfa.pom00(pole[:, 0], pole[:, 1], 0.0), xyz)
        return OrbitTable(self.names(len(found)), start - np.timedelta64(round(margin * 1e9), "ns"), step, xyz)

    def _from_almanac(self, path: Path, start, span: float, margin: float) -> OrbitTable:
        records = read_yuma(path, start)
        step = 300.0
        times = -margin - 5 * step + step * np.arange(int(np.ceil((span + 2.0 * margin) / step)) + 12)
        xyz, names, clock = [], [], []
        for prn, r in records.items():
            tk = float((start - r["time"]).astype(np.int64)) / 1e9 + times
            _, e, i, _, w, _ = r["elements"]
            a = r["elements"][0]
            m = r["elements"][5] + np.sqrt(3.986005e14 / a**3) * tk
            u = np.mod(m, 2 * np.pi)
            for _ in range(15):
                u = u - (u - e * np.sin(u) - np.mod(m, 2 * np.pi)) / (1.0 - e * np.cos(u))
            argument = np.arctan2(np.sqrt(1.0 - e * e) * np.sin(u), np.cos(u) - e) + w
            radius = a * (1.0 - e * np.cos(u))
            node = r["elements"][3] + (r["node_rate"] - OMEGA_EARTH) * tk - OMEGA_EARTH * r["toa"]
            p, q = radius * np.cos(argument), radius * np.sin(argument)
            xyz.append(np.column_stack([p * np.cos(node) - q * np.cos(i) * np.sin(node), p * np.sin(node) + q * np.cos(i) * np.cos(node), q * np.sin(i)]))
            names.append(f"{self.system[0]}{prn:02d}")
            clock.append([r["af0"] + r["af1"] * tk[0], r["af1"]])
        return OrbitTable(names, start + np.timedelta64(round(times[0] * 1e9), "ns"), step, np.stack(xyz, axis=1), np.array(clock))


def walker(total: int, planes: int, phasing: float = 0, inclination: float = 55.0, altitude: float = 23222e3, pattern: str = "delta", eccentricity: float = 0.0,
           perigee: float = 0.0, node: float = 0.0, anomaly: float = 0.0) -> np.ndarray:
    """Elements (n, 6) [m, rad] of a Walker constellation; angles in degrees, the ``altitude`` [m] is that above the equator radius."""
    if total % planes:
        raise ValueError("a Walker constellation has the same number of satellites in every plane: total must be a multiple of planes")
    if pattern not in ("delta", "star"):
        raise ValueError(f"unknown pattern {pattern!r}: 'delta' or 'star'")
    per_plane = total // planes
    spread = 360.0 if pattern == "delta" else 180.0
    plane, slot = np.divmod(np.arange(total), per_plane)
    out = np.zeros((total, 6))
    out[:, 0], out[:, 1], out[:, 2] = RADIUS + altitude, eccentricity, inclination
    out[:, 3] = node + plane * spread / planes
    out[:, 4], out[:, 5] = perigee, anomaly + slot * 360.0 / per_plane + plane * phasing * 360.0 / total
    out[:, 2:] = np.radians(out[:, 2:])
    out[:, 3:] = np.mod(out[:, 3:], 2.0 * np.pi)
    return out


def read_yuma(path, near) -> dict[int, dict]:
    """Almanac of GPS in the YUMA format: number of the satellite -> elements [m, rad], rates, clock.  The week numbers begin anew every 1024 weeks; that next to the
    date ``near`` is taken."""
    out: dict[int, dict] = {}
    names = {"id": "id", "health": "health", "eccentricity": "e", "time of applicability(s)": "toa", "orbital inclination(rad)": "i", "rate of right ascen(r/s)": "rate",
             "sqrt(a)  (m 1/2)": "root", "right ascen at week(rad)": "node", "argument of perigee(rad)": "w", "mean anom(rad)": "m", "af0(s)": "af0",
             "af1(s/s)": "af1", "week": "week"}
    record: dict[str, float] = {}

    def finish():
        if {"id", "root", "week"} <= set(record) and record.get("health", 0) == 0:
            now = int(gtime.gps_week_sow(near)[0])
            week = int(record["week"]) + 1024 * round((now - record["week"]) / 1024)
            out[int(record["id"])] = {
                "elements": np.array([record["root"] ** 2, record["e"], record["i"], record["node"], record["w"], record["m"]]), "node_rate": record["rate"],
                "toa": record["toa"], "time": np.datetime64(gtime.from_gps_week(week, record["toa"]), "ns"), "af0": record["af0"], "af1": record["af1"]}

    for line in Path(path).read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("****"):
            finish()
            record = {}
        elif ":" in line:
            key, value = line.split(":", 1)
            key = re.sub(r"\s+", " ", key.strip().lower())
            for text, short in names.items():
                if re.sub(r"\s+", " ", text) == key:
                    record[short] = float(value)
    finish()
    if not out:
        raise ValueError(f"{Path(path).name}: no healthy satellites in the YUMA format")
    return out
