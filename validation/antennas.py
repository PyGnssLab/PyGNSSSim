"""Responses of antennas from their construction: the source of ``src/pygnsssim/environment/antennas.txt``.

    python validation/antennas.py            # tests of the solver, and what the antennas do above soil and sea
    python validation/antennas.py --write    # writes the table of the package

A patch antenna radiates like a ring of magnetic current at the edge of the patch.  The currents that this ring causes in the ground plane, a disc of finite size, and
in the metal patches are computed with the method of moments (functions of Rao, Wilton and Glisson on triangles, integrals from nine points in every triangle), and
radiate as well: this gives the field in all directions, also below the horizon, with amplitude and phase for both polarisations.  By reciprocity it is the response to
waves from these directions.

geodetic
    Two metal patches (L1 above L2) on a disc of 33.96 cm, the diameter of the antenna TRM57971.00 (Zephyr Geodetic 2) in the drawings of the IGS (antenna.gra).  The disc
    is a sheet whose resistance grows exponentially with the radius, from 3 to 650 ohms per square outside of the patch; the patents of the manufacturer (US 5,694,136 and
    US 5,986,615) name 0 to 3 in the centre and 500 to 800 at the edge.
patch-10, patch-15, patch-20
    Smaller patches on metal plates with diameters of 10, 15 and 20 cm, for low-cost antennas.  The sizes of the patches are assumptions; the results depend
    strongly on the plate, even in their sign.

Nothing here was adjusted to reflections.  Phases refer to the phase centre of every frequency, the point for which the phase above 10 degrees changes least.  The
dielectric of the patches, their feeds, the radome and what is below the antenna are left out.  Choke rings are not here: a trial (38.1 cm, grooves of 6.4 cm) gave
results that hardly depend on the number of grooves, but very much on the element in the centre, whose construction was not found.

1. The solver: power that a plane wave loses at a metal disc against the power that the disc scatters, and the echo of the disc against physical optics.
2. The phase above the horizon against the calibration of the same antenna by a robot (igs20.atx of the IGS, TRM57971.00 without radome), an independent measurement;
   for comparison a disc of plain metal.  Below the horizon nobody has measured it.
3. Antennas above soil whose moisture grows from 5 to 45 %, and above a calm sea.  Nothing was chosen to obtain these numbers.  For comparison, the program gnssrefl
   uses 1.48 % of moisture for one degree, from a network with choke ring antennas.
4. Heights above a calm sea from satellites below and above 12 degrees.  These errors are NOT confirmed by real stations: see part 4 of validation/sea.py, where
   the difference between low and high satellites does not agree at L1.  They are probably too large.  Housing, mast, size and height of the patches and the resistance
   within the limits of the patents were varied: between 5 and 12 degrees the error stays between 16 and 28 cm, so that the reason is something else.
5. What the heights depend on: they change most with the phase of the response to left-handed waves from below, which no calibration contains.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pygnsssim.analysis.reflectometry import _periodogram
from pygnsssim.environment.multipath import Antenna, fresnel, reflect
from pygnsssim.environment.surfaces import permittivity

C, ETA = 299792458.0, 376.730313668
ELEVATIONS = np.arange(-90.0, 91.0, 2.5)
FREQUENCIES = 1176.45, 1207.14, 1227.60, 1278.75, 1561.098, 1575.42, 1602.0
#: radius of the disc, (radius, height) of the upper and of the lower patch [m], size of the triangles in wavelengths, resistance at the patch and at the edge [ohm]
ANTENNAS = {"geodetic": (0.1698, (0.028, 0.012), (0.036, 0.006), 0.09, 3.0, 650.0),
            **{f"patch-{d}": (0.005 * d, (0.022, 0.008), (0.028, 0.004), 0.06, 0.0, 0.0) for d in (10, 15, 20)}}
#: distance of the ring from the edge of its patch [m]
GAP = 0.004


class Disc:
    """Thin horizontal discs of triangles."""

    def __init__(self, *plates):
        """``plates``: (radius, height, size) with ``size(r)``, length of the edges at the distance r from the centre; the first one may have a resistance."""
        points, corners = [], []
        for number, (radius, height, size) in enumerate(plates):
            rings = [0.0]
            while rings[-1] < radius - 1e-9:
                rings.append(min(radius, rings[-1] + size(rings[-1])))
            if radius - rings[-2] < 0.5 * size(radius):
                rings.pop(-2)
            before = [len(points)]
            points.append([0.0, 0.0, height])
            for n, r in enumerate(rings[1:], 1):
                count = max(int(round(2.0 * np.pi * r / size(r))), 8)
                turn = 2.0 * np.pi * (np.arange(count) + 0.5 * (n % 2)) / count
                now = list(range(len(points), len(points) + count))
                points += [[r * np.cos(a), r * np.sin(a), height] for a in turn]
                corners += self._between(np.array(points), before, now)
                before = now
            if number == 0:
                self.first = len(corners)
        self.points = np.array(points)
        self.corners = np.array(corners)
        p = self.points[self.corners]
        self.area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        self.centre = p.mean(axis=1)
        edges: dict = {}
        for t, (a, b, c) in enumerate(self.corners):
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                edges.setdefault((min(u, v), max(u, v)), []).append((t, w))
        inner = [(k, v) for k, v in edges.items() if len(v) == 2]
        self.length = np.array([np.linalg.norm(self.points[a] - self.points[b]) for (a, b), _ in inner])
        self.plus, self.minus = (np.array([v[i][0] for _, v in inner]) for i in (0, 1))
        self.tip_plus, self.tip_minus = (self.points[[v[i][1] for _, v in inner]] for i in (0, 1))
        q = np.array([(i + 1 / 3, j + 1 / 3) for i in range(3) for j in range(3 - i)] + [(i + 2 / 3, j + 2 / 3) for i in range(3) for j in range(2 - i)]) / 3.0
        self.nine = p[:, :1] + q[None, :, :1] * (p[:, 1:2] - p[:, :1]) + q[None, :, 1:] * (p[:, 2:] - p[:, :1])

    @staticmethod
    def _between(points, inner: list, outer: list) -> list:
        """Triangles between two rings."""
        if len(inner) == 1:
            return [[inner[0], outer[i], outer[(i + 1) % len(outer)]] for i in range(len(outer))]
        a, b = (np.mod(np.arctan2(points[r, 1], points[r, 0]), 2.0 * np.pi) for r in (inner, outer))
        a, b, i, j, out = np.append(a, a[0] + 2.0 * np.pi), np.append(b, b[0] + 2.0 * np.pi), 0, 0, []
        while i < len(inner) or j < len(outer):
            if j >= len(outer) or (i < len(inner) and a[i + 1] < b[j + 1]):
                out.append([inner[i % len(inner)], inner[(i + 1) % len(inner)], outer[j % len(outer)]])
                i += 1
            else:
                out.append([inner[i % len(inner)], outer[j % len(outer)], outer[(j + 1) % len(outer)]])
                j += 1
        return out

    def matrix(self, k: float, resistance=None) -> np.ndarray:
        """Impedances between all edges; ``resistance(r)`` of the sheet [ohm per square]."""
        w, mu, eps = k * C, ETA / C, 1.0 / (ETA * C)
        t, n = len(self.area), len(self.length)
        single, moment = np.empty((t, t), dtype=complex), np.empty((2, t, t), dtype=complex)
        for i in range(0, t, 200):
            r = np.linalg.norm(self.centre[i:i + 200, None, None] - self.nine[None], axis=3)
            g = np.exp(-1j * k * r) / r / 9.0
            single[i:i + 200] = g.sum(axis=2) * self.area
            moment[:, i:i + 200] = np.einsum("ats,tsx->xat", g, self.nine[..., :2]) * self.area
        p, m = 0.5 * self.length / self.area[self.plus], 0.5 * self.length / self.area[self.minus]
        out = np.zeros((n, n), dtype=complex)
        for at, arm, sign in ((self.plus, self.centre[self.plus] - self.tip_plus, 1.0), (self.minus, self.tip_minus - self.centre[self.minus], -1.0)):
            one, two = single[at][:, self.plus], single[at][:, self.minus]
            for x in range(2):
                a = p * (moment[x][at][:, self.plus] - self.tip_plus[:, x] * one) + m * (self.tip_minus[:, x] * two - moment[x][at][:, self.minus])
                out += 0.5j * w * mu / (4.0 * np.pi) * a * arm[:, x][:, None]
            out += sign * 2.0 / (4j * np.pi * w * eps) * (p * one - m * two)
        out *= self.length[:, None]
        if resistance is not None:
            weight = resistance(np.linalg.norm(self.nine[..., :2], axis=2)) * (self.area / 9.0)[:, None]
            weight[self.first:] = 0.0
            of: dict = {}
            for i in range(n):
                of.setdefault(self.plus[i], []).append((i, 1.0, self.tip_plus[i]))
                of.setdefault(self.minus[i], []).append((i, -1.0, self.tip_minus[i]))
            for number, users in of.items():
                f = [(i, s * 0.5 * self.length[i] / self.area[number] * (self.nine[number] - tip)) for i, s, tip in users]
                for i, u in f:
                    for j, v in f:
                        out[i, j] += np.sum(np.sum(u * v, axis=1) * weight[number])
        return out

    def test(self, field) -> np.ndarray:
        """Right side for an incident ``field(points)``."""
        e = field(self.centre)
        return 0.5 * self.length * (np.sum(e[self.plus] * (self.centre[self.plus] - self.tip_plus), axis=1)
                                    + np.sum(e[self.minus] * (self.tip_minus - self.centre[self.minus]), axis=1))

    def far(self, currents, k: float, directions) -> np.ndarray:
        """Radiated field without exp(-j k r) / r."""
        j = np.zeros((*self.nine.shape,), dtype=complex)
        np.add.at(j, self.plus, (0.5 * currents * self.length / self.area[self.plus])[:, None, None] * (self.nine[self.plus] - self.tip_plus[:, None]))
        np.add.at(j, self.minus, (0.5 * currents * self.length / self.area[self.minus])[:, None, None] * (self.tip_minus[:, None] - self.nine[self.minus]))
        out = []
        for u in directions:
            n = np.sum(j * (np.exp(1j * k * (self.nine @ u)) * (self.area / 9.0)[:, None])[..., None], axis=(0, 1))
            out.append(-1j * k * ETA / (4.0 * np.pi) * (n - u * (n @ u)))
        return np.array(out)


#: calibration of the antenna by frequency [MHz]: height of the phase centre and variations from the zenith to the horizon in steps of 5 degrees [mm]; igs20.atx, robot of
#: Geo++, 9 June 2019, 25 antennas
CALIBRATION = {
    1575.42: (64.24, (0.0, -0.05, -0.22, -0.48, -0.84, -1.27, -1.74, -2.19, -2.55, -2.79, -2.84, -2.71, -2.4, -1.91, -1.21, -0.22, 1.21, 3.17, 5.66)),
    1227.60: (58.27, (0.0, -0.1, -0.37, -0.76, -1.21, -1.69, -2.19, -2.69, -3.15, -3.48, -3.56, -3.28, -2.65, -1.75, -0.7, 0.45, 1.81, 3.69, 6.4)),
    1176.45: (59.66, (0.0, -0.05, -0.21, -0.49, -0.89, -1.4, -1.98, -2.56, -3.01, -3.23, -3.16, -2.81, -2.24, -1.58, -0.84, 0.04, 1.34, 3.38, 6.39)),
}


def pattern(task) -> tuple[np.ndarray, np.ndarray]:
    """Response to right- and left-handed waves by elevation, 1 and 0 at the zenith, against the phase centre; ``task``: antenna, frequency [MHz]."""
    name, megahertz = task
    radius, upper, lower, cell, inside, edge = ANTENNAS[name] if name in ANTENNAS else (*ANTENNAS["geodetic"][:4], 0.0, 0.0)
    f = 1e6 * megahertz
    k, fine = 2.0 * np.pi * f / C, 0.005
    high = megahertz > 1400.0
    # the field of a patch leaves between its edge and the metal below it
    ring = (upper if high else lower)[0] + GAP
    height = 0.5 * (upper[1] + lower[1]) if high else 0.5 * lower[1]
    disc = Disc((radius, 0.0, lambda r: min(cell * C / f, max(fine, fine + 0.35 * (abs(r - ring) - 0.012)))),
                *((r, z, lambda _: fine) for r, z in (upper, lower)))
    z = disc.matrix(k, None if edge == 0.0 else lambda r: inside * (edge / inside) ** np.clip((r - ring) / (radius - ring), 0.0, 1.0))
    a = 2.0 * np.pi * (np.arange(120) + 0.5) / 120
    place = np.column_stack([ring * np.cos(a), ring * np.sin(a), np.full(a.size, height)])
    magnetic = np.column_stack([-np.sin(a), np.cos(a), 0.0 * a]) * np.exp(1j * a)[:, None]                       # the field in the patch turns once in a period

    def near(x):
        d = x[:, None] - place[None]
        r = np.linalg.norm(d, axis=2)
        return np.sum(((1.0 + 1j * k * r) * np.exp(-1j * k * r) / r**3)[..., None] * np.cross(d, magnetic[None]), axis=1)

    currents = np.linalg.solve(z, disc.test(near))
    e = np.radians(ELEVATIONS)
    u = np.column_stack([np.cos(e), 0.0 * e, np.sin(e)])
    field = disc.far(currents, k, u) + np.array([1j * k * np.cross(x, np.sum(magnetic * np.exp(1j * k * (place @ x))[:, None], axis=0)) for x in u])
    horizontal, vertical = field[:, 1], np.sum(field * np.column_stack([-np.sin(e), 0.0 * e, np.cos(e)]), axis=1) / 1j
    right, left = 0.5 * (horizontal + vertical) / horizontal[-1], 0.5 * (horizontal - vertical) / horizontal[-1]
    # phase centre: the height that explains most of the phase above 10 degrees
    s, high = np.sin(e), ELEVATIONS >= 10.0
    centre = np.polyfit(s[high], np.unwrap(np.angle(right[high])), 1)[0]
    return right * np.exp(-1j * centre * (s - 1.0)), left * np.exp(-1j * centre * (s - 1.0))


def solver() -> None:
    k, disc = 2.0 * np.pi, Disc((0.8, 0.0, lambda r: 0.08))
    currents = np.linalg.solve(disc.matrix(k), disc.test(lambda x: np.exp(1j * k * x[:, 2:]) * np.array([[1.0, 0.0, 0.0]])))
    lost = -4.0 * np.pi / k * np.imag(disc.far(currents, k, np.array([[0.0, 0.0, -1.0]]))[0][0])
    x, w = np.polynomial.legendre.leggauss(40)
    scattered = 0.0
    for a in np.arange(8) * np.pi / 4.0:
        d = np.column_stack([np.sqrt(1.0 - x * x) * np.cos(a), np.sqrt(1.0 - x * x) * np.sin(a), x])
        scattered += np.pi / 4.0 * np.sum(w * np.sum(np.abs(disc.far(currents, k, d)) ** 2, axis=1))
    echo = np.sum(np.abs(disc.far(currents, k, np.array([[0.0, 0.0, 1.0]]))[0]) ** 2) / (np.pi * 0.8**2) ** 2
    print(f"1. Metal disc with a radius of 0.8 wavelengths: power lost by the wave {lost:.3f}, scattered {scattered:.3f}; echo {echo:.3f} of that of physical optics")


def calibration() -> None:
    print("2. Phase from the zenith to the horizon against the calibration by a robot [mm]: RMS of the difference above 10 degrees, difference at 5 and 0 degrees")
    e = np.arange(90.0, -1.0, -5.0)
    s, high = np.sin(np.radians(e)), e >= 10.0
    for name in ("geodetic", "metal"):
        text = []
        for f, (up, variations) in CALIBRATION.items():
            right = pattern((name, f))[0][[int(np.argmin(np.abs(ELEVATIONS - x))) for x in e]]
            d = -np.unwrap(np.angle(right)) * C / (2e3 * np.pi * f) - (np.array(variations) - up * s)
            d -= np.polyval(np.polyfit(s[high], d[high], 1), s)
            text.append(f"{f:.2f} MHz {np.sqrt(np.mean(d[high] ** 2)):.2f}, {d[-2]:+.1f} {d[-1]:+.1f}")
        print(f"   {'geodetic' if name == 'geodetic' else 'the same with a disc of plain metal'}: " + "   ".join(text))


def oscillation(antenna, surface, height: float, f: float, low: float, high: float) -> tuple[float, float, float]:
    """Phase [deg] and amplitude of the oscillation of the strength for the true height, and the height found [m]."""
    e = np.radians(np.linspace(low, high, 500))
    s, k, eps = np.sin(e), 2.0 * np.pi * f / C, complex(permittivity(surface, f))
    d = np.column_stack([np.cos(e) * 0.6, np.cos(e) * 0.8, s])
    y = np.abs(1.0 + reflect(d, [([0.0, 0.0, 1.0], lambda x: fresnel(x, eps))], np.full(e.size, C / f), antenna) * np.exp(-2j * k * height * s))
    columns = [v - np.polyval(np.polyfit(s - s.mean(), v, 4), s - s.mean()) for v in (y, np.sin(2.0 * k * height * s), np.cos(2.0 * k * height * s))]
    a, b = np.linalg.lstsq(np.column_stack(columns[1:]), columns[0], rcond=None)[0]
    grid = np.arange(0.7 * height, 1.3 * height, 0.002)
    return float(np.degrees(np.arctan2(b, a))), float(np.hypot(a, b)), float(grid[np.argmax(_periodogram(s, columns[0], 2.0 * grid * f / C))])


def effects() -> None:
    print("3. Antenna 2 m above loam, 5 to 30 degrees; moisture from 5 to 45 %: change of the phase, % of moisture for one degree, ratio of the amplitudes; "
          "height found less the true one [cm] with 20 % of moisture, and 5 m above a calm sea, 5 to 15 degrees")
    for name in ANTENNAS:
        for f in (1575.42e6, 1227.60e6, 1176.45e6):
            antenna = Antenna(kind=name)
            dry, middle, wet = (oscillation(antenna, {"kind": "soil", "moisture": m}, 2.0, f, 5.0, 30.0) for m in (0.05, 0.20, 0.45))
            phase = (wet[0] - dry[0] + 180.0) % 360.0 - 180.0
            sea = oscillation(antenna, "sea water", 5.0, f, 5.0, 15.0)
            print(f"   {name:9s} {f / 1e6:7.2f} MHz: phase {phase:+5.1f} degrees, {40.0 / phase:+6.2f} % per degree, amplitude x{wet[1] / dry[1]:.2f}; "
                  f"height {100 * (middle[2] - 2.0):+.1f} cm, sea {100 * (sea[2] - 5.0):+.1f} cm")


def heights() -> None:
    print("4. Height found less the true one [cm], calm sea; antenna 5, 10, 17 m above it")
    for name in ANTENNAS:
        for low, high in ((5.0, 12.0), (12.0, 20.0), (12.0, 30.0)):
            text = [f"{label} " + " ".join(f"{100 * (oscillation(Antenna(kind=name), 'sea water', h, f, low, high)[2] - h):+5.1f}" for h in (5.0, 10.0, 17.0))
                    for label, f in (("L1", 1575.42e6), ("L2", 1227.60e6), ("L5", 1176.45e6))]
            print(f"   {name:9s} {low:2.0f} to {high:2.0f} degrees: " + "   ".join(text))


def sensitivity() -> None:
    print("5. The same, geodetic antenna 17 m above the sea, 5 to 12 and 12 to 20 degrees, if the responses below the horizon were different [cm]")
    down, s = 1.0 / (1.0 + np.exp(ELEVATIONS / 1.5)), np.sin(np.radians(ELEVATIONS))
    for label, f in (("L1", 1575.42e6), ("L5", 1176.45e6)):
        ratios = Antenna(kind="geodetic")._gains(s, C / f)
        right, left = ratios[0] * np.maximum((1.0 + s) / 2.0, 1e-3), ratios[1] * np.maximum((1.0 - s) / 2.0, 1e-3)
        text = []
        for what, a, b in (("as computed", 0.0, 0.0), ("right-handed -3 dB", -3.0, 0.0), ("left-handed -3 dB", 0.0, -3.0),
                           ("left-handed -20 degrees", 0.0, -20j), ("+20", 0.0, 20j), ("+40", 0.0, 40j)):
            r, q = (v * 10.0 ** (np.real(x) * down / 20.0) * np.exp(1j * np.radians(np.imag(x)) * down) for v, x in ((right, a), (left, b)))
            columns = [20.0 * np.log10(np.abs(v) + 1e-7) for v in (r, q)] + [np.degrees(np.angle(v)) for v in (r, q)]
            antenna = Antenna(table=tuple(zip(ELEVATIONS, *columns, strict=True)))
            text.append(what + " " + " ".join(f"{100 * (oscillation(antenna, 'sea water', 17.0, f, *band)[2] - 17.0):+.0f}" for band in ((5.0, 12.0), (12.0, 20.0))))
        print(f"   {label}: " + "   ".join(text))


def main() -> None:
    if "--write" in sys.argv:
        tasks = [(name, f) for name in ANTENNAS for f in FREQUENCIES]
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(pattern, tasks))
        lines = ["# Responses of antennas, computed by validation/antennas.py: antenna, frequency [MHz], elevation [deg], "
                 "real and imaginary parts for right-handed and left-handed waves"]
        for (name, f), (right, left) in zip(tasks, results, strict=True):
            lines += [f"{name} {f:g} {e:g} {r.real:.5f} {r.imag:.5f} {v.real:.5f} {v.imag:.5f}" for e, r, v in zip(ELEVATIONS, right, left, strict=True)]
        (Path(__file__).parents[1] / "src" / "pygnsssim" / "environment" / "antennas.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    solver()
    calibration()
    effects()
    heights()
    sensitivity()


if __name__ == "__main__":
    main()
