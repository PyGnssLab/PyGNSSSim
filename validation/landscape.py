"""Reflections from a surface in three dimensions against exact solutions, theory, and a published relation.

    python validation/landscape.py            # downloads the broadcast ephemerides of eight days

1. The sum over the cells of a level and of tilted planes against the reflection at the plane.
2. A surface that ends at a straight edge against Fresnel's integral.
3. Random surfaces, described in two ways: as relief of the cells, and as roughness of flat cells.  The mean wave is compared with exp(-(2 k s sin e)^2 / 2).
4. Phase and amplitude of the oscillation of the strength against the moisture of bare soil.  The program gnssrefl uses 1.48 % of the volume for one degree, found with
   choke ring antennas.  The antenna here was computed from its construction and not adjusted to this number; other antennas give other relations.
5. A field with rain: eight days with a low-cost receiver on uneven ground.  The moisture is computed from the strengths in the files, in steps of 1 dB, with the
   relation that part 4 gives for this antenna and soil, 1.08 % for one degree, and compared with the simulated one.
6. Which height the oscillation shows on a slope, with an ideal antenna: not the one above the point of reflection (``reflector-height``), but the rate of the detour over
   the sine of the elevation (``apparent-height``).
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import reflection_phases, reflector_heights
from pygnsssim.environment.multipath import Antenna, fresnel, reflect
from pygnsssim.environment.relief import Cover, Grid, Reflector, reach
from pygnsssim.environment.surfaces import permittivity
from pygnsssim.environment.terrain import Terrain
from pygnsssim.experiments.campaign import days

WAVE = 0.190293673
ANTENNA = Antenna(kind="geodetic")
SOIL = complex(permittivity({"kind": "soil", "moisture": 0.2}, 1.57542e9))
GROUND = Cover(lambda sine, wavelength, time: fresnel(sine, SOIL))
MOISTURE = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def direction(e, a) -> np.ndarray:
    return np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def planes() -> None:
    print("1. Planes: sum over the cells divided by the reflection at the plane, 5 to 40 degrees")
    for height in (1.5, 2.0, 5.0, 20.0):
        for slope in (0.0, 0.05, 0.10):
            terrain = Terrain(slope=100.0 * slope, aspect=135.0)
            grid = Grid.around(height, reach(height, np.radians(2.0)))
            grid.shape(terrain)
            normal = np.array([-terrain.tilt[0], -terrain.tilt[1], 1.0]) / np.sqrt(1.0 + slope**2)
            e, a = np.repeat(np.radians(np.linspace(5.0, 40.0, 15)), 8), np.tile(np.arange(8) * np.pi / 4.0 + 0.1, 15)
            s = direction(e, a)
            ok = np.arcsin(s @ normal) > np.radians(3.0)
            e, a, s = e[ok], a[ok], s[ok]
            exact = reflect(s, [(normal, lambda x: fresnel(x, SOIL))], np.full(len(s), WAVE), ANTENNA)
            exact = exact * np.exp(-4j * np.pi / WAVE * height * (normal[2] * (s @ normal) - s[:, 2]))
            v = Reflector(grid, [GROUND], ANTENNA).fields(e, a, np.full(len(s), height), WAVE, np.zeros(len(s)), (0.0, *terrain.tilt)) / exact
            size, turn = np.abs(v), np.degrees(np.angle(v))
            print(f"   height {height:4.1f} m, slope {100 * slope:3.0f} %: size {size.mean():.3f} +- {size.std():.3f}, "
                  f"phase {turn.mean():+.1f} +- {turn.std():.1f} degrees")


def edge() -> None:
    print("2. Surface that ends at an edge; distance of the edge in units of the zones: size of the wave, sum / Fresnel's integral")

    def integral(v):
        t = np.linspace(0.0, abs(v), 20001)
        part = np.trapezoid(np.exp(-0.5j * np.pi * t * t), t)
        return abs((0.5 * (1.0 - 1.0j) - np.sign(v) * part) / (1.0 - 1.0j))

    nothing = Cover(lambda sine, wavelength, time: (0j * sine, 0j * sine))
    for height, degrees in ((5.0, 10.0), (5.0, 20.0), (10.0, 15.0)):
        e = np.radians(degrees)
        grid = Grid.around(height, reach(height, np.radians(3.0)))
        grid.shape(lambda x, y: 0.0 * x)
        whole = Reflector(grid, [GROUND], ANTENNA).field(e, 0.0, height, WAVE)
        middle, long = height / np.tan(e), np.sqrt(0.5 * WAVE * height / np.sin(e)) / np.sin(e)
        text = []
        for u in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
            y = middle + u * long
            more = np.hypot(y, height) - y * np.cos(e) - height * np.sin(e)
            grid.cover = (grid.north < y).astype(int)
            v = 2.0 * np.sign(u) * np.sqrt(max(more, 0.0) / WAVE)
            text.append(f"{v:+.1f}: {abs(Reflector(grid, [GROUND, nothing], ANTENNA).field(e, 0.0, height, WAVE) / whole):.2f}/{integral(v):.2f}")
        print(f"   height {height:4.1f} m, elevation {degrees:.0f} degrees:  " + "  ".join(text))


ANGLES = np.radians([20.0, 30.0, 40.0])


def surface(task) -> np.ndarray:
    seed, rms, length, relief = task
    height = 1.5
    far = reach(height, ANGLES[0], zones=20)
    if relief:
        terrain = Terrain(undulation={"rms": rms, "length": length, "seed": seed})
        grid = Grid.around(height, far, terrain.details)
        grid.shape(lambda x, y: terrain(x, y) + terrain._zero)                                      # heights around zero, not around the foot
        reflector = Reflector(grid, [GROUND], ANTENNA, zones=(1.0, 20.0))
    else:
        grid = Grid.around(height, far)
        grid.shape(lambda x, y: 0.0 * x)
        reflector = Reflector(grid, [Cover(GROUND.coefficients, rms, length)], ANTENNA, seed=seed, zones=(1.0, 20.0))
    return reflector.fields(ANGLES, np.full(3, 0.3), np.full(3, height), WAVE, np.zeros(3))


def rough(pool) -> None:
    print("3. Random surfaces with a correlation length of 0.4 m: mean wave and power of the scattered waves, relative to the wave of a smooth surface; "
          "as relief / as roughness / theory of the mean")
    smooth = surface((1, 1e-9, 0.4, False))
    for rms in (0.01, 0.02, 0.03):
        a, b = (np.array(list(pool.map(surface, [(s, rms, 0.4, relief) for s in range(n)], chunksize=5))) / smooth for relief, n in ((True, 60), (False, 400)))
        text = []
        for i, e in enumerate(ANGLES):
            theory = np.exp(-0.5 * (4.0 * np.pi / WAVE * rms * np.sin(e)) ** 2)
            text.append(f"{np.degrees(e):.0f} degrees: {abs(a[:, i].mean()):.2f}/{abs(b[:, i].mean()):.2f}/{theory:.2f}, {np.var(a[:, i]):.2f}/{np.var(b[:, i]):.2f}")
        print(f"   {100 * rms:.0f} cm:  " + "   ".join(text))


def soil(task) -> tuple[dict, float]:
    moisture, options, ground = task
    height = options.get("height", 2.0)
    surface_ = {"kind": "soil", "moisture": moisture, **ground}
    rms = surface_.pop("roughness", 0.0)
    warnings.simplefilter("ignore")
    sim = ps.simulate({
        "scenario": {"name": "s", "start": "2026-06-01T00:00:00", "duration": "6h", "interval": 30, "seed": 1}, "space": {"systems": "G"},
        "receiver": [{"name": "SOIL", "position": [39.9, 32.8, 900.0], "elevation_mask": 4, "signals": {"G": ["2L"]}}],
        "effects": {"noise": {"enabled": False}, "landscape": {"scattered": False, "ground": {"surface": surface_, "roughness": rms}, **options}},
    }, without=("ionosphere", "troposphere"))
    truth = sim.first.truth
    found = {(p.satellite, str(p.time)): (p.phase, p.amplitude) for p in reflection_phases(truth, height)}
    return found, float(np.median([a.height for a in reflector_heights(truth, (5.0, 30.0), (0.5 * height, 1.5 * height))]))


def moisture(pool) -> None:
    print("4. Bare soil from 5 to 40 % water, L2C, 5 to 30 degrees, median of the arcs: change of the phase [degrees], moisture per degree (gnssrefl: 1.48), "
          "amplitude, height found")
    cases = [("loam, antenna at 2 m", {}, {}), ("ideal turnstile", {"turn": 0.0}, {}), ("patch on a plate of 15 cm", {"antenna": "patch-15"}, {}),
             ("patch on a plate of 20 cm", {"antenna": "patch-20"}, {}), ("sandy loam", {}, {"texture": "sandy loam"}),
             ("silty loam", {}, {"texture": "silty loam"}),
             ("antenna at 1.5 m", {"height": 1.5}, {}), ("antenna at 4 m", {"height": 4.0}, {}), ("roughness 2 cm", {}, {"roughness": 0.02}),
             ("moist below (25 %), scale 5 cm", {}, {"deep": 0.25})]
    results = list(pool.map(soil, [(w, options, ground) for _, options, ground in cases for w in MOISTURE]))
    for n, (name, *_) in enumerate(cases):
        r = results[n * len(MOISTURE): (n + 1) * len(MOISTURE)]
        arcs = [k for k in r[0][0] if all(k in q[0] for q in r)]
        base = np.array([r[4][0][k][0] for k in arcs])
        phase = np.array([np.median(np.degrees(np.angle(np.exp(1j * np.radians(np.array([q[0][k][0] for k in arcs]) - base))))) for q in r])
        size = np.array([np.median([q[0][k][1] / r[4][0][k][1] for k in arcs]) for q in r])
        slope = np.polyfit(phase, 100.0 * np.array(MOISTURE), 1)[0]
        print(f"   {name:32s} phase " + " ".join(f"{v:6.1f}" for v in phase) + f"   {slope:7.2f} %/degree   amplitude {size[0]:.2f} to {size[-1]:.2f}   "
              f"height {r[0][1]:.3f} to {r[-1][1]:.3f} m")


FIELD = {
    "scenario": {"name": "field", "start": "2026-06-01T00:00:00", "duration": 8 * 86400 - 30, "interval": 30, "seed": 1, "level": "realistic"},
    "space": {"systems": "GE"},
    "receiver": [{"name": "SOIL", "position": [39.9, 32.8, 900.0], "elevation_mask": 4, "profile": "low-cost", "signals": {"G": ["2L"], "E": ["7Q"]}}],
    "effects": {"multipath-random": {"enabled": False}, "signal-strength": {"slow": False}, "landscape": {
        "height": 2.0, "terrain": {"slope": 2.0, "aspect": 120, "undulation": {"rms": 0.03, "length": 3.0}},
        "ground": {"surface": {"kind": "soil", "texture": "loam", "moisture": {"mean": 0.08, "pulses": [[2.25 * 86400, 0.25, 3.0]]}},
                   "roughness": 0.01, "length": 0.08}}}}


def day(scenario) -> tuple[dict, float]:
    warnings.simplefilter("ignore")
    truth = ps.simulate(scenario).first.truth
    phases = {(p.satellite, int(p.azimuth // 90)): p.phase for p in reflection_phases(truth, 2.0, reported=True)}
    return phases, float(np.mean(truth.links.notes["environment"]["moisture_ground"]))


def field(pool) -> None:
    results = list(pool.map(day, days(ps.Scenario.from_dict(FIELD))))
    tracks = [k for k in results[0][0] if all(k in r[0] for r in results)]
    # the first two days are dry: they give the zero of every track, as in practice
    zero = {k: np.angle(np.mean([np.exp(1j * np.radians(r[0][k])) for r in results[:2]])) for k in tracks}
    change = np.array([[np.degrees(np.angle(np.exp(1j * (np.radians(r[0][k]) - zero[k])))) for k in tracks] for r in results])
    found, true = 0.08 + 0.0108 * np.median(change, axis=1), np.array([r[1] for r in results])
    print(f"5. Eight days of a field, rain in the morning of the third, {len(tracks)} tracks of GPS L2C and Galileo E5b, strengths in steps of 1 dB")
    print("   true moisture of the day   " + " ".join(f"{v:.3f}" for v in true))
    print("   from the phases            " + " ".join(f"{v:.3f}" for v in found))
    print(f"   scatter of the tracks: {np.median(1.4826 * np.median(np.abs(change - np.median(change, axis=1)[:, None]), axis=1)):.1f} degrees; "
          f"RMS of the difference {np.sqrt(np.mean((found - true) ** 2)):.3f}, correlation {np.corrcoef(found, true)[0, 1]:.3f}")


def slope(task) -> tuple[tuple, np.ndarray]:
    """Height found, height above the point of reflection and apparent height of the arcs of eight hours."""
    percent, rms = task
    terrain = {"slope": percent, "aspect": 120, **({"undulation": {"rms": rms, "length": 3.0, "seed": 1}} if rms else {})}
    sim = ps.simulate({"scenario": {"name": "slope", "start": "2026-06-01T00:00:00", "duration": "8h", "interval": 30, "seed": 1}, "space": {"systems": "GE"},
                       "receiver": [{"name": "A", "position": [39.9, 32.8, 900.0], "elevation_mask": 4, "signals": {"G": ["1C"], "E": ["1C"]}}],
                       "effects": {"landscape": {"height": 2.0, "terrain": terrain, "antenna": "turnstile"}}}, without=("noise",))
    truth, out = sim.first.truth, []
    k = truth.links
    for arc in reflector_heights(truth, (5.0, 25.0), (1.0, 4.0)):
        rows = k.rows_of_satellite(k.satellites.index(arc.satellite))
        e = np.degrees(k.elevation[rows])
        rows = rows[(np.abs(k.epochs[k.epoch_index[rows]] - arc.time) < np.timedelta64(40, "m")) & (e > 5.0) & (e < 25.0)]
        out.append((arc.height, *(np.nanmean(k.notes[n][rows]) for n in ("reflector-height", "apparent-height"))))
    return task, np.array(out)


def slopes(pool) -> None:
    print("6. Height found less that above the point of reflection, and less the apparent height, RMS [m]; ideal antenna 2 m above a slope")
    for (percent, rms), v in pool.map(slope, [(0.0, 0.0), (2.0, 0.0), (8.0, 0.0), (2.0, 0.03)]):
        a, b = (np.sqrt(np.mean((v[:, 0] - v[:, i]) ** 2)) for i in (1, 2))
        print(f"   slope {percent:.0f} %, undulation {100 * rms:.0f} cm: {a:.3f}, {b:.3f}   ({len(v)} arcs)")


def main() -> None:
    planes()
    edge()
    with ProcessPoolExecutor(4) as pool:
        rough(pool)
        moisture(pool)
        field(pool)
        slopes(pool)


if __name__ == "__main__":
    main()
