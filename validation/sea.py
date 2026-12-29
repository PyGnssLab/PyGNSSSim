"""Reflections from the sea against a surface with single waves, published measurements, and a real day at a harbour.

    python validation/sea.py [folder]            # downloads about 75 MB into the folder (observations of one day from BKG)

1. The effect ``landscape`` describes waves by their statistics.  Here the same sea is built from 400 single waves with random directions and phases, and the wave
   reflected by its relief is computed at many moments: mean, and power of what changes.
2. Coherence time of the reflection from the sea against the relation that Soulat et al. (2004) found at the coast of Barcelona for waves of 0.3 to 1.2 m.
3. A shore: land and water of the same kind and height have to give one plane; side of a ship against the sum over its cells.
4. The IGS station BRST in the harbour of Brest, 9 June 2026, one observation per second.  The antenna stands 17 m above the sea, which it sees between the azimuths
   120 and 190 degrees.  The tide is found from the strengths of the real signals.  Then the day is simulated with this tide, and both days are analysed alike:
   height of every arc, and size of the oscillation by elevation.  The antenna of the station is the one from whose construction the response "geodetic" was computed
   (validation/antennas.py); it was not adjusted.  Nothing is known about the waves in the harbour: their height (0.15 m) was chosen by hand.
   The simulated sea has the height that the real arcs gave.  Therefore the difference of real and simulated heights shows how far the simulated antenna moves the
   height found; it says nothing about errors.  Differences between the frequencies, and between low and high satellites, are real tests.
"""

import sys
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import _periodogram
from pygnsssim.environment.ground_reflection import bending
from pygnsssim.environment.multipath import Antenna, fresnel, reflect
from pygnsssim.environment.relief import Cover, Grid, Reflector, reach
from pygnsssim.environment.structures import Box
from pygnsssim.environment.surfaces import permittivity
from pygnsssim.environment.water import _TABLES, _X, GRAVITY, PEAK, TILT, Water, Waves, glitter, slopes, wind_sea

WAVE = 0.190293673
ANTENNA = Antenna(kind="geodetic")
SEA = Cover(lambda sine, wavelength, time: fresnel(sine, complex(permittivity("sea water", 1.57542e9))))
ANGLES = np.radians([15.0, 25.0, 40.0])


# ---- 1. single waves ---------------------------------------------------------------------------------
def single_waves(speed: float, fetch: float, seed: int, number: int = 400) -> tuple:
    """Amplitudes, wave numbers (n, 2) and phases of a growing sea, without the waves that are too short to tilt the surface."""
    rng = np.random.default_rng(seed)
    m0, peak, _ = (np.ravel(v)[0] for v in wind_sea(speed, fetch))
    low, high = np.log(0.5), np.log(np.sqrt(2.0 * np.pi * GRAVITY / (TILT * WAVE)) / (2.0 * np.pi) / peak)
    x = np.exp(low + (high - low) * (np.arange(number) + rng.uniform(size=number)) / number)
    size = np.sqrt(2.0 * m0 * np.interp(x, _X, _TABLES[PEAK][0]) * x * (high - low) / number)
    k, turn = (2.0 * np.pi * peak * x) ** 2 / GRAVITY, rng.uniform(0.0, 2.0 * np.pi, number)
    return size, np.column_stack([k * np.sin(turn), k * np.cos(turn)]), rng.uniform(0.0, 2.0 * np.pi, number)


def moment(task) -> np.ndarray:
    speed, fetch, height, seed = task
    size, k, phase = single_waves(speed, fetch, seed)

    def relief(x, y):
        shape, x, y = np.shape(x), np.ravel(x), np.ravel(y)
        parts = [np.cos(np.outer(x[i:i + 20000], k[:, 0]) + np.outer(y[i:i + 20000], k[:, 1]) + phase) @ size for i in range(0, x.size, 20000)]
        return np.concatenate(parts).reshape(shape)

    grid = Grid.around(height, reach(height, ANGLES[0], zones=40), [(0.6, np.sqrt(np.sum(size**2) / 2.0))])
    grid.shape(relief)
    a = np.arange(12) * np.pi / 6.0
    return Reflector(grid, [SEA], ANTENNA, zones=(1.0, 40.0)).fields(np.repeat(ANGLES, 12), np.tile(a, 3), np.full(36, height), WAVE, np.zeros(36)).reshape(3, 12)


def statistics(pool) -> None:
    print("1. Wind sea, antenna 3 m above it; elevation 15, 25, 40 degrees; single waves / statistics")
    for speed, fetch in ((3.0, 1e3), (5.0, 1e3), (5.0, 3e3)):
        v = np.array(list(pool.map(moment, [(speed, fetch, 3.0, s) for s in range(20)])))
        size, k, _ = single_waves(speed, fetch, 0)
        rms = np.sqrt(np.sum(size**2) / 2.0)
        slope = np.sum(size**2 * np.sum(k**2, axis=1)) / 2.0
        grid = Grid.around(3.0, reach(3.0, ANGLES[0]))
        grid.shape(lambda x, y: 0.0 * x)
        flat = Reflector(grid, [SEA], ANTENNA)
        calm = np.abs(flat.fields(ANGLES, np.zeros(3), np.full(3, 3.0), WAVE, np.zeros(3)))
        mean, theory = np.abs(v.mean(axis=(0, 2))) / calm, np.exp(-0.5 * (4.0 * np.pi / WAVE * rms * np.sin(ANGLES)) ** 2)
        power = glitter(flat, ANGLES, np.zeros(3), np.full(3, 3.0), WAVE, np.full(3, rms), np.full(3, slope))
        regular = "  ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(mean, theory, strict=True))
        changing = "  ".join(f"{a:.4f}/{b:.4f}" for a, b in zip(np.var(v, axis=(0, 2)), power, strict=True))
        print(f"   wind {speed:.0f} m/s, fetch {fetch / 1e3:.0f} km, waves {4 * rms:.2f} m: regular wave {regular}   power of the changing one {changing}")


# ---- 2. coherence time -------------------------------------------------------------------------------
def coherence() -> None:
    print("2. Coherence time of the reflected wave at 20 degrees [s]: simulated / relation of Soulat et al., (0.07 s + 0.12 MWP) lambda / (pi sin(e) SWH)")
    s, t = np.sin(np.radians(20.0)), np.arange(0.0, 1200.0, 0.01)
    text = []
    for height, period in ((0.3, 3.0), (0.6, 4.0), (0.9, 5.0), (1.2, 6.0)):
        water = Water(swell={"height": height, "period": 1.0}, average=0.0)
        water = Water(swell={"height": height, "period": period / float(water.waves.height_and_period(0.0)[1])}, average=0.0)              # mean period as wanted
        depth = 4.0 * np.pi / WAVE * height / 4.0 * s
        power = np.full(t.size, 1.0 - np.exp(-(depth**2)))
        w = water.moving(np.ones(t.size, dtype=complex), power, np.full(t.size, s), WAVE, t, water.sway(water.waves.surface(np.random.default_rng(1)), t))
        c = np.array([np.mean(np.conj(w[: t.size - n]) * w[n:]).real for n in range(400)]) / np.mean(np.abs(w) ** 2)
        width = 0.01 * np.argmax(c < np.exp(-0.5))
        text.append(f"SWH {height:.1f} m, MWP {period:.0f} s: {width:.2f}/{WAVE / (np.pi * s * height) * (0.07 + 0.12 * period):.2f}")
    print("   " + "   ".join(text))


# ---- 3. shore and ship -------------------------------------------------------------------------------
def shore_and_ship() -> None:
    def scenario(landscape):
        return {"scenario": {"name": "s", "start": "2026-06-09T00:00:00", "duration": "3h", "interval": 30, "seed": 1}, "space": {"systems": "G"},
                "receiver": [{"name": "SEAS", "position": [48.38, -4.50, 66.0], "elevation_mask": 4, "signals": {"G": ["1C"]}}],
                "effects": {"noise": {"enabled": False}, "landscape": landscape}}

    plane = {"height": 4.0, "ground": {"surface": "sea water"}, "scattered": False}
    shore = {"water": {"coast": {"direction": 100, "distance": 15}}}
    a, b = (ps.simulate(scenario({**plane, **more}), without=("ionosphere", "troposphere")).first.truth.links for more in ({}, shore))
    d = (a.cn0 - b.cn0)[np.degrees(a.elevation) > 5.0]
    print(f"3. Land and water of the same kind and height against one plane: {np.sqrt(np.mean(d**2)):.3f} dB RMS, largest {np.abs(d).max():.2f} dB")
    box, height, k = Box([60.0, 12.0, 10.0], center=[0.0, 40.0], heading=90.0, base="water"), 6.0, 2.0 * np.pi / WAVE
    u, v = (np.arange(1500) + 0.5) / 1500 - 0.5, (np.arange(400) + 0.5) / 400 - 0.5
    p = np.stack(np.broadcast_arrays(60.0 * u[:, None], 34.0, 5.0 - height + 10.0 * v[None]), axis=-1)
    r, text = np.sqrt(np.sum(p**2, axis=-1)), []
    for e, azimuth in ((3, 180), (5, 170), (8, 180), (15, 200)):
        s = np.array([[np.cos(np.radians(e)) * np.sin(np.radians(azimuth)), np.cos(np.radians(e)) * np.cos(np.radians(azimuth)), np.sin(np.radians(e))]])
        wave = box.waves(s, WAVE, np.zeros(1), np.zeros(1), np.array([height]), ANTENNA, None, lambda which, x, y, sine: (0j * sine, 0j * sine))[1]
        total = 1j * k / (4.0 * np.pi) * np.sum((s[0] - p / r[..., None]) @ [0.0, -1.0, 0.0] / r * np.exp(-1j * k * (r - p @ s[0]))) * 0.04 * 0.025
        one = reflect(s, [([0.0, -1.0, 0.0], lambda x: (-1.0 + 0j * x, 1.0 + 0j * x))], np.array([WAVE]), ANTENNA)[0]
        text.append(f"{e}/{azimuth} degrees {np.abs(wave[0, :4]).max() / abs(one):.2f}/{abs(total):.2f}")
    print("   side of a ship, closed form / sum over its cells: " + "   ".join(text))


# ---- 4. Brest ----------------------------------------------------------------------------------------
DAY = np.datetime64("2026-06-09T00:00:00")
SIGNALS = {"G1C": ("1C", 1575.42e6), "E1X": ("1C", 1575.42e6), "G2X": ("2L", 1227.60e6), "E7X": ("7Q", 1207.14e6), "G5X": ("5Q", 1176.45e6), "E5X": ("5Q", 1176.45e6)}
PERIODS = 12.4206, 12.0, 25.8193, 23.9345, 6.2103
BINS = (4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 18), (18, 22), (22, 27)
SATELLITES = {"G": [f"G{i:02d}" for i in range(1, 33)], "E": [f"E{i:02d}" for i in range(1, 37)]}


def fetch(task) -> Path:
    folder, hour, minute = task
    name = f"BRST00FRA_S_2026160{hour:02d}{minute:02d}_15M_01S_MO.crx.gz"
    path = folder / name
    if not path.exists():
        url = f"https://igs.bkg.bund.de/root_ftp/IGS/highrate/2026/160/{chr(97 + hour)}/{name}"
        path.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pygnsssim-validation/1.0"}), timeout=120).read())
    return path


def strengths(path: Path) -> tuple:
    from pygnsslab.io import read_rinex_obs

    obs, out = read_rinex_obs(path), {}
    keep = np.flatnonzero((obs.epochs - DAY).astype("timedelta64[s]").astype(int) % 10 == 0)
    for name in SIGNALS:
        table = np.full((keep.size, len(SATELLITES[name[0]])), np.nan)
        columns = [SATELLITES[name[0]].index(s) for s in obs.systems[name[0]].sats]
        table[:, columns] = np.asarray(obs.grid(name[0], "S" + name[1:]))[keep]
        out[name] = table
    return obs.epochs[keep], out


def real_day(folder: Path, pool) -> dict:
    from pygnsslab.download import Downloader
    from pygnsslab.io import read_rinex_nav
    from pygnsslab.orbits.broadcast import BroadcastEphemeris

    from pygnsssim.receiver.measure import _directions

    folder.mkdir(parents=True, exist_ok=True)
    parts = list(pool.map(strengths, list(pool.map(fetch, [(folder, h, m) for h in range(24) for m in (0, 15, 30, 45)])), chunksize=8))
    day = {name: np.concatenate([p[1][name] for p in parts]) for name in SIGNALS}
    epochs = np.concatenate([p[0] for p in parts])
    orbits = BroadcastEphemeris(read_rinex_nav(Downloader().nav("2026-06-09")))
    for s in "GE":
        a, e = _directions(orbits, SATELLITES[s], epochs.astype("datetime64[ns]"), np.array([4231162.0, -332747.0, 4745131.0]))
        day["azimuth" + s], day["elevation" + s] = np.degrees(a), np.degrees(e)
    return {"seconds": (epochs - DAY).astype("timedelta64[s]").astype(float), **day}


def harmonics(hours, rate: bool = False) -> np.ndarray:
    out = [np.full(np.shape(hours), 0.0 if rate else 1.0)]
    for p in PERIODS:
        w = 2.0 * np.pi / p
        out += [-w * np.sin(w * hours), w * np.cos(w * hours)] if rate else [np.cos(w * hours), np.sin(w * hours)]
    return np.stack(out, axis=-1)


def arcs(day: dict, name: str, low: float, high: float) -> list[tuple]:
    """(satellite, hour, height, peak over mean, relative amplitude, lag [h]) of all arcs over the sea."""
    s, grid, out = name[0], np.arange(14.0, 20.0, 0.02), []
    a, e, v, t = day["azimuth" + s], day["elevation" + s], day[name], day["seconds"]
    for j, sat in enumerate(SATELLITES[s]):
        ok = np.flatnonzero((e[:, j] > low) & (e[:, j] < high) & np.isfinite(v[:, j]) & (a[:, j] > 120.0) & (a[:, j] < 190.0))
        if ok.size < 24:
            continue
        up = np.gradient(e[ok, j]) > 0
        for arc in np.split(ok, np.flatnonzero((np.diff(ok) > 12) | (np.diff(up.astype(int)) != 0)) + 1):
            if arc.size < 24 or np.ptp(e[arc, j]) < 0.8 * (high - low):
                continue
            r = np.radians(e[arc, j])
            r = r + bending(r, 1015.0, 14.0)
            x, y = np.sin(r), 10.0 ** (v[arc, j] / 20.0)
            y = y / np.mean(y)
            y = y - np.polyval(np.polyfit(x - x.mean(), y, 4), x - x.mean())
            p = _periodogram(x, y, 2.0 * grid * SIGNALS[name][1] / 299792458.0)
            best = int(np.argmax(p))
            out.append((sat, t[arc[arc.size // 2]] / 3600.0, grid[best], p[best] / p.mean(), p[best], np.mean(np.tan(r) / np.gradient(r, t[arc])) / 3600.0))
    return out


def tide(found: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Harmonics of the height of the antenna above the sea, with the change of the height during an arc, robust against wrong arcs; differences of the arcs."""
    hours, height, lag = (np.array([f[i] for f in found]) for i in (1, 2, 5))
    m = harmonics(hours) + lag[:, None] * harmonics(hours, rate=True)
    hold = np.diag([0.0, 0.02, 0.02, 0.05, 0.05, 0.2, 0.2, 0.2, 0.2, 0.3, 0.3])
    w = np.ones(hours.size)
    for _ in range(20):
        x = np.linalg.lstsq(np.vstack([m * w[:, None], hold]), np.append(height * w, np.zeros(11)), rcond=None)[0]
        d = height - m @ x
        s = max(1.4826 * float(np.median(np.abs(d))), 0.02)
        w = np.sqrt(1.0 / np.maximum(1.0, np.abs(d) / (2.0 * s))) * (np.abs(d) < 6.0 * s)
    return x, d


def simulated_part(task) -> tuple:
    x, part = task
    warnings.simplefilter("ignore")
    t = np.arange(-3600.0, 90001.0, 600.0)
    level = 0.5 - harmonics(t / 3600.0) @ x                                                        # against a foot 0.5 m below the antenna, in the water
    data = {"scenario": {"name": "b", "start": str(DAY + np.timedelta64(3 * part, "h")), "origin": str(DAY), "duration": 3 * 3600 - 10, "interval": 10, "seed": 1},
            "space": {"systems": "GE"}, "receiver": [{"name": "BRST", "position": [48.38049, -4.49659, 65.8], "elevation_mask": 3,
                                                      "signals": {"G": ["1C", "2L", "5Q"], "E": ["1C", "5Q", "7Q"]}}],
            "effects": {"noise": {"enabled": False}, "signal-strength": {"model": "geodetic"},
                        "landscape": {"height": 0.5, "pressure": 1015.0, "temperature": 14.0,
                                      "water": {"level": [[float(a), float(b)] for a, b in zip(t, level, strict=True)], "swell": {"height": 0.15, "period": 2.0}}}}}
    k = ps.simulate(data, without=("ionosphere", "troposphere")).first.truth.links
    out = {"seconds": (k.epochs - DAY).astype("timedelta64[s]").astype(float)}
    for s in "GE":
        mine = [(k.rows_of_satellite(j), SATELLITES[s].index(sat)) for j, sat in enumerate(k.satellites) if sat[0] == s]
        rows = np.concatenate([r for r, _ in mine])
        where = k.epoch_index[rows], np.concatenate([np.full(r.size, c) for r, c in mine])
        for name, values in [("azimuth" + s, np.degrees(k.azimuth[rows]) % 360.0), ("elevation" + s, np.degrees(k.elevation[rows]))] + [
                (n, np.where(np.isfinite(k.frequency[rows, i]), k.cn0[rows, i], np.nan)) for n in SIGNALS if n[0] == s for i in [k.signals[s].index(SIGNALS[n][0])]]:
            out[name] = np.full((k.epochs.size, len(SATELLITES[s])), np.nan)
            out[name][where] = values
    return out


def brest(folder: Path, pool) -> None:
    real = real_day(folder, pool)
    good = {(n, a[0], round(2.0 * a[1])): a for n in SIGNALS for a in arcs(real, n, 5.0, 12.0) if a[3] > 2.2 and 14.3 < a[2] < 19.7}
    x, d = tide(list(good.values()))
    parts = list(pool.map(simulated_part, [(x, n) for n in range(8)]))
    simulated = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    same = {(n, a[0], round(2.0 * a[1])): a for n in SIGNALS for a in arcs(simulated, n, 5.0, 12.0) if a[3] > 2.2}
    y, f = tide(list(same.values()))
    print("4. Brest, 9 June 2026: height of the antenna above the sea from the oscillations between 5 and 12 degrees")
    for name, coefficients, rest, number in (("real", x, d, len(good)), ("simulated", y, f, len(same))):
        size = [float(np.hypot(*coefficients[i:i + 2])) for i in (1, 3)]
        print(f"   {name:9s} {number:3d} arcs, mean height {coefficients[0]:.2f} m, tides of 12.42 h {size[0]:.2f} m and of 12.00 h {size[1]:.2f} m, "
              f"scatter of the arcs {1.4826 * np.median(np.abs(rest)):.3f} m")
    both = np.array([good[k][2] - same[k][2] for k in good if k in same])
    print(f"   the same arcs, real - simulated: median {np.median(both):+.2f} m, scatter {1.4826 * np.median(np.abs(both - np.median(both))):.2f} m, {both.size} arcs")
    text = []
    for name in SIGNALS:
        moved = []
        for found, c in ((good, x), (same, y)):
            values = [a[2] - float((harmonics(np.array(a[1])) + a[5] * harmonics(np.array(a[1]), rate=True)) @ c) for k, a in found.items() if k[0] == name]
            moved.append(100.0 * float(np.median(values)))
        text.append("{} {:+.0f}/{:+.0f}".format(name, *moved))
    print("   height of single signals against all [cm], real/simulated: " + "  ".join(text))
    # low against high satellites: needs neither the level of the sea nor the height of the station
    text = []
    for name in SIGNALS:
        moved = []
        for day, c in ((real, x), (simulated, y)):
            middle = []
            for low, high in ((5.0, 12.0), (12.0, 20.0)):
                v = np.array([a[2] - float((harmonics(np.array(a[1])) + a[5] * harmonics(np.array(a[1]), rate=True)) @ c) for a in arcs(day, name, low, high)
                              if a[3] > 2.0 and 14.3 < a[2] < 19.7])
                middle.append(float(np.median(v[np.abs(v - np.median(v)) < 0.6])))
            moved.append(100.0 * (middle[0] - middle[1]))
        text.append("{} {:+.0f}/{:+.0f}".format(name, *moved))
    print("   height from 5 to 12 degrees less that from 12 to 20 degrees [cm], real/simulated: " + "  ".join(text))
    print("   size of the oscillation relative to the strength, real/simulated, by elevation: " + "  ".join(f"{a}-{b}" for a, b in BINS))
    for name in SIGNALS:
        text = []
        for low, high in BINS:
            values = []
            for day, c in ((real, x), (simulated, y)):
                near = [a[4] for a in arcs(day, name, low, high) if abs(a[2] - float(harmonics(np.array(a[1])) @ c)) < 0.5]
                values.append(np.median(near) if len(near) > 2 else np.nan)
            text.append("{:.2f}/{:.2f}".format(*values))
        print(f"   {name}  " + "  ".join(text))


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "brest")
    with ProcessPoolExecutor(4) as pool:
        statistics(pool)
        coherence()
        shore_and_ship()
        print(f"   open sea, wind of 10 m/s: mean square slope for signals of the L band {float(slopes(*wind_sea(10.0, 1e6)[:2], WAVE, 1.0)):.3f}, "
              f"waves {float(Waves(10.0, 1e6).height_and_period(0.0)[0]):.1f} m")
        brest(folder, pool)


if __name__ == "__main__":
    main()
