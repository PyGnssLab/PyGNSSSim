"""Plants, snow and sea ice of the effect ``landscape`` against measurements and published relations.

    python validation/seasons.py            # downloads the broadcast ephemerides of one day, and 6 MB from Zenodo

1. Plants as an even layer: optical depth of the canopy for one kilogram of water per square metre.  Radiometers find 0.11 +- 0.03 m^2/kg in the L band (Jackson and
   Schmugge, 1991, as given by Gao et al., 2022).
2. Oscillation of the strength above plants on moist soil.  The program gnssrefl 4.4.0 describes observations with two relations: wet weight of the plants in kg/m^2 from
   the normalised amplitude A, ``10.6 A^4 - 34.9 A^3 + 41.8 A^2 - 22.6 A + 5.24``, and change of the phase in degrees, ``34 (A - 1)``.  ``loss`` and ``delay`` of the
   plants were chosen with them.
3. Depth of snow from the height that the oscillation gives, dry and wet snow on soil that is frozen or not.
4. One Arctic year: sea ice that grows by the degree days of a generic climate (-10 +- 18 deg C) with up to 25 cm of snow, a rough sea in summer; antenna 5 m above it.
   Compared with 20 years of the station TUKT at the Beaufort Sea (Song et al., 2026, doi 10.5281/zenodo.18212535, CC BY 4.0).  Its integrated amplitude has been
   standardised, therefore only the course over the year can be compared: both are scaled to 0 for the open water and 1 for the month after freezing.
"""

import csv
import io
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import reflection_phases, reflector_heights
from pygnsssim.environment.layers import Canopy, SeaIce
from pygnsssim.environment.terrain import stack

SOIL = {"kind": "soil", "moisture": 0.2}
PLANTS = (0.0, 0.0), (0.12, 0.12), (0.25, 0.20), (0.50, 0.30), (0.75, 0.40), (1.0, 0.50)
SNOW = ((0.0, 300, 0.0, 5.0), (0.1, 200, 0.0, 1.0), (0.3, 250, 0.0, 1.0), (0.6, 250, 0.0, -1.0), (1.0, 300, 0.0, -1.0), (1.5, 350, 0.0, -1.0), (2.0, 380, 0.0, -1.0),
        (1.0, 400, 0.04, 0.5))
RECORD = "https://zenodo.org/api/records/18212535/files/TUKT_Hourly_AIF_Series_2003_2023_v1.csv/content"


def arcs(task) -> tuple[dict, float]:
    """Phase and amplitude of all arcs, and median of the heights found."""
    landscape, elevation, heights = task
    warnings.simplefilter("ignore")
    data = {"scenario": {"name": "s", "start": "2026-06-01T00:00:00", "duration": "2h", "interval": 30, "seed": 1}, "space": {"systems": "G"},
            "receiver": [{"name": "A", "position": [39.9, 32.8, 900.0], "elevation_mask": 4, "signals": {"G": ["2L"]}}],
            "effects": {"noise": {"enabled": False}, "landscape": {"scattered": False, **landscape}}}
    truth = ps.simulate(data, without=("ionosphere", "troposphere")).first.truth
    phases = {(p.satellite, round(p.azimuth)): (p.phase, p.amplitude) for p in reflection_phases(truth, landscape["height"], elevation=elevation)}
    return phases, float(np.median([a.height for a in reflector_heights(truth, elevation, heights)]))


def against(some, bare) -> tuple[float, float]:
    """Median change of the phase [deg] and ratio of the amplitudes."""
    same = [k for k in bare[0] if k in some[0]]
    return (float(np.median([(some[0][k][0] - bare[0][k][0] + 180.0) % 360.0 - 180.0 for k in same])), float(np.median([some[0][k][1] / bare[0][k][1] for k in same])))


def plants(pool) -> None:
    wave, up = 299792458.0 / 1.413e9, np.array([1.0])
    bare = abs(stack(up, wave, [], 80.0)[0][0])
    depth = [-np.log(abs(stack(up, wave, Canopy(height=1.0, water=1.0, moisture=m, loss=1.0, delay=1.0).layers(wave, 0.0), 80.0)[0][0]) / bare) for m in (0.5, 0.6, 0.7)]
    print("1. Plants as an even layer: optical depth of 1 kg/m2 of water with 50, 60, 70 % water in the plants: "
          + " ".join(f"{v:.3f}" for v in depth) + "; measured 0.11 +- 0.03")
    a = np.linspace(1.0, 0.2, 801)
    weight = 10.6 * a**4 - 34.9 * a**3 + 41.8 * a**2 - 22.6 * a + 5.24
    published = [a[np.argmin(np.abs(weight - w / 0.7))] for w, _ in PLANTS[1:]]
    print("2. Plants with " + ", ".join(f"{w:g}" for w, _ in PLANTS[1:]) + " kg/m2 of water, antenna 2 m above the soil, L2C, 5 to 25 degrees: "
          "amplitude and change of the phase")
    print("   gnssrefl            " + "  ".join(f"{v:.2f} {34.0 * (v - 1.0):+4.0f}" for v in published))
    for name, more in (("simulated", {}), ("as an even layer", {"loss": 1.0, "delay": 1.0})):
        grounds = [{"surface": SOIL, **({"canopy": {"height": h, "water": w, **more}} if w else {})} for w, h in PLANTS]
        tasks = [({"height": 2.0, "ground": g}, (5.0, 25.0), (1.0, 3.0)) for g in grounds]
        found = list(pool.map(arcs, tasks))
        print(f"   {name:20s}" + "  ".join("{1:.2f} {0:+4.0f}".format(*against(f, found[0])) for f in found[1:]))


def snow(pool) -> None:
    covers = [({"snow": {"depth": d, "density": r, "wetness": w}} if d else {}) for d, r, w, _ in SNOW]
    tasks = [({"height": 4.0, "ground": {"surface": {**SOIL, "temperature": row[3]}}, **c}, (5.0, 25.0), (1.0, 6.0)) for c, row in zip(covers, SNOW, strict=True)]
    found = [f[1] for f in pool.map(arcs, tasks)]
    print("3. Snow, antenna 4 m above the soil, L2C: true depth and depth from the change of the height found [m]")
    print("   " + "   ".join(f"{d:.1f} {'wet' if w else 'dry'}: {found[0] - h:.2f}" for (d, _, w, _), h in zip(SNOW[1:], found[1:], strict=True)))


def ice(pool) -> None:
    rows = list(csv.reader(io.TextIOWrapper(urllib.request.urlopen(urllib.request.Request(RECORD, headers={"User-Agent": "pygnsssim-validation/1.0"}), timeout=120))))[1:]
    day, value = np.array([int(r[2]) for r in rows]), np.array([float(r[3]) if r[3] else np.nan for r in rows])
    middle = 8 + 15 * np.arange(24)
    real = np.array([np.nanmedian(value[np.abs(day - m) <= 7.5]) for m in middle])
    # freezing begins about day 280; the year of the simulation begins there
    air = {"mean": -10.0, "tides": [[18.0, 24 * 365.25, 360.0 * (200 - 280) / 365.25]]}
    grown = SeaIce(temperature=air)
    after = np.mod(middle - 280, 365)
    tasks, state = [], []
    for d in after:
        thick = float(grown.thickness(d * 86400.0)) if d < 260 else 0.0                              # broken up in the last days of June
        cover = min(0.25, 0.0018 * d)
        water = {"wind": 6.0, "fetch": 100.0}
        if thick > 0.02:
            water["ice"] = {"thickness": thick, "snow": cover, "cold": float(np.clip(grown._cold(d * 86400.0), -30.0, -2.0)), "roughness": 0.01 + 0.0001 * d}
        state.append(thick)
        tasks.append(({"height": 5.0, "water": water}, (5.0, 15.0), (3.0, 7.0)))
    found = list(pool.map(arcs, tasks))
    size = np.array([np.median([v[1] for v in f[0].values()]) for f in found])
    print("4. Amplitude over the year at the Beaufort Sea, scaled to open water = 0 and the month after freezing = 1")

    def scaled(v):
        return (v - np.median(v[13:18])) / (np.median(v[19:21]) - np.median(v[13:18]))

    print("   day of the year   " + " ".join(f"{m:5d}" for m in middle))
    print("   TUKT 2003 to 2023 " + " ".join(f"{v:5.2f}" for v in scaled(real)))
    print("   simulated         " + " ".join(f"{v:5.2f}" for v in scaled(size)))
    print("   ice [m]           " + " ".join(f"{v:5.2f}" for v in state) + f"   correlation {np.corrcoef(scaled(real), scaled(size))[0, 1]:.2f}")


def main() -> None:
    with ProcessPoolExecutor(4) as pool:
        plants(pool)
        snow(pool)
        ice(pool)


if __name__ == "__main__":
    main()
