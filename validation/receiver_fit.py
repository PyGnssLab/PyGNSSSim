"""Simulated receivers that were adjusted to real ones, against observations that were not used for it; the source of the profile "low-cost".

    python validation/receiver_fit.py [folder]                # downloads about 250 MB (Zenodo, BKG)
    python validation/receiver_fit.py [folder] --write        # writes src/pygnsssim/receiver/low_cost.toml as well

Receivers
    u-blox ZED-F9P with patch antennas in Wrocław, 30 s: BX03, BX06, BX09 and BX12 (Marut, 2022, doi 10.5281/zenodo.6488497); u-blox ZED-F9P with the antenna
    ANN-MB-00, 1 s, and two of them at one geodetic antenna (Sieradzki and Paziewski, 2025, doi 10.5281/zenodo.15789590), all CC BY 4.0; the geodetic stations WTZS
    (Septentrio PolaRx5TR) and ZIM2 (Leica GR50).

1. Known settings: a simulated receiver is measured, the settings found are compared with the true ones.
2. Zero baseline: differences of two receivers at one antenna contain only their noise.  A single receiver cannot give it reliably at an interval of 30 s, because
   reflections change within a minute as well.  The noise of the u-blox receivers is taken from here, therefore.
3. Every receiver is adjusted on one day; this is compared with the same receiver on another day.  The scatter of point positions, which the adjustment knows
   nothing about, is compared as well: standard deviation of the change from epoch to epoch divided by the square root of two, two frequencies, GPS and Galileo.
4. The profile "low-cost" is the median of three stations in Wrocław and the receiver with the ANN-MB; it is compared with a station that it does not contain, and
   with the last receiver at an interval of one second.
"""

import sys
import urllib.request
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.coords import ecef_to_geodetic, enu_rotation
from pygnsslab.download import Downloader
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from pygnsslab.positioning.spp import SPPConfig, spp

import pygnsssim as ps
from pygnsssim.receiver.fit import compare, first, fit
from pygnsssim.receiver.measure import deviation, measure
from pygnsssim.receiver.profiles import Profile, write_toml

WROCLAW = "https://zenodo.org/api/records/6488497/files/{}/content"
OLSZTYN = "https://zenodo.org/api/records/15789590/files/{}/content"
#: name -> observations for the adjustment, and of another day
RECEIVERS = {"BX03": ("BX0300POL_S_20210780000_01D_30S_MO.rnx.gz", "BX0300POL_S_20210770000_01D_30S_MO.rnx.gz"),
             "BX06": ("BX0600POL_S_20210780000_01D_30S_MO.rnx.gz", "BX0600POL_S_20210770000_01D_30S_MO.rnx.gz"),
             "BX09": ("BX0900POL_S_20210820000_01D_30S_MO.rnx.gz", "BX0900POL_S_20210830000_01D_30S_MO.rnx.gz"),
             "ANN-MB": ("ubl10750.zip", None),
             "WTZS": ("WTZS00DEU 2026-10-12", "WTZS00DEU 2026-10-15"), "ZIM2": ("ZIM200CHE 2026-10-12", "ZIM200CHE 2026-10-15")}
LOW_COST = ("BX03", "BX06", "BX09", "ANN-MB")
OTHER = "BX1200POL_S_20210610000_01D_30S_MO.rnx.gz"


def fetch(folder: Path, name: str) -> Path:
    """An observation file; of the files with one observation per second a part."""
    if " " in name:
        return Path(Downloader().obs(*name.split()))
    path = folder / name
    if not path.exists():
        request = urllib.request.Request((OLSZTYN if name.endswith(".zip") else WROCLAW).format(name), headers={"User-Agent": "pygnsssim-validation/1.0"})
        path.write_bytes(urllib.request.urlopen(request, timeout=600).read())
    return path


def part(folder: Path, name: str, step: int, hours: float) -> Path:
    """Every ``step``-th second of the first hours of an archive with one file."""
    out = folder / f"{Path(name).stem}_{step}s_{hours:g}h.rnx"
    if out.exists():
        return out
    with zipfile.ZipFile(fetch(folder, name)) as archive, archive.open(archive.namelist()[0]) as fh, open(out.with_suffix(".part"), "wb") as o:
        number, keep = 0, True
        for line in fh:
            if line[:1] == b">":
                number += 1
                if number > 3600 * hours:
                    break
                keep = round(float(line[19:29])) % step == 0
            if keep:
                o.write(line)
    out.with_suffix(".part").rename(out)
    return out


def files(folder: Path, name: str) -> tuple[Path, Path]:
    a, b = RECEIVERS[name]
    if a.endswith(".zip"):
        return part(folder, a, 30, 24.0), part(folder, a, 1, 2.0)
    return fetch(folder, a), fetch(folder, b)


def scatter(obs) -> np.ndarray:
    """Change of point positions from epoch to epoch divided by the square root of two (east, north, up) [m]."""
    nav = io.read_rinex_nav(*[str(Downloader().nav(d)) for d in np.unique(obs.epochs.astype("datetime64[D]"))])
    p = np.asarray(spp(obs, BroadcastEphemeris(nav), nav=nav, config=SPPConfig(systems="GE")).xyz)
    lat, lon, _ = ecef_to_geodetic(np.nanmedian(p, axis=0))
    d = np.diff(p, axis=0) @ enu_rotation(float(lat), float(lon)).T
    return 1.4826 * np.nanmedian(np.abs(d), axis=0) / np.sqrt(2.0)


def lines(text: str, title: str) -> str:
    return f"  {title}\n" + "\n".join("  " + v for v in text.splitlines()[1:])


def adjusted(name: str, folder: Path, noise: dict | None) -> tuple[Profile, str]:
    """Settings from the first file, and the comparisons."""
    warnings.simplefilter("ignore")
    one, second = files(folder, name)
    found = fit(one, noise=noise)
    text = [f"\n{name}: {found.title or one.name}", lines(found.summary(), "the day of the adjustment")]
    if not one.stem.endswith("24h"):
        other = compare(second, found.profile, seed=7)
        text.append(lines(other.summary(), "another day, settings unchanged"))
        real = io.read_rinex_obs(second)
        real = real.select(end=real.epochs[0] + np.timedelta64(6, "h"))
        scenario = other.scenario(found.profile, seed=7, duration=6.0 * 3600.0)
        text.append("  positions of six hours, east, north, up [m]: real " + " ".join(f"{v:.2f}" for v in scatter(real))
                    + "   simulated " + " ".join(f"{v:.2f}" for v in scatter(ps.simulate(scenario).first.observations)))
    return found.profile, "\n".join(text)


def average(profiles: list[Profile], noise: dict) -> Profile:
    """Median of the settings by band."""
    tables: dict[str, dict] = {}
    for p in profiles:
        for effect in ("signal-strength", "tracking-noise", "multipath-random"):
            for name, values in p.effects[effect]["signals"].items():
                tables.setdefault(effect, {}).setdefault(name[:2], []).append(values)

    def middle(values, digits):
        return [round(float(v), digits) for v in np.median(np.array(values, dtype=float), axis=0)] if np.ndim(values[0]) else float(f"{np.median(values):.3g}")

    out: dict[str, dict] = {}
    for effect, bands in tables.items():
        out[effect] = {}
        for band, entries in sorted(bands.items()):
            if band[0] in "GREC":
                out[effect][band] = {k: middle([e[k] for e in entries if k in e], {"strength": 1, "slow": 2, "phase": 5}.get(k, 3)) for k in entries[0]}
    between = float(np.median([p.effects["signal-strength"]["satellite_sigma"] for p in profiles]))
    return Profile(clock={"oscillator": "tcxo", "steering": "millisecond"}, effects={
        "signal-strength": {"model": "geodetic", "offset": -5.0, "satellite_sigma": round(between, 1), "resolution": 1.0, "signals": out["signal-strength"]},
        "tracking-noise": {"dll": noise["dll"], "threshold": 25.0, "signals": out["tracking-noise"]},
        "multipath-random": {"signals": out["multipath-random"]}})


def known() -> str:
    """A receiver with known settings."""
    warnings.simplefilter("ignore")
    true = Profile(clock={"oscillator": "tcxo", "steering": "millisecond", "drift": 5e-8}, signals={"G": ["1C", "2W"]}, effects={
        "signal-strength": {"resolution": 0.25, "signals": {
            n: {"elevation": [0.0, 10.0, 45.0, 90.0], "strength": s, "slow": [3.0, 1.5, 0.5, 0.5], "time": 200.0, "noise": 0.4}
            for n, s in (("G1C", [28.0, 38.0, 46.0, 48.0]), ("G2W", [20.0, 30.0, 42.0, 46.0]))}},
        "tracking-noise": {"threshold": 18.0, "signals": {
            "G1C": {"code": 0.25, "code_slope": 0.8, "phase": 0.0012, "phase_slope": 1.0, "acquisition": 30.0, "search": 600.0},
            "G2W": {"code": 0.15, "code_slope": 0.8, "phase": 0.0015, "phase_slope": 1.0}}},
        "multipath-random": {"signals": {n: {"elevation": [0.0, 90.0], "code": [0.8, 0.3], "phase": [0.003, 0.001], "time": 100.0} for n in ("G1C", "G2W")}}})
    data = {"scenario": {"name": "known", "start": "2026-10-12T00:00:00", "duration": 86370, "interval": 30, "seed": 21, "level": "realistic"}, "space": {"systems": "G"},
            "receiver": [{"name": "TRUE", "position": [49.1, 12.9, 660.0], "elevation_mask": 0.0, "profile": true}]}
    found = fit(ps.simulate(data).first.observations).profile
    text = ["1. Known settings, found from one simulated day                             true    found"]

    def row(label, a, b, unit=1.0, digits=2):
        text.append(f"   {label:66s} {unit * a:8.{digits}f} {unit * b:8.{digits}f}")

    for n in ("G1C", "G2W"):
        a, b = (p.effects["signal-strength"]["signals"][n] for p in (true, found))
        for e in (10.0, 45.0):
            row(f"{n} strength at {e:.0f} degrees [dB-Hz]", np.interp(e, a["elevation"], a["strength"]), np.interp(e, b["elevation"], b["strength"]), 1.0, 1)
        row(f"{n} slow changes of the strength at 45 degrees [dB]", 0.5, np.interp(45.0, b["elevation"], b["slow"]))
        a, b = (p.effects["tracking-noise"]["signals"][n] for p in (true, found))
        row(f"{n} white error of the code at 45 dB-Hz [cm]", a["code"], b["code"], 100.0, 1)
        row(f"{n} white error of the phase at 45 dB-Hz [mm]", a["phase"], b["phase"], 1000.0)
        b = found.effects["multipath-random"]["signals"][n]
        for e in (12.5, 45.0):
            row(f"{n} slow error of the code at {e:g} degrees [cm]", np.interp(e, [0, 90], [0.8, 0.3]), np.interp(e, b["elevation"], b["code"]), 100.0, 0)
        row(f"{n} its correlation time [s]", 100.0, b["time"], 1.0, 0)
    b = found.effects["tracking-noise"]["signals"]["G1C"]
    row("G1C strength needed by rising satellites [dB-Hz]", 30.0, b["acquisition"], 1.0, 1)
    row("G1C time of the search [s]", 600.0, b["search"], 1.0, 0)
    return "\n".join(text)


def zero_baseline(folder: Path) -> tuple[str, dict]:
    """Noise from the differences of two receivers: text, and options of the effect ``tracking-noise``."""
    warnings.simplefilter("ignore")
    a, b = (io.read_rinex_obs(part(folder, f"ubl{i}0730.zip", 1, 5.0)) for i in (1, 2))
    second = [np.round((x.epochs - a.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9).astype(int) for x in (a, b)]
    _, ia, ib = np.intersect1d(*second, return_indices=True)
    text = ["2. Two receivers u-blox ZED-F9P at one geodetic antenna: noise of the code of one receiver [cm], as its change over 1, 4, 16, 30, 64 s, "
            "divided by the square root of two"]
    signals = {}
    for name in ("G1C", "G2X", "E1X", "E7X", "R1C", "R2C", "C2I", "C7I"):
        system, signal = name[0], name[1:]
        sats = [[str(s) for s in x.systems[system].sats] for x in (a, b)]
        both = [s for s in sats[0] if s in sats[1]]
        ja, jb = ([n.index(s) for s in both] for n in sats)
        d = a.grid(system, "C" + signal)[ia][:, ja] - b.grid(system, "C" + signal)[ib][:, jb]
        d -= np.nanmedian(d, axis=1)[:, None]
        s = a.grid(system, "S" + signal)[ia][:, ja]
        rows = []
        for low in range(30, 54, 4):
            x = np.where((s >= low) & (s < low + 4), d, np.nan)
            if np.isfinite(x).sum() > 5000:
                rows.append([low + 2.0, *(deviation(x[k:] - x[:-k]) / 2.0 for k in (1, 4, 16, 30, 64))])
                text.append(f"   {name} {low}-{low + 4} dB-Hz: " + " ".join(f"{100.0 * v:5.1f}" for v in rows[-1][1:]))
        rows = np.array(rows)
        slope, level = np.polyfit((rows[:, 0] - 45.0) / 20.0, np.log10(rows[:, -1]), 1)
        signals[name[:2]] = {"code": float(f"{10.0**level:.3g}"), "code_slope": round(float(np.clip(-slope, 0.0, 2.0)), 2)}
    text.append("   at 45 dB-Hz [cm], and slope: " + ", ".join(f"{k} {100 * v['code']:.1f} ({v['code_slope']:.2f})" for k, v in signals.items()))
    # the changes grow until about 30 seconds: a correlation time of ten seconds, 1 / (4 x 0.025 Hz)
    return "\n".join(text), {"dll": 0.025, "signals": signals}


def alone(name: str, folder: Path) -> str:
    """White part of the code that the observations of one receiver give without knowing the noise."""
    warnings.simplefilter("ignore")
    obs = io.read_rinex_obs(files(folder, name)[0])
    nav = io.read_rinex_nav(*[str(Downloader().nav(d)) for d in np.unique(obs.epochs.astype("datetime64[D]"))])
    found = first(measure(obs, nav)).signals
    return f"   {name:7s}" + "  ".join(f"{k[:2]} {100 * v.code.white:.0f}" for k, v in found.items() if k[0] in "GER" and v.code is not None)


def main() -> None:
    folder = Path(next((a for a in sys.argv[1:] if not a.startswith("-")), Path.home() / ".cache" / "pygnsssim-receivers"))
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("ubl10730.zip", "ubl20730.zip", OTHER):
        fetch(folder, name)
    for name in RECEIVERS:
        files(folder, name)
    with ProcessPoolExecutor(4) as pool:
        start = pool.submit(known)
        text, noise = zero_baseline(folder)
        jobs = {n: pool.submit(adjusted, n, folder, noise if n in LOW_COST else None) for n in RECEIVERS}
        single = [pool.submit(alone, n, folder) for n in LOW_COST]
        print(start.result() + "\n\n" + text)
        print("   white part of the code [cm] at 45 dB-Hz that single receivers give at an interval of 30 s, without the zero baseline")
        print("\n".join(s.result() for s in single))
        print("\n3. Real receivers: settings from one day against another day; the noise of the u-blox receivers is that of the zero baseline")
        for job in jobs.values():
            print(job.result()[1])
        low = average([jobs[n].result()[0] for n in LOW_COST], noise)
        if "--write" in sys.argv:
            write_toml(Path(ps.__file__).parent / "receiver" / "low_cost.toml", {"clock": low.clock, "effects": low.effects},
                       ["Receivers u-blox ZED-F9P with patch antennas: medians of four, written by validation/receiver_fit.py --write",
                        "Data: Marut (2022) and Sieradzki and Paziewski (2025), CC BY 4.0; names of bands stand for all signals of the band"])
        checks = [pool.submit(compare, fetch(folder, OTHER), low), pool.submit(compare, part(folder, "ubl10750.zip", 1, 2.0), low)]
        print("\n4. The profile \"low-cost\"")
        print(lines(checks[0].result().summary(), "against the station BX12, which it does not contain, 30 s"))
        print(lines(checks[1].result().summary(), "against the receiver with the ANN-MB at an interval of one second"))


if __name__ == "__main__":
    main()
