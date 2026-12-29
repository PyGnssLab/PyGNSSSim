"""Observations of smartphones: strength, noise, multipath and interruptions; the source of the profile "smartphone".

    python validation/smartphones.py [folder]            # downloads about 110 MB from Zenodo

Four telephones lay under the open sky for 45 to 90 minutes each (Grenier et al., 2023, scenario S1: Google Pixel 7, OnePlus Nord 2, Samsung A52, Xiaomi 11T;
doi 10.5281/zenodo.8340005, CC-BY 4.0).  From the raw data of Android the pseudorange, the accumulated delta range (phase) and the range rate (Doppler) are formed.  The
distance and the clocks of the satellites are computed with the broadcast ephemerides; what all satellites have in common at an epoch is removed as clock of the
receiver.  What remains is the ionosphere and troposphere, slow, and noise and multipath of the receiver:

* code: standard deviation after a straight line is removed from every ten minutes, by strength of the signal; change from one second to the next;
  correlation in time;
* phase: change from second to second divided by the square root of two; interruptions and slips that the receiver reports per hour and satellite;
* range rate: difference to the computed one.
"""

import struct
import sys
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.constants import OMEGA_EARTH, C
from pygnsslab.coords import azimuth_elevation, geodetic_to_ecef
from pygnsslab.models.troposphere import zenith_delays
from pygnsslab.orbits.broadcast import BroadcastEphemeris

ARCHIVE = "https://zenodo.org/api/records/8340005/files/Android_GNSS_Dataset_Hervanta.zip/content"
#: file -> place in the archive, compressed size, and the same of the navigation file of the day
PHONES = {
    "Google Pixel 7": ("pixel7.txt", 8912, 26636206, "n048.rnx", 123009561, 396261),
    "OnePlus Nord 2": ("oneplus.txt", 33323084, 30124467, "n062.rnx", 135797466, 369409),
    "Samsung A52": ("a52.txt", 63447660, 18257552, "n076.rnx", 148653595, 406463),
    "Xiaomi 11T": ("xiaomi11.txt", 81705319, 28773073, "n062.rnx", 135797466, 369409),
}
SYSTEMS = {1: "G", 3: "R", 4: "J", 5: "C", 6: "E"}
WEEK = 604800.0


def fetch(folder: Path, name: str, offset: int, size: int) -> Path:
    """One member of the archive, without the rest of it."""
    path = folder / name
    if path.exists():
        return path

    def part(a, b):
        request = urllib.request.Request(ARCHIVE, headers={"User-Agent": "pygnsssim-validation/1.0", "Range": f"bytes={a}-{b}"})
        return urllib.request.urlopen(request, timeout=120).read()

    head = part(offset, offset + 29)
    start = offset + 30 + sum(struct.unpack("<HH", head[26:30]))
    data = part(start, start + size - 1)
    path.write_bytes(zlib.decompress(data, -15) if struct.unpack("<H", head[8:10])[0] == 8 else data)
    return path


def read(path: Path) -> tuple[dict, np.ndarray]:
    """Columns of the lines "Raw", and the position from the lines "Fix"."""
    names, rows, fixes = None, [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("# Raw,"):
                names = line[2:].strip().split(",")
            elif line.startswith("Raw,"):
                rows.append(line.rstrip("\n").split(","))
            elif line.startswith("Fix,GPS"):
                f = line.split(",")
                fixes.append([float(v) for v in f[2:5]])
    wanted = ("TimeNanos", "FullBiasNanos", "BiasNanos", "HardwareClockDiscontinuityCount", "Svid", "TimeOffsetNanos", "State", "ReceivedSvTimeNanos", "Cn0DbHz",
              "PseudorangeRateMetersPerSecond", "AccumulatedDeltaRangeState", "AccumulatedDeltaRangeMeters", "CarrierFrequencyHz", "ConstellationType", "CodeType")
    index = {n: names.index(n) for n in wanted if n in names}
    out = {n: [r[i] if i < len(r) else "" for r in rows] for n, i in index.items()}
    for n in out:
        if n in ("TimeNanos", "FullBiasNanos", "ReceivedSvTimeNanos"):
            out[n] = np.array([int(v or 0) for v in out[n]], dtype=np.int64)
        elif n != "CodeType":
            out[n] = np.array([float(v) if v not in ("", "NaN") else np.nan for v in out[n]])
    return out, np.median(np.array(fixes), axis=0)


def observations(raw: dict, nav, position) -> dict:
    """(satellite, band) -> second, strength, elevation, code residual [m], phase residual [m], state of the phase, rate residual [m/s]."""
    broadcast = BroadcastEphemeris(nav)
    xyz = geodetic_to_ecef(np.radians(position[0]), np.radians(position[1]), position[2])
    hydrostatic, wet = zenith_delays(np.radians(position[0]), position[2])
    full, bias = raw["FullBiasNanos"][0], raw["BiasNanos"][0]
    # time of reception in the GPS scale: whole nanoseconds and a small rest; the oscillator of the first epoch runs through
    received = raw["TimeNanos"] - full
    rest = -bias + np.nan_to_num(raw["TimeOffsetNanos"])
    letters = np.array([SYSTEMS.get(int(v), "?") for v in raw["ConstellationType"]])
    f = raw["CarrierFrequencyHz"]
    low = f < 1.3e9
    state = raw["State"].astype(np.int64)
    decoded = np.where(letters == "R", state & 128, state & 8) > 0
    locked = (state & 1) | (state & 1024) > 0
    week = received // int(WEEK * 1e9)
    ok = decoded & locked & np.isin(letters, ["G", "E", "C"])
    second = np.round(received / 1e9).astype(np.int64)
    out: dict = {}
    rows = np.flatnonzero(ok)
    for sec in np.unique(second[rows]):
        r = rows[second[rows] == sec]
        lag = np.where(letters[r] == "C", 14_000_000_000, 0)
        tau = ((received[r] - week[r] * int(WEEK * 1e9)) - raw["ReceivedSvTimeNanos"][r] - lag + rest[r]) * 1e-9
        tau = (tau + WEEK / 2) % WEEK - WEEK / 2
        good = (tau > 0.01) & (tau < 0.3)
        r, tau = r[good], tau[good]
        if r.size < 5:
            continue
        sats = [f"{letters[i]}{int(raw['Svid'][i]):02d}" for i in r]
        have = [broadcast.has(s) for s in sats]
        r, tau, sats = r[have], tau[have], [s for s, h in zip(sats, have, strict=True) if h]
        t = np.datetime64("1980-01-06", "ns") + np.timedelta64(int(received[r[0]]), "ns")
        p, clock, v = broadcast.state(sats, t, -tau, velocity=True)
        angle = OMEGA_EARTH * tau
        c, s = np.cos(angle), np.sin(angle)
        p = np.column_stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], p[:, 2]])
        d = p - xyz
        distance = np.linalg.norm(d, axis=1)
        _, el = azimuth_elevation(xyz, p)
        tropo = (hydrostatic + wet) / np.sin(np.maximum(el, 0.05))
        code = C * tau - (distance - C * clock + tropo)
        turn = np.cross([0, 0, OMEGA_EARTH], p)
        rate = raw["PseudorangeRateMetersPerSecond"][r] - np.sum((v + turn - np.cross([0, 0, OMEGA_EARTH], xyz)) * d, axis=1) / distance
        phase = raw["AccumulatedDeltaRangeMeters"][r] - (distance - C * clock + tropo)
        flags = raw["AccumulatedDeltaRangeState"][r].astype(int)
        use = np.isfinite(code) & (el > np.radians(5))
        base = use & ~low[r] & np.isin([x[0] for x in sats], ["G", "E"]) & (raw["Cn0DbHz"][r] > 30)
        if base.sum() < 4:
            continue
        code, rate = code - np.median(code[base]), rate - np.median(rate[base])
        for i in np.flatnonzero(use):
            out.setdefault((sats[i], "5" if low[r[i]] else "1"), []).append((sec, raw["Cn0DbHz"][r[i]], np.degrees(el[i]), code[i], phase[i], flags[i], rate[i]))
    return {k: np.array(v) for k, v in out.items() if len(v) > 120}


def spread(x) -> float:
    x = np.asarray(x)[np.isfinite(x)]
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if x.size > 30 else np.nan


BINS = tuple(range(16, 48, 4))
ELEVATIONS = ((5, 15), (15, 30), (30, 50), (50, 90))


def statistics(table: dict, band: str) -> dict | None:
    """Numbers that describe the signals of GPS and Galileo in one band."""
    arcs = {k: v for k, v in table.items() if k[1] == band and k[0][0] in "GE"}
    if len(arcs) < 3:
        return None
    cn0, el, noise, change, rate, slow, wave, waves = ([] for _ in range(8))
    steps: dict = {}                                                                     # change of the phase of all satellites by second
    valid = seen = slips = 0
    for v in arcs.values():
        t, s, e, code, phase, state, doppler = v.T
        for start in range(int(t[0]), int(t[-1]), 600):
            m = (t >= start) & (t < start + 600)
            if m.sum() < 120:
                continue
            x = t[m] - start
            r = code[m] - np.polyval(np.polyfit(x, code[m], 1), x)
            w = s[m] - np.polyval(np.polyfit(x, s[m], 1), x)
            near = np.diff(t[m]) == 1
            steps_of_code = np.append(np.where(near, np.diff(r), np.nan), np.nan) / np.sqrt(2.0)
            for target, value in ((cn0, s[m]), (el, e[m]), (noise, r), (rate, doppler[m]), (change, steps_of_code)):
                target.append(value)
            slow.append([np.mean(r[:-k] * r[k:]) / np.mean(r**2) for k in (1, 10, 30, 100)])
            waves.append(w.std())
            wave.append([np.mean(w[:-k] * w[k:]) / np.mean(w**2) for k in (1, 10, 30, 100)])
        state = state.astype(int)
        seen += t.size
        valid += int(np.sum(state & 1 > 0))
        slips += int(np.sum((state & 1 > 0) & (state & 6 > 0)))
        both = (np.diff(t) == 1) & (state[1:] & 1 > 0) & (state[:-1] & 1 > 0) & (state[1:] & 6 == 0)
        for sec, x, strength in zip(t[1:][both], np.diff(phase)[both], s[1:][both], strict=True):
            steps.setdefault(int(sec), []).append((x, strength))
    cn0, el, noise, change, rate = (np.concatenate(x) for x in (cn0, el, noise, change, rate))
    # change of the phase less the median of all satellites at the same second: the clock
    moves = [(x - np.median([y for y, _ in v]), s) for v in steps.values() if len(v) >= 5 for x, s in v]
    moves = np.array(moves) if moves else np.zeros((0, 2))
    rows = np.full((len(BINS), 4), np.nan)
    for i, lo in enumerate(BINS):
        m = (cn0 >= lo) & (cn0 < lo + 4)
        if m.sum() < 300:
            continue
        q = moves[(moves[:, 1] >= lo) & (moves[:, 1] < lo + 4), 0]
        rows[i] = spread(noise[m]), spread(change[m]), spread(rate[m]), spread(q) / np.sqrt(2.0) if q.size > 100 else np.nan
    strength = [np.median(cn0[(el >= a) & (el < b)]) if ((el >= a) & (el < b)).sum() > 100 else np.nan for a, b in ELEVATIONS]
    means = [v[:, 1].mean() - np.interp(v[:, 2].mean(), (10, 22, 40, 70), np.where(np.isfinite(strength), strength, np.nanmean(strength))) for v in arcs.values()]
    return {"satellites": len(arcs), "strength": np.array(strength), "between": float(np.std(means)), "rows": rows, "correlation": np.median(slow, axis=0),
            "wave": float(np.median(waves)), "wave_correlation": np.median(wave, axis=0), "valid": valid / seen, "slips": slips / max(valid, 1) * 3600.0}


def show(s: dict | None, label: str) -> str:
    if s is None:
        return f"  {label}: no data of GPS and Galileo"
    lines = [f"  {label}: {s['satellites']} satellites, median strength " + "  ".join(f"{a}-{b}°: {v:.1f}" for (a, b), v in zip(ELEVATIONS, s["strength"], strict=True))
             + f" dB-Hz; differences between satellites {s['between']:.1f} dB",
             f"    fluctuation of the strength {s['wave']:.1f} dB, correlation after 1, 10, 30, 100 s: " + " ".join(f"{v:5.2f}" for v in s["wave_correlation"]),
             "    strength [dB-Hz]   code [m]   change in 1 s [m]   range rate [m/s]   phase [mm]"]
    for lo, r in zip(BINS, s["rows"], strict=True):
        lines.append(f"    {lo:3d}-{lo + 4:3d}         {r[0]:8.2f}      {r[1]:8.2f}          {r[2]:8.3f}         {1e3 * r[3]:8.1f}")
    lines.append("    correlation of the code after 1, 10, 30, 100 s: " + " ".join(f"{v:5.2f}" for v in s["correlation"]))
    lines.append(f"    phase valid in {100 * s['valid']:.0f} % of the observations; {s['slips']:.0f} reported slips or resets per hour of phase")
    return "\n".join(lines)


BANDS = {"1": "L1/E1", "5": "L5/E5a"}


def one(name: str, folder: Path) -> dict:
    text, a, b, nav, c, d = PHONES[name]
    raw, position = read(fetch(folder, text, a, b))
    table = observations(raw, io.read_rinex_nav(fetch(folder, nav, c, d)), position)
    return {band: statistics(table, band) for band in BANDS}


def simulated(folder: Path) -> dict:
    """The same statistics of a simulated telephone at the same place on one of the days."""
    import pygnsssim as ps

    nav = fetch(folder, *PHONES["Xiaomi 11T"][3:])
    sim = ps.simulate({
        "scenario": {"name": "phone", "start": "2023-03-03T08:00:00", "duration": 5400, "interval": 1, "seed": 3, "level": "realistic"},
        "space": {"systems": "GE", "nav": str(nav)},
        "receiver": [{"name": "PHON", "position": [61.4487, 23.8572, 180.0], "profile": "smartphone", "signals": {"G": ["1C", "5Q"], "E": ["1C", "5Q"]}}],
    }, without=("ionosphere",))
    truth = sim.first.truth
    links, table = truth.links, {}
    base = {"range", "satellite-clock", "relativistic-clock", "troposphere", "receiver-clock"}
    code, phase, rate = (sum(np.broadcast_to(v if v.ndim == 2 else v[:, None], links.shape) for n, v in getattr(truth, kind).items() if n not in base)
                         for kind in ("code", "phase", "rate"))
    phase = phase + truth.wavelength * truth.ambiguity
    second = links.seconds[links.epoch_index].astype(int)
    for j, sat in enumerate(links.satellites):
        rows = links.rows_of_satellite(j)
        for i, band in enumerate(BANDS):
            r = rows[~truth.lost[rows, i]]
            if r.size > 120:
                state = np.where(truth.phase_lost[r, i], 0, 1 + 4 * truth.flag[r, i])
                table[sat, band] = np.column_stack([second[r], links.cn0[r, i], np.degrees(links.elevation[r]), code[r, i], phase[r, i], state, rate[r, i]])
    return {band: statistics(table, band) for band in BANDS}


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache" / "pygnsssim-phones")
    folder.mkdir(parents=True, exist_ok=True)
    print("Smartphones under the open sky (Grenier et al., 2023): residuals of code, range rate and phase by strength of the signal, GPS and Galileo")
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(PHONES, pool.map(one, PHONES, [folder] * len(PHONES)), strict=True))
        results['Simulation, profile "smartphone"'] = pool.submit(simulated, folder).result()
    for name, found in results.items():
        print("\n" + name)
        for band, label in BANDS.items():
            print(show(found[band], label))


if __name__ == "__main__":
    main()
