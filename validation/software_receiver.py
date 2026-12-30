"""Digital samples for the independent software receiver GNSS-SDR: does it track the signals, read the messages and find the position?

usage: python validation/software_receiver.py [--folder FOLDER] [--again] [L1] [L2] [L5]

Needs the program ``gnss-sdr`` (Debian and Ubuntu: ``apt install gnss-sdr``) and up to 2.5 GB in FOLDER (default: a temporary one).  For a receiver at rest near
Bern the samples of each band are made with 8 bits; the ephemerides are those of the tests.  GNSS-SDR computes a position from each of these alone:

* L1: GPS L1 C/A and Galileo E1, 75 s with 4 million samples per second
* L2: GPS L2C, 90 s with 4 million samples per second
* L5: GPS L5, and in a second run Galileo E5a, 100 s with 12.5 million samples per second

The recordings begin so that the messages with the clock and the orbit come early, but after the satellites have been found: GNSS-SDR uses the orbit of CNAV
also when it has not received the clock yet.

A second position is computed by pygnsslab from the pseudoranges of GNSS-SDR.  Its own positions from L2C and E5a are off by some metres, because version 0.0.19
does not correct the group delays as the interface documents say: for L2C the sign is wrong (function ``prange`` in rtklib_pntpos.cc: P + TGD - ISC;
IS-GPS-200N, 30.3.3.3.1.1.1: P - TGD + ISC), and the BGD of F/NAV is read but not used (function ``get_ephemeris`` in galileo_fnav_message.cc).
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.coords import ecef_to_enu, geodetic_to_ecef
from pygnsslab.orbits.broadcast import BroadcastEphemeris
from pygnsslab.positioning.spp import SPPConfig, spp

from pygnsssim.products import iq

PLACE = [46.8771, 7.4653, 956.4]
SCENARIO = {"scenario": {"name": "samples", "start": "2024-04-09T00:15:00", "duration": 75.0, "interval": 1.0, "seed": 3},
            "space": {"systems": "GE", "nav": str(Path(__file__).parents[1] / "tests" / "data" / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")},
            "receiver": [{"name": "BERN", "position": PLACE}]}
#: beginning, duration [s] and samples per second of the recordings
RECORDINGS = {"L1": ("2024-04-09T00:15:00", 75.0, 4e6), "L2": ("2024-04-09T00:14:50", 90.0, 4e6), "L5": ("2024-04-09T00:14:30", 100.0, 12.5e6)}
# Settings for the signals with 10.23 million chips per second.  After its acquisition GNSS-SDR begins about a chip beside the signal, more if the Doppler frequency
# is positive, so the correlators are far apart and the code loop is fast.  The secondary codes change the sign within the sums of the acquisition, which may give
# frequencies that are wrong by 500 Hz; then the secondary code is not found, and the channel soon starts again.
WIDE = ({"doppler_max": 5000, "doppler_step": 125, "max_dwells": 10},
        {"track_pilot": "true", "pll_bw_hz": 30, "dll_bw_hz": 6, "early_late_space_chips": 0.8, "enable_fll_pull_in": "true", "fll_bw_hz": 20, "pull_in_time_s": 1,
         "bit_synchronization_time_limit_s": 4})
#: settings of the signals: name in GNSS-SDR, number of channels, blocks, settings of the acquisition and of the tracking
SIGNALS = {
    "GPS L1 C/A": ("1C", 11, "GPS_L1_CA_PCPS_Acquisition", "GPS_L1_CA_DLL_PLL_Tracking", "GPS_L1_CA_Telemetry_Decoder",
                   {"doppler_max": 6000, "doppler_step": 250, "max_dwells": 2}, {"pll_bw_hz": 30, "dll_bw_hz": 2}),
    "Galileo E1": ("1B", 10, "Galileo_E1_PCPS_Ambiguous_Acquisition", "Galileo_E1_DLL_PLL_VEML_Tracking", "Galileo_E1B_Telemetry_Decoder",
                   {"doppler_max": 6000, "doppler_step": 125, "max_dwells": 2}, {"pll_bw_hz": 15, "dll_bw_hz": 1, "track_pilot": "true"}),
    "GPS L2C": ("2S", 10, "GPS_L2_M_PCPS_Acquisition", "GPS_L2_M_DLL_PLL_Tracking", "GPS_L2C_Telemetry_Decoder",
                {"doppler_max": 5000, "doppler_step": 8, "max_dwells": 3}, {"pll_bw_hz": 8, "dll_bw_hz": 0.5, "pull_in_time_s": 2, "early_late_space_chips": 0.5}),
    "GPS L5": ("L5", 10, "GPS_L5i_PCPS_Acquisition", "GPS_L5_DLL_PLL_Tracking", "GPS_L5_Telemetry_Decoder", *WIDE),
    "Galileo E5a": ("5X", 9, "Galileo_E5a_Pcps_Acquisition", "Galileo_E5a_DLL_PLL_Tracking", "Galileo_E5a_Telemetry_Decoder", *WIDE)}
#: the signals that are used together for one position
RUNS = {"L1": [("GPS L1 C/A", "Galileo E1")], "L2": [("GPS L2C",)], "L5": [("GPS L5",), ("Galileo E5a",)]}
OPTIONS = """[GNSS-SDR]
GNSS-SDR.internal_fs_sps={rate:.0f}
SignalSource.implementation=File_Signal_Source
SignalSource.filename={samples}
SignalSource.item_type=ibyte
SignalSource.sampling_frequency={rate:.0f}
SignalSource.samples=0
SignalSource.repeat=false
SignalConditioner.implementation=Signal_Conditioner
DataTypeAdapter.implementation=Ibyte_To_Complex
InputFilter.implementation=Pass_Through
InputFilter.item_type=gr_complex
Resampler.implementation=Pass_Through
Resampler.item_type=gr_complex
Channels.in_acquisition=2
{signals}Observables.implementation=Hybrid_Observables
PVT.implementation=RTKLIB_PVT
PVT.positioning_mode=Single
PVT.iono_model=Broadcast
PVT.trop_model=Saastamoinen
PVT.output_rate_ms=100
PVT.display_rate_ms=1000
PVT.rinex_version=3
PVT.rinex_output_enabled=true
PVT.nmea_output_file_enabled=true
PVT.gpx_output_enabled=false
PVT.geojson_output_enabled=false
PVT.kml_output_enabled=false
PVT.xml_output_enabled=false
"""


def options(signals: tuple, samples: Path, rate: float) -> str:
    """Configuration of GNSS-SDR."""
    lines = []
    for signal in signals:
        name, count, acquisition, tracking, decoder, search, loops = SIGNALS[signal]
        lines += [f"Channels_{name}.count={count}", f"Acquisition_{name}.implementation={acquisition}", f"Acquisition_{name}.item_type=gr_complex",
                  f"Acquisition_{name}.pfa=0.01", *(f"Acquisition_{name}.{k}={v}" for k, v in search.items()),
                  f"Tracking_{name}.implementation={tracking}", f"Tracking_{name}.item_type=gr_complex", *(f"Tracking_{name}.{k}={v}" for k, v in loops.items()),
                  f"TelemetryDecoder_{name}.implementation={decoder}"]
    return OPTIONS.format(rate=rate, samples=samples, signals="".join(line + "\n" for line in lines))


def receive(folder: Path, signals: tuple, samples: Path, rate: float, again: bool) -> Path:
    """Run GNSS-SDR in a folder of its own."""
    place = folder.resolve() / "_".join(signals).replace(" ", "-").replace("/", "")
    if again:
        return place
    shutil.rmtree(place, ignore_errors=True)
    place.mkdir()
    (place / "receiver.conf").write_text(options(signals, samples, rate))
    with open(place / "log.txt", "w") as log:
        subprocess.run(["gnss-sdr", "--config_file=receiver.conf", f"--log_dir={place}"], cwd=place, check=True, stdout=log, stderr=subprocess.STDOUT)
    return place


def differences(positions: np.ndarray, satellites: np.ndarray, whose: str) -> None:
    lat, lon = np.radians(PLACE[:2])
    d = ecef_to_enu(positions - geodetic_to_ecef(lat, lon, PLACE[2]), lat, lon)
    print(f"  {len(d)} positions of {whose} with up to {int(satellites.max())} satellites; difference to the truth, east / north / up [m]:\n"
          f"    mean    {d[:, 0].mean():6.2f} {d[:, 1].mean():6.2f} {d[:, 2].mean():6.2f}\n    scatter {d[:, 0].std():6.2f} {d[:, 1].std():6.2f} {d[:, 2].std():6.2f}")


def positions(place: Path) -> None:
    """Positions that GNSS-SDR has computed itself."""
    found = []
    for line in (place / "nmea_pvt.nmea").read_text().splitlines():
        x = line.split(",")
        if "GGA" in x[0] and x[2]:
            lat, lon = float(x[2][:2]) + float(x[2][2:]) / 60, float(x[4][:3]) + float(x[4][3:]) / 60
            found.append([*geodetic_to_ecef(np.radians(lat), np.radians(lon), float(x[9]) + float(x[11] or 0)), int(x[7])])
    found = np.array(found)
    differences(found[:, :3], found[:, 3], "GNSS-SDR")


def ranges(place: Path, truth, band: str) -> None:
    """Pseudoranges of GNSS-SDR less the truth (the median over the satellites is the clock of the receiver), and positions from them."""
    observed, k = io.read_rinex_obs(next(place.glob("*O"))), truth.links
    # with CNAV alone GNSS-SDR counts the weeks of the dates in its files from the last but one roll-over
    observed.epochs = observed.epochs + np.timedelta64(1024 * 7 * int(round((k.epochs[0] - observed.epochs[0]) / np.timedelta64(1024 * 7, "D"))), "D")
    code, found = truth.total("code"), {}
    for e, epoch in enumerate(observed.epochs):
        near = np.flatnonzero(np.abs((k.epochs - epoch).astype("timedelta64[ns]").astype(np.int64)) < 60e6)
        if not near.size:
            continue
        now = {}
        for r in range(*k.rows_of_epoch[near[0]].indices(len(k))):
            sat = str(k.names[r])
            if sat in observed.satellites:
                v = observed.series(sat, next(c for c in observed.codes(sat[0]) if c[0] == "C"))[e]
                if np.isfinite(v):
                    now[sat] = v - code[r, k.signals[sat[0]].index(iq.SIGNALS[sat[0], band][0])]
        if len(now) > 3:
            middle = np.median(list(now.values()))
            for s, v in now.items():
                found.setdefault(s, []).append(v - middle)
    print("  pseudoranges less the truth and the clock of the receiver [m]: satellite, mean, scatter")
    print("    " + "; ".join(f"{s} {np.mean(v):.2f} {np.std(v):.2f}" for s, v in sorted(found.items()) if len(v) > 5))
    nav = io.read_rinex_nav(SCENARIO["space"]["nav"])
    options = SPPConfig(systems="".join(observed.systems), ionosphere="klobuchar")
    s = spp(observed, BroadcastEphemeris(nav, healthy_only=False), nav=nav, config=options)
    good = np.isfinite(s.xyz).all(axis=1)
    differences(s.xyz[good], s.n_sat[good], "pygnsslab from these pseudoranges")


def main(folder: Path, bands: list[str], again: bool) -> None:
    for band in bands:
        start, duration, rate = RECORDINGS[band]
        scenario = {**SCENARIO, "scenario": {**SCENARIO["scenario"], "start": start, "duration": duration}}
        begin, samples = time.time(), (folder / f"{band}.bin").resolve()
        if not again:
            iq.write_iq(samples, scenario, iq.FrontEnd(rate=rate, bits=8), band=band)
        print(f"{band}: {duration:.0f} s from {start}, {rate / 1e6:g} million samples per second, {2 * rate * duration / 1e6:.0f} MB", flush=True)
        middle = time.time()
        truth = iq.simulate_signals(scenario, bands=(band,))[0].first.truth
        with ThreadPoolExecutor() as pool:
            places = [job.result() for job in [pool.submit(receive, folder, signals, samples, rate, again) for signals in RUNS[band]]]
        for signals, place in zip(RUNS[band], places, strict=True):
            log = (place / "log.txt").read_text(errors="replace")
            messages = f"{log.count('New GPS NAV message')} subframes of LNAV" if band == "L1" else ""
            count = log.count("ephemeris from satellite")
            print(f" {' and '.join(signals)}: {', '.join(filter(None, [messages, f'{count} ephemerides']))} read")
            positions(place)
            ranges(place, truth, band)
        if again:
            continue
        print(f" time: {middle - begin:.0f} s for the samples, {time.time() - middle:.0f} s for GNSS-SDR", file=sys.stderr, flush=True)
        samples.unlink()


if __name__ == "__main__":
    if shutil.which("gnss-sdr") is None:
        sys.exit("gnss-sdr is not installed")
    parser = argparse.ArgumentParser()
    parser.add_argument("bands", nargs="*", choices=[*RECORDINGS, []], help="L1, L2, L5; default: all")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--again", action="store_true", help="only evaluate what GNSS-SDR has written into FOLDER before")
    given = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        main(given.folder or Path(temporary), given.bands or list(RECORDINGS), given.again)
