"""Digital samples for the independent software receiver GNSS-SDR: does it track the signals, read the messages and find the position?

usage: python validation/software_receiver.py [FOLDER]

Needs the program ``gnss-sdr`` (Debian and Ubuntu: ``apt install gnss-sdr``) and 600 MB in FOLDER (default: a temporary one).  75 seconds of GPS L1 C/A and
Galileo E1 are made with 4 million samples per second and 8 bits for a receiver at rest near Bern; the ephemerides are those of the tests.
"""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from pygnsslab import io
from pygnsslab.coords import ecef_to_enu, geodetic_to_ecef

from pygnsssim.products import iq

PLACE = [46.8771, 7.4653, 956.4]
SCENARIO = {"scenario": {"name": "samples", "start": "2024-04-09T00:15:00", "duration": 75.0, "interval": 1.0, "seed": 3},
            "space": {"systems": "GE", "nav": str(Path(__file__).parents[1] / "tests" / "data" / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")},
            "receiver": [{"name": "BERN", "position": PLACE}]}
OPTIONS = """[GNSS-SDR]
GNSS-SDR.internal_fs_sps=4000000
SignalSource.implementation=File_Signal_Source
SignalSource.filename=samples.bin
SignalSource.item_type=ibyte
SignalSource.sampling_frequency=4000000
SignalSource.samples=0
SignalSource.repeat=false
SignalConditioner.implementation=Signal_Conditioner
DataTypeAdapter.implementation=Ibyte_To_Complex
InputFilter.implementation=Pass_Through
InputFilter.item_type=gr_complex
Resampler.implementation=Pass_Through
Resampler.item_type=gr_complex
Channels_1C.count=11
Channels_1B.count=10
Channels.in_acquisition=2
Acquisition_1C.implementation=GPS_L1_CA_PCPS_Acquisition
Acquisition_1C.item_type=gr_complex
Acquisition_1C.pfa=0.01
Acquisition_1C.doppler_max=6000
Acquisition_1C.doppler_step=250
Acquisition_1C.max_dwells=2
Acquisition_1B.implementation=Galileo_E1_PCPS_Ambiguous_Acquisition
Acquisition_1B.item_type=gr_complex
Acquisition_1B.pfa=0.01
Acquisition_1B.doppler_max=6000
Acquisition_1B.doppler_step=125
Acquisition_1B.max_dwells=2
Tracking_1C.implementation=GPS_L1_CA_DLL_PLL_Tracking
Tracking_1C.item_type=gr_complex
Tracking_1C.pll_bw_hz=30
Tracking_1C.dll_bw_hz=2
Tracking_1B.implementation=Galileo_E1_DLL_PLL_VEML_Tracking
Tracking_1B.item_type=gr_complex
Tracking_1B.pll_bw_hz=15
Tracking_1B.dll_bw_hz=1
Tracking_1B.track_pilot=true
TelemetryDecoder_1C.implementation=GPS_L1_CA_Telemetry_Decoder
TelemetryDecoder_1B.implementation=Galileo_E1B_Telemetry_Decoder
Observables.implementation=Hybrid_Observables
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


def main(folder: Path) -> None:
    begin = time.time()
    iq.write_iq(folder / "samples.bin", SCENARIO, iq.FrontEnd(rate=4e6, bits=8))
    print(f"samples: {(folder / 'samples.bin').stat().st_size / 1e6:.0f} MB in {time.time() - begin:.0f} s")
    (folder / "receiver.conf").write_text(OPTIONS)
    log = subprocess.run(["gnss-sdr", "--config_file=receiver.conf"], cwd=folder, check=True, capture_output=True, text=True).stdout
    print(f"GPS subframes read: {log.count('New GPS NAV message')}, ephemerides of Galileo read: {log.count('ephemeris from satellite Galileo')}")
    places = []
    for line in (folder / "nmea_pvt.nmea").read_text().splitlines():
        x = line.split(",")
        if "GGA" in x[0] and x[2]:
            places.append([float(x[2][:2]) + float(x[2][2:]) / 60, float(x[4][:3]) + float(x[4][3:]) / 60, float(x[9]) + float(x[11] or 0), int(x[7])])
    places = np.array(places)
    lat, lon = np.radians(PLACE[:2])
    truth = geodetic_to_ecef(lat, lon, PLACE[2])
    d = ecef_to_enu(np.array([geodetic_to_ecef(np.radians(a), np.radians(b), h) for a, b, h, _ in places]) - truth, lat, lon)
    print(f"{len(d)} positions with up to {int(places[:, 3].max())} satellites; difference to the truth, east / north / up [m]:\n"
          f"  mean    {d[:, 0].mean():6.2f} {d[:, 1].mean():6.2f} {d[:, 2].mean():6.2f}\n  scatter {d[:, 0].std():6.2f} {d[:, 1].std():6.2f} {d[:, 2].std():6.2f}")
    sim, _ = iq.simulate_signals(SCENARIO)
    t, k, observed = sim.first.truth, sim.first.truth.links, io.read_rinex_obs(next(folder.glob("*O")))
    differences: dict[str, list] = {}
    for e, epoch in enumerate(observed.epochs):
        near = np.flatnonzero(np.abs((k.epochs - epoch).astype("timedelta64[ns]").astype(np.int64)) < 60e6)
        if not near.size:
            continue
        found = {}
        for r in range(*k.rows_of_epoch[near[0]].indices(len(k))):
            sat = str(k.names[r])
            if sat in observed.satellites:
                j = [s for s in observed.satellites if s[0] == sat[0]].index(sat)
                v = observed.grid(sat[0], "C1C" if sat[0] == "G" else "C1B")[e, j]
                if np.isfinite(v):
                    found[sat] = v - t.total("code")[r, 0]
        if len(found) > 4:
            middle = np.median(list(found.values()))
            for s, v in found.items():
                differences.setdefault(s, []).append(v - middle)
    print("pseudoranges less the truth and the clock of the receiver [m]: satellite, mean, scatter")
    print("  " + "; ".join(f"{s} {np.mean(v):.2f} {np.std(v):.2f}" for s, v in sorted(differences.items()) if len(v) > 20))


if __name__ == "__main__":
    if shutil.which("gnss-sdr") is None:
        sys.exit("gnss-sdr is not installed")
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as place:
            main(Path(place))
