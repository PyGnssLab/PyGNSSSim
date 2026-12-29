"""How much the signal strength that geodetic receivers report changes by chance: the source of ``noise`` and ``resolution`` in the profile "geodetic".

    python validation/strength_noise.py [folder]            # downloads 15 files of 15 minutes, one observation per second (BKG)

Signals with more than 44 dB-Hz.  The second difference over one second removes slow changes; its standard deviation divided by the square root of 6 is the part that is
new every second.  Also: steps of the numbers in the files.
"""

import sys
import urllib.request
from pathlib import Path

import numpy as np
from pygnsslab.io import read_rinex_obs

STATIONS = ("BRST00FRA_S", "BRUX00BEL_S", "GANP00SVK_S", "GOP600CZE_R", "GRAZ00AUT_S", "HERS00GBR_S", "ISTA00TUR_S", "JOZ200POL_S", "KIR000SWE_S", "LEIJ00DEU_S",
            "MATE00ITA_S", "METG00FIN_R", "ONSA00SWE_S", "WTZR00DEU_S", "ZIM200CHE_S")


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "strengths")
    folder.mkdir(parents=True, exist_ok=True)
    found = []
    for station in STATIONS:
        path = folder / f"{station}_20261601200_15M_01S_MO.crx.gz"
        if not path.exists():
            url = f"https://igs.bkg.bund.de/root_ftp/IGS/highrate/2026/160/m/{path.name}"
            path.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "pygnsssim-validation/1.0"}), timeout=120).read())
        obs, rows = read_rinex_obs(path), []
        for system in (s for s in "GE" if s in obs.systems):
            for code in (c for c in obs.header.obs_types[system] if c[0] == "S" and c[1] in "1257"):
                for v in np.asarray(obs.grid(system, code)).T:
                    v = v[np.isfinite(v)]
                    if v.size >= 600 and np.median(v) >= 44.0:
                        rows.append((np.std(v[2:] - 2.0 * v[1:-1] + v[:-2]) / np.sqrt(6.0), np.min(np.diff(np.unique(v)), initial=99.0)))
        noise, step = np.median(np.array(rows), axis=0)
        found.append((noise, step))
        print(f"   {station[:9]} {obs.header.receiver_type[:20]:20s} {len(rows):3d} signals, noise {noise:.3f} dB, steps of {step:.3f} dB")
    print(f"median of {len(found)} stations: noise {np.median([n for n, _ in found]):.3f} dB, steps {np.median([s for _, s in found]):.4f} dB")


if __name__ == "__main__":
    main()
