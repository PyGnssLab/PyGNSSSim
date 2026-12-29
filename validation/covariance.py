"""Do the standard deviations of a positioning program describe its errors?

    python validation/covariance.py            # some minutes

Static baselines of 200 m and 9 km between two geodetic stations are simulated 60 times each and computed with pygnsslab, with fixed ambiguities.  "white": noise
as the weights of the program assume it.  "realistic": noise, multipath and turbulence like those of real stations, which are correlated in time.  The normalised
squared error e' Q^-1 e of a position with the covariance Q has the mean 3 if Q is right; the square root of its third part says how many times the errors are larger
than the program states.
"""

import numpy as np

from pygnsssim.experiments import run
from pygnsssim.experiments.study import Study

NAV = "tests/data/BRDC00IGS_R_20241000000_02H_MN.rnx.gz"
ANTEX = ["tests/data/igs20_sample.atx.gz", "tests/data/igs20_2309_satellites_sample.atx.gz"]
FAR = {200: [46.8789, 7.4653, 956.4], 9000: [46.9571, 7.4753, 900.0]}


def main() -> None:
    print("length  minutes  noise       runs  correctly fixed   error E/N/U [mm] (std)   stated E/N/U [mm]   mean e'Q^-1 e (95 % bounds)   errors / stated")
    for length, place in FAR.items():
        for minutes in (10, 40):
            for level, without in (("basic", ()), ("realistic", ("receiver-bias",))):
                scenario = {
                    "scenario": {"name": "c", "start": "2024-04-09T00:15:00", "duration": 60 * minutes, "interval": 30, "seed": 5, "level": level},
                    "space": {"systems": "GE", "nav": NAV, "antex": ANTEX},
                    "receiver": [{"name": "BASE", "position": [46.8771, 7.4653, 956.4]}, {"name": "ROVE", "position": place}],
                }
                study = run(scenario, "rtk", runs=60, without=without)
                good = Study([r for r in study.rows if "error" not in r and np.linalg.norm([r["east"], r["north"], r["up"]]) < 0.1], [])
                mean, low, high = good.consistency()
                error = [1e3 * np.sqrt(np.mean(good[a] ** 2)) for a in ("east", "north", "up")]
                stated = [1e3 * np.sqrt(np.mean(good["sigma_" + a] ** 2)) for a in ("east", "north", "up")]
                print(f"{length:5d} m  {minutes:4d}    {'white' if level == 'basic' else 'realistic':10s} {len(study.rows):4d}   {len(good.rows):4d}             "
                      + " ".join(f"{v:6.2f}" for v in error) + "   " + " ".join(f"{v:6.2f}" for v in stated)
                      + f"       {mean:6.2f} ({low:.2f} to {high:.2f})           {np.sqrt(mean / 3):5.2f}", flush=True)


if __name__ == "__main__":
    main()
