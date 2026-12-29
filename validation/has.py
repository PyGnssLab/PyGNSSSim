"""Simulated pages of the Galileo High Accuracy Service, decoded by the independent program cssrlib.

usage: python validation/has.py PYTHON

PYTHON: the interpreter of an environment with cssrlib (``pip install cssrlib``).  The station Zimmerwald is simulated with the files of the tests.  Two of five
pages are lost; the message is decoded from the others, and its orbits, clocks and code biases are compared with those of the simulation.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import pygnsssim as ps
from pygnsssim.products import has

DATA = Path(__file__).parents[1] / "tests" / "data"
DECODER = """
import json, sys
import numpy as np
from cssrlib.cssr_has import cnav_msg, cssr_has
from cssrlib.gnss import sat2id

folder = sys.argv[1]
truth, matrix = json.load(open(folder + "/truth.json")), np.loadtxt(folder + "/matrix.csv", delimiter=",").astype("u1")
decoder, rows, lost = cssr_has(), [x.split() for x in open(folder + "/a.has") if x[0] != "#"], np.random.default_rng(1)
number = [int(x[2], 16) >> 471 & 31 for x in rows]
for wanted in (0, 1):
    pages = cnav_msg()
    pages.gMat = matrix
    for row, i in zip(rows, number):
        if i == wanted and lost.random() < 0.6:
            message = pages.decode_cnav(0, [{"nav": row[2]}])
            if message is not None:
                break
    decoder.msgtype, decoder.tow0, decoder.week = 1, 0, 2309
    decoder.decode_cssr(message)
c, d = decoder.lc[0], []
for i in decoder.sat_n:
    issue, orbit, clock, bias = truth[sat2id(i)]
    # the program turns the sign of the orbits
    d.append([abs(c.iode[i] - issue), *np.abs(np.asarray(c.dorb[i]) + orbit), abs(c.dclk[i] - clock), abs(list(c.cbias[i].values())[0] - bias)])
print(json.dumps(np.max(d, axis=0).tolist() + [len(d)]))
"""


def main(python: str) -> None:
    day = str(DATA / "COD0OPSFIN_20241000000_")
    scenario = {"scenario": {"name": "zimm", "start": "2024-04-09T01:00:00", "duration": 60, "interval": 30},
                "space": {"systems": "G", "orbits": "precise", "sp3": day + "ORB_sample.SP3.gz", "clk": day + "CLK_sample.CLK.gz", "attitude": day + "ATT_sample.OBX.gz",
                          "bias": day + "OSB_GPS_sample.BIA.gz", "erp": day + "01D_01D_ERP.ERP.gz", "nav": str(DATA / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz"),
                          "antex": [str(DATA / "igs20_sample.atx.gz"), str(DATA / "igs20_2309_satellites_sample.atx.gz")]},
                "receiver": [{"name": "ZIMM", "xyz": [4331296.7974, 567556.2244, 4633134.1571], "signals": {"G": ["1W", "2W"]}}]}
    sim = ps.simulate(scenario)
    c, t = has.HasCorrections(sim), sim.scenario.epochs[0]
    c.orbits_and_biases(t)
    names = [s for s, _ in c._known]
    orbit, clock = c.differences(names, t, 0.0)
    truth = {s: [c.issue(s, t), (-o).tolist(), float(k), c._bias(c.products.bias.find_code_osb, s, "C", 9, t)] for s, o, k in zip(names, orbit, clock, strict=True)}
    with tempfile.TemporaryDirectory() as folder:
        has.write_has(Path(folder) / "a.has", sim)
        (Path(folder) / "truth.json").write_text(json.dumps(truth))
        np.savetxt(Path(folder) / "matrix.csv", has.generator(), delimiter=",", fmt="%d")
        (Path(folder) / "decode.py").write_text(DECODER)
        out = subprocess.run([python, str(Path(folder) / "decode.py"), folder], check=True, capture_output=True, text=True).stdout
    d = json.loads(out.strip().splitlines()[-1])
    print(f"{d[6]} satellites, largest difference between the decoded and the simulated corrections (half of the resolution)\n"
          f"issue of the ephemeris {d[0]:.0f}\nradial {1e3 * d[1]:.2f} mm (1.25), along-track {1e3 * d[2]:.2f} mm (4), cross-track {1e3 * d[3]:.2f} mm (4)\n"
          f"clock {1e3 * d[4]:.2f} mm (1.25)\ncode bias {1e3 * d[5]:.2f} mm (10)")


if __name__ == "__main__":
    main(sys.argv[1])
