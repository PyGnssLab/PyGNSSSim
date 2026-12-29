"""Phase residuals of real stations against those of the simulation.

    python validation/phase_residuals.py            # downloads observations (BKG) and products (CODE) of one day

For five stations with receivers and antennas of different makes six hours are treated as in ``real_station.py``: the station is simulated without
noise at its position with the products of that day, and from the difference real minus simulated of the ionosphere-free phase the receiver clock,
ambiguities, zenith delays and gradients are removed.  What remains is noise, multipath and turbulence of the real station.  Then the same is done
with a simulation of the level "realistic" in the place of the real data: its remains should have the same size at every elevation, and the same
correlation in time.
"""

import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pygnsslab import io
from pygnsslab.download import Downloader
from pygnsslab.positioning.ppp import PPPConfig, ppp
from real_station import C, residuals

import pygnsssim as ps

DAY = "2026-10-12"
HOURS = 6
EDGES = (10, 15, 20, 30, 45, 90)
#: the first two were used to choose the size of the phase multipath, the others were not
STATIONS = ("ZIM200CHE", "POTS00DEU", "ONSA00SWE", "WTZS00DEU", "HERS00GBR")


class Shifted:
    """Total phase of a simulation as observations, in the form that ``residuals`` expects."""

    def __init__(self, observations):
        self.grid, self.systems, self.epochs = observations.grid, observations.systems, observations.epochs


def scenario(header, position, clock, level="geodetic", profile="geodetic") -> dict:
    return {
        "scenario": {"name": "x", "start": DAY + "T03:00:00", "duration": HOURS * 3600, "interval": 30, "seed": 5, "level": level},
        "space": {"systems": "G", "orbits": "precise", "nav": "auto"},
        "receiver": [{"name": "X", "xyz": [float(v) for v in position], "antenna": header.antenna_type, "antenna_delta": [float(v) for v in header.antenna_delta],
                      "elevation_mask": 10, "signals": {"G": ["1C", "2W"]}, "clock": {"table": clock}, "profile": profile}],
    }


def autocorrelation(r, links_index, lag: int) -> float:
    k, sat = links_index
    value = {(a, b): x for a, b, x in zip(k, sat, r, strict=True)}
    pairs = np.array([(x, value[a + lag, b]) for (a, b), x in value.items() if (a + lag, b) in value])
    return float(np.mean(pairs[:, 0] * pairs[:, 1]) / np.mean(pairs**2))


def one(station: str) -> str:
    warnings.simplefilter("ignore")
    loader = Downloader()
    obs = io.read_rinex_obs(loader.obs(station, DAY))
    begin = np.datetime64(DAY + "T03:00:00")
    obs = obs.select(start=begin, end=begin + np.timedelta64(HOURS, "h"))
    header = obs.header
    world = ps.World(ps.Scenario.from_dict(scenario(header, header.approx_position, [[0, 0], [1e6, 0]])))
    s = ppp(obs, world.orbits, antex=world.antex, bias=world.bias, erp=world.erp, attitude=world.attitude, config=PPPConfig(systems="G"))
    seconds = (s.epochs - begin).astype("timedelta64[ns]").astype(np.int64) / 1e9
    ok = np.isfinite(s.clock["G"])
    clock = np.column_stack([seconds[ok], s.clock["G"][ok] / C]).tolist()
    exact = ps.simulate(scenario(header, s.final_xyz, clock), without=("noise", "receiver-bias", "satellite-bias"), world=world).first.truth
    kind = "geodetic" if header.receiver_type.startswith(("SEPT", "JAVAD")) else "geodetic-smoothed"
    copy = ps.simulate(scenario(header, s.final_xyz, clock, "realistic", kind)).first
    lines = [f"{station}  {header.receiver_type}, {header.antenna_type}"]
    for name, data in (("real", obs), ("simulated", copy.observations)):
        r, el = residuals(Shifted(data), exact)
        deg = np.degrees(el)
        size = [1e3 * np.sqrt(np.mean(r[(deg >= a) & (deg < b)] ** 2)) for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)]
        lines.append(f"  {name:10s} " + " ".join(f"{v:6.1f}" for v in size) + f"   all {1e3 * np.sqrt(np.mean(r**2)):5.1f}   {r.size}")
    return "\n".join(lines)


def main() -> None:
    print(f"Ionosphere-free phase less clock, ambiguities and troposphere, GPS, {DAY}, {HOURS} hours: RMS [mm] by elevation")
    print("             " + " ".join(f"{a:3d}-{b:2d}" for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)) + " degrees")
    with ProcessPoolExecutor(4) as pool:
        for text in pool.map(one, STATIONS):
            print(text)


if __name__ == "__main__":
    main()
