"""The command ``pygnsssim``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__

TEMPLATE = '''# A simulation of pygnsssim; docs/guide.md explains all settings.
[scenario]
name = "first"
start = 2024-04-09T00:00:00            # GPS time
duration = "1h"
interval = 30                          # seconds
seed = 1                               # the same seed gives the same data

[space]
systems = "GE"                         # G GPS, R GLONASS, E Galileo, C BeiDou, J QZSS, I NavIC, S SBAS
orbits = "broadcast"                   # the truth: "broadcast" or "precise"
nav = "auto"                           # a RINEX navigation file, or "auto": download

[[receiver]]
name = "ROOF"
position = [46.8771, 7.4653, 956.4]    # latitude, longitude [deg], ellipsoidal height [m]
elevation_mask = 5

[receiver.clock]
oscillator = "tcxo"

[effects.troposphere]
model = "niell"

[effects.ionosphere]
model = "klobuchar"

# [effects.noise]
# enabled = false
'''


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pygnsssim", description="Simulation of GNSS observations.")
    p.add_argument("--version", action="version", version=f"pygnsssim {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def scenario(name, text):
        q = sub.add_parser(name, help=text, description=text)
        q.add_argument("scenario", help="scenario file (.toml)")
        q.add_argument("--without", nargs="+", default=[], metavar="EFFECT", help="leave out these effects")
        q.add_argument("--seed", type=int, help="another seed than that of the file")
        return q

    q = scenario("run", "simulate and write the files")
    q.add_argument("-o", "--out", default=".", help="folder for the results")
    q.add_argument("--truth", choices=("npz", "csv", "none"), default="npz", help="format of the truth file")
    q.add_argument("--rinex", type=float, default=3.05, help="RINEX version (3.xx)")
    q.add_argument("--by-day", action="store_true", help="a campaign: one observation file for every day, named after the RINEX convention, without truth files")
    q.add_argument("--workers", type=int, help="number of days that are computed at the same time (default: one per processor)")
    q.add_argument("--every", type=int, default=1, help="with --by-day: simulate only every N-th day")
    q = scenario("show", "simulate and draw what happens at every step, on one page (needs matplotlib)")
    q.add_argument("-o", "--out", default="pictures", help="folder for index.html and the single pictures")
    q.add_argument("--receiver", help="name of the receiver, default: the first one")
    q.add_argument("--satellite", help="satellite that is followed through all steps, e.g. G05 (default: one with a long pass)")
    q.add_argument("--column", type=int, default=0, help="number of the signal in the list of the receiver")
    q.add_argument("--day", type=int, default=1, help="scenarios of more than one day: which day is simulated and drawn")
    q.add_argument("--format", choices=("png", "pdf", "svg"), default="png", help="format of the single pictures")
    q = scenario("budget", "table with the size of every effect")
    q.add_argument("--kind", choices=("code", "phase"), default="code")
    q.add_argument("--column", type=int, default=0, help="number of the signal in the list of the receiver")
    q = scenario("close", "simulate, compute the position with pygnsslab, compare with the truth")
    q.add_argument("--engine", choices=("spp", "ppp", "ppp-ar", "rtk", "heading", "ins"), default="spp")
    q.add_argument("--rover", help="receiver to compute (default: the first; rtk: the second)")
    q.add_argument("--base", help="base station of a baseline (default: the first)")
    q = scenario("study", "repeat a scenario with other random numbers and settings, and summarise the errors of the positions")
    q.add_argument("--measure", choices=("spp", "ppp", "ppp-ar", "rtk"), default="spp")
    q.add_argument("--runs", type=int, default=20, help="repetitions of every setting")
    q.add_argument("--set", nargs="+", default=[], metavar="NAME=V1,V2", help="settings to compare, e.g. effects.noise.code=0.3,1.0")
    q.add_argument("--vary", nargs="+", default=[], metavar="EFFECT", help="only these effects get other random numbers")
    q.add_argument("--workers", type=int, help="number of processes (default: one per processor)")
    q.add_argument("-o", "--out", help="file for the table (.csv)")
    q = scenario("dataset", "simulate many times and write a labelled data set for machine learning")
    q.add_argument("--runs", type=int, default=20)
    q.add_argument("--draw", nargs="+", default=[], metavar="NAME=LOW:HIGH", help="settings drawn at random for every run: low:high, or choices a|b|c")
    q.add_argument("--csv", action="store_true", help="text files instead of NumPy archives")
    q.add_argument("--workers", type=int, help="number of processes (default: one per processor)")
    q.add_argument("-o", "--out", default="dataset", help="folder")
    q = sub.add_parser("sky", help="visible satellites and DOP values at a place", description="Visible satellites and DOP values at a place.")
    q.add_argument("place", nargs="+", type=float, metavar="NUMBER", help="latitude, longitude [deg] and ellipsoidal height [m] (default 0)")
    q.add_argument("--date", required=True, help="day or start time, GPS time")
    q.add_argument("--duration", default="24h")
    q.add_argument("--systems", default="GRECJ")
    q.add_argument("--mask", type=float, default=10.0, help="elevation mask [deg]")
    q.add_argument("--nav", default="auto", help="navigation file (default: download)")
    q.add_argument("--session", type=float, help="find the best time for a session of so many minutes")
    q = scenario("coverage", "visible satellites and DOP values of the constellations of a scenario all over the Earth")
    q.add_argument("--mask", type=float, default=10.0, help="elevation mask [deg]")
    q.add_argument("--grid", type=float, default=15.0, help="step in latitude and longitude [deg]")
    q.add_argument("--epochs", type=int, default=24, help="number of epochs, spread over the scenario")
    q = scenario("iq", "write digital samples of GPS (L1 C/A, L2C, L5) and Galileo (E1, E5a) for software receivers")
    q.add_argument("-o", "--output", default="samples.bin", help="file of the samples; with several bands their names are added")
    q.add_argument("--band", nargs="+", choices=("L1", "L2", "L5"), default=["L1"], help="L1: L1 C/A and E1; L2: L2C; L5: L5 and E5a (default: L1)")
    q.add_argument("--receiver", help="name of the receiver, default: the first one")
    q.add_argument("--rate", type=float, help="samples per second (default: 4e6 for L1 and L2, 12.5e6 for L5)")
    q.add_argument("--intermediate", type=float, default=0.0, help="frequency of the carrier in the samples [Hz]")
    q.add_argument("--bandwidth", type=float, help="bandwidth of the filter [Hz]")
    q.add_argument("--bits", type=int, default=8, help="bits per value, 1 to 16, or 32 for floating point numbers")
    q.add_argument("--real", action="store_true", help="one real value per sample in place of I and Q")
    q = sub.add_parser("fit", help="adjust a simulated receiver to the observations of a real one",
                       description="Measure strength, noise, multipath, slips and clock of a receiver at rest from its RINEX file, and write a profile for scenarios.")
    q.add_argument("observations", help="RINEX observation file of at least one hour, better a day")
    q.add_argument("--nav", default="auto", help="broadcast ephemerides of the day (default: download)")
    q.add_argument("--position", nargs=3, type=float, metavar=("LAT", "LON", "HEIGHT"), help="place of the antenna [deg, m] (default: that of the file, or computed)")
    q.add_argument("--rounds", type=int, default=3, help="number of corrections after a simulation of the day")
    q.add_argument("--hours", type=float, help="length of the simulated time (default: that of the file, at most 6000 epochs)")
    q.add_argument("--compare", metavar="PROFILE", help="compare the observations with this profile (a name or a file) and adjust nothing")
    q.add_argument("-o", "--out", default="fit", help="folder for profile.toml, again.toml and report.txt")
    sub.add_parser("effects", help="list all effects and their options")
    q = sub.add_parser("new", help="write an example scenario")
    q.add_argument("path", nargs="?", default="scenario.toml")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"pygnsssim: {e}", file=sys.stderr)
        return 1


def _value(text: str):
    """A number, true or false, or a text."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(text, text)


def _pairs(items) -> dict[str, str]:
    for item in items:
        if "=" not in item:
            raise ValueError(f"{item!r} has not the form NAME=VALUES")
    return dict(item.split("=", 1) for item in items)


def _experiment(args, scenario) -> int:
    if args.command == "study":
        from .experiments.study import run

        changes = {name: [_value(v) for v in text.split(",")] for name, text in _pairs(args.set).items()}
        result = run(scenario, args.measure, args.runs, changes, args.vary, args.without, args.workers)
        print(result.summary())
        if args.out:
            print(result.write(args.out))
        return 0
    from .experiments.dataset import write_dataset

    if args.without:
        raise ValueError("dataset: switch effects off in the scenario file, so that its description is complete")
    draw = {}
    for name, text in _pairs(args.draw).items():
        draw[name] = {"choices": [_value(v) for v in text.split("|")]} if "|" in text or ":" not in text else [_value(v) for v in text.split(":")]
    result = write_dataset(scenario, args.out, args.runs, draw, csv=args.csv, workers=args.workers)
    for part in result["parts"].values():
        print(f"{Path(args.out) / part['file']}: {part['rows']} rows, {part['slips']} slips, {len(part['repetitions'])} repetitions")
    print(Path(args.out) / "dataset.json")
    return 0


def _sky(args) -> int:
    from pathlib import Path as _Path

    from .analysis.sky import format_sky, sky
    from .engine import simulate

    if len(args.place) not in (2, 3):
        raise ValueError("sky: latitude, longitude and optionally the height are needed")
    result = simulate({
        "scenario": {"name": "sky", "start": args.date, "duration": args.duration, "interval": 300},
        "space": {"systems": args.systems, "nav": args.nav if args.nav == "auto" else str(_Path(args.nav).resolve())},
        "receiver": [{"name": "SKY", "position": [*args.place, 0.0][:3], "elevation_mask": args.mask}],
    }, without=("noise", "troposphere", "ionosphere", "group-delay", "shapiro"))
    s = sky(result.first.truth.links)
    print(format_sky(s))
    if args.session:
        a, b, pdop = s.best_time(args.session)
        print(f"best session of {args.session:g} minutes: {str(a)[:16]} to {str(b)[:16]}, mean PDOP {pdop:.2f}")
    return 0


def _fit(args) -> int:
    from pygnsslab.coords import geodetic_to_ecef

    from .receiver.fit import compare, fit

    xyz = None if args.position is None else geodetic_to_ecef(np.radians(args.position[0]), np.radians(args.position[1]), args.position[2])
    longest = None if args.hours is None else 3600.0 * args.hours
    if args.compare:
        print(compare(args.observations, args.compare, args.nav, xyz, longest))
        return 0
    found = fit(args.observations, args.nav, xyz, args.rounds, longest)
    print(found)
    for path in found.write(args.out, args.nav if args.nav == "auto" else str(Path(args.nav).resolve())):
        print(path)
    return 0


def _show(args, scenario) -> int:
    try:
        from .pictures import show
    except ImportError as e:
        raise ValueError(str(e)) from e
    from .engine import simulate

    whole = None
    if scenario.duration > 86400.0 + 1e-6:                                                       # a campaign: one of its days
        from .experiments.campaign import days

        parts, whole = days(scenario), (scenario.origin, scenario.duration)
        if not 1 <= args.day <= len(parts):
            raise ValueError(f"the scenario has the days 1 to {len(parts)}, not {args.day}")
        scenario = parts[args.day - 1]
        print(f"day {args.day} of {len(parts)}: {str(scenario.start)[:10]}")
    for path in show(simulate(scenario, tuple(args.without)), args.out, args.receiver, args.satellite, args.column, whole, args.format):
        print(path)
    return 0


def _run(args) -> int:
    if args.command == "effects":
        from .effects import describe

        print(describe())
        return 0
    if args.command == "new":
        path = Path(args.path)
        if path.exists():
            raise FileExistsError(f"{path} exists already")
        path.write_text(TEMPLATE, encoding="utf-8")
        print(path)
        return 0

    if args.command == "fit":
        return _fit(args)

    from .engine import simulate
    from .scenario.config import Scenario

    if args.command == "sky":
        return _sky(args)
    scenario = Scenario.read(args.scenario)
    if args.seed is not None:
        scenario.seed = args.seed
    if args.command == "iq":
        from .products.iq import RATES, FrontEnd, write_iq

        output = Path(args.output)
        for band in dict.fromkeys(args.band):
            front_end = FrontEnd(args.rate or RATES[band], args.intermediate, args.bandwidth, args.bits, args.real)
            path = output if len(args.band) == 1 else output.with_name(f"{output.stem}_{band}{output.suffix}")
            print(write_iq(path, scenario, front_end, args.receiver, band=band))
        return 0
    if args.command == "coverage":
        from .analysis.coverage import coverage
        from .world import World

        world, epochs = World(scenario), scenario.epochs
        chosen = epochs[np.unique(np.linspace(0, epochs.size - 1, min(args.epochs, epochs.size)).astype(int))]
        print(coverage(world.orbits, world.satellites, chosen, args.grid, args.mask).summary())
        return 0
    if args.command in ("study", "dataset"):
        return _experiment(args, scenario)
    if args.command == "run" and args.by_day:
        from .experiments.campaign import run

        if args.without:
            raise ValueError("run --by-day: switch effects off in the scenario file")
        for path in run(scenario, args.out, args.workers, version=args.rinex, every=args.every):
            print(path)
        return 0
    if args.command == "show":
        return _show(args, scenario)
    result = simulate(scenario, tuple(args.without))
    if args.command == "run":
        for path in result.write(args.out, args.truth, args.rinex):
            print(path)
    elif args.command == "budget":
        from .analysis.budget import budget, format_budget

        for data in result:
            print(format_budget(budget(data.truth, args.kind, args.column), f"{data.config.name}: {args.kind}, signal {args.column}"))
    else:
        from .analysis.closure import close_heading, close_ins, close_ppp, close_rtk, close_spp

        names = list(result.receivers)
        if args.engine == "rtk":
            if len(names) < 2:
                raise ValueError("a baseline needs two receivers")
            print(close_rtk(result, args.rover or names[1], args.base or names[0]))
        elif args.engine in ("heading", "ins"):
            riders = [n for n in names if result[n].config.platform]
            others = [n for n in names if n not in riders]
            if len(riders) < (2 if args.engine == "heading" else 1) or (args.engine == "ins" and not others):
                raise ValueError("'heading' needs two receivers on a platform, 'ins' one on a platform and a base station")
            if args.engine == "heading":
                print(close_heading(result, args.rover or riders[0], args.base or riders[1]))
            else:
                print(close_ins(result, args.rover or riders[0], args.base or others[0]))
        elif args.engine.startswith("ppp"):
            print(close_ppp(result, args.rover, ambiguity_resolution=args.engine == "ppp-ar"))
        else:
            print(close_spp(result, args.rover))
    return 0


if __name__ == "__main__":
    sys.exit(main())
