"""The command ``pygnsssim``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    q = scenario("budget", "table with the size of every effect")
    q.add_argument("--kind", choices=("code", "phase"), default="code")
    q.add_argument("--column", type=int, default=0, help="number of the signal in the list of the receiver")
    q = scenario("close", "simulate, compute the position with pygnsslab, compare with the truth")
    q.add_argument("--engine", choices=("spp", "rtk"), default="spp")
    q.add_argument("--rover", help="receiver to compute (default: the first; rtk: the second)")
    q.add_argument("--base", help="base station of a baseline (default: the first)")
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

    from .engine import simulate
    from .scenario.config import Scenario

    scenario = Scenario.read(args.scenario)
    if args.seed is not None:
        scenario.seed = args.seed
    result = simulate(scenario, tuple(args.without))
    if args.command == "run":
        for path in result.write(args.out, args.truth, args.rinex):
            print(path)
    elif args.command == "budget":
        from .analysis.budget import budget, format_budget

        for data in result:
            print(format_budget(budget(data.truth, args.kind, args.column), f"{data.config.name}: {args.kind}, signal {args.column}"))
    else:
        from .analysis.closure import close_rtk, close_spp

        names = list(result.receivers)
        if args.engine == "rtk":
            if len(names) < 2:
                raise ValueError("a baseline needs two receivers")
            print(close_rtk(result, args.rover or names[1], args.base or names[0]))
        else:
            print(close_spp(result, args.rover))
    return 0


if __name__ == "__main__":
    sys.exit(main())
