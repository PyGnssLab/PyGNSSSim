"""Kinds of receivers: ready-made settings of clock, tracking, signal strength and multipath for the level "realistic".

``geodetic`` A station of a permanent network.  Every number was adjusted to real stations: ``validation/zero_baseline.py`` (noise),
    ``validation/receiver_statistics.py`` (multipath of the code), ``validation/signal_strength.py`` (signal strength).

``geodetic-smoothed``
    The same with a code that is smoothed with the carrier inside the receiver, as the Leica and Trimble receivers among the stations seem to do: a narrower loop
    for the code.

``low-cost`` A receiver module of the consumer class with a small patch antenna.  The numbers, in the file ``low_cost.toml``, are medians of four receivers
    u-blox ZED-F9P for two bands: ``validation/receiver_fit.py``.  Signals of other bands have those of a geodetic receiver, 5 dB weaker.

``smartphone``
    A telephone under the open sky.  The numbers are medians of four real ones: ``validation/smartphones.py``.

A profile can also come from a file (``profile = "my_receiver.toml"``), as ``pygnsssim fit`` writes it for a real receiver::

    [clock]
    steering = "millisecond"

    [signals]
    G = ["1C", "2L"]

    [effects.tracking-noise]
    threshold = 25.0
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Profile:
    """Settings of a kind of receiver."""

    clock: dict = field(default_factory=dict)
    #: effect -> options; None switches a default effect off
    effects: dict = field(default_factory=dict)
    #: signals of the constellations, for scenarios that do not name them
    signals: dict = field(default_factory=dict)

    def write(self, path, comments: list | None = None) -> Path:
        """Save as a file that a scenario can name."""
        effects = {k: {"enabled": False} if v is None else v for k, v in self.effects.items()}
        return write_toml(path, {"clock": self.clock, "signals": self.signals, "effects": effects}, comments)

    @classmethod
    def read(cls, path) -> Profile:
        """A profile from a file."""
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        wrong = set(data) - {"clock", "signals", "effects"}
        if wrong:
            raise ValueError(f"{path}: unknown section [{wrong.pop()}]; a profile has clock, signals and effects")
        effects = {}
        for name, options in data.get("effects", {}).items():
            options = dict(options)
            effects[name] = options if options.pop("enabled", True) else None
        return cls(data.get("clock", {}), effects, data.get("signals", {}))


PROFILES = {
    "geodetic": Profile(
        clock={"oscillator": "tcxo", "steering": "continuous"},
        effects={"signal-strength": {"model": "geodetic", "satellite_sigma": 1.0, "noise": 0.07, "resolution": 0.0625}, "tracking-noise": {},
                 "multipath-random": {"code": 0.20, "code_floor": 0.03}},
    ),
    "geodetic-smoothed": Profile(
        clock={"oscillator": "tcxo", "steering": "continuous"},
        effects={"signal-strength": {"model": "geodetic", "satellite_sigma": 1.0, "noise": 0.07, "resolution": 0.0625}, "tracking-noise": {"dll": 0.02},
                 "multipath-random": {"code": 0.38, "code_floor": 0.08}},
    ),
    "smartphone": Profile(
        clock={"oscillator": "tcxo-low"},
        effects={"signal-strength": {"model": "phone", "satellite_sigma": 3.5, "fluctuation": 2.2}, "phone-tracking": {}, "tracking-noise": None,
                 "multipath-random": None, "receiver-antenna": None},
    ),
}


#: profiles in files of the package
FILES = {"low-cost": "low_cost.toml"}


def profile(name) -> Profile:
    """The profile with this name, or from this file (``.toml``)."""
    if isinstance(name, Profile):
        return name
    if isinstance(name, dict):
        return Profile(**name)
    if str(name).endswith(".toml"):
        return Profile.read(name)
    if name in FILES:
        return Profile.read(Path(__file__).with_name(FILES[name]))
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r} of a receiver; available: {', '.join([*PROFILES, *FILES])}, or a file (.toml)")
    return PROFILES[name]


def write_toml(path, data: dict, comments: list | None = None) -> Path:
    """Write nested dictionaries as TOML; lists of dictionaries become arrays of tables."""
    lines = [f"# {c}" for c in comments or []]

    def value(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{ " + ", ".join(f"{key(k)} = {value(x)}" for k, x in v.items()) + " }"
        return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'

    def key(k) -> str:
        return k if k.replace("-", "").replace("_", "").isalnum() else value(k)

    def table(name: str, d: dict, inner: bool = False) -> None:
        plain = {k: v for k, v in d.items() if not isinstance(v, dict) and not (isinstance(v, list) and v and isinstance(v[0], dict))}
        if name and (plain or not d):
            lines.extend(["", f"[[{name}]]" if inner else f"[{name}]"])
        lines.extend(f"{key(k)} = {value(v)}" for k, v in plain.items())
        for k, v in d.items():
            below = f"{name}.{key(k)}" if name else key(k)
            if isinstance(v, dict):
                table(below, v)
            elif k not in plain:
                for x in v:
                    table(below, x, True)

    table("", data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).lstrip("\n") + "\n", encoding="utf-8")
    return path
