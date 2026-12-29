"""Kinds of receivers: ready-made settings of clock, tracking, signal strength and multipath for the level "realistic".

``geodetic`` A station of a permanent network.  Every number was adjusted to real stations: ``validation/zero_baseline.py`` (noise),
    ``validation/receiver_statistics.py`` (multipath of the code), ``validation/signal_strength.py`` (signal strength).

``geodetic-smoothed``
    The same with a code that is smoothed with the carrier inside the receiver, as the Leica and Trimble receivers among the stations seem to do: a narrower loop
    for the code.

``low-cost`` A receiver module of the consumer class with a small patch antenna.  The numbers are choices between those of a geodetic receiver and a
    telephone; adjust them if you have data of your own receiver.

``smartphone``
    A telephone under the open sky.  The numbers are medians of four real ones: ``validation/smartphones.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Profile:
    """Settings of a kind of receiver."""

    clock: dict = field(default_factory=dict)
    #: effect -> options; None switches a default effect off
    effects: dict = field(default_factory=dict)


PROFILES = {
    "geodetic": Profile(
        clock={"oscillator": "tcxo", "steering": "continuous"},
        effects={"signal-strength": {"model": "geodetic", "satellite_sigma": 1.0}, "tracking-noise": {},
                 "multipath-random": {"code": 0.20, "code_floor": 0.03}},
    ),
    "geodetic-smoothed": Profile(
        clock={"oscillator": "tcxo", "steering": "continuous"},
        effects={"signal-strength": {"model": "geodetic", "satellite_sigma": 1.0}, "tracking-noise": {"dll": 0.02},
                 "multipath-random": {"code": 0.38, "code_floor": 0.08}},
    ),
    "low-cost": Profile(
        clock={"oscillator": "tcxo-low", "steering": "millisecond"},
        effects={"signal-strength": {"model": "geodetic", "offset": -5.0, "satellite_sigma": 2.0},
                 "tracking-noise": {"pll": 18.0, "dll": 1.0, "spacing": 2.5e-7, "bandwidth": 1e7, "threshold": 22.0},
                 "multipath-random": {"code": 3.0, "code_floor": 0.5, "phase": 0.02, "phase_floor": 0.002, "decay": 30.0}},
    ),
    "smartphone": Profile(
        clock={"oscillator": "tcxo-low"},
        effects={"signal-strength": {"model": "phone", "satellite_sigma": 3.5, "fluctuation": 2.2}, "phone-tracking": {}, "tracking-noise": None,
                 "multipath-random": None, "receiver-antenna": None},
    ),
}


def profile(name: str) -> Profile:
    """The profile with this name."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r} of a receiver; available: {', '.join(PROFILES)}")
    return PROFILES[name]
