"""The interface of an effect, and the list of all effects.

An effect is anything that changes what the receiver measures: the troposphere, a clock, an antenna, an interfering
transmitter.  Each one returns its own :class:`Contribution`; the engine adds them up and keeps them apart in the truth
data.  A new effect needs no change of the engine::

    import numpy as np
    from pygnsssim.effects import Contribution, Effect, register

    @register("my-delay")
    class MyDelay(Effect):
        \"\"\"A delay that depends on the elevation only.\"\"\"

        stage = "propagation"

        def __init__(self, zenith=0.02):
            self.zenith = zenith

        def __call__(self, links, random):
            delay = self.zenith / np.sin(links.elevation)
            return Contribution(code=delay, phase=delay)

and it is used by its name in a scenario, ``[effects.my-delay]``.

Stages
------
The effects run in the order of :data:`STAGES`.  The stage ``site`` moves the receiver before the geometry is computed.
The later stages may use what the former ones have done to the signal strength (``links.cn0``).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Callable

import numpy as np

#: order of evaluation
STAGES = ("site", "space", "propagation", "environment", "antenna", "receiver")


@dataclass
class Contribution:
    """What one effect does to the observations.

    Arrays have one row per link (epoch and satellite) and either one column for all signals or one per signal, i.e. the
    shape ``(n,)``, ``(n, 1)`` or ``(n, m)``.  ``None`` stands for no influence.
    """

    #: metres added to the pseudorange
    code: np.ndarray | None = None
    #: metres added to the carrier phase
    phase: np.ndarray | None = None
    #: metres per second added to the rate of the phase; only for effects that are not ``deterministic``
    rate: np.ndarray | None = None
    #: dB added to the carrier-to-noise density
    cn0: np.ndarray | None = None
    #: the signal is not received
    lost: np.ndarray | None = None
    #: whole or half cycles by which the ambiguity changes at this epoch
    slip: np.ndarray | None = None
    #: slips that the receiver reports with the loss-of-lock indicator; default: all
    flag: np.ndarray | None = None
    #: signals whose phase is not measured, while the code is
    phase_lost: np.ndarray | None = None


class Effect:
    """Base class of the effects."""

    #: name in the scenario and in the truth data; set by :func:`register`
    name = ""
    stage = "propagation"
    #: the same input always gives the same result.  The engine then evaluates the effect a moment before and after
    #: every epoch as well, and the Doppler observation follows from the difference
    deterministic = True

    def prepare(self, world, receiver) -> None:
        """Called once before the simulation of a receiver."""

    def displacement(self, epochs: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Movement of the receiver (n, 3), Earth-fixed [m]; for the stage ``site``."""
        raise NotImplementedError(f"{self.name}: an effect of the stage 'site' needs the method displacement")

    def __call__(self, links, random) -> Contribution:
        raise NotImplementedError


_REGISTRY: dict[str, type[Effect]] = {}


def register(name: str, *, replace: bool = False) -> Callable[[type[Effect]], type[Effect]]:
    """Class decorator that adds an effect to the list under ``name``."""
    key = name.strip().lower()

    def add(cls: type[Effect]) -> type[Effect]:
        if key in _REGISTRY and not replace:
            raise ValueError(f"an effect {name!r} exists already (replace=True takes its place)")
        if cls.stage not in STAGES:
            raise ValueError(f"{name}: unknown stage {cls.stage!r}; one of {', '.join(STAGES)}")
        cls.name = key
        _REGISTRY[key] = cls
        return cls

    return add


def names() -> list[str]:
    """Names of all registered effects in the order of evaluation."""
    _load_builtin()
    return sorted(_REGISTRY, key=lambda n: (STAGES.index(_REGISTRY[n].stage), n))


def get(name: str) -> type[Effect]:
    """The class registered under ``name``."""
    _load_builtin()
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise ValueError(f"unknown effect {name!r}; available: {', '.join(names())}")
    return _REGISTRY[key]


def create(name: str, options: dict | None = None) -> Effect:
    """An effect with the options of a scenario; unknown options are an error."""
    cls = get(name)
    options = dict(options or {})
    known = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
    wrong = [o for o in options if o not in known]
    if wrong:
        raise ValueError(f"effect {name!r} has no option {wrong[0]!r}; available: {', '.join(known) or 'none'}")
    return cls(**options)


def describe() -> str:
    """Text with all effects, their stage and options."""
    lines = []
    for n in names():
        cls = _REGISTRY[n]
        text = (inspect.getdoc(cls) or "").split("\n")[0]
        lines.append(f"{n:22s} {cls.stage:12s} {text}")
        for p in inspect.signature(cls.__init__).parameters.values():
            if p.name != "self" and p.default is not inspect.Parameter.empty:
                lines.append(f"{'':22s}   {p.name} = {p.default!r}")
    return "\n".join(lines)


def _load_builtin() -> None:
    from . import builtin  # noqa: F401  (registers the effects)
