"""Closed loop: simulate, compute the position with pygnsslab, and compare with the truth.

A closed loop shows that simulation and processing follow the same conventions and that nothing is lost on the way.  It does
not show that the models are right, because both sides use the same formulas; ``docs/validation.md`` describes the
tests against independent programs and real data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic
from pygnsslab.models.troposphere import NiellModel

from ..engine import Simulation


@dataclass
class Closure:
    """Difference between solution and truth: east, north, up [m]."""

    engine: str
    receiver: str
    #: by epoch (E, 3)
    epochs: np.ndarray
    #: of the final position of a static solution
    final: np.ndarray | None = None
    #: share of epochs with fixed ambiguities
    fixed: float | None = None
    solution: object = None

    @property
    def rms(self) -> np.ndarray:
        return np.sqrt(np.nanmean(self.epochs**2, axis=0))

    @property
    def mean(self) -> np.ndarray:
        return np.nanmean(self.epochs, axis=0)

    def __str__(self) -> str:
        def mm(v):
            return " ".join(f"{1e3 * x:9.2f}" for x in v)

        out = [f"{self.engine} of {self.receiver}: difference to the truth, east / north / up [mm]",
               f"  mean  {mm(self.mean)}", f"  rms   {mm(self.rms)}"]
        if self.final is not None:
            out.append(f"  final {mm(self.final)}")
        if self.fixed is not None:
            out.append(f"  epochs with fixed ambiguities {100 * self.fixed:.0f} %")
        return "\n".join(out)


def _difference(xyz, truth_xyz) -> np.ndarray:
    out = np.empty_like(truth_xyz)
    for k, (a, b) in enumerate(zip(xyz, truth_xyz, strict=True)):
        lat, lon, _ = ecef_to_geodetic(b)
        out[k] = ecef_to_enu(a - b, float(lat), float(lon))
    return out


def _marker(data) -> np.ndarray:
    """True positions of the marker by epoch (the truth refers to the antenna)."""
    from ..engine import _offset

    delta = data.config.antenna_delta
    xyz = data.truth.links.receiver_xyz
    return xyz - _offset(xyz, np.array([delta[1], delta[2], delta[0]], dtype=float))


def _tide_free_marker(data) -> np.ndarray:
    """Positions of the marker without tides, as programs report them."""
    marker = data.config.marker()
    return np.tile(marker, (data.truth.links.epochs.size, 1)) if marker is not None else _marker(data)


def close_spp(simulation: Simulation, receiver: str | None = None, troposphere=None, **settings) -> Closure:
    """Single point positioning with the troposphere model ``troposphere`` (default: standard atmosphere, Niell).

    The point positioning of pygnsslab gives the position of the antenna: it does not reduce it to the marker with the
    antenna height of the RINEX header.  It is compared with the antenna therefore."""
    from pygnsslab.positioning.spp import SPPConfig, spp

    data = simulation[receiver] if receiver else simulation.first
    settings.setdefault("systems", simulation.scenario.space.systems)
    config = SPPConfig(troposphere=troposphere or NiellModel(), **settings)
    world = simulation.world
    nav = world.nav if simulation.scenario.space.nav else None
    s = spp(data.observations, world.orbits, nav=nav, config=config)
    return Closure("SPP", data.config.name, _difference(s.xyz, data.truth.links.receiver_xyz), solution=s)


def close_ppp(simulation: Simulation, receiver: str | None = None, troposphere=None, **settings) -> Closure:
    """Precise point positioning with the products of the simulation, i.e. with their errors.

    ``settings`` are those of :class:`pygnsslab.positioning.ppp.PPPConfig`, e.g. ``ambiguity_resolution=True`` or ``mode="kinematic"``.
    """
    from pygnsslab.positioning.ppp import PPPConfig, ppp

    data = simulation[receiver] if receiver else simulation.first
    world, products = simulation.world, simulation.products
    settings.setdefault("systems", simulation.scenario.space.systems)
    name = "PPP-AR" if settings.get("ambiguity_resolution") else "PPP"
    s = ppp(data.observations, products.orbits, antex=world.antex, bias=products.bias, erp=world.erp, attitude=world.attitude, gpt=troposphere,
            config=PPPConfig(**settings))
    truth = _tide_free_marker(data)
    static = settings.get("mode", "static") == "static"
    final = _difference(np.atleast_2d(s.final_xyz), truth[-1:])[0] if static and s.final_xyz is not None else None
    fixed = s.extra.get("fixed")
    return Closure(name, data.config.name, _difference(s.xyz, truth), final, float(np.mean(fixed)) if fixed is not None else None, s)


def close_rtk(simulation: Simulation, rover: str, base: str, **settings) -> Closure:
    """Baseline between two receivers with integer ambiguities."""
    from pygnsslab.positioning.relative import RelativeConfig, relative

    r, b = simulation[rover], simulation[base]
    settings.setdefault("systems", simulation.scenario.space.systems)
    s = relative(r.observations, b.observations, simulation.world.orbits, _marker(b)[0], config=RelativeConfig(**settings))
    truth = _marker(r)
    final = _difference(np.atleast_2d(s.final_xyz), truth[-1:])[0] if getattr(s, "final_xyz", None) is not None else None
    fixed = s.extra.get("fixed") if hasattr(s, "extra") else None
    return Closure("RTK", rover, _difference(s.xyz, truth), final, float(np.mean(fixed)) if fixed is not None else None, s)
