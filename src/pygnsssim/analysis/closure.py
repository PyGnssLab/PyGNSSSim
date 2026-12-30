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
from ..motion.imu import Imu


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


def _systems(simulation: Simulation) -> str:
    """Letters of all constellations of a scenario."""
    return simulation.scenario.space.systems + "".join(c.system for c in simulation.scenario.constellations)


def _difference(xyz, truth_xyz) -> np.ndarray:
    out = np.empty_like(truth_xyz)
    for k, (a, b) in enumerate(zip(xyz, truth_xyz, strict=True)):
        lat, lon, _ = ecef_to_geodetic(b)
        out[k] = ecef_to_enu(a - b, float(lat), float(lon))
    return out


def _at(solution, data, truth: np.ndarray) -> np.ndarray:
    """The rows of ``truth`` (one per epoch of the receiver) at the epochs of a solution, which may have fewer."""
    epochs = data.truth.links.epochs
    return truth[np.minimum(np.searchsorted(epochs, solution.epochs), epochs.size - 1)]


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
    settings.setdefault("systems", _systems(simulation))
    if data.config.orbit is not None:                                                             # above the atmosphere
        troposphere = "none"
    config = SPPConfig(troposphere=troposphere or NiellModel(), **settings)
    world = simulation.world
    space = simulation.scenario.space
    nav = world.nav if space.nav and space.systems else None                                       # own satellites have no navigation file
    s = spp(data.observations, world.orbits, nav=nav, config=config)
    return Closure("SPP", data.config.name, _difference(s.xyz, _at(s, data, data.truth.links.receiver_xyz)), solution=s)


def close_ppp(simulation: Simulation, receiver: str | None = None, troposphere=None, **settings) -> Closure:
    """Precise point positioning with the products of the simulation, i.e. with their errors.

    ``settings`` are those of :class:`pygnsslab.positioning.ppp.PPPConfig`, e.g. ``ambiguity_resolution=True`` or ``mode="kinematic"``.
    """
    from pygnsslab.positioning.ppp import PPPConfig, ppp

    data = simulation[receiver] if receiver else simulation.first
    world, products = simulation.world, simulation.products
    settings.setdefault("systems", _systems(simulation))
    name = "PPP-AR" if settings.get("ambiguity_resolution") else "PPP"
    s = ppp(data.observations, products.orbits, antex=world.antex, bias=products.bias, erp=world.erp, attitude=world.attitude,
            troposphere=troposphere, config=PPPConfig(**settings))
    truth = _at(s, data, _tide_free_marker(data))
    static = settings.get("mode", "static") == "static"
    final = _difference(np.atleast_2d(s.final_xyz), truth[-1:])[0] if static and s.final_xyz is not None else None
    fixed = s.extra.get("fixed")
    return Closure(name, data.config.name, _difference(s.xyz, truth), final, float(np.mean(fixed)) if fixed is not None else None, s)


def close_rtk(simulation: Simulation, rover: str, base: str, **settings) -> Closure:
    """Baseline between two receivers with integer ambiguities.  The program reduces the tides, so receivers at rest are compared with their markers."""
    from pygnsslab.positioning.relative import RelativeConfig, relative

    r, b = simulation[rover], simulation[base]
    settings.setdefault("systems", _systems(simulation))
    s = relative(r.observations, b.observations, simulation.world.orbits, _tide_free_marker(b)[0], config=RelativeConfig(**settings))
    truth = _at(s, r, _tide_free_marker(r))
    final = _difference(np.atleast_2d(s.final_xyz), truth[-1:])[0] if getattr(s, "final_xyz", None) is not None else None
    fixed = s.extra.get("fixed") if hasattr(s, "extra") else None
    return Closure("RTK", rover, _difference(s.xyz, truth), final, float(np.mean(fixed)) if fixed is not None else None, s)


@dataclass
class MotionClosure:
    """Difference of a solution of a moving platform to the truth."""

    engine: str
    #: position: east, north, up [m] by epoch (E, 3), and roll, pitch, heading [deg] (E, 3); NaN where the engine gives none
    position: np.ndarray
    attitude: np.ndarray
    solution: object = None

    def rms(self, first: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """RMS of position [m] and attitude [deg] from epoch number ``first`` on."""
        def of(x):
            with np.errstate(invalid="ignore"):
                n = np.isfinite(x[first:]).sum(axis=0)
                return np.where(n > 0, np.sqrt(np.nansum(x[first:] ** 2, axis=0) / np.maximum(n, 1)), np.nan)
        return of(self.position), of(self.attitude)

    def __str__(self) -> str:
        first = len(self.position) // 5
        position, attitude = self.rms(first)
        lines = [f"{self.engine}: RMS of the differences to the truth after the first fifth of the epochs"]
        if np.isfinite(position).any():
            lines.append("  east / north / up [mm]       " + " ".join(f"{1e3 * v:9.2f}" for v in position))
        lines.append("  roll / pitch / heading [deg] " + " ".join(f"{v:9.4f}" if np.isfinite(v) else f"{'-':>9}" for v in attitude))
        return "\n".join(lines)


def _angles(difference) -> np.ndarray:
    return (np.asarray(difference, dtype=float) + 180.0) % 360.0 - 180.0


def close_heading(simulation: Simulation, front: str, rear: str, **settings) -> MotionClosure:
    """Heading and pitch from two antennas on one platform, without any base station.  The vector between them must point forward."""
    from pygnsslab.positioning.relative import RelativeConfig, relative

    f, r = simulation[front], simulation[rear]
    if f.config.platform is None or f.config.platform != r.config.platform:
        raise ValueError("two receivers on the same platform are needed")
    body = simulation.platforms[f.config.platform]
    vector = np.asarray(f.config.lever_arm, dtype=float) - np.asarray(r.config.lever_arm, dtype=float)
    if vector[0] <= 0 or np.hypot(vector[1], vector[2]) > 1e-3:
        raise ValueError(f"{front!r} must lie exactly in front of {rear!r}")
    settings = {"systems": simulation.scenario.space.systems, "mode": "kinematic", "moving_base": True, "baseline_length": float(vector[0]), **settings}
    s = relative(f.observations, r.observations, simulation.world.orbits, None, config=RelativeConfig(**settings))
    k = np.searchsorted(body.epochs, s.epochs)
    attitude = np.full((s.epochs.size, 3), np.nan)
    attitude[:, 1] = _angles(s.extra["pitch"] - body.attitude[k, 1])
    attitude[:, 2] = _angles(s.extra["heading"] - body.attitude[k, 2])
    return MotionClosure("two antennas", np.full((s.epochs.size, 3), np.nan), attitude, s)


def close_ins(simulation: Simulation, rover: str, base: str, **settings) -> MotionClosure:
    """Kinematic baseline from a base station, combined with the IMU of the platform (loose coupling)."""
    from pygnsslab.inertial.coupled import InsConfig, gnss_ins

    data = simulation[rover]
    body = simulation.platforms.get(data.config.platform)
    if body is None or body.imu is None:
        raise ValueError(f"receiver {rover!r} is not on a platform with an IMU")
    gnss = close_rtk(simulation, rover, base, mode="kinematic").solution
    unit = Imu(**(next(p for p in simulation.scenario.platforms if p.name == data.config.platform).imu))
    settings.setdefault("noise", unit.grade if unit.grade != "perfect" else "navigation")
    lever = np.asarray(data.config.lever_arm, dtype=float) - np.asarray(unit.lever_arm, dtype=float)
    s = gnss_ins(body.imu, gnss, InsConfig(lever_arm=tuple(float(v) for v in lever), **settings))
    links = data.truth.links
    k = np.searchsorted(links.epochs, s.epochs)
    attitude = _angles(np.column_stack([s.extra[n] for n in ("roll", "pitch", "heading")]) - body.attitude[k])
    return MotionClosure("GNSS/INS", _difference(s.xyz, links.receiver_xyz[k]), attitude, s)


def close_network(simulation: Simulation, rover: str, master: str, auxiliaries: list[str], method: str = "vrs") -> Closure:
    """Kinematic positions of a rover from a virtual reference station that a network of base stations computes for it."""
    from pygnsslab.positioning.network import NetworkConfig, network_corrections, rover_config, virtual_station
    from pygnsslab.positioning.relative import relative

    data, systems, orbits = simulation[rover], simulation.scenario.space.systems, simulation.world.orbits
    coordinates = {n[:4].upper(): _tide_free_marker(simulation[n])[0] for n in (master, *auxiliaries)}
    m = simulation[master].observations
    net = network_corrections(m, {n: simulation[n].observations for n in auxiliaries}, coordinates, orbits, config=NetworkConfig(systems=systems))
    # a point some metres from the rover, as a rover would report its position from code observations
    place = np.round(data.truth.links.receiver_xyz[0], -1)
    base = virtual_station(m, net, place, orbits, method=method)
    s = relative(data.observations, base, orbits, place, config=rover_config(systems))
    fixed = s.extra.get("fixed")
    return Closure("network RTK", rover, _difference(s.xyz, _at(s, data, _tide_free_marker(data))), None, float(np.mean(fixed)) if fixed is not None else None, s)
