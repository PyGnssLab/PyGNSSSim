"""Real-time data of a simulation: base stations and corrections as a stream of RTCM messages.

The messages come at certain times, late by the latency of the connection, and not at all while it is interrupted.  A rover program can be fed with them
through a file, a serial line or a network connection.

The corrections refer to the broadcast ephemerides (IGS SSR): differences of orbit and clock between the broadcast message and the products of the
simulation, i.e. with the errors of the product line, at the phase centre of the reference frequency, and the biases of the satellites with the sign with
which they are added to the observations.

References
----------
* IGS SSR (2020): definition of the corrections

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C
from pygnsslab.gnss import frequency
from pygnsslab.orbits.broadcast import BroadcastEphemeris

from . import rtcm

#: antenna file name of the reference frequency of a constellation (IGS SSR, table 2)
_REFERENCE = {"G": "G01", "R": "R01", "E": "E01", "C": "C02", "J": "J01"}


class Corrections:
    """Corrections of a simulation to its broadcast ephemerides.

    ``interval`` [s] between the messages for orbits and clocks; ``bias_interval`` for the biases.
    """

    def __init__(self, simulation, interval: float = 5.0, bias_interval: float = 30.0):
        self.world, self.products = simulation.world, simulation.products
        self.interval, self.bias_interval = float(interval), float(bias_interval)
        self.broadcast = BroadcastEphemeris(self.world.nav)
        self._com = getattr(self.world.orbits, "reference_point", "COM") == "COM"
        self.satellites = [s for s in self.world.satellites if s[0] in rtcm._SSR_BASE and self.broadcast.has(s)]

    def issue(self, sat: str, t) -> int | None:
        """Number of the ephemeris that is corrected, as the format defines it; None if there is none."""
        row = self.broadcast._select(sat, t)
        if row is None:
            return None
        table = self.world.nav[sat[0]]
        if sat[0] == "R":
            moscow = gtime.gpst_to_utc(table["toe_time"][row]) + np.timedelta64(3, "h")
            return round(float(gtime.seconds_of_day(moscow)) / 900.0)
        if sat[0] == "C":
            return int(table["toe"][row] / 720.0) % 240
        return int(table["iode"][row]) & 255

    def _offset(self, antenna, sat: str) -> np.ndarray:
        """Phase centre in the axes of the satellite [m] that the corrections refer to."""
        return antenna.pco(_REFERENCE[sat[0]])

    def _states(self, satellites, t, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Broadcast position, velocity, clock, and position and clock of the products, at t + dt."""
        p0, c0, v0 = self.broadcast.state(satellites, t, dt, velocity=True)
        p1, c1 = self.products.orbits.state(satellites, t, dt)[:2]
        if self._com:
            from ..space.attitude import nominal_axes

            when = t + np.timedelta64(round(dt * 1e9), "ns")
            ex, ey, ez = self.products._axes(when) if self.world.attitude is not None else nominal_axes(
                self.world, satellites, p1, v0, np.tile(self._sun(when), (len(satellites), 1)), np.full(len(satellites), when))
            if self.world.attitude is not None:
                index = [self.world.satellites.index(s) for s in satellites]
                ex, ey, ez = ex[index], ey[index], ez[index]
            for i, sat in enumerate(satellites):
                antenna = self.world.antex.satellite(sat, t)
                if antenna is not None:
                    x, y, z = self._offset(antenna, sat)
                    p1[i] = p1[i] + ex[i] * x + ey[i] * y + ez[i] * z
        return p0, v0, c0, p1, c1

    @staticmethod
    def _sun(t) -> np.ndarray:
        from pygnsslab.orbits.sunmoon import sun_moon_ecef

        return sun_moon_ecef(t)[0]

    def differences(self, satellites, t, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Broadcast orbit minus product (radial, along-track, cross-track), and clock of the product minus broadcast clock [m], at t + dt."""
        p0, v0, c0, p1, c1 = self._states(satellites, t, dt)
        along = v0 / np.linalg.norm(v0, axis=1)[:, None]
        cross = np.cross(p0, v0)
        cross /= np.linalg.norm(cross, axis=1)[:, None]
        radial = np.cross(along, cross)
        return np.stack([np.sum((p0 - p1) * a, axis=1) for a in (radial, along, cross)], axis=1), C * (c1 - c0)

    def orbit_clock(self, t) -> list[bytes]:
        """Messages with the corrections of orbits and clocks that are valid from ``t`` on."""
        names, issues = [], []
        for s in self.satellites:
            k = self.issue(s, t)
            if k is not None:
                names.append(s)
                issues.append(k)
        if not names:
            return []
        middle, h = 0.5 * self.interval, 0.5
        rows: dict[str, list] = {}
        parts = [self.differences(names, t, dt) for dt in (middle - h, middle, middle + h)]
        orbit, clock = parts[1]
        speed, drift = (parts[2][0] - parts[0][0]) / (2.0 * h), (parts[2][1] - parts[0][1]) / (2.0 * h)
        for i, s in enumerate(names):
            ok = np.isfinite(orbit[i]).all() and np.isfinite(clock[i]) and np.isfinite(speed[i]).all() and np.isfinite(drift[i])
            if ok and np.abs(orbit[i]).max() < 200.0 and abs(clock[i]) < 200.0:
                rows.setdefault(s[0], []).append((s, issues[i], orbit[i], np.clip(speed[i], -1.0, 1.0), clock[i], float(np.clip(drift[i], -1.0, 1.0))))
        out = [(letter, r[i: i + 30]) for letter, r in rows.items() for i in range(0, len(r), 30)]
        return [rtcm.orbit_clock_message(a, t, self.interval, r, more=j < len(out) - 1) for j, (a, r) in enumerate(out)]

    def biases(self, t) -> list[bytes]:
        """Messages with the code and phase biases; none if the truth has no biases."""
        data = self.products.bias
        if data is None:
            return []
        out = []
        for phase, find, first in ((False, data.find_code_osb, "C"), (True, data.find_phase_osb, "L")):
            for letter in dict.fromkeys(s[0] for s in self.satellites):
                rows = []
                for s in (s for s in self.satellites if s[0] == letter):
                    values = {}
                    for name in rtcm.SSR_SIGNALS[letter]:
                        value, _ = find(s, first + name, t, "strict")
                        if value is None:
                            continue
                        limit = 50.0 if phase else 80.0
                        if phase:                                                                      # whole cycles are left out: they are ambiguities
                            wavelength = C / frequency(letter, name[0], self.world.channels.get(s))
                            value -= wavelength * np.round(value / wavelength)
                        if abs(value) < limit:
                            values[name] = -value
                    if values:
                        rows.append((s, values, self._yaw(s, t) if phase else 0.0))
                if rows:
                    out.append(rtcm.bias_message(letter, t, self.bias_interval, rows, phase))
        return out

    def _yaw(self, sat: str, t) -> float:
        """Angle of the x axis of the body from the direction of motion [rad]."""
        axes = self.products._axes(t)
        i = self.world.satellites.index(sat)
        _, _, velocity = self.world.orbits.state([sat], t, velocity=True)
        ex, ey = axes[0][i], axes[1][i]
        return float(np.arctan2(-(velocity[0] @ ey), velocity[0] @ ex)) % (2.0 * np.pi)

    def at(self, t) -> list[bytes]:
        """All messages that begin at ``t``."""
        seconds = float(gtime.seconds_of_day(t))
        out = self.orbit_clock(t) if abs(seconds / self.interval - round(seconds / self.interval)) < 1e-6 else []
        return out + (self.biases(t) if abs(seconds / self.bias_interval - round(seconds / self.bias_interval)) < 1e-6 else [])


def messages(simulation, receiver: str | None = None, number: int = 1, level: int = 7, station_interval: float = 30.0, ephemerides: bool = True,
             corrections: Corrections | None = None, latency: float = 0.0, outages: list | None = None) -> Iterator[tuple[float, bytes]]:
    """The stream of a base station, or of corrections alone (``receiver=None``).

    Yields the time of arrival [s after the start of the scenario] and the message.  ``latency`` [s]; ``outages``: rows [start, end] [s] in which
    nothing arrives.
    """
    epochs = simulation.scenario.epochs
    seconds = (epochs - epochs[0]).astype(np.int64) / 1e9
    data = simulation[receiver] if receiver else None
    maker = rtcm.ObservationMessages(data.observations, number, level) if data else None
    index = {t: k for k, t in enumerate(data.observations.epochs)} if data else {}
    station = b""
    if data:
        # the point to which the observations refer: marker plus eccentricity of the antenna
        header = data.observations.header
        station = b"".join(rtcm.station_messages(number, _reference(data), float(header.antenna_delta[0]), header.antenna_type, header.receiver_type,
                                                 "".join(data.observations.systems)))
        if "R" in data.observations.systems:
            station += rtcm.glonass_bias_message(number)
    sent: set = set()
    broken = [(float(a), float(b)) for a, b in outages or []]
    for k, t in enumerate(epochs):
        out = []
        if station and (k == 0 or seconds[k] % station_interval < 1e-6):
            out.append(station)
        if ephemerides:
            out += _new_ephemerides(simulation.world, t, sent)
        if maker and t in index:
            out += maker.epoch(index[t])
        if corrections:
            out += corrections.at(t)
        arrival = float(seconds[k]) + latency
        if any(a <= arrival <= b for a, b in broken):
            continue
        for m in out:
            yield arrival, m


def _reference(data) -> np.ndarray:
    from pygnsslab.coords import ecef_to_geodetic, enu_to_ecef

    marker = data.config.marker()
    if marker is None:
        raise ValueError(f"receiver {data.config.name!r} moves; only a receiver at rest can be a base station")
    lat, lon, _ = ecef_to_geodetic(marker)
    up, east, north = (float(v) for v in data.config.antenna_delta)
    return marker + enu_to_ecef(np.array([east, north, up]), float(lat), float(lon))


def _new_ephemerides(world, t, sent: set) -> list[bytes]:
    """Broadcast ephemerides that are in use at ``t`` and were not sent before."""
    broadcast = world.__dict__.setdefault("_stream_broadcast", None) or BroadcastEphemeris(world.nav, healthy_only=False)
    world.__dict__["_stream_broadcast"] = broadcast
    out = []
    for sat in world.satellites:
        row = broadcast._select(sat, t) if broadcast.has(sat) else None
        if row is None or (sat, row) in sent:
            continue
        sent.add((sat, row))
        m = rtcm.ephemeris_message(sat[0], world.nav[sat[0]].record(row))
        if m:
            out.append(m)
    return out


def write_rtcm(path, simulation, receiver: str | None = None, **options) -> Path:
    """The stream as a file, see :func:`messages`."""
    path = Path(path)
    with open(path, "wb") as fh:
        for _, m in messages(simulation, receiver, **options):
            fh.write(m)
    return path
