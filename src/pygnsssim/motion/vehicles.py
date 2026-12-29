"""Motion of vehicles that follow a route: cars, ships, aircraft, multicopters, pedestrians.

Speed
    Between two points of the route the vehicle accelerates to its speed, and brakes in time for the next corner or stop.  In a corner with the change
    of direction ``g`` the velocity changes by ``2 v sin(g / 2)`` within the time ``turn``; the speed there is constant, and so low that the sideways
    acceleration stays below its limit.

Smoothness
    The motion along the straight lines is averaged over the time ``turn`` and again over the time ``jerk``.  The first turns corners into curves, the
    second makes the acceleration continuous; both are moving averages, so no limit is exceeded by them.  The curve passes the corners at a small
    distance, as vehicles do.

Attitude
    The heading follows the velocity.  A car leans outwards in curves and lifts its nose when it accelerates; an aircraft banks so that no sideways force is
    left, ``tan(roll) = a / g`` (coordinated turn); a multicopter points its thrust against gravity plus acceleration.

Ship in waves
    Heave, roll and pitch are sums of many harmonic waves with random phases, whose amplitudes follow the spectrum of the sea with the significant
    wave height H and the peak frequency p, ``S(f) = 5/16 H^2 p^4 f^-5 exp(-5/4 (p / f)^4)``, the form of Pierson and Moskowitz.  Its variance is
    H^2 / 16.  Waves shorter than half of the period of the largest ones are left out, because a hull does not follow them.  Roll and pitch have the
    same form with their own size and period; the response of a certain ship is not modelled.

Pedestrian
    The body moves up and down once per step and sideways once per two steps (Zijlstra and Hof).

References
----------
* Pierson and Moskowitz (1964): spectrum of the sea
* Zijlstra and Hof (1997): movement of the body during walking
* Groves (2013): attitude, frames

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
from pygnsslab.constants import WGS84_A, WGS84_E2

from .trajectory import CubicSpline, Waypoints

GRAVITY = 9.80665


@dataclass(frozen=True)
class Vehicle:
    """What a kind of vehicle can do.  Speeds [m/s], accelerations [m/s^2], times [s]."""

    speed: float
    acceleration: float
    braking: float
    #: largest sideways acceleration
    sideways: float
    #: time of a turn, and time in which the acceleration changes
    turn: float = 3.0
    jerk: float = 1.0
    #: how the attitude follows the motion: "car", "aircraft", "multicopter", "level"
    lean: str = "level"
    #: car: roll and pitch per sideways and forward acceleration [deg per g]
    roll_gradient: float = 0.0
    pitch_gradient: float = 0.0
    #: ship: significant wave height [m] and period [s]; significant roll and pitch [deg] and their periods [s]
    waves: float = 0.0
    wave_period: float = 8.0
    roll: float = 0.0
    roll_period: float = 10.0
    pitch: float = 0.0
    pitch_period: float = 7.0
    #: pedestrian: steps per second, amplitudes up and sideways [m]
    steps: float = 0.0
    bounce: float = 0.0
    sway: float = 0.0


#: choices for typical vehicles, not data of a certain one
VEHICLES = {
    "car": Vehicle(13.9, 2.0, 2.5, 2.5, turn=3.0, lean="car", roll_gradient=5.0, pitch_gradient=3.0),
    "truck": Vehicle(22.0, 0.6, 1.5, 1.5, turn=5.0, jerk=1.5, lean="car", roll_gradient=7.0, pitch_gradient=2.0),
    "aircraft": Vehicle(70.0, 1.5, 1.5, 5.0, turn=12.0, jerk=3.0, lean="aircraft"),
    "multicopter": Vehicle(8.0, 2.0, 2.0, 2.0, turn=2.0, jerk=1.0, lean="multicopter"),
    "ship": Vehicle(6.0, 0.05, 0.05, 0.2, turn=30.0, jerk=10.0, waves=1.5, roll=4.0, pitch=2.0),
    "pedestrian": Vehicle(1.4, 1.0, 1.0, 1.0, turn=1.0, jerk=0.5, steps=1.9, bounce=0.02, sway=0.02),
}


def wave_heights(seconds: np.ndarray, height: float, period: float, rng: np.random.Generator, number: int = 200) -> np.ndarray:
    """A random process with the spectrum of Pierson and Moskowitz: significant height ``height``, period ``period`` of the largest waves [s].

    Every one of ``number`` waves has the same energy, so the process has no period of its own.
    """
    # share of the energy below f: exp(-5/4 (p / f)^4), inverted at evenly spread shares up to that of twice the peak frequency
    share = np.exp(-1.25 / 2.0**4) * (np.arange(number) + rng.uniform(size=number)) / number
    f = 1.0 / period / (-np.log(np.maximum(share, 1e-9)) / 1.25) ** 0.25
    phase = rng.uniform(0.0, 2.0 * np.pi, number)
    out = np.empty(seconds.size)
    for i in range(0, seconds.size, 5000):
        out[i: i + 5000] = np.cos(2.0 * np.pi * np.outer(seconds[i: i + 5000], f) + phase).sum(axis=1)
    return 0.25 * height * np.sqrt(2.0 / number) * out


def _average(x: np.ndarray, n: int) -> np.ndarray:
    """Moving average over ``n`` (odd) samples; the first and the last value continue."""
    half = n // 2
    long = np.concatenate([np.repeat(x[:1], half + 1, axis=0), x, np.repeat(x[-1:], half, axis=0)])
    total = np.cumsum(long - x[0], axis=0)
    return x[0] + (total[n:] - total[:-n]) / n


class Drive:
    """A vehicle on a route.

    Parameters
    ----------
    route : points [latitude, longitude] or [latitude, longitude, height] [deg, m]
    vehicle : a name of :data:`VEHICLES` or a :class:`Vehicle`
    duration : length of the scenario [s]
    start : time at which the vehicle starts to move [s]
    stops : rows [number of the point, seconds]: the vehicle waits there
    repeat : ``"stay"`` at the end of the route, ``"loop"`` from the last point to the first one again, ``"return"`` the same way back
    rng : random numbers for waves
    height : height for points without one
    settings : changes of the properties of the vehicle, e.g. ``speed=8.3``
    """

    #: interval of the calculation, and of the points of the final curve [s]
    fine, coarse = 0.02, 0.1

    def __init__(self, route, vehicle="car", duration: float = 3600.0, start: float = 0.0, stops: list | None = None, repeat: str = "stay",
                 rng: np.random.Generator | None = None, height: float = 0.0, **settings):
        if isinstance(vehicle, str):
            if vehicle not in VEHICLES:
                raise ValueError(f"unknown vehicle {vehicle!r}; available: {', '.join(VEHICLES)}")
            vehicle = VEHICLES[vehicle]
        unknown = set(settings) - {f.name for f in fields(Vehicle)}
        if unknown:
            raise ValueError(f"unknown property {sorted(unknown)[0]!r} of a vehicle; available: {', '.join(f.name for f in fields(Vehicle))}")
        self.vehicle = replace(vehicle, **settings)
        points = np.array([[*p, height] if len(p) == 2 else p for p in route], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError("a route needs at least two points [latitude, longitude] or [latitude, longitude, height]")
        if repeat not in ("stay", "loop", "return"):
            raise ValueError(f"repeat {repeat!r}: 'stay', 'loop' or 'return'")
        self._origin = np.radians(points[0, 0]), np.radians(points[0, 1])
        s2 = 1.0 - WGS84_E2 * np.sin(self._origin[0]) ** 2
        self._scale = np.array([WGS84_A * (1.0 - WGS84_E2) / s2**1.5, WGS84_A / np.sqrt(s2) * np.cos(self._origin[0])])
        flat = np.column_stack([(np.radians(points[:, :2]) - self._origin) * self._scale, points[:, 2]])       # north, east, height [m]
        margin = 2.0 * (self.vehicle.turn + self.vehicle.jerk) + 5.0
        t = np.arange(-margin, float(duration) + margin, self.fine)
        self._length = 0.0
        track = self._along(flat, t - float(start), dict((int(a), float(b)) for a, b in stops or []), repeat)
        for width in (self.vehicle.turn, self.vehicle.jerk):
            track = _average(track, 2 * int(round(width / self.fine / 2.0)) + 1)
        step = int(round(self.coarse / self.fine))
        t, track = t[::step], track[::step]
        self._first, self._last = -0.5 * margin, float(duration) + 0.5 * margin
        self._attitude(t, track, rng or np.random.default_rng(0))

    # ---- along the straight lines ------------------------------------------------
    def _along(self, points: np.ndarray, t: np.ndarray, stops: dict, repeat: str) -> np.ndarray:
        v = self.vehicle
        order = list(range(len(points)))
        if repeat == "loop":
            order = [*order, 0]
        elif repeat == "return":
            order = [*order, *order[-2::-1]]
        one = order
        rows, reached = [], 0.0
        legs = np.linalg.norm(np.diff(points[one], axis=0), axis=1)
        if np.any(legs < 1e-3):
            raise ValueError("two consecutive points of the route are the same")
        if repeat != "stay":
            while (len(rows) or 1) and reached < t[-1] * v.speed + legs.sum():                # enough rounds for the whole time
                order = [*order, *one[1:]]
                reached += legs.sum()
                if len(order) > 200000:
                    raise ValueError("the route is too short for so many rounds")
        path = points[order]
        way = np.diff(path, axis=0)
        length = np.linalg.norm(way, axis=1)
        unit = way / length[:, None]
        # speed at the points
        limit = np.full(len(path), v.speed)
        limit[0] = limit[-1] = 0.0
        cosine = np.clip(np.sum(unit[1:] * unit[:-1], axis=1), -1.0, 1.0)
        change = np.sqrt(2.0 * (1.0 - cosine))                                              # 2 sin(g / 2)
        with np.errstate(divide="ignore"):
            limit[1:-1] = np.minimum(limit[1:-1], v.sideways * v.turn / np.where(change > 1e-9, change, 1e-9))
        # the whole turn must fit between its neighbours
        limit[1:-1] = np.minimum(limit[1:-1], 0.9 * np.minimum(length[1:], length[:-1]) / (v.turn + v.jerk))
        if v.lean in ("car", "aircraft") and np.any(cosine < np.cos(np.radians(150.0))):
            raise ValueError("a car or an aircraft cannot turn back on the spot; add points for the curve")
        wait = np.zeros(len(path))
        for i, number in enumerate(order):
            if stops.get(number):
                limit[i], wait[i] = 0.0, stops[number]
                if v.lean == "car" and 0 < i < len(path) - 1 and cosine[i - 1] < np.cos(np.radians(30.0)):
                    raise ValueError(f"stop at the point {number}: a car cannot turn while it stands; put the stop before or after the corner")
        # the speed is constant while the vehicle turns: way before and after every point without change of the speed
        corner = np.concatenate([[False], change > 0.02, [False]])
        same = np.where(corner, 0.5 * (v.turn + v.jerk) * limit, 0.0)
        free = length - same[1:] - same[:-1]
        for i in range(len(length)):
            limit[i + 1] = min(limit[i + 1], np.sqrt(limit[i] ** 2 + 2.0 * v.acceleration * free[i]))
        for i in range(len(length) - 1, -1, -1):
            limit[i] = min(limit[i], np.sqrt(limit[i + 1] ** 2 + 2.0 * v.braking * free[i]))
        same = np.where(corner, 0.5 * (v.turn + v.jerk) * limit, 0.0)
        free = length - same[1:] - same[:-1]
        self._length = float(length.sum())
        # phases of constant acceleration: start time, way, speed, acceleration, number of the leg
        phases, now = [], 0.0
        for i in range(len(length)):
            now += wait[i]
            a, b, v0, v1 = v.acceleration, v.braking, limit[i], limit[i + 1]
            top = min(v.speed, np.sqrt((2.0 * a * b * free[i] + b * v0**2 + a * v1**2) / (a + b)))
            d1, d3 = (top**2 - v0**2) / (2.0 * a), (top**2 - v1**2) / (2.0 * b)
            d2 = max(free[i] - d1 - d3, 0.0)
            done = 0.0
            hold = 0.5 * (v.turn + v.jerk)
            for d, speed, acc, time in ((same[i], v0, 0.0, hold if same[i] > 0.0 else 0.0), (d1, v0, a, (top - v0) / a), (d2, top, 0.0, d2 / top),
                                        (d3, top, -b, (top - v1) / b), (same[i + 1], v1, 0.0, hold if same[i + 1] > 0.0 else 0.0)):
                if time > 0.0:
                    phases.append((now, done, speed, acc, i))
                    now, done = now + time, done + d
        phases.append((now, length[-1], 0.0, 0.0, len(length) - 1))
        begin, done, speed, acc, leg = (np.array(x) for x in zip(*phases, strict=True))
        k = np.clip(np.searchsorted(begin, t, side="right") - 1, 0, None)
        since = np.maximum(t - begin[k], 0.0)
        # a phase ends where the next one begins; after a leg with a stop the vehicle waits
        ends = np.append(begin[1:], np.inf)
        stands = np.zeros(len(begin))
        for j in range(len(begin) - 1):
            if leg[j + 1] != leg[j]:
                stands[j] = wait[leg[j + 1]]
        since = np.minimum(since, (ends - stands)[k] - begin[k])
        s = np.clip(done[k] + speed[k] * since + 0.5 * acc[k] * since**2, 0.0, length[leg[k]])
        return path[leg[k]] + unit[leg[k]] * s[:, None]

    # ---- attitude and small movements ----------------------------------------------
    def _attitude(self, t: np.ndarray, track: np.ndarray, rng: np.random.Generator) -> None:
        v = self.vehicle
        velocity = np.gradient(track, t, axis=0)
        acceleration = np.gradient(velocity, t, axis=0)
        speed = np.hypot(velocity[:, 0], velocity[:, 1])
        heading = np.arctan2(velocity[:, 1], velocity[:, 0])
        moving = speed > 0.02 * v.speed
        if not moving.any():
            heading[:] = 0.0
            moving[:] = True
        k = np.where(moving, np.arange(t.size), -1)
        k = np.maximum.accumulate(k)
        k[k < 0] = np.flatnonzero(moving)[0]
        heading = np.unwrap(heading[k])
        if v.lean not in ("car", "aircraft"):                                                  # may turn while they stand
            heading = _average(heading[:, None], 2 * int(round(v.turn / self.coarse / 2.0)) + 1)[:, 0]
        ch, sh = np.cos(heading), np.sin(heading)
        forward, right = acceleration[:, 0] * ch + acceleration[:, 1] * sh, acceleration[:, 1] * ch - acceleration[:, 0] * sh
        roll, pitch = np.zeros(t.size), np.zeros(t.size)
        climb = np.arctan2(velocity[:, 2], np.maximum(speed, 0.2 * v.speed))
        if v.lean == "car":
            roll = -np.radians(v.roll_gradient) * right / GRAVITY
            pitch = climb + np.radians(v.pitch_gradient) * forward / GRAVITY
        elif v.lean == "aircraft":
            roll, pitch = np.arctan2(right, GRAVITY + acceleration[:, 2]), climb
        elif v.lean == "multicopter":
            thrust = GRAVITY + acceleration[:, 2]
            pitch = -np.arctan2(forward, thrust)
            roll = np.arctan2(right * np.cos(pitch), thrust)
        elif v.lean != "level":
            raise ValueError(f"lean {v.lean!r}: 'car', 'aircraft', 'multicopter' or 'level'")
        if v.waves > 0.0:
            track = track.copy()
            track[:, 2] += wave_heights(t, v.waves, v.wave_period, rng)
        if v.roll > 0.0:
            roll = roll + np.radians(wave_heights(t, 2.0 * v.roll, v.roll_period, rng))            # significant amplitude: half of the height
        if v.pitch > 0.0:
            pitch = pitch + np.radians(wave_heights(t, 2.0 * v.pitch, v.pitch_period, rng))
        if v.steps > 0.0:
            share = np.minimum(speed / v.speed, 1.0)
            count = np.cumsum(share) * self.coarse * v.steps                                          # slower walking: fewer steps
            side = v.sway * share * np.sin(np.pi * count)
            track = track + np.column_stack([-sh * side, ch * side, v.bounce * share * np.cos(2.0 * np.pi * count)])
        lat, lon = self._origin[0] + track[:, 0] / self._scale[0], self._origin[1] + track[:, 1] / self._scale[1]
        self._path = Waypoints(t, lat, lon, track[:, 2])
        self._angles = CubicSpline(t, np.column_stack([roll, pitch, heading]))

    def _check(self, seconds) -> np.ndarray:
        s = np.atleast_1d(np.asarray(seconds, dtype=float))
        if s.size and (s.min() < self._first or s.max() > self._last):
            raise ValueError(f"the motion was computed from {self._first:g} to {self._last:g} s, not {s.min():g} to {s.max():g} s")
        return s

    def state(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        """Earth-fixed positions [m] and velocities [m/s]."""
        return self._path.state(self._check(seconds))

    def attitude(self, seconds) -> np.ndarray:
        """Roll, pitch and heading [rad] (n, 3)."""
        return self._angles(self._check(seconds))[0]
