"""The table of links: one row per epoch and satellite, one column per signal.

All effects read this table.  Directions refer to the position of the antenna at the time of reception; satellite positions
are given in the Earth-fixed frame of that time, i.e. the rotation of the Earth during the travel of the signal (Sagnac
effect) is applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from pygnsslab.coords import ecef_to_geodetic, enu_rotation


@dataclass
class Links:
    """Geometry of all visible satellites of one receiver.

    ``n`` rows (links), sorted by epoch and satellite; ``m`` signals per satellite.  The meaning of a column depends on the
    constellation, see ``signals``; columns that a constellation does not use have a frequency of NaN.
    """

    #: name of the receiver
    receiver: str
    #: epochs as the receiver writes them, GPS time (E,)
    epochs: np.ndarray
    #: true GPS time minus the time that the receiver writes [s] (E,), i.e. minus the receiver clock offset
    time_offset: np.ndarray
    #: names of the satellites
    satellites: list[str]
    #: constellation -> signals, e.g. ``{"G": ["1C", "2W"]}``: band and tracking attribute of RINEX
    signals: dict[str, list[str]]
    #: index of the epoch and of the satellite of every row
    epoch_index: np.ndarray
    sat_index: np.ndarray
    #: satellite position [m] and velocity [m/s] (n, 3)
    sat_xyz: np.ndarray
    sat_velocity: np.ndarray
    #: satellite clock offset [s] without the periodic relativistic part, and this part [s]
    sat_clock: np.ndarray
    sat_clock_relativistic: np.ndarray
    #: receiver position [m] and velocity [m/s] by epoch (E, 3)
    receiver_xyz: np.ndarray
    receiver_velocity: np.ndarray
    #: geometric distance [m]
    distance: np.ndarray
    #: carrier frequency [Hz] (n, m)
    frequency: np.ndarray
    #: seconds by which this geometry differs from the epoch, used for the derivatives
    shift: float = 0.0
    #: carrier-to-noise density [dB-Hz] (n, m); the engine updates it from stage to stage
    cn0: np.ndarray | None = None
    #: axes of the antenna of the receiver: mark, right, down, as columns in Earth-fixed axes (E, 3, 3); None: north, east, down
    antenna_axes: np.ndarray | None = None
    #: rate of the acceleration of the receiver [m/s^3] (E, 3); None for a receiver at rest
    jerk: np.ndarray | None = None
    #: information that one effect passes on to later ones
    notes: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return self.epoch_index.size

    @property
    def shape(self) -> tuple[int, int]:
        """Number of links and of signals."""
        return self.frequency.shape

    @cached_property
    def seconds(self) -> np.ndarray:
        """Seconds of every epoch since the first one (E,)."""
        return (self.epochs - self.epochs[0]).astype("timedelta64[ns]").astype(np.int64) / 1e9

    @cached_property
    def direction(self) -> np.ndarray:
        """Unit vectors from the receiver to the satellite, Earth-fixed (n, 3)."""
        return (self.sat_xyz - self.receiver_xyz[self.epoch_index]) / self.distance[:, None]

    @cached_property
    def geodetic(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Latitude, longitude [rad] and ellipsoidal height [m] of the receiver by epoch (E,)."""
        return ecef_to_geodetic(self.receiver_xyz)

    @cached_property
    def enu(self) -> np.ndarray:
        """Unit vectors to the satellite: east, north, up (n, 3)."""
        lat, lon, _ = self.geodetic
        if np.ptp(self.receiver_xyz, axis=0).max() < 1e-6:                        # a receiver at rest has one rotation
            return self.direction @ enu_rotation(float(lat[0]), float(lon[0])).T
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
        zero = np.zeros_like(sl)
        rot = np.array([[-so, co, zero], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])        # (3, 3, E)
        return np.einsum("ijn,nj->ni", rot[:, :, self.epoch_index], self.direction)

    @cached_property
    def receiver_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors of the antenna of the receiver by epoch: its mark (north) and the direction to the left of it (E, 3)."""
        if self.antenna_axes is not None:
            return self.antenna_axes[:, :, 0], -self.antenna_axes[:, :, 1]
        lat, lon, _ = self.geodetic
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
        north = np.column_stack([-sl * co, -sl * so, cl])
        west = np.column_stack([so, -co, np.zeros_like(so)])
        return north, west

    @cached_property
    def elevation(self) -> np.ndarray:
        """Elevation of the satellite [rad]."""
        return np.arctan2(self.enu[:, 2], np.hypot(self.enu[:, 0], self.enu[:, 1]))

    @cached_property
    def azimuth(self) -> np.ndarray:
        """Azimuth of the satellite, clockwise from north [rad]."""
        return np.mod(np.arctan2(self.enu[:, 0], self.enu[:, 1]), 2.0 * np.pi)

    @cached_property
    def antenna_frame(self) -> np.ndarray | None:
        """Mark, right and down axis of the antenna as columns in the directions east, north, up, for every row (n, 3, 3); None: level, mark to the north."""
        if self.antenna_axes is None:
            return None
        lat, lon, _ = self.geodetic
        sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
        rot = np.moveaxis(np.array([[-so, co, np.zeros_like(sl)], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]]), 2, 0)
        return (rot @ self.antenna_axes)[self.epoch_index]

    @cached_property
    def antenna_enu(self) -> np.ndarray:
        """Unit vectors to the satellite in the axes of the antenna: right of its mark ("east"), mark ("north"), boresight ("up") (n, 3)."""
        if self.antenna_axes is None:
            return self.enu
        body = np.einsum("nji,nj->ni", self.antenna_axes[self.epoch_index], self.direction)
        return np.column_stack([body[:, 1], body[:, 0], -body[:, 2]])

    @cached_property
    def antenna_elevation(self) -> np.ndarray:
        """Angle of the satellite above the plane of the antenna [rad]; the elevation if the antenna is level."""
        return np.arctan2(self.antenna_enu[:, 2], np.hypot(self.antenna_enu[:, 0], self.antenna_enu[:, 1]))

    @cached_property
    def antenna_azimuth(self) -> np.ndarray:
        """Angle from the mark of the antenna, clockwise [rad]."""
        return np.mod(np.arctan2(self.antenna_enu[:, 0], self.antenna_enu[:, 1]), 2.0 * np.pi)

    @cached_property
    def names(self) -> np.ndarray:
        """Name of the satellite of every row."""
        return np.array(self.satellites)[self.sat_index]

    @cached_property
    def system(self) -> np.ndarray:
        """Letter of the constellation of every row."""
        return np.array([s[0] for s in self.satellites])[self.sat_index]

    @cached_property
    def rows_of_epoch(self) -> list[slice]:
        """The rows of every epoch."""
        edges = np.searchsorted(self.epoch_index, np.arange(self.epochs.size + 1))
        return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]

    def rows_of_satellite(self, k: int) -> np.ndarray:
        """The rows of satellite number ``k`` in the order of time."""
        return np.flatnonzero(self.sat_index == k)

    def signal_names(self) -> np.ndarray:
        """Signal of every link and column, e.g. ``"1C"``; empty where a constellation has fewer signals (n, m)."""
        m = self.shape[1]
        out = np.full((len(self), m), "", dtype="U2")
        for letter, names in self.signals.items():
            out[self.system == letter, : len(names)] = names
        return out

    def time_of(self, k: int) -> np.datetime64:
        """True GPS time of epoch number ``k`` including the shift."""
        ns = round((float(self.time_offset[k]) + self.shift) * 1e9)
        return self.epochs[k] + np.timedelta64(ns, "ns")
