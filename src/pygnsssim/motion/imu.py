"""Inertial measurement units (IMU) on a platform.

The perfect measurements, specific force and angular rate, follow from the motion (pygnsslab).  A real sensor changes them::

    measured = (I + S) M true + bias + vibration + noise

with the scale factor errors S, the misalignment M of the axes, biases that are constant or change slowly, and white noise.  The noise and the biases
of four classes of sensors are those of pygnsslab.

References
----------
* Groves (2013): errors of inertial sensors

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pygnsslab.inertial.sensors import ImuNoise, imu_noise
from pygnsslab.inertial.simulation import simulate_imu
from pygnsslab.inertial.strapdown import rotation
from pygnsslab.io.imu import ImuData


@dataclass
class Imu:
    """An inertial measurement unit."""

    #: "consumer", "industrial", "tactical", "navigation", "perfect", or the numbers of :class:`pygnsslab.inertial.sensors.ImuNoise`
    grade: str | dict = "industrial"
    #: measurements per second
    rate: float = 100.0
    #: place on the platform: forward, right, down [m]
    lever_arm: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    #: standard deviations: scale factors of accelerometers and gyroscopes [ppm], misalignment of the axes [deg]
    accel_scale: float = 0.0
    gyro_scale: float = 0.0
    misalignment: float = 0.0
    #: vibration: standard deviation of the specific force [m/s^2], and its frequency [Hz]
    vibration: float = 0.0
    vibration_frequency: float = 25.0
    #: the time stamps are late by this time [s]
    time_shift: float = 0.0

    def __post_init__(self):
        if self.rate <= 0:
            raise ValueError("the rate of an IMU must be positive")
        if isinstance(self.grade, dict):
            self.grade = ImuNoise(**self.grade)

    def measure(self, platform, start: np.datetime64, duration: float, rng: np.random.Generator) -> tuple[ImuData, dict]:
        """Measurements during the scenario, and the truth: position, velocity, attitude of the IMU and its errors."""
        # half a second more at both ends, so that derivatives at the ends are formed from both sides
        extra = int(np.ceil(0.5 * self.rate))
        n = int(round(duration * self.rate)) + 1 + 2 * extra
        t = (np.arange(n) - extra) / self.rate
        epochs = np.datetime64(start, "ns") + np.round(t * 1e9).astype(np.int64).astype("timedelta64[ns]")
        xyz, velocity = platform.point(t, self.lever_arm)
        angles = platform.attitude(t)
        true = simulate_imu(epochs, xyz, *np.degrees(angles).T)
        seed = int(rng.integers(2**62))
        accel, gyro = true.accel, true.gyro
        turn = [rotation(np.radians(self.misalignment) * rng.normal(size=3)) for _ in range(2)]
        scale = [1.0 + 1e-6 * s * rng.normal(size=3) for s in (self.accel_scale, self.gyro_scale)]
        accel, gyro = (accel @ turn[0].T) * scale[0], (gyro @ turn[1].T) * scale[1]
        if self.vibration > 0.0:
            phase = rng.uniform(0.0, 2.0 * np.pi, 3)
            accel = accel + self.vibration * np.sqrt(2.0) * np.sin(2.0 * np.pi * self.vibration_frequency * t[:, None] + phase)
        bias = np.zeros((2, n, 3))
        if self.grade != "perfect":
            noisy = simulate_imu(epochs, xyz, *np.degrees(angles).T, noise=imu_noise(self.grade), seed=seed)
            accel, gyro = accel + noisy.accel - true.accel, gyro + noisy.gyro - true.gyro
            bias = np.array([noisy.true_accel_bias, noisy.true_gyro_bias])
        keep = slice(extra, n - extra)
        late = np.timedelta64(int(round(self.time_shift * 1e9)), "ns")
        data = ImuData(epochs[keep] + late, accel[keep], gyro[keep], f"simulated, {self.grade if isinstance(self.grade, str) else 'own'}")
        truth = {"epochs": epochs[keep], "xyz": xyz[keep], "velocity": velocity[keep], "attitude": np.degrees(angles[keep]),
                 "accel": true.accel[keep], "gyro": true.gyro[keep], "accel_bias": bias[0][keep], "gyro_bias": bias[1][keep],
                 "accel_scale": scale[0], "gyro_scale": scale[1]}
        return data, truth
