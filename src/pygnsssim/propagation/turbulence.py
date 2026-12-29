"""Turbulence of the water vapour: fluctuations of the wet delay between directions, times and places.

The refractivity of the wet air has the structure function ``D(R) = C^2 R^(2/3)`` (Kolmogorov), and the wind carries the frozen pattern over the
station (Treuhaft and Lanyi).  The delay of a signal is the integral along its path up to the effective height h of the water vapour.  Delays of
neighbouring directions and times are therefore alike, but not the same, with a covariance that no white noise has.

The pattern is made of random plane waves.  Their wave vectors are spread evenly over all directions and over the logarithm of the wavelength, and
their variances follow from the spectrum that belongs to the structure function, ``Phi(k) = 0.0330 C^2 (k^2 + k0^2)^(-11/6)`` with ``k0 = 2 pi / L``;
the outer scale L takes the place of the saturation of Treuhaft and Lanyi, equation (15).  The integral along a straight path is known for every wave
in closed form, so the delay can be computed for any direction, time and place, and all receivers of a scenario see the same air.

References
----------
* Treuhaft and Lanyi (1986, 1987): the model; C = 1.99e-7 m^(-1/3), h = 2 km, wind 8 m/s, scale 2000 km
* Schön and Brunner (2008): consequences for GPS phases
* Nilsson and Haas (2010): simulation of turbulence for geodetic observations

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from math import gamma, pi, sin

import numpy as np
from pygnsslab.coords import ecef_to_enu, ecef_to_geodetic

from ..effects import Contribution, Effect, register
from ..randomness import RandomStreams

#: factor between structure function and spectrum: Gamma(8/3) sin(pi/3) / (4 pi^2) = 0.0330
SPECTRUM = gamma(8.0 / 3.0) * sin(pi / 3.0) / (4.0 * pi**2)


class TurbulentAir:
    """The frozen pattern of the wet refractivity as a sum of plane waves.

    Parameters
    ----------
    structure : constant C [m^(-1/3)]
    scale : outer scale [m]
    smallest : smallest wavelength [m]
    waves : number of waves
    """

    def __init__(self, rng: np.random.Generator, structure: float = 1.99e-7, scale: float = 2e6, smallest: float = 10.0, waves: int = 4000):
        n = int(waves)
        low, high = np.log(2.0 * pi / (3.0 * scale)), np.log(2.0 * pi / smallest)
        # one wave in every one of n equal steps of the logarithm
        k = np.exp(low + (high - low) * (np.arange(n) + rng.uniform(size=n)) / n)
        z = rng.uniform(-1.0, 1.0, n)
        a = rng.uniform(0.0, 2.0 * pi, n)
        s = np.sqrt(1.0 - z**2)
        self.k = k[:, None] * np.stack([s * np.cos(a), s * np.sin(a), z], axis=1)                              # east, north, up [1/m]
        spectrum = SPECTRUM * structure**2 * (k**2 + (2.0 * pi / scale) ** 2) ** (-11.0 / 6.0)
        variance = spectrum * 4.0 * pi * k**3 * (high - low) / n
        self.cosine, self.sine = np.sqrt(variance) * rng.normal(size=(2, n))

    def delay(self, place: np.ndarray, direction: np.ndarray, height: float, wind=None) -> tuple[np.ndarray, np.ndarray]:
        """Delay [m] and its rate [m/s] on paths from ``place`` (n, 3) in the ``direction`` (n, 3; east, north, up) up to ``height`` [m].

        ``place`` is given in the air, i.e. it moves against the ``wind`` (east, north [m/s]), which is needed for the rate.
        """
        out, rate = np.empty(len(place)), np.zeros(len(place))
        along = None if wind is None else -(self.k[:, 0] * wind[0] + self.k[:, 1] * wind[1])                    # change of the phase per second
        for i in range(0, len(place), 2000):
            s = slice(i, i + 2000)
            up = direction[s, 2]
            slope = (direction[s] / up[:, None]) @ self.k.T                                                        # phase per metre of height
            half = 0.5 * slope * height
            phase = place[s] @ self.k.T + half                                                                      # phase in the middle of the path
            weight = np.sinc(half / pi)
            cos, sin_ = np.cos(phase), np.sin(phase)
            out[s] = height / up * ((weight * cos) @ self.cosine + (weight * sin_) @ self.sine)
            if along is not None:
                rate[s] = height / up * ((weight * cos) @ (self.sine * along) - (weight * sin_) @ (self.cosine * along))
        return out, rate


@register("turbulence")
class Turbulence(Effect):
    """Fluctuations of the wet troposphere that the wind carries over the station.

    ``structure``: C [m^(-1/3)]; ``height`` [m] of the wet troposphere; ``wind`` [m/s] and the ``azimuth`` [deg] to which it blows; ``scale`` [m];
    ``waves``: number of waves, more of them are more exact and slower.
    """

    deterministic = False

    def __init__(self, structure: float = 1.99e-7, height: float = 2000.0, wind: float = 8.0, azimuth: float = 90.0, scale: float = 2e6, waves: int = 4000):
        self.structure, self.height, self.scale, self.waves = float(structure), float(height), float(scale), int(waves)
        a = np.radians(float(azimuth))
        self.wind = np.array([np.sin(a), np.cos(a)]) * float(wind)

    def prepare(self, world, receiver) -> None:
        # one pattern for all receivers of the scenario
        rng = RandomStreams(world.scenario.seed).child(self.name)("air")
        self._air = TurbulentAir(rng, self.structure, self.scale, waves=self.waves)
        first = world.scenario.receivers[0].marker()
        self._origin = first

    def __call__(self, links, random) -> Contribution:
        if not len(links):
            return Contribution()
        origin = self._origin if self._origin is not None else links.receiver_xyz[0]
        lat, lon, _ = ecef_to_geodetic(origin)
        place = ecef_to_enu(links.receiver_xyz - origin, float(lat), float(lon))
        place[:, 2] = 0.0                                                                       # the wet layer begins at the ground
        place[:, :2] -= links.seconds[:, None] * self.wind
        delay, rate = self._air.delay(place[links.epoch_index], links.enu, self.height, self.wind)
        return Contribution(code=delay, phase=delay, rate=rate)
