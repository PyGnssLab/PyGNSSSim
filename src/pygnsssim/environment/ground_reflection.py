"""Reflections from the ground around the antenna whose height or surface changes: ground-based reflectometry (GNSS-IR).

The strength of a low satellite oscillates, because the wave reflected from water, snow or soil below the antenna interferes with the direct one.  The
frequency of the oscillation over the sine of the elevation gives the height of the antenna above the surface: ``2 H / lambda`` cycles per unit.  The same waves
as in the effect ``multipath`` are added up here, with:

height
    a function of time, for example of the tide
layer
    a second medium on the ground, such as snow.  The waves reflected from both of its faces add up::

        r = (r01 + r12 p) / (1 + r01 r12 p),     p = exp(-2 j k d sqrt(eps - cos^2 e))

    with Fresnel's coefficients r01 of the upper and r12 of the lower face, the thickness d and the permittivity eps of the layer
bending
    In the atmosphere the wave arrives from a somewhat larger elevation than the geometric one (Bennett's formula for light; moist air bends radio
    waves by some percent more).  The refractivity of the air between antenna and surface, 0.3 mm per metre of height, is neglected.

The mean of many arcs of this effect is the closure test of :mod:`pygnsssim.analysis.reflectometry`.

References
----------
* Nievinski and Larson (2014b): model of the strength, sections 2 and 3
* Zavorotny et al. (2010): layers
* Bennett (1982): bending; its use in reflectometry: Santamaría-Gómez and Watson (2017)

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from ..effects import Contribution, Effect, register
from ..signals.catalog import modulation
from .multipath import antenna_of, combine, fresnel, reflect
from .surfaces import permittivity


def variable(value, seconds) -> np.ndarray:
    """A number that may change with time.

    ``value``: a number; rows [seconds, value], linear in between; or ``{mean, tides = [[amplitude, period [h], phase [deg]], ...]}``, a sum of cosines.
    """
    s = np.asarray(seconds, dtype=float)
    if isinstance(value, dict):
        out = np.full(s.shape, float(value.get("mean", 0.0)))
        for size, period, phase in value.get("tides", []):
            out = out + float(size) * np.cos(2.0 * np.pi * s / (3600.0 * float(period)) - np.radians(float(phase)))
        return out
    if np.ndim(value) == 2:
        table = np.asarray(value, dtype=float)
        return np.interp(s, table[:, 0], table[:, 1])
    return np.full(s.shape, float(value))


def bending(elevation, pressure: float = 1010.0, temperature: float = 10.0) -> np.ndarray:
    """Difference between the apparent and the geometric ``elevation`` [rad]; ``pressure`` [hPa], ``temperature`` [deg C]."""
    e = np.degrees(np.asarray(elevation, dtype=float))
    out = np.zeros_like(e)
    for _ in range(12):                                                                      # the formula has the apparent elevation as its argument
        a = np.maximum(e + out, -1.0)
        out = pressure / 1010.0 * 283.0 / (273.0 + temperature) / np.tan(np.radians(a + 7.31 / (a + 4.4))) / 60.0
    return np.radians(out)


def layered(sine, wavelength, top, depth, below) -> tuple[np.ndarray, np.ndarray]:
    """Reflection coefficients (horizontal, vertical) of a layer with the permittivity ``top`` and the thickness ``depth`` [m] on a medium ``below``."""
    s = np.asarray(sine, dtype=float)
    k, square = 2.0 * np.pi / wavelength, 1.0 - s**2
    z0, z1, z2 = s + 0j, np.sqrt(top - square + 0j), np.sqrt(below - square + 0j)
    # the wave decays in the layer: exp(+i omega t), so that the root needs a negative imaginary part
    z1, z2 = np.where(z1.imag > 0, -z1, z1), np.where(z2.imag > 0, -z2, z2)
    p = np.exp(-2j * k * z1 * depth)
    out = []
    for r01, r12 in (((z0 - z1) / (z0 + z1), (z1 - z2) / (z1 + z2)), ((top * z0 - z1) / (top * z0 + z1), (below * z1 - top * z2) / (below * z1 + top * z2))):
        out.append((r01 + r12 * p) / (1.0 + r01 * r12 * p))
    return out[0], out[1]


@register("ground-reflection")
class GroundReflection(Effect):
    """Reflection from water, snow or soil below the antenna, whose height may change with time.

    ``height`` [m] of the antenna above the ground: a number, rows [seconds, height], or ``{mean, tides = [[amplitude, period [h], phase [deg]], ...]}``;
    ``surface``: as for the effect ``multipath``; ``layer``: ``{surface, depth}`` on the ground, ``depth`` [m] in the same forms as the height;
    ``roughness`` [m] of the upper surface; ``azimuth``: [from, to] [deg] clockwise, where the surface is; ``bending`` of the waves in the atmosphere with
    ``pressure`` [hPa] and ``temperature`` [deg C]; ``antenna``, ``pattern``, ``shielding``, ``spacing``, ``bandwidth``: as for the effect ``multipath``.
    """

    stage = "environment"

    def __init__(self, height=2.0, surface="sea water", layer: dict | None = None, roughness: float = 0.0, azimuth: list | None = None, bending: bool = True,
                 pressure: float = 1010.0, temperature: float = 10.0, pattern: float | None = None, shielding: float | None = None, spacing: float = 5e-8,
                 bandwidth: float = 4e7, antenna: str | None = None):
        self.height, self.surface, self.layer, self.roughness, self.azimuth = height, surface, layer, float(roughness), azimuth
        self.bending, self.pressure, self.temperature = bool(bending), float(pressure), float(temperature)
        self.antenna, self.spacing, self.bandwidth = antenna_of(antenna, "turnstile", pattern, shielding), float(spacing), float(bandwidth)
        permittivity(surface, 1.5e9)
        if layer is not None:
            if set(layer) != {"surface", "depth"}:
                raise ValueError("ground-reflection: a layer has the entries 'surface' and 'depth'")
            permittivity(layer["surface"], 1.5e9)
        if np.any(variable(height, 0.0) <= 0):
            raise ValueError("ground-reflection: the height of the antenna above the ground must be positive")

    def __call__(self, links, random) -> Contribution:
        code, phase, cn0 = (np.zeros(links.shape) for _ in range(3))
        seconds = links.seconds[links.epoch_index] + links.shift
        height = variable(self.height, seconds)
        depth = np.zeros_like(height) if self.layer is None else np.maximum(variable(self.layer["depth"], seconds), 0.0)
        above = height - depth
        e = links.elevation + (bending(links.elevation, self.pressure, self.temperature) if self.bending else 0.0)
        s, c = np.sin(e), np.cos(e)
        direction = np.column_stack([c * np.sin(links.azimuth), c * np.cos(links.azimuth), s])
        seen = (s > 1e-3) & (above > 0.0)
        if self.azimuth is not None:
            a, b = (float(v) for v in self.azimuth)
            seen &= np.mod(np.degrees(links.azimuth) - a, 360.0) <= (b - a if b - a == 360.0 else np.mod(b - a, 360.0))
        if links.shift == 0.0:
            links.notes["reflector-height"] = links.notes["apparent-height"] = np.where(seen, above, np.nan)
        for letter, signals in links.signals.items():
            for i, signal in enumerate(signals):
                f = links.frequency[:, i]
                ok = np.flatnonzero((links.system == letter) & np.isfinite(f) & seen)
                if not ok.size:
                    continue
                wavelength = C / f[ok]
                ground, d = permittivity(self.surface, f[ok]), depth[ok]
                top = ground if self.layer is None else permittivity(self.layer["surface"], f[ok])

                def coefficients(sine, wavelength=wavelength, top=top, ground=ground, d=d):
                    return fresnel(sine, ground) if self.layer is None else layered(sine, wavelength, top, d, ground)

                frame = None if links.antenna_frame is None else links.antenna_frame[ok]
                wave = reflect(direction[ok], [([0.0, 0.0, 1.0], coefficients)], wavelength, self.antenna, frame)
                wave = wave * np.exp(-0.5 * (4.0 * np.pi * self.roughness * s[ok] / wavelength) ** 2)
                detour = (2.0 * above[ok] * s[ok])[:, None]
                code[ok, i], phase[ok, i], cn0[ok, i] = combine(detour, wave[:, None], wavelength, modulation(letter, signal), self.spacing, self.bandwidth)
        return Contribution(code=code, phase=phase, cn0=cn0)
