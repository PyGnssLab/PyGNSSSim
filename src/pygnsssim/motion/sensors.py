"""Further sensors of a vehicle: wheel speed, barometer, magnetometer.

* wheel speed: forward velocity of a point of the vehicle (middle of the rear axle), with a scale factor error (size of the tyre), noise, and the steps of a counter;
* barometer: pressure of the standard atmosphere at the height of the vehicle, plus an offset and a slow change of the weather;
* magnetometer: magnetic field of the Earth (IGRF-14) in the axes of the vehicle, plus the constant field of the vehicle and noise.

References
----------
* Groves (2013): sensors and their errors

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.coords import ecef_to_geodetic
from pygnsslab.models.troposphere import standard_atmosphere

from ..randomness import correlated_noise

#: sensor -> options with their defaults
DEFAULTS = {
    "wheel": {"rate": 10.0, "lever_arm": [0.0, 0.0, 0.0], "scale": 5000.0, "noise": 0.02, "step": 0.0},                    # scale [ppm], noise and step [m/s]
    "barometer": {"rate": 1.0, "offset": 1.0, "weather": 0.5, "weather_time": 7200.0, "noise": 0.03},                         # [hPa], [s]
    "magnetometer": {"rate": 10.0, "vehicle": 5000.0, "noise": 100.0},                                                        # [nT]
}


def measure(platform, settings: dict, start, duration: float, streams) -> dict[str, dict]:
    """Measurements of all sensors that ``settings`` names: sensor -> columns (``seconds``, measurements, ``true_...``)."""
    out = {}
    for name, options in settings.items():
        if name not in DEFAULTS:
            raise ValueError(f"unknown sensor {name!r}; available: {', '.join(DEFAULTS)}")
        unknown = set(options) - set(DEFAULTS[name])
        if unknown:
            raise ValueError(f"sensor {name!r}: unknown option {sorted(unknown)[0]!r}; available: {', '.join(DEFAULTS[name])}")
        o, rng = {**DEFAULTS[name], **options}, streams(name)
        t = np.arange(int(duration * o["rate"]) + 1) / o["rate"]
        if name == "wheel":
            _, velocity = platform.point(t, o["lever_arm"])
            true = np.einsum("ni,ni->n", velocity, platform.axes(t)[:, :, 0])
            value = true * (1.0 + 1e-6 * o["scale"] * rng.normal()) + o["noise"] * rng.normal(size=t.size) * (np.abs(true) > 1e-3)
            if o["step"] > 0:
                value = np.round(value / o["step"]) * o["step"]
            out[name] = {"seconds": t, "speed": value, "true_speed": true}
        elif name == "barometer":
            height = ecef_to_geodetic(platform.state(t)[0])[2]
            true = np.array([standard_atmosphere(float(h))[0] for h in height])
            value = true + o["offset"] * rng.normal() + correlated_noise(rng, t, o["weather"], o["weather_time"]) + o["noise"] * rng.normal(size=t.size)
            out[name] = {"seconds": t, "pressure": value, "true_height": height}
        else:
            from pygnsslab.models.geomagnetic import MagneticField

            xyz = platform.state(t)[0]
            nodes = np.unique(np.linspace(0, t.size - 1, min(t.size, 200)).astype(int))                      # changes slowly along the way
            b = 1e9 * MagneticField(start)(xyz[nodes])
            b = np.column_stack([np.interp(np.arange(t.size), nodes, b[:, i]) for i in range(3)])
            body = np.einsum("nji,nj->ni", platform.axes(t), b)
            value = body + o["vehicle"] * rng.normal(size=3) + o["noise"] * rng.normal(size=(t.size, 3))
            out[name] = {"seconds": t, **{f"field_{a}": value[:, i] for i, a in enumerate(("forward", "right", "down"))},
                         **{f"true_{a}": body[:, i] for i, a in enumerate(("forward", "right", "down"))}}
    return out


def write(path, table: dict) -> None:
    """A table of a sensor as CSV."""
    np.savetxt(path, np.column_stack(list(table.values())), delimiter=",", header="# SIMULATED DATA, NOT MEASURED\n" + ",".join(table), comments="", fmt="%.6f")
