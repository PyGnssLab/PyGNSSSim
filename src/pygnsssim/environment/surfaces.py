"""Electrical properties of surfaces that reflect signals.

Complex relative permittivity ``eps' - j eps''`` of water, snow, soil and building materials, as functions of the frequency.  Equation numbers are
those of the recommendations.

References
----------
* ITU-R P.527 (2021): water, snow, soil
* ITU-R P.2040 (2021): building materials

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np

#: a, b, c, d of eps' = a f^b and sigma = c f^d [S/m], f in GHz: ITU-R P.2040, table 3
MATERIALS = {
    "concrete": (5.24, 0.0, 0.0462, 0.7822), "brick": (3.91, 0.0, 0.0238, 0.16), "wood": (1.99, 0.0, 0.0047, 1.0718),
    "glass": (6.31, 0.0, 0.0036, 1.3394), "metal": (1.0, 0.0, 1e7, 0.0),
}

#: sand, clay, silt [%], specific gravity and bulk density [g/cm^3]: ITU-R P.527, table 2
SOILS = {"sandy loam": (51.52, 13.42, 35.06, 2.66, 1.6006), "loam": (41.96, 8.53, 49.51, 2.70, 1.5781),
         "silty loam": (30.63, 13.48, 55.89, 2.59, 1.5750), "silty clay": (5.02, 47.38, 47.60, 2.56, 1.4758)}


def _debye(temperature: float) -> tuple[float, float, float, float, float]:
    theta = 300.0 / (temperature + 273.15) - 1.0
    es = 77.66 + 103.3 * theta
    f1 = 20.20 - 146.4 * theta + 316.0 * theta**2
    return es, 0.0671 * es, 3.52 - 7.52 * theta, f1, 39.8 * f1


def water(f, temperature: float = 15.0, salinity: float = 0.0) -> np.ndarray:
    """Fresh or sea water, equations (5) to (27); ``f`` [GHz], ``temperature`` [deg C], ``salinity`` [g/kg]."""
    f = np.asarray(f, dtype=float)
    t, s = float(temperature), float(salinity)
    es, e1, ei, f1, f2 = _debye(t)
    sigma = 0.0
    if s > 0.0:
        es = es * np.exp(-3.33330e-3 * s + 4.74868e-6 * s**2)
        f1 = f1 * (1.0 + s * (2.3232e-3 - 7.9208e-5 * t + 3.6764e-6 * t**2 + 3.5594e-7 * t**3 + 8.9795e-9 * t**4))
        e1 = e1 * np.exp(-6.28908e-3 * s + 1.76032e-4 * s**2 - 9.22144e-5 * t * s)
        f2 = f2 * (1.0 + s * (-1.99723e-2 + 1.81176e-4 * t))
        ei = ei * (1.0 + s * (-2.04265e-3 + 1.57883e-4 * t))
        s35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * t**2 - 2.991e-6 * t**3 + 4.3047e-9 * t**4
        r15 = s * (37.5109 + 5.45216 * s + 1.4409e-2 * s**2) / (1004.75 + 182.283 * s + s**2)
        a0 = (6.9431 + 3.2841 * s - 9.9486e-2 * s**2) / (84.850 + 69.024 * s + s**2)
        a1 = 49.843 - 0.2276 * s + 0.198e-2 * s**2
        sigma = s35 * r15 * (1.0 + a0 * (t - 15.0) / (a1 + t))
    x, y = f / f1, f / f2
    real = (es - e1) / (1.0 + x**2) + (e1 - ei) / (1.0 + y**2) + ei
    loss = x * (es - e1) / (1.0 + x**2) + y * (e1 - ei) / (1.0 + y**2) + 18.0 * sigma / f
    return real - 1j * loss


def dry_snow(f, density: float = 0.3, temperature: float = -5.0) -> np.ndarray:
    """Dry snow, equations (28) to (34) and (51) to (53); ``density`` [g/cm^3]."""
    f = np.asarray(f, dtype=float)
    kelvin = temperature + 273.15
    theta = 300.0 / kelvin - 1.0
    a = (0.00504 + 0.0062 * theta) * np.exp(-22.1 * theta)
    tau = 335.0 / kelvin
    b = 0.0207 / kelvin * np.exp(-tau) / (np.exp(-tau) - 1.0) ** 2 + 1.16e-11 * f**2 + np.exp(-9.963 + 0.0372 * temperature)
    ice, ice_loss = 3.1884 + 0.00091 * temperature, a / f + b * f
    e = 1.0 + 1.9 * density if density <= 0.5 else 0.51 + 2.88 * density
    share = density / 0.916
    return e - 1j * 3.0 * ice_loss * share * e**2 * (2.0 * e + 1.0) / ((ice + 2.0 * e) * (ice + 2.0 * e**2))


def soil(f, moisture: float = 0.15, kind: str = "loam", temperature: float = 15.0) -> np.ndarray:
    """Soil with the volumetric water content ``moisture`` [m^3/m^3], equations (57) to (70)."""
    f = np.asarray(f, dtype=float)
    if kind not in SOILS:
        raise ValueError(f"unknown soil {kind!r}; available: {', '.join(SOILS)}")
    if not 0.0 < moisture < 1.0:
        raise ValueError("the moisture of the soil must be between 0 and 1")
    sand, clay, _, rs, rb = SOILS[kind]
    alpha = 0.65
    es, e1, ei, f1, f2 = _debye(temperature)
    s1 = 0.0467 + 0.2204 * rb - 0.004111 * sand - 0.006614 * clay
    s2 = -1.645 + 1.939 * rb - 0.0225622 * sand + 0.01594 * clay
    q = f / 1.35
    bound = 18.0 * (rs - rb) / (f * rs * moisture)
    x, y = f / f1, f / f2
    real = (es - e1) / (1.0 + x**2) + (e1 - ei) / (1.0 + y**2) + ei + bound * q * (s1 - s2) / (1.0 + q**2)
    loss = x * (es - e1) / (1.0 + x**2) + y * (e1 - ei) / (1.0 + y**2) + bound * (s2 + (s1 - s2) / (1.0 + q**2))
    # the part of the bound water can become negative in dry soils with much clay, for which the equations were not made
    real, loss = np.maximum(real, 0.0), np.maximum(loss, 0.0)
    solid = (1.01 + 0.44 * rs) ** 2 - 0.062
    b1, b2 = 1.2748 - 0.00519 * sand - 0.00152 * clay, 1.33797 - 0.00603 * sand - 0.00166 * clay
    mixed = (1.0 + rb / rs * (solid**alpha - 1.0) + moisture**b1 * real**alpha - moisture) ** (1.0 / alpha)
    return mixed - 1j * (moisture**b2 * loss**alpha) ** (1.0 / alpha)


def permittivity(surface, f) -> np.ndarray:
    """Complex relative permittivity of a surface at the frequency ``f`` [Hz].

    ``surface``: a building material of :data:`MATERIALS`; ``"fresh water"``, ``"sea water"``, ``"snow"``, ``"dry soil"`` (5 % water) or ``"wet
    soil"`` (35 %); or a table with ``kind`` (``"water"``, ``"snow"``, ``"soil"``) and the arguments of the function of this name; or ``permittivity``
    and ``conductivity`` [S/m].
    """
    g = np.asarray(f, dtype=float) / 1e9
    if isinstance(surface, dict):
        options = dict(surface)
        if "permittivity" in options:
            return float(options["permittivity"]) - 18.0j * float(options.get("conductivity", 0.0)) / g
        kind = options.pop("kind", None)
        functions = {"water": water, "snow": dry_snow, "soil": soil}
        if kind not in functions:
            raise ValueError(f"unknown kind of surface {kind!r}; available: {', '.join(functions)}")
        if kind == "soil" and "texture" in options:
            options["kind"] = options.pop("texture")
        return functions[kind](g, **options)
    if surface in MATERIALS:
        a, b, c, d = MATERIALS[surface]
        return a * g**b - 18.0j * c * g**d / g
    named = {"fresh water": lambda: water(g), "sea water": lambda: water(g, salinity=35.0), "snow": lambda: dry_snow(g),
             "dry soil": lambda: soil(g, 0.05), "wet soil": lambda: soil(g, 0.35)}
    if surface not in named:
        raise ValueError(f"unknown surface {surface!r}; available: {', '.join([*MATERIALS, *named])}")
    return named[surface]()
