"""Electrical properties of surfaces that reflect signals.

Complex relative permittivity ``eps' - j eps''`` of water, ice, snow, soil, plants and building materials, as functions of the frequency.  Equation numbers are
those of the recommendations.

Frozen soil is not in the recommendation.  A part of its water stays liquid, ``a |T|^-b`` (Anderson and Tice, 1972, with the numbers of Liu et al., 2025); the rest
becomes ice, which enters the mixture in the same way as the other constituents.

References
----------
* ITU-R P.527 (2021): water, ice, sea ice, snow, soil, vegetation
* ITU-R P.2040 (2021): building materials
* Anderson and Tice (1972): water that does not freeze
* Liu et al. (2025): its size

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


def ice(f, temperature: float = -5.0) -> np.ndarray:
    """Pure ice, equations (28) to (34)."""
    f = np.asarray(f, dtype=float)
    kelvin = temperature + 273.15
    theta = 300.0 / kelvin - 1.0
    a = (0.00504 + 0.0062 * theta) * np.exp(-22.1 * theta)
    tau = 335.0 / kelvin
    b = 0.0207 / kelvin * np.exp(-tau) / (np.exp(-tau) - 1.0) ** 2 + 1.16e-11 * f**2 + np.exp(-9.963 + 0.0372 * temperature)
    return 3.1884 + 0.00091 * temperature - 1j * (a / f + b * f)


def _root(a, b, c, sign: float = 1.0) -> np.ndarray:
    """Solution of a x^2 + b x + c = 0 with a positive real part."""
    return (-b + sign * np.sqrt(b * b - 4.0 * a * c + 0j)) / (2.0 * a)


def salinity_of_ice(thickness: float) -> float:
    """Salinity [g/kg] of first-year ice from its ``thickness`` [m], equation (42)."""
    return max(7.88 - 1.59 * thickness if thickness > 0.3573 else 14.24 - 19.39 * thickness, 0.0)


def brine_share(temperature: float, salinity: float) -> float:
    """Volume of the brine in sea ice, equations (40) to (43)."""
    t = float(np.clip(temperature, -30.0, -2.0))
    cold = ((9899.0, 1309.0, 55.27, 0.716), (8.547, 1.089, 0.04518, 0.0005819))
    mild = ((-4.732, -22.45, -0.6397, -0.01074), (0.08903, -0.01763, -0.000533, -0.000008801))
    one, two = (sum(c * t**n for n, c in enumerate(row)) for row in (cold if t < -22.9 else mild))
    mass = (0.917 - 1.403e-4 * t) * salinity
    return float(np.clip(mass / (one - mass * two), 0.0, 1.0))


def sea_ice(f, thickness: float = 0.5, temperature: float = -5.0, kind: str = "columnar", salinity: float | None = None, air: float = 0.05):
    """Sea ice, equations (35) to (50): permittivities along the surface and across it.

    ``kind``: ``"frazil"`` (young, needles in all directions), ``"columnar"`` (first year, vertical channels of brine) or ``"old"`` (several years, with the share ``air``
    of bubbles and without brine); ``salinity`` [g/kg], default from the ``thickness`` [m]; ``temperature`` [deg C], used between -30 and -2.
    """
    f = np.asarray(f, dtype=float)
    t = float(np.clip(temperature, -30.0, -2.0))
    pure = ice(f, t)
    if kind == "old":
        e = _root(2.0, 1.0 - 2.0 * pure - 3.0 * air * (1.0 - pure), -pure)
        return e, e
    if kind not in ("frazil", "columnar"):
        raise ValueError(f"sea ice: kind {kind!r}; 'frazil', 'columnar' or 'old'")
    high = (82.79 + 8.19 * t**2) / (15.68 + t**2)
    low = (939.66 - 19.068 * t) / (10.737 - t)
    x = (0.10990 + 0.13603e-2 * t + 0.20894e-3 * t**2 + 0.28167e-5 * t**3) * f
    sigma = -t * np.exp(0.5193 + 0.08755 * t) if t >= -22.9 else -t * np.exp(1.0334 + 0.1100 * t)
    brine = high + (low - high) / (1.0 + x**2) - 1j * (x * (low - high) / (1.0 + x**2) + 18.0 * sigma / f)
    v = brine_share(t, salinity_of_ice(thickness) if salinity is None else float(salinity))
    if kind == "frazil":
        e = _root(3.0, (3.0 - 5.0 * v) * (brine - pure), -(3.0 - v) * brine * pure - v * brine**2)
        return e, e
    return _root(1.0, (1.0 - 2.0 * v) * (brine - pure), -brine * pure), pure + v * (brine - pure)


def dry_snow(f, density: float = 0.3, temperature: float = -5.0, wetness: float = 0.0) -> np.ndarray:
    """Dry snow, equations (51) to (53), and wet snow with the share ``wetness`` of its volume filled by water, (54) and (55); ``density`` [g/cm^3] without this water."""
    pure = ice(f, temperature)
    e = 1.0 + 1.9 * density if density <= 0.5 else 0.51 + 2.88 * density
    share = density / 0.916
    dry = e + 3j * pure.imag * share * e**2 * (2.0 * e + 1.0) / ((pure.real + 2.0 * e) * (pure.real + 2.0 * e**2))
    if wetness <= 0.0:
        return dry
    liquid = water(f, 0.0)
    return _root(2.0, liquid - 2.0 * dry - 3.0 * wetness * (liquid - dry), -liquid * dry)


def vegetation(f, moisture: float = 0.6, temperature: float = 15.0) -> np.ndarray:
    """Matter of plants, equations (71) to (89); ``moisture``: weight of the water divided by that of the fresh plant, up to 0.7."""
    f = np.asarray(f, dtype=float)
    m, t = float(moisture), max(float(temperature), -20.0)
    if not 0.0 <= m <= 0.7:
        raise ValueError("vegetation: the share of water in the weight of the plants is between 0 and 0.7")
    if t > 0.0:
        es, e1, ei, f1, f2 = _debye(t)
        free, bound = max(m * (0.55 * m - 0.076), 0.0), 4.64 * m**2 / (1.0 + 7.36 * m**2)
        x, y, r = f / f1, f / f2, np.sqrt(f / (0.02 * f1))
        below = 1.0 + 2.0 * r + 2.0 * r**2
        real = free * (ei + (es - e1) / (1.0 + x**2) + (e1 - ei) / (1.0 + y**2)) + bound * (2.9 + 55.0 * (1.0 + r) / below) + 1.7 - 0.74 * m + 6.16 * m**2
        loss = free * (x * (es - e1) / (1.0 + x**2) + y * (e1 - ei) / (1.0 + y**2) + 22.86 / f) + bound * 55.0 * r / below
        return real - 1j * loss
    d = t + 6.5
    free = max(-0.106 + 0.6591 * m - 0.610 * m**2, 0.0) * np.exp((0.06 + 0.6883 * m + 0.0001 * m**2) * d)
    bound = max(-0.16 + 1.1876 * m - 0.387 * m**2, 0.0) * np.exp((0.721 - 1.2733 * m + 0.8139 * m**2) * d)
    frozen = max((0.001 - 0.012 * m + 0.0082 * m**2) * d**2 + (0.036 - 0.2389 * m + 0.1435 * m**2) * d - 0.0538 + 0.4616 * m - 0.3398 * m**2, 0.0)
    p = (f / 1.2582) ** 0.2054
    c, s = np.cos(0.1027 * np.pi), np.sin(0.1027 * np.pi)
    below = 1.0 + 2.0 * p * c + p**2
    real = 6.76 - 10.24 * m + 6.19 * m**2 + free * (4.9 + 82.2 / (1.0 + (f / 9.0) ** 2)) + bound * (8.092 + 14.2067 * (1.0 + p * c) / below) + 3.15 * frozen
    return real - 1j * (free * (82.2 * (f / 9.0) / (1.0 + (f / 9.0) ** 2) + 11.394 / f) + 14.2067 * bound * p * s / below)


def soil(f, moisture: float = 0.15, kind: str = "loam", temperature: float = 15.0, unfrozen=(0.07, 0.47)) -> np.ndarray:
    """Soil with the volumetric water content ``moisture`` [m^3/m^3], equations (57) to (70).

    Below 0 deg C only ``a |T|^-b`` [m^3/m^3] of the water stays liquid, ``unfrozen = (a, b)``.
    """
    f = np.asarray(f, dtype=float)
    if kind not in SOILS:
        raise ValueError(f"unknown soil {kind!r}; available: {', '.join(SOILS)}")
    if not 0.0 < moisture < 1.0:
        raise ValueError("the moisture of the soil must be between 0 and 1")
    sand, clay, _, rs, rb = SOILS[kind]
    alpha = 0.65
    frozen = 0.0
    if temperature < 0.0:
        liquid = min(moisture, float(unfrozen[0]) * abs(temperature) ** -float(unfrozen[1]))
        # volume of the ice, and its part of the mixture against air
        frozen = (moisture - liquid) / 0.917 * (ice(f, temperature) ** alpha - 1.0)
        moisture = liquid
    es, e1, ei, f1, f2 = _debye(max(temperature, -4.0))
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
    mixed = (1.0 + rb / rs * (solid**alpha - 1.0) + moisture**b1 * real**alpha - moisture + np.real(frozen)) ** (1.0 / alpha)
    return mixed - 1j * (moisture**b2 * loss**alpha) ** (1.0 / alpha)


def permittivity(surface, f) -> np.ndarray:
    """Complex relative permittivity of a surface at the frequency ``f`` [Hz].

    ``surface``: a building material of :data:`MATERIALS`; ``"fresh water"``, ``"sea water"``, ``"ice"``, ``"snow"``, ``"dry soil"`` (5 % water) or ``"wet
    soil"`` (35 %); or a table with ``kind`` (``"water"``, ``"ice"``, ``"snow"``, ``"soil"``) and the arguments of the function of this name; or ``permittivity``
    and ``conductivity`` [S/m].
    """
    g = np.asarray(f, dtype=float) / 1e9
    if isinstance(surface, dict):
        options = dict(surface)
        if "permittivity" in options:
            return float(options["permittivity"]) - 18.0j * float(options.get("conductivity", 0.0)) / g
        kind = options.pop("kind", None)
        functions = {"water": water, "ice": ice, "snow": dry_snow, "soil": soil}
        if kind not in functions:
            raise ValueError(f"unknown kind of surface {kind!r}; available: {', '.join(functions)}")
        if kind == "soil" and "texture" in options:
            options["kind"] = options.pop("texture")
        return functions[kind](g, **options)
    if surface in MATERIALS:
        a, b, c, d = MATERIALS[surface]
        return a * g**b - 18.0j * c * g**d / g
    named = {"fresh water": lambda: water(g), "sea water": lambda: water(g, salinity=35.0), "ice": lambda: ice(g), "snow": lambda: dry_snow(g),
             "dry soil": lambda: soil(g, 0.05), "wet soil": lambda: soil(g, 0.35)}
    if surface not in named:
        raise ValueError(f"unknown surface {surface!r}; available: {', '.join([*MATERIALS, *named])}")
    return named[surface]()
