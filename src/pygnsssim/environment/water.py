"""The sea and other waters around an antenna: level, coast, waves, and what the waves do to a reflection.

Level
    The sum of a mean, tides, surges and the response to the pressure of the air: water rises by ``100 / (rho g)`` metres, about one centimetre, for one hPa less.  Tides
    come from harmonic constants, amplitude A and Greenwich phase lag G of the constituents, as ``A cos(V(t) - G)`` with the astronomical argument V of the IERS
    Conventions.  Their slow modulation over 18.6 years is left out.
Waves
    A wind of the speed U at 10 m height that blows over the length F (fetch) raises waves with the variance and the peak frequency (JONSWAP; Hasselmann et al., 1973)::

        m0 = 1.6e-7 U^2 F / g,     fp = 3.5 (g / U) (g F / U^2)^(-0.33)

    which grow until the sea is fully developed, ``fp = 0.13 g / U``, ``m0 = 0.0081 g^2 / (5 (2 pi)^4 fp^4)`` (Pierson and Moskowitz, 1964).  The significant wave height
    is 4 sqrt(m0).  The waves follow the wind at once and do not feel the ground.  Swell with its own height and period can be added.
Reflection
    Around the mean level the surface has a normal distribution with the standard deviation s.  With ``K = 2 k s sin(e)`` the regular reflection has the factor
    ``exp(-K^2 / 2)``; the rest of the power goes into waves that change with time.  Their mean power is the sum over the glittering area (Kirchhoff, as in
    :mod:`pygnsssim.environment.relief`) for a surface with the same variances of height and slope.  Only waves that are longer than three times the wavelength of the
    signal tilt it (Hwang, 2019).  In time the reflected wave follows the surface: with a random surface height ``s eta(t)`` that has the spectrum of the waves it is
    proportional to ``exp(j K eta(t))``.  Its correlation, ``exp(-K^2 (1 - C(t)))`` with the correlation C of the surface, is the one that Soulat et al. (2004) derived
    and measured at a coast.
    For waves that are longer than the zones of reflection this is a surface that moves up and down.

References
----------
* Hasselmann et al. (1973): growth of the waves with the fetch, shape of the spectrum
* Pierson and Moskowitz (1964): fully developed sea
* Williams et al. (2026): the equations of both spectra
* Hwang (2019): shortest waves that tilt the surface for signals in the L band
* Soulat et al. (2004): coherence of the reflection from the sea at a coast
* Petit and Luzum (2010): arguments of the tides, chapter 7

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np

from .relief import _scattered
from .terrain import Ground, amount

GRAVITY = 9.80665
#: density of sea water [kg/m^3]
DENSITY = 1025.0
#: pressure [hPa] at which the level is not changed
PRESSURE = 1013.25
#: shape of the spectrum of a growing sea: enhancement of the peak, widths below and above it
PEAK, BELOW, ABOVE = 3.3, 0.07, 0.09
#: a wave that tilts the surface is at least so many times longer than the wavelength of the signal
TILT = 3.0

#: constituents: multiples of the hour angle of the mean sun (from midnight), of the mean longitudes of sun, moon and lunar perigee, and a constant [turns]
CONSTITUENTS = {
    "M2": (2, 2, -2, 0, 0.0), "S2": (2, 0, 0, 0, 0.0), "N2": (2, 2, -3, 1, 0.0), "K2": (2, 2, 0, 0, 0.0), "K1": (1, 1, 0, 0, 0.25), "O1": (1, 1, -2, 0, -0.25),
    "P1": (1, -1, 0, 0, -0.25), "Q1": (1, 1, -3, 1, -0.25), "MF": (0, 0, 2, 0, 0.0), "MM": (0, 0, 1, -1, 0.0), "SSA": (0, 2, 0, 0, 0.0),
}


def argument(name: str, time) -> tuple[float, float]:
    """Astronomical argument [deg] of a constituent at the ``time`` (UT, datetime64), and its speed [deg/h]."""
    if name.upper() not in CONSTITUENTS:
        raise ValueError(f"unknown constituent {name!r}; available: {', '.join(CONSTITUENTS)}")
    n, h, s, p, constant = CONSTITUENTS[name.upper()]
    t = np.datetime64(time, "ns")
    hours = float((t - t.astype("datetime64[D]")).astype(np.int64)) / 3.6e12
    # days since 1975 began, at the time itself
    days = float((t - np.datetime64("1975-01-01", "ns")).astype(np.int64)) / 8.64e13 + 1.0
    c = (27392.500528 + 1.000000035 * days) / 36525.0
    sun = 279.69668 + 36000.768930485 * c + 3.03e-4 * c * c
    moon = 270.434358 + 481267.88314137 * c - 0.001133 * c * c + 1.9e-6 * c**3
    perigee = 334.329653 + 4069.0340329577 * c - 0.010325 * c * c - 1.2e-5 * c**3
    speed = 15.0 * n + (h * 36000.768930485 + s * 481267.88314137 + p * 4069.0340329577) / (36525.0 * 24.0)
    return float(np.mod(15.0 * hours * n + h * sun + s * moon + p * perigee + 360.0 * constant, 360.0)), speed


def resolve(value, scenario=None, files: dict | None = None):
    """An amount as :func:`pygnsssim.environment.terrain.amount` takes it, from one that may also have ``constituents`` or a ``file``.

    ``constituents``: ``{M2 = [amplitude, Greenwich phase lag [deg]], ...}``.  ``file``: a table with the time, as date (GPS time) or as seconds from the beginning, and
    the value in each row, separated by a comma, linear in between; for example the record of a gauge.  Other parts of the amount are added to it.
    """
    if not isinstance(value, dict) or not {"constituents", "file"} & set(value):
        return value
    value = dict(value)
    origin = np.datetime64("2000-01-01", "ns") if scenario is None else scenario.origin
    constituents = value.pop("constituents", {})
    if constituents:
        value["tides"] = [list(row) for row in value.get("tides", [])]
        for name, (size, lag) in constituents.items():
            v, speed = argument(name, origin)                                                  # GPS time instead of UT: 18 s, 0.15 deg of M2
            value["tides"].append([float(size), 360.0 / speed, float(lag) - v])
    if value.get("file") is not None:
        path = scenario.path(value.pop("file"))
        seconds, numbers = [], []
        for line in path.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.split(",")]
            if len(cells) < 2 or line.startswith("#"):
                continue
            try:
                number = float(cells[1])
            except ValueError:                                                                 # a heading
                continue
            try:
                s = float(cells[0])
            except ValueError:
                s = float((np.datetime64(cells[0].rstrip("Z").replace(" ", "T"), "ns") - origin).astype(np.int64)) / 1e9
            seconds.append(s)
            numbers.append(number)
        if len(seconds) < 2 or np.any(np.diff(seconds) <= 0):
            raise ValueError(f"{path.name}: a table needs at least two rows 'time, value' with ascending times")
        value["rows"] = [list(row) for row in zip(seconds, numbers, strict=True)]
        if files is not None:
            import hashlib

            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return value


class Coast:
    """Where the land ends.

    ``direction`` [deg] and ``distance`` [m]: a straight shore; ``slope`` [%]: a beach that falls behind it, 0: a quay or cliff.  Or an area of water with vertical
    shores: ``circle``, ``polygon`` or ``sector`` as for the patches of ``landscape``.  ``depth`` [m] of the bottom below the terrain.
    """

    def __init__(self, options: dict):
        from .landscape import Shape

        options = dict(options)
        self.depth = float(options.pop("depth", 20.0))
        self.area, self.line = None, None
        if {"circle", "polygon", "sector"} & set(options):
            self.area = Shape(options, "coast")
        elif {"direction", "distance"} <= set(options):
            a = np.radians(float(options.pop("direction")))
            self.line = np.sin(a), np.cos(a), float(options.pop("distance"))
            self.slope = 0.01 * float(options.pop("slope", 0.0))
            if self.slope < 0.0:
                raise ValueError("coast: the slope of a beach is positive")
        else:
            raise ValueError("coast: needs direction and distance, or one of circle, polygon and sector")
        if options:
            raise ValueError(f"coast: unknown setting {next(iter(options))!r}")

    @property
    def beach(self) -> float:
        """Slope of the beach, 0 for vertical shores."""
        return self.slope if self.line is not None else 0.0

    def share(self, x, y) -> np.ndarray:
        """1 where the bottom lies ``depth`` below the terrain behind a vertical shore, else 0."""
        if self.beach > 0.0:
            return np.zeros(np.shape(x))
        if self.area is not None:
            return self.area.inside(x, y).astype(float)
        return (self.line[0] * x + self.line[1] * y > self.line[2]).astype(float)

    def fall(self, x, y) -> np.ndarray:
        """Depth [m] of a beach below the terrain."""
        if self.beach == 0.0:
            return np.zeros(np.shape(x))
        return np.clip(self.slope * (self.line[0] * x + self.line[1] * y - self.line[2]), 0.0, self.depth)


def wind_sea(speed, fetch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Variance m0 [m^2] of the surface, peak frequency [Hz], and whether the sea is fully developed, for the wind ``speed`` [m/s] at 10 m and the ``fetch`` [m]."""
    u = np.maximum(np.asarray(speed, dtype=float), 0.05)
    x = GRAVITY * fetch / u**2
    frequency, limit = 3.5 * GRAVITY / u * x**-0.33, 0.13 * GRAVITY / u
    full = frequency <= limit
    grown = 0.0081 * GRAVITY**2 / (5.0 * (2.0 * np.pi) ** 4 * limit**4)
    variance = np.where(full, grown, np.minimum(1.6e-7 * u**2 * fetch / GRAVITY, grown)) * (np.asarray(speed) > 0.05)
    return variance, np.maximum(frequency, limit), full


def spectrum(x, peak: float = PEAK) -> np.ndarray:
    """Density over the frequency in units of the peak frequency, with the integral 1 up to a constant factor; ``peak`` = 1: fully developed sea."""
    x = np.asarray(x, dtype=float)
    width = np.where(x <= 1.0, BELOW, ABOVE)
    return x**-5.0 * np.exp(-1.25 * x**-4.0) * peak ** np.exp(-0.5 * ((x - 1.0) / width) ** 2)


#: grid of relative frequencies, and for growing and full seas: density with the integral 1, share of the variance and of the slope below each frequency
_X = np.geomspace(0.3, 200.0, 6000)


def _table(peak: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    density = spectrum(_X, peak)
    step = np.diff(_X)

    def below(y):
        return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * step)])

    whole = below(density)
    return density / whole[-1], whole / whole[-1], below(density * _X**4) / whole[-1]


_TABLES = {peak: _table(peak) for peak in (PEAK, 1.0)}


def slopes(variance, frequency, wavelength: float, peak: float = PEAK) -> np.ndarray:
    """Mean square slope, over both directions, of the waves that are longer than ``TILT`` wavelengths of the signal; in deep water k = (2 pi f)^2 / g."""
    limit = np.sqrt(2.0 * np.pi * GRAVITY / (TILT * wavelength)) / (2.0 * np.pi)
    share = np.interp(limit / np.asarray(frequency, dtype=float), _X, _TABLES[peak][2])
    return np.asarray(variance) * ((2.0 * np.pi * np.asarray(frequency)) ** 2 / GRAVITY) ** 2 * share


class Waves:
    """Sea state over time from ``wind`` [m/s] and ``fetch`` [m], and swell with ``height`` (significant) [m] and ``period`` (of the peak) [s], all of them amounts."""

    def __init__(self, wind=0.0, fetch: float = 1e5, height=0.0, period=8.0):
        self.wind, self.fetch, self.height, self.period = wind, float(fetch), height, period
        if self.fetch <= 0.0:
            raise ValueError("water: the fetch must be positive")
        if np.any(amount(period, 0.0) <= 0.0):
            raise ValueError("water: the period of the swell must be positive")

    def parts(self, seconds) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Variance, peak frequency and enhancement of the peak of wind sea and swell."""
        seconds = np.asarray(seconds, dtype=float)
        m0, f, full = wind_sea(np.maximum(amount(self.wind, seconds), 0.0), self.fetch)
        swell = np.maximum(amount(self.height, seconds), 0.0) ** 2 / 16.0
        return [(m0, f, 1.0 if np.all(full) else PEAK), (swell, 1.0 / np.maximum(amount(self.period, seconds), 0.1), PEAK)]

    def state(self, seconds, wavelength: float = 0.19) -> tuple[np.ndarray, np.ndarray]:
        """Standard deviation of the surface [m], and the mean square slope that signals of this ``wavelength`` see."""
        parts = self.parts(seconds)
        return np.sqrt(sum(m0 for m0, *_ in parts)), sum(slopes(m0, f, wavelength, peak) for m0, f, peak in parts)

    def height_and_period(self, seconds) -> tuple[np.ndarray, np.ndarray]:
        """Significant wave height [m] and mean period sqrt(m0 / m2) [s]."""
        parts = self.parts(seconds)
        total = sum(m0 for m0, *_ in parts)
        second = 0.0
        for m0, f, peak in parts:
            density = _TABLES[peak][0]
            second = second + m0 * f**2 * np.trapezoid(density * _X**2, _X)
        return 4.0 * np.sqrt(total), np.sqrt(total / np.maximum(second, 1e-30))

    def surface(self, rng: np.random.Generator, number: int = 64):
        """A random surface height with the standard deviation 1 at one place, as a function of the time [s] (any shape); its spectrum follows the sea state."""
        draws = []
        for _ in range(2):
            draws.append(((np.arange(number) + rng.uniform(size=number)) / number, rng.uniform(0.0, 2.0 * np.pi, size=number)))
        table = np.empty((0, 3))

        def turns(seconds, which) -> np.ndarray:
            """Number of peak periods since the beginning; the peak frequency changes slowly."""
            nonlocal table
            low, high = float(np.min(seconds)), float(np.max(seconds))
            if not table.size or low < table[0, 0] or high > table[-1, 0]:
                t = np.arange(low - 60.0, high + 121.0, 60.0)
                f = [part[1] for part in self.parts(t)]
                table = np.column_stack([t] + [np.concatenate([[0.0], np.cumsum(30.0 * (x[1:] + x[:-1]))]) for x in f])
            return np.interp(seconds, table[:, 0], table[:, 1 + which])

        def height(seconds) -> np.ndarray:
            s = np.asarray(seconds, dtype=float)
            parts = self.parts(s)
            total = np.maximum(sum(m0 for m0, *_ in parts), 1e-30)
            out = np.zeros(s.shape)
            for n, ((m0, _, peak), (share, phase)) in enumerate(zip(parts, draws, strict=True)):
                if not np.any(m0 > 0.0):
                    continue
                x = np.interp(share, _TABLES[peak][1], _X)
                part = np.sum(np.cos(2.0 * np.pi * x * turns(s, n)[..., None] + phase), axis=-1)
                out += np.sqrt(2.0 / number * m0 / total) * part
            return out

        return height


class Water:
    """Water at a changing level, with waves.

    ``level`` [m] against the foot of the antenna: an amount that may have ``constituents`` or a ``file``, see :func:`resolve`; ``pressure`` [hPa]: an amount, the level
    responds to it; ``wind`` [m/s at 10 m]: an amount, and ``fetch`` [km] raise waves; ``swell``: ``{height, period}``, significant height [m] and period of the peak [s],
    amounts; ``coast``: see :class:`Coast`, default: water wherever its level is above the terrain, and everywhere if the terrain is level; ``surface``: as for the effect
    ``multipath``; ``average`` [s]: time over which the receiver averages the strength; ``ice``: ice on it, see :class:`pygnsssim.environment.layers.SeaIce`; waves
    are lower by the share that is covered.
    """

    def __init__(self, level=0.0, pressure=PRESSURE, wind=0.0, fetch: float = 100.0, swell: dict | None = None, coast: dict | None = None, surface="sea water",
                 average: float = 1.0, ice: dict | None = None):
        from .landscape import _made
        from .layers import SeaIce

        wrong = set(swell or {}) - {"height", "period"}
        if wrong:
            raise ValueError(f"water: swell has height and period, not {wrong.pop()!r}")
        self._level, self._pressure, self._wind, self.fetch, self._swell = level, pressure, wind, float(fetch), dict(swell or {})
        self.coast = None if coast is None else Coast(coast)
        self.ground = Ground(surface)
        self.average = float(average)
        self.ice = None if ice is None else _made(SeaIce, ice, "ice")
        self.prepare()

    def prepare(self, scenario=None, files: dict | None = None) -> None:
        """Reads files and places the tides in time."""
        def ready(value):
            if scenario is None and isinstance(value, dict) and "file" in value:
                value = {k: v for k, v in value.items() if k != "file"}
            return resolve(value, scenario, files)

        self.level_, self.pressure_ = ready(self._level), ready(self._pressure)
        self.waves = Waves(ready(self._wind), 1e3 * self.fetch, ready(self._swell.get("height", 0.0)), ready(self._swell.get("period", 8.0)))
        amount(self.level_, 0.0)
        if self.ice is not None and scenario is not None:
            self.ice.prepare(scenario, files)

    def covered(self, seconds) -> np.ndarray:
        """Share of the water below ice."""
        return np.zeros(np.shape(seconds)) if self.ice is None else self.ice.share(seconds)

    def state(self, seconds, wavelength: float = 0.19) -> tuple[np.ndarray, np.ndarray]:
        """As :meth:`Waves.state`, with ice."""
        rms, slope = self.waves.state(seconds, wavelength)
        free = 1.0 - self.covered(seconds)
        return rms * free, slope * free**2

    def level(self, seconds) -> np.ndarray:
        """Mean surface [m] against the foot of the antenna."""
        return amount(self.level_, seconds) - 100.0 / (DENSITY * GRAVITY) * (amount(self.pressure_, seconds) - PRESSURE)

    def table(self, seconds) -> dict[str, np.ndarray]:
        """What a retrieval should find, over time."""
        height, period = self.waves.height_and_period(seconds)
        height = height * (1.0 - self.covered(seconds))
        out = {"water_level": self.level(seconds), "wave_height": height, "wave_period": np.where(height > 0.0, period, 0.0)}
        if self._wind != 0.0:
            out["wind"] = np.maximum(amount(self.waves.wind, seconds), 0.0)
        if self.ice is not None:
            out.update(self.ice.table(seconds))
        return out

    def sway(self, surface, seconds) -> np.ndarray:
        """Heights (n, moments) of the random ``surface``, see :meth:`Waves.surface`, in the time before each of the ``seconds`` (n,) over which the receiver averages."""
        number = 8 if self.average > 0.0 else 1
        return surface(np.asarray(seconds)[:, None] - self.average * (np.arange(number) + 0.5) / number)

    def moving(self, wave, power, sine, wavelength: float, seconds, eta) -> np.ndarray:
        """The reflection from the moving surface from that of the calm one, ``wave`` (n,).

        ``power`` (n,): mean power of the scattered waves; ``sine`` of the elevation; ``eta`` (n, moments): from :meth:`sway`.
        """
        s = self.state(seconds, wavelength)[0]
        depth = 4.0 * np.pi / wavelength * s * sine
        regular = np.exp(-0.5 * depth**2)
        change = np.mean(np.exp(1j * depth[:, None] * eta), axis=1) - regular
        if self.average > 0.0:
            # the mean over so many moments stands for that over the whole time, if the wave changes faster than from one moment to the next
            changing = self.waves.height_and_period(seconds)[1] / (2.0 * np.pi) / np.maximum(depth, 1e-6)
            change = change * np.minimum(1.0, np.sqrt(np.sqrt(2.0 * np.pi) * changing * eta.shape[1] / self.average))
        size = np.sqrt(np.maximum(-np.expm1(-(depth**2)), 1e-30))
        middle = np.where(np.abs(wave) > 1e-12, wave / np.maximum(np.abs(wave), 1e-12), 1.0)
        return regular * wave + np.where(depth > 1e-6, np.sqrt(np.maximum(power, 0.0)) * change / size, 0.0) * middle


def glitter(reflector, elevation, azimuth, height, wavelength: float, rms, slope, seen=None, rings: int = 48, sides: int = 40) -> np.ndarray:
    """Mean power (n,) of the waves that a rough level surface scatters towards the antenna, relative to the direct wave.

    ``height`` (n,) [m] of the antenna above the surface, ``rms`` (n,) [m] and mean square ``slope`` (n,) of the surface; ``reflector``: a
    :class:`pygnsssim.environment.relief.Reflector` whose first cover is the surface; ``seen(which, x, y)``: weight of the places (x, y) for this direction.
    """
    n = len(elevation)
    out = np.zeros(n)
    use = np.flatnonzero((np.asarray(rms) > 1e-6) & (np.asarray(height) > 0.0) & (np.asarray(elevation) > 1e-3))
    if not use.size:
        return out
    e, a, h, s2, m2 = (np.asarray(v, dtype=float)[use] for v in (elevation, azimuth, height, rms, slope))
    s2 = s2**2
    k = 2.0 * np.pi / wavelength
    # places in a polar grid around the foot, finer near the direction of the satellite: distance from 0.05 to 60 times that of the point of reflection
    u = np.linspace(np.log(0.05), np.log(60.0), rings + 1)
    edge = np.exp(u)
    w = np.linspace(-1.0, 1.0, sides + 1)
    for j in range(use.size):
        far = h[j] / np.tan(e[j]) + 0.3 * h[j]
        r = far * np.sqrt(edge[1:] * edge[:-1])
        width = max(0.35 * np.sin(e[j]), 0.02)
        turn = width * np.sinh(w * np.arcsinh(np.pi / width))
        middle = width * np.sinh(0.5 * (w[1:] + w[:-1]) * np.arcsinh(np.pi / width))
        area = (0.5 * far**2 * (edge[1:] ** 2 - edge[:-1] ** 2))[:, None] * np.diff(turn)
        x, y = r[:, None] * np.sin(a[j] + middle), r[:, None] * np.cos(a[j] + middle)
        x, y, area = x.ravel(), y.ravel(), area.ravel()
        d = np.sqrt(x * x + y * y + h[j] ** 2)
        to = np.array([np.cos(e[j]) * np.sin(a[j]), np.cos(e[j]) * np.cos(a[j]), np.sin(e[j])])
        back = np.column_stack([-x / d, -y / d, h[j] / d])
        q = to + back
        size = np.sum(q * q, axis=1)
        flat = q[:, 0] ** 2 + q[:, 1] ** 2
        # correlation length of a surface with a normal correlation and these variances of height and slope
        length2 = 4.0 * s2[j] / m2[j]
        power = _scattered(k * k * q[:, 2] ** 2 * s2[j], k * k * flat * length2) * np.pi * length2
        keep = np.flatnonzero(power * area > 1e-12 * np.max(power * area))
        weight = 1.0 if seen is None else seen(use[j], x[keep], y[keep])
        response = reflector.response_to(to, back[keep], q[keep] / np.sqrt(size[keep])[:, None], wavelength)
        front = (k / (4.0 * np.pi)) ** 2 * np.abs(response) ** 2 * (size[keep] / q[keep, 2]) ** 2 / d[keep] ** 2
        out[use[j]] = np.sum(front * area[keep] * power[keep] * weight)
    return out
