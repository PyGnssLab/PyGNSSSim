"""What lies on the ground and on the sea and changes over days and months: plants, snow, sea ice.

Plants
    A canopy of the height h holds W kg of water per square metre.  With the share M of water in the weight of the fresh plants and their density r, matter of plants
    fills the part ``v = W / (M r h)`` of the volume, less in the upper part of the canopy.  If this matter were spread evenly, the refractive index would be
    ``1 + v (sqrt(e_v) - 1)`` with the permittivity e_v of the matter (ITU-R P.527).  Its imaginary part gives an attenuation of the power by ``exp(-b W / sin(e))`` with
    b = 0.116 m^2/kg, as radiometers find it, 0.11 +- 0.03 (Jackson and Schmugge, 1991, as given by Gao et al., 2022).

    For the reflection near the horizon this is not enough.  The relations that the program gnssrefl uses for observations, between the weight of the plants and the
    amplitude of the oscillation of the strength, and between amplitude and phase, need an attenuation 2.5 times as large and hardly any delay of the wave; an even layer
    would change the phase in the wrong direction.  ``loss = 2.5`` and ``delay = 0`` are therefore the defaults: factors of both parts of the index that fit published
    results, not a theory.  ``loss = 1``, ``delay = 1`` is the even layer.
Snow
    Depth, density and water in the snow are given, or follow from temperature and precipitation with the usual model of degree days (Forthman et al., 2026, after
    Staudinger et al., 2014): below 0 deg C precipitation is snow, and water in the snow freezes again; above, ``3 mm`` melt for each degree and day.  The snow holds
    water up to a tenth of its weight.  New snow has 100 kg/m^3; its density approaches 300 kg/m^3 with ``exp(-0.24 t)``, t in days (Verseghy, 1991, as given by
    Mocko and Sud, 2000).
Sea ice
    Its thickness is given, or follows from the sum F of the degrees below the freezing point over the days, ``0.0133 F^0.58`` metres (Lebedev, 1938, as given by
    Onarheim et al., 2024).  When it is warmer F falls again, which is only a rough description of melting.  Ice floats: its surface, or that of the snow on it, is above
    the water by the part that the densities demand.

All layers reflect together: waves from every boundary, with their way through the layers and their losses, add up (:func:`pygnsssim.environment.terrain.stack`).  Snow
and ice are not equally thick everywhere (``uneven``), so that the waves from below them are weaker than in an ideal layer.

References
----------
* ITU-R P.527 (2021): permittivity of plants, snow, sea ice
* Jackson and Schmugge (1991), Gao et al. (2022): attenuation by plants
* Forthman et al. (2026), Staudinger et al. (2014): degree days
* Verseghy (1991), Mocko and Sud (2000): density of snow
* Lebedev (1938), Onarheim et al. (2024): growth of sea ice
* Zavorotny et al. (2010): reflection from layers

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab.constants import C

from .surfaces import dry_snow, ice, sea_ice, vegetation
from .terrain import SINES, Ground, amount, later, stack

DAY = 86400.0
#: layers are computed for moments with this distance [s]
MOMENT = 600.0
#: freezing point of sea water [deg C], densities of sea water, sea ice and pure ice [kg/m^3]
FREEZING, SEA, FLOE, ICE = -1.8, 1025.0, 917.0, 917.0


def _number(value, seconds) -> float:
    return float(amount(value, np.asarray(float(seconds))))


class Seasonal:
    """Something whose amounts may come from files or tidal constituents."""

    #: attributes that are amounts
    AMOUNTS: tuple = ()

    def prepare(self, scenario, files: dict | None = None) -> None:
        """Reads the files of the amounts."""
        from .water import resolve

        for name in self.AMOUNTS:
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, resolve(value, scenario, files))


class Canopy(Seasonal):
    """Plants on the ground.

    ``height`` [m] and ``water`` [kg/m^2]: amounts that may grow; ``moisture``: share of water in the weight of the fresh plants; ``density`` [kg/m^3] of fresh plant
    matter; ``temperature`` [deg C], an amount; ``top``: part of the height in which the canopy becomes thin; ``loss``, ``delay``: attenuation and delay of the waves in
    units of those of an even layer, see above.
    """

    AMOUNTS = "height_", "water_", "temperature"

    def __init__(self, height=0.3, water=0.5, moisture: float = 0.7, density: float = 600.0, temperature=15.0, top: float = 0.3,
                 loss: float = 2.5, delay: float = 0.0):
        self.loss, self.delay = float(loss), float(delay)
        self.height_, self.water_, self.moisture, self.density, self.temperature, self.top = height, water, float(moisture), float(density), temperature, float(top)
        if not 0.05 <= self.moisture <= 0.7 or self.density <= 0.0 or not 0.0 <= self.top <= 1.0:
            raise ValueError("canopy: moisture between 0.05 and 0.7, a positive density, and top between 0 and 1 are needed")
        amount(later(height), 0.0), amount(later(water), 0.0)

    def height(self, seconds) -> np.ndarray:
        return np.maximum(amount(self.height_, seconds), 0.0)

    def water(self, seconds) -> np.ndarray:
        return np.where(self.height(seconds) > 1e-3, np.maximum(amount(self.water_, seconds), 0.0), 0.0)

    def layers(self, wavelength: float, seconds: float, buried: float = 0.0) -> list[tuple]:
        """(permittivity, thickness) from the top down to the ground, or to the snow that buries the lowest ``buried`` metres."""
        h, w = float(self.height(seconds)), float(self.water(seconds))
        if h - buried < 0.005 or w <= 0.0:
            return []
        number = int(np.clip(np.ceil((h - buried) / 0.02), 4, 60))
        step = (h - buried) / number
        z = h - step * (np.arange(number) + 0.5)
        shape = np.minimum(1.0, (h - z) / max(self.top * h, 1e-9)) / (1.0 - 0.5 * self.top)
        filled = np.minimum(w / (self.moisture * self.density * h) * shape, 1.0)
        matter = np.sqrt(complex(vegetation(C / wavelength / 1e9, self.moisture, _number(self.temperature, seconds))))
        index = 1.0 + filled * (self.delay * (matter.real - 1.0) + 1j * self.loss * matter.imag)
        return [(complex(n * n), step) for n in index]


class Snow(Seasonal):
    """Snow on the land.

    Either ``depth`` [m], ``density`` [kg/m^3] without liquid water, and ``wetness``, the share of the volume that liquid water fills; amounts.  Or ``precipitation``
    [mm/h] and ``temperature`` [deg C] of the air, amounts, from which the snow is computed hour by hour from the beginning of the campaign, with ``start`` [kg/m^2] of
    snow at first, ``melt`` [mm per degree and day], ``refreeze``, ``holding`` and ``density`` of the snow at first.  ``uneven`` [m]: standard deviation of the depth.
    """

    AMOUNTS = "depth_", "density_", "wetness_", "temperature", "precipitation"

    def __init__(self, depth=None, density=None, wetness=0.0, temperature=None, precipitation=None, start: float = 0.0, melt: float = 3.0, refreeze: float = 0.05,
                 holding: float = 0.1, uneven: float = 0.02):
        self.uneven = float(uneven)
        self.given = precipitation is None
        if self.given == (depth is None):
            raise ValueError("snow: give either its depth, or precipitation and temperature")
        if not self.given and temperature is None:
            raise ValueError("snow: precipitation needs the temperature of the air")
        self.depth_, self.density_, self.wetness_ = depth, 250.0 if density is None else density, wetness
        self.temperature, self.precipitation = -5.0 if temperature is None else temperature, precipitation
        self.start, self.melt, self.refreeze, self.holding = float(start), float(melt), float(refreeze), float(holding)
        self._run: np.ndarray | None = None

    def _until(self, last: float) -> np.ndarray:
        """Rows [seconds, depth, dry density, wetness, weight of all water] for every hour."""
        if self._run is not None and self._run[-1, 0] >= last:
            return self._run
        hours = np.arange(0.0, max(last, 0.0) / 3600.0 + 25.0)
        t = 3600.0 * hours
        warm, rain = amount(self.temperature, t), np.maximum(amount(self.precipitation, t), 0.0)
        frozen, liquid = self.start, 0.0
        density = _number(self.density_, 0.0)
        out = np.empty((t.size, 5))
        for i in range(t.size):
            depth = frozen / density if frozen > 1e-6 else 0.0
            wet = min(liquid / (1000.0 * depth), 0.4) if depth > 1e-4 else 0.0
            out[i] = t[i], depth, density, wet, frozen + liquid
            if warm[i] < 0.0:
                again = min(liquid, self.refreeze * self.melt * -warm[i] / 24.0)
                liquid -= again
                if frozen + again > 1e-9:
                    # freezing water fills the snow without changing its depth, new snow lies on it
                    density = min((frozen + again) / depth, ICE) if depth > 1e-4 else 100.0
                frozen += again
                if rain[i] > 0.0:
                    density = (frozen + rain[i]) / (frozen / density + rain[i] / 100.0)
                    frozen += rain[i]
            else:
                gone = min(frozen, self.melt * warm[i] / 24.0)
                frozen -= gone
                liquid = min(liquid + gone + rain[i], self.holding * frozen)
            if density < 300.0:
                density = (density - 300.0) * np.exp(-0.24 / 24.0) + 300.0
        self._run = out
        return out

    def table(self, seconds) -> dict[str, np.ndarray]:
        """Depth [m], density of the dry snow [kg/m^3], wetness, and weight of the water in all forms [kg/m^2]."""
        s = np.asarray(seconds, dtype=float)
        if self.given:
            depth, density = np.maximum(amount(self.depth_, s), 0.0), np.clip(amount(self.density_, s), 30.0, ICE)
            wet = np.clip(amount(self.wetness_, s), 0.0, 0.4) * (depth > 0.0)
            return {"depth": depth, "density": density, "wetness": wet, "water": depth * (density + 1000.0 * wet)}
        run = self._until(float(np.max(s, initial=0.0)))
        return {name: np.interp(s, run[:, 0], run[:, i]) for i, name in enumerate(("depth", "density", "wetness", "water"), 1)}

    def depth(self, seconds) -> np.ndarray:
        return self.table(seconds)["depth"]

    def layers(self, wavelength: float, seconds: float) -> list[tuple]:
        now = {name: float(v) for name, v in self.table(seconds).items()}
        if now["depth"] < 1e-3:
            return []
        cold = 0.0 if now["wetness"] > 0.0 else min(_number(self.temperature, seconds), 0.0)
        return [(complex(dry_snow(C / wavelength / 1e9, now["density"] / 1000.0, max(cold, -60.0), now["wetness"])), now["depth"], self.uneven)]


class Covering:
    """Reflection coefficients of a ground with plants and snow, against the surface of the snow, or of the ground without snow."""

    def __init__(self, ground: Ground, canopy: Canopy | None = None, snow: Snow | None = None):
        self.ground, self.canopy, self.snow = ground, canopy, snow
        self._known: dict = {}

    def coefficients(self, sine, wavelength: float, time) -> tuple[np.ndarray, np.ndarray]:
        """Both coefficients for arrays (n,) of the sine of the grazing angle and of the time [s]."""
        if self.canopy is None and self.snow is None:
            return self.ground.coefficients(sine, wavelength, time)
        s, moments = np.asarray(sine, dtype=float), np.round(np.broadcast_to(time, np.shape(sine)) / MOMENT).astype(int)
        out = np.empty((2, s.size), dtype=complex)
        k = 2.0 * np.pi / wavelength
        for moment in np.unique(moments):
            use = moments == moment
            above, grid, horizontal, vertical = self._table(int(moment), wavelength)
            # the upper side of the plants is nearer to the antenna than the surface that the coefficients refer to
            nearer = np.exp(2j * k * above * s[use])
            out[0, use], out[1, use] = np.interp(s[use], grid, horizontal) * nearer, np.interp(s[use], grid, vertical) * nearer
        return out[0], out[1]

    def _table(self, moment: int, wavelength: float) -> tuple:
        key = moment, round(C / wavelength)
        if key not in self._known:
            t = moment * MOMENT
            snow = [] if self.snow is None else self.snow.layers(wavelength, t)
            deep = sum(layer[1] for layer in snow)
            plants = [] if self.canopy is None else self.canopy.layers(wavelength, t, deep)
            above = sum(layer[1] for layer in plants)
            soil, below = self.ground.profile(wavelength, t)
            # the waves of the lowest boundary turn against those of the highest one: steps of an eighth of a radian
            grid = np.union1d(SINES, np.linspace(0.0, 1.0, int(4.0 * np.pi / wavelength * (above + 1.4 * deep) / 0.125) + 2))
            if len(self._known) > 4000:
                self._known.clear()
            self._known[key] = (above, grid, *stack(grid, wavelength, [*plants, *snow, *soil], below))
        return self._known[key]


class SeaIce(Seasonal):
    """Ice on water.

    ``thickness`` [m], an amount; or ``temperature`` [deg C] of the air, an amount, from which it grows since the beginning of the campaign, with ``start`` [degree days]
    at first.  ``share``: part of the water that is covered, an amount; ``kind``: ``"columnar"``, ``"frazil"``, ``"old"`` or ``"fresh"`` (lakes); ``cold`` [deg C]:
    temperature of the ice, default: the mean of the air during the last day and the water, or -5; ``snow`` [m] on the ice, an amount, with ``density`` [kg/m^3];
    ``roughness`` [m] of the upper side; ``uneven``: standard deviation of the thickness in parts of it.
    """

    AMOUNTS = "thickness_", "temperature", "share_", "cold", "snow"

    def __init__(self, thickness=None, temperature=None, start: float = 0.0, share=1.0, kind: str = "columnar", cold=None, snow=0.0, density: float = 300.0,
                 roughness: float = 0.0, uneven: float = 0.1):
        self.uneven = float(uneven)
        if (thickness is None) == (temperature is None):
            raise ValueError("ice: give either its thickness or the temperature of the air")
        if kind not in ("columnar", "frazil", "old", "fresh"):
            raise ValueError(f"ice: kind {kind!r}; 'columnar', 'frazil', 'old' or 'fresh'")
        self.thickness_, self.temperature, self.start, self.share_, self.kind = thickness, temperature, float(start), share, kind
        self.cold, self.snow, self.density, self.roughness = cold, snow, float(density), float(roughness)
        self.freezing = 0.0 if kind == "fresh" else FREEZING
        self._run: np.ndarray | None = None
        self._known: dict = {}

    def thickness(self, seconds) -> np.ndarray:
        s = np.asarray(seconds, dtype=float)
        if self.thickness_ is not None:
            return np.maximum(amount(self.thickness_, s), 0.0)
        last = float(np.max(s, initial=0.0))
        if self._run is None or self._run[-1, 0] < last:
            t = np.arange(0.0, last + 25 * 3600.0, 3600.0)
            total, sums = self.start, np.empty(t.size)
            for i, warm in enumerate(amount(self.temperature, t)):
                sums[i] = total
                total = max(total + (self.freezing - warm) / 24.0, 0.0)
            self._run = np.column_stack([t, sums])
        return 0.0133 * np.interp(s, self._run[:, 0], self._run[:, 1]) ** 0.58

    def share(self, seconds) -> np.ndarray:
        """Part of the water that is covered."""
        return np.where(self.thickness(seconds) > 1e-3, np.clip(amount(self.share_, seconds), 0.0, 1.0), 0.0)

    def freeboard(self, seconds) -> np.ndarray:
        """Height [m] of the upper side, with snow, above the water."""
        h, snow = self.thickness(seconds), np.maximum(amount(self.snow, seconds), 0.0)
        water = 1000.0 if self.kind == "fresh" else SEA
        return h * (1.0 - FLOE / water) + snow * (1.0 - self.density / water)

    def _cold(self, seconds: float) -> float:
        if self.cold is not None:
            return _number(self.cold, seconds)
        if self.temperature is None:
            return -5.0
        day = float(np.mean(amount(self.temperature, seconds - 3600.0 * np.arange(24.0))))
        return 0.5 * (min(day, self.freezing) + self.freezing)

    def coefficients(self, sine, wavelength: float, time, water: Ground) -> tuple[np.ndarray, np.ndarray]:
        """As for :class:`Covering`, against the level of the water."""
        s, moments = np.asarray(sine, dtype=float), np.round(np.broadcast_to(time, np.shape(sine)) / MOMENT).astype(int)
        out = np.zeros((2, s.size), dtype=complex)
        k, f = 2.0 * np.pi / wavelength, C / wavelength / 1e9
        for moment in np.unique(moments):
            use, t, key = moments == moment, moment * MOMENT, (int(moment), round(C / wavelength))
            if key not in self._known:
                h, snow, cold = float(self.thickness(t)), max(_number(self.snow, t), 0.0), self._cold(t)
                layers = [(complex(dry_snow(f, self.density / 1000.0, min(cold, 0.0))), snow, 0.1 * snow)] if snow > 1e-3 else []
                if h > 1e-3:
                    e = (ice(f, min(cold, 0.0)),) * 2 if self.kind == "fresh" else sea_ice(f, h, cold, self.kind)
                    e = tuple(complex(v) for v in e)
                    layers.append((e, h, self.uneven * h))
                grid = np.union1d(SINES, np.linspace(0.0, 1.0, int(4.0 * np.pi / wavelength * (2.0 * h + 1.4 * snow) / 0.125) + 2))
                if len(self._known) > 4000:
                    self._known.clear()
                self._known[key] = (float(self.freeboard(t)), grid, *stack(grid, wavelength, layers, complex(water.profile(wavelength, t)[1])))
            up, grid, horizontal, vertical = self._known[key]
            nearer = np.exp(2j * k * up * s[use] - 0.5 * (2.0 * k * self.roughness * s[use]) ** 2)
            out[0, use], out[1, use] = np.interp(s[use], grid, horizontal) * nearer, np.interp(s[use], grid, vertical) * nearer
        return out[0], out[1]

    def table(self, seconds) -> dict[str, np.ndarray]:
        return {"ice_thickness": self.thickness(seconds), "ice_share": self.share(seconds), "ice_snow": np.maximum(amount(self.snow, seconds), 0.0)}
