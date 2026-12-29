"""Delays in the troposphere and in the ionosphere.

The models themselves are those of pygnsslab; this module applies them to all links.

Troposphere
    The delay is the same for code and phase and for all frequencies.  ``niell``: standard atmosphere with the zenith delays of
    Saastamoinen and the mapping functions of Niell, needs no file; ``gpt3``, ``vmf3``: see :mod:`pygnsslab.models`.

Ionosphere, first order
    The group delay 40.3 TEC / f^2 is added to the code and subtracted from the phase.  ``klobuchar``: the broadcast model;
    ``ionex``: maps of the vertical electron content; ``nequick``: electron density in three dimensions, see :mod:`pygnsssim.propagation.nequick`.

Ionosphere, second order
    The magnetic field of the Earth adds a term with 1 / f^3, some millimetres to centimetres.  It does not vanish in the ionosphere-free
    combination.  Computed from the maps and the IGRF-14 field: ``+ 2 s / f^3`` for the code, ``- s / f^3`` for the phase.

References
----------
* Saastamoinen (1972), Davis et al. (1985), Niell (1996), Landskron and Boehm (2018a, 2018b): troposphere
* Klobuchar (1987), IS-GPS-200N (2022), figure 20-4: broadcast ionosphere
* Schaer et al. (1998): IONEX maps, single-layer mapping function
* Petit and Luzum (2010), IERS Conventions, section 9.4.1: second-order ionosphere

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import K_IONO
from pygnsslab.coords import ecef_to_geodetic, geodetic_to_ecef
from pygnsslab.models.ionosphere import SecondOrderIonosphere, klobuchar
from pygnsslab.models.troposphere import NiellModel, model_delay

from ..effects import Contribution, Effect, register


@register("troposphere")
class Troposphere(Effect):
    """Slant delay of the neutral atmosphere, from the model that the scenario names."""

    def __init__(self, model="niell", zenith_scale: float = 1.0):
        self.model, self.zenith_scale = model, float(zenith_scale)

    def prepare(self, world, receiver) -> None:
        self._model = NiellModel() if self.model == "niell" else world.troposphere(self.model)

    def __call__(self, links, random) -> Contribution:
        lat, lon, height = links.geodetic
        out = np.empty(len(links))
        zenith = np.full((links.epochs.size, 2), np.nan)
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start < rows.stop:
                d = model_delay(self._model, links.time_of(k), float(lat[k]), float(lon[k]), float(height[k]),
                                links.elevation[rows], links.azimuth[rows])
                out[rows] = d.total
                zenith[k] = d.zhd, d.zwd
        links.notes["zenith-delay"] = self.zenith_scale * zenith
        return Contribution(code=self.zenith_scale * out, phase=self.zenith_scale * out)


@register("ionosphere")
class Ionosphere(Effect):
    """First-order ionospheric delay: ``model`` "klobuchar", "ionex" or "nequick", multiplied by ``scale``.

    ``coefficients``: the three coefficients of NeQuick G; default: those of the navigation file.
    """

    def __init__(self, model="klobuchar", scale: float = 1.0, coefficients: list | None = None):
        self.model, self.scale, self.coefficients = model, float(scale), coefficients

    def prepare(self, world, receiver) -> None:
        if receiver.orbit is not None and self.model in ("klobuchar", "ionex"):
            raise ValueError(f"ionosphere: {self.model!r} is a thin layer below a receiver in orbit; use model = \"nequick\", or enabled = false")
        if self.model == "klobuchar":
            self._coefficients = world.klobuchar()
        elif self.model == "ionex":
            self._maps = world.ionex()
        elif self.model == "nequick":
            self._nequick = world.nequick()
            if self.coefficients is None:
                known = world.nav.header.iono.get("GAL")
                if known is None:
                    raise ValueError("ionosphere: the navigation file has no coefficients of NeQuick G; give them with 'coefficients'")
                self.coefficients = list(known[:3])
        elif not hasattr(self.model, "delay"):
            raise ValueError(f"unknown ionosphere {self.model!r}: 'klobuchar', 'ionex', 'nequick' or an object with delay")

    def _delay(self, t, lat, lon, azimuth, elevation, f):
        if self.model == "klobuchar":
            return klobuchar(t, lat, lon, azimuth, elevation, *self._coefficients, f)
        if self.model == "ionex":
            return self._maps.slant_delay(t, lat, lon, azimuth, elevation, f)
        return self.model.delay(t, lat, lon, azimuth, elevation, f)

    def content(self, t, receiver: np.ndarray, satellite: np.ndarray) -> np.ndarray:
        """Slant electron content [TECU] of NeQuick G between Earth-fixed positions (n, 3) [m] at the GPS time ``t``."""
        utc = gtime.gpst_to_utc(t)
        month = int(gtime.calendar(utc)[1])
        hours = float(gtime.seconds_of_day(utc)) / 3600.0
        a, b = (np.column_stack([np.degrees(v[0]), np.degrees(v[1]), v[2]]) for v in (ecef_to_geodetic(receiver), ecef_to_geodetic(satellite)))
        return self._nequick.stec(month, hours, self._nequick.ionisation(self.coefficients, a[:, 0], a[:, 1]), a, b)

    def __call__(self, links, random) -> Contribution:
        lat, lon, _ = links.geodetic
        reference = 1575.42e6
        out = np.empty(len(links))
        if self.model == "nequick":
            for k, rows in enumerate(links.rows_of_epoch):
                if rows.start < rows.stop:
                    tec = self.content(links.time_of(k), np.repeat(links.receiver_xyz[k: k + 1], rows.stop - rows.start, axis=0), links.sat_xyz[rows])
                    out[rows] = K_IONO * tec * 1e16 / reference**2
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start < rows.stop and self.model != "nequick":
                out[rows] = self._delay(links.time_of(k), float(lat[k]), float(lon[k]), links.azimuth[rows], links.elevation[rows], reference)
        links.notes["ionosphere-l1"] = self.scale * out
        delay = self.scale * out[:, None] * (reference / links.frequency) ** 2
        return Contribution(code=delay, phase=-delay)


def vertical_content(effect: Ionosphere, t, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Vertical electron content [TECU] of the model of an ionosphere effect at latitudes and longitudes [rad]."""
    if effect.model == "nequick":
        low, high = (geodetic_to_ecef(lat, lon, np.full(lat.size, h)) for h in (0.0, 2.02e7))
        return effect.scale * effect.content(t, low, high)
    f = 1575.42e6
    if effect.model == "ionex":
        return effect.scale * effect._maps.vtec(t, lat, lon)
    up = np.array([np.pi / 2.0])
    delay = np.array([float(np.ravel(effect._delay(t, float(a), float(b), np.zeros(1), up, f))[0]) for a, b in zip(lat, lon, strict=True)])
    return effect.scale * delay * f**2 / (K_IONO * 1e16)


@register("ionosphere-second-order")
class IonosphereSecondOrder(Effect):
    """Second-order effect of the ionosphere from maps of the electron content and the magnetic field."""

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    def prepare(self, world, receiver) -> None:
        self._model = SecondOrderIonosphere(world.ionex(), world.scenario.epochs)

    def __call__(self, links, random) -> Contribution:
        s = np.empty(len(links))
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start < rows.stop:
                s[rows] = self._model(links.time_of(k), links.receiver_xyz[k], links.direction[rows])
        value = self.scale * s[:, None] / links.frequency**3
        return Contribution(code=2.0 * value, phase=-value)
