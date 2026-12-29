"""Delays in the troposphere and in the ionosphere.

The models themselves are those of pygnsslab; this module applies them to all links.

Troposphere
    The delay is the same for code and phase and for all frequencies.  ``niell``: standard atmosphere with the zenith delays of
    Saastamoinen and the mapping functions of Niell, needs no file; ``gpt3``, ``vmf3``: see :mod:`pygnsslab.models`.

Ionosphere, first order
    The group delay 40.3 TEC / f^2 is added to the code and subtracted from the phase.  ``klobuchar``: the broadcast model;
    ``ionex``: maps of the vertical electron content.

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
    """First-order ionospheric delay from a map or from the broadcast model."""

    def __init__(self, model="klobuchar", scale: float = 1.0):
        self.model, self.scale = model, float(scale)

    def prepare(self, world, receiver) -> None:
        if self.model == "klobuchar":
            self._coefficients = world.klobuchar()
        elif self.model == "ionex":
            self._maps = world.ionex()
        elif not hasattr(self.model, "delay"):
            raise ValueError(f"unknown ionosphere {self.model!r}: 'klobuchar', 'ionex' or an object with delay")

    def _delay(self, t, lat, lon, azimuth, elevation, f):
        if self.model == "klobuchar":
            return klobuchar(t, lat, lon, azimuth, elevation, *self._coefficients, f)
        if self.model == "ionex":
            return self._maps.slant_delay(t, lat, lon, azimuth, elevation, f)
        return self.model.delay(t, lat, lon, azimuth, elevation, f)

    def __call__(self, links, random) -> Contribution:
        lat, lon, _ = links.geodetic
        reference = 1575.42e6
        out = np.empty(len(links))
        for k, rows in enumerate(links.rows_of_epoch):
            if rows.start < rows.stop:
                out[rows] = self._delay(links.time_of(k), float(lat[k]), float(lon[k]), links.azimuth[rows], links.elevation[rows], reference)
        links.notes["ionosphere-l1"] = self.scale * out
        delay = self.scale * out[:, None] * (reference / links.frequency) ** 2
        return Contribution(code=delay, phase=-delay)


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
