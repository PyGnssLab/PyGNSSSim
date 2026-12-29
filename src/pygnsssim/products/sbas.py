"""Messages of a satellite-based augmentation system (SBAS) for users of GPS L1 C/A: corrections of orbits and clocks, and a grid of the ionosphere.

Every second a geostationary satellite sends 250 bits: a preamble, the type, 212 bits of data and a checksum.  The types made here:

=======  =====================================================================================================
type     content
=======  =====================================================================================================
1        mask: the satellites that are corrected, and their order
2 to 5   fast corrections of the ranges and the indicators of their accuracy (UDREI), 13 satellites each
7        degradation of the fast corrections
18       mask of the grid points of the ionosphere
25       corrections of the ephemerides (position and clock) of one issue, four satellites each
26       vertical delay at the grid points, and the indicators of its accuracy (GIVEI), 15 points each
63       nothing
=======  =====================================================================================================

The corrections are the difference between the products of the simulation and the broadcast ephemerides for a user of L1 C/A with the group delay of the message.
A satellite with a fault whose ``alert`` has come gets the indicator 15, "do not use".  A ranging signal of the geostationary satellite is not simulated.

The file ``.sbs`` has the form that RTKLIB reads: week, second, number of the geostationary satellite, type, and the first 226 bits.

References
----------
* Takasu (2013) and the open source of RTKLIB (``sbas.c``): layout of the messages, grid of the ionosphere, variances of the indicators.  The standard
  of RTCA itself (DO-229) is not open and was not consulted
* Porras Sánchez and Pisonero Berges (2006): purpose of the messages

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C

from ..space.faults import faults_of
from .rtcm import Bits, crc24q
from .stream import Corrections

#: variances [m^2] of the indicators UDREI 0 to 13 and GIVEI 0 to 14
UDRE = (0.052, 0.0924, 0.1444, 0.283, 0.4678, 0.8315, 1.2992, 1.8709, 2.5465, 3.326, 5.1968, 20.7870, 230.9661, 2078.695)
GIVE = (0.0084, 0.0333, 0.0749, 0.1331, 0.2079, 0.2994, 0.4075, 0.5322, 0.6735, 0.8315, 1.1974, 1.8709, 3.326, 20.787, 187.0826)
_PREAMBLE = (0x53, 0x9A, 0xC6)
#: metres of vertical delay on L1 for one TECU
_DELAY = 40.3e16 / 1575.42e6**2


#: kinds of the eight meridians of every band: 1 and 4 have a point near a pole more than 3, 2 ends at 55 degrees
_MERIDIANS = ("12323232", "42323232", "32123232", "32423232", "32321232", "32324232", "32323212", "32323242", "32323232")


def _latitudes() -> dict[str, list[int]]:
    inner = list(range(-55, 56, 5))
    wide = [-75, -65, *inner, 65, 75]
    return {"2": inner, "3": wide, "1": [*wide, 85], "4": [-85, *wide]}


def grid(band: int) -> list[tuple[int, int]]:
    """Latitude and longitude [deg] of the grid points of a band 0 to 8, in the order of the mask."""
    if not 0 <= band <= 8:
        raise ValueError("SBAS: the bands of the grid between 85 degrees south and north have the numbers 0 to 8")
    lats = _latitudes()
    return [(lat, -180 + 40 * band + 5 * i) for i, kind in enumerate(_MERIDIANS[band]) for lat in lats[kind]]


def message(kind: int, data: Bits, preamble: int) -> bytes:
    """250 bits, filled up with zeros to 32 bytes."""
    if data._length > 212:
        raise ValueError("an SBAS message has 212 bits of data")
    value = ((preamble << 6 | kind) << data._length | data._value) << (212 - data._length)
    return ((value << 24 | crc24q(value.to_bytes(29, "big"))) << 6).to_bytes(32, "big")


class SbasCorrections(Corrections):
    """SBAS messages of a simulation.

    ``udre``, ``give`` [m]: standard deviations that the indicators state; ``area``: south, north, west, east [deg] of the grid, default: 15 degrees to the
    south and north and 20 to the west and east of the first receiver.
    """

    def __init__(self, simulation, udre: float = 0.5, give: float = 0.5, area: list | None = None):
        super().__init__(simulation, 6.0, 120.0)
        self.scenario = simulation.scenario
        self.satellites = sorted(s for s in self.satellites if s[0] == "G" and int(s[1:]) <= 37)
        if not self.satellites:
            raise ValueError("SBAS: the scenario has no GPS satellites")
        self._udrei = next((i for i, v in enumerate(UDRE) if v >= udre**2), 13)
        self._givei = next((i for i, v in enumerate(GIVE) if v >= give**2), 14)
        self.faults = faults_of(self.scenario, simulation.world.satellites)
        self._long: dict[str, tuple] = {}
        self.effect = self._ionosphere(simulation)
        if area is None:
            lat, lon, _ = simulation.first.truth.links.geodetic
            lat, lon = np.degrees(lat[0]), np.degrees(lon[0])
            area = [lat - 15, lat + 15, lon - 20, lon + 20]
        south, north, west, east = (float(v) for v in area)
        self.points = {}
        if self.effect is not None:
            for band in range(9):
                index = [i for i, (a, b) in enumerate(grid(band)) if south <= a <= north and (b - west) % 360.0 <= (east - west)]
                if index:
                    self.points[band] = index
        self._list = self._schedule()

    def _ionosphere(self, simulation):
        from ..effects import create

        options = simulation.scenario.effect_options(simulation.scenario.receivers[0])
        if "ionosphere" not in options:
            return None
        effect = create("ionosphere", options["ionosphere"])
        effect.prepare(simulation.world, simulation.scenario.receivers[0])
        return effect

    # ---- corrections ----------------------------------------------------------------
    def _differences(self, t) -> dict[str, tuple[int, np.ndarray, float]]:
        """Satellite -> issue of the ephemeris, position [m] (3,) and clock [m] to be added, for a user of L1 C/A."""
        issues = {s: self.issue(s, t) for s in self.satellites}
        names = [s for s, k in issues.items() if k is not None]
        if not names:
            return {}
        p0, _, c0, p1, c1 = self._states(names, t, 0.0)
        out = {}
        for i, s in enumerate(names):
            clock = C * (c1[i] - c0[i])
            if self._com and self.products.bias is not None:
                value = self.products.bias.find_code_osb(s, "C1C", t, "strict")[0]
                row = self.broadcast._select(s, t)
                if value is None:
                    continue
                clock += C * float(self.world.nav["G"]["tgd"][row]) - value
            if np.isfinite(p1[i]).all() and np.isfinite(clock):
                out[s] = issues[s], p1[i] - p0[i], float(clock)
        return out

    def _indicator(self, sat: str, t) -> int:
        seconds = float((t - self.scenario.epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        for f in self.faults:
            if f.alert is not None and f.concerns(sat) and f.start + f.alert <= seconds < f.start + f.duration:
                return 15
        return self._udrei

    # ---- messages -------------------------------------------------------------------
    def _schedule(self) -> list[tuple]:
        """Order of the messages; fast corrections come every 6 seconds."""
        blocks = range((len(self.satellites) + 12) // 13)
        slow = [(1,), (7,), *((25, i) for i in range((len(self.satellites) + 3) // 4))]
        for band, points in self.points.items():
            slow += [(18, band), *((26, band, i) for i in range((len(points) + 14) // 15))]
        fast, out, i = [(2 + b, b) for b in blocks], [(1,)], 0
        while i < len(slow):
            out += fast
            out += slow[i: i + max(6 - len(fast), 1)]
            i += max(6 - len(fast), 1)
        return out

    def at(self, t) -> tuple[int, bytes]:
        """Type and bits of the message that is sent in the second ``t``."""
        second = int(round(float(gtime.seconds_of_day(t))))
        entry = self._list[second % len(self._list)]
        kind = entry[0]
        now = self._differences(t) if kind in (2, 3, 4, 5, 25) else {}
        if kind == 1:
            b = Bits()
            for i in range(1, 211):
                b.unsigned(f"G{i:02d}" in self.satellites, 1)
            b.unsigned(0, 2)
        elif kind in (2, 3, 4, 5):
            names = self.satellites[13 * entry[1]: 13 * entry[1] + 13]
            b, marks = Bits().unsigned(0, 2).unsigned(0, 2), []
            for i in range(13):
                value, mark = 0.0, 14
                if i < len(names) and names[i] in now:
                    s = names[i]
                    issue, place, clock = now[s]
                    # what the long-term correction, as it was sent, leaves over
                    sent = self._long.get(s)
                    if sent is not None and sent[0] == issue:
                        value, mark = clock - sent[2], self._indicator(s, t)
                    if abs(value) > 255.0:
                        value, mark = 0.0, 15
                b.signed(round(value / 0.125), 12)
                marks.append(mark)
            for m in marks:
                b.unsigned(m, 4)
        elif kind == 7:
            b = Bits().unsigned(0, 4).unsigned(0, 2).unsigned(0, 2)
            for _ in range(51):
                b.unsigned(0, 4)
        elif kind == 25:
            # programs stop at an empty place: the satellites that are known fill all places
            b, names = Bits(), [s for s in self.satellites if s in now]
            for half in range(2):
                b.unsigned(0, 1)
                for i in range(2):
                    self._long_term(b, names[(4 * entry[1] + 2 * half + i) % len(names)] if names else None, now)
                b.unsigned(0, 2).unsigned(0, 1)
        elif kind == 18:
            band = entry[1]
            b = Bits().unsigned(len(self.points), 4).unsigned(band, 4).unsigned(0, 2)
            for i in range(201):
                b.unsigned(i in self.points[band], 1)
        else:
            band, block = entry[1:]
            index, places = self.points[band][15 * block: 15 * block + 15], grid(band)
            lat, lon = np.radians(np.array([places[i] for i in index], dtype=float)).T
            from ..propagation.atmosphere import vertical_content

            delay = vertical_content(self.effect, t, lat, lon) * _DELAY
            b = Bits().unsigned(band, 4).unsigned(block, 4)
            for i in range(15):
                known = i < len(index) and np.isfinite(delay[i]) and 0.0 <= delay[i] < 63.8
                b.unsigned(round(delay[i] / 0.125) if known else 511, 9).unsigned(self._givei if known else 15, 4)
            b.unsigned(0, 2)
        return kind, message(kind, b, _PREAMBLE[second % 3])

    def _long_term(self, b: Bits, sat: str | None, now: dict) -> None:
        if sat is None:
            b.unsigned(0, 51)
            return
        issue, place, clock = now[sat]
        unit = C / 2.0**31
        ok = np.abs(place).max() < 31.8
        steps = [round(v / 0.125) for v in place] if ok else [0, 0, 0]
        af0 = int(np.clip(round(clock / unit), -511, 511))
        b.unsigned(self.satellites.index(sat) + 1, 6).unsigned(issue, 8)
        for v in steps:
            b.signed(v, 9)
        b.signed(af0, 10)
        if ok:
            self._long[sat] = issue, 0.125 * np.array(steps), af0 * unit


def write_sbas(path, simulation, satellite: int = 120, lead: float = 360.0, **options) -> Path:
    """The messages as a file for RTKLIB (``.sbs``), beginning ``lead`` seconds before the scenario, so that the first epoch has all corrections."""
    path, corrections = Path(path), SbasCorrections(simulation, **options)
    epochs = simulation.scenario.epochs
    first = epochs[0].astype("datetime64[s]") - np.timedelta64(int(lead), "s")
    with open(path, "w", encoding="ascii") as fh:
        for t in np.arange(first, epochs[-1].astype("datetime64[s]") + np.timedelta64(1, "s")).astype("datetime64[ns]"):
            kind, bits = corrections.at(t)
            # 226 bits without the checksum, at the end of 29 bytes with six zeros behind them
            week, tow = gtime.gps_week_sow(t)
            fh.write(f"{int(week):4d} {float(tow):6.0f} {satellite:3d} {kind:2d} : {(int.from_bytes(bits, 'big') >> 30 << 6).to_bytes(29, 'big').hex().upper()}\n")
    return path
