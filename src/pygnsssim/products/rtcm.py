"""RTCM 3 messages: the binary format of real-time corrections.

=============  ==========================================================================================
1006, 1033     position of the base station, its antenna and receiver
1074 ... 1137  observations of one constellation, multiple signal messages (MSM) 4 or 7
1230           code-phase biases of GLONASS (zero)
1019, 1020     broadcast ephemerides of GPS and GLONASS; 1042 BeiDou, 1046 Galileo (I/NAV)
4076           corrections of orbits, clocks, code and phase biases to the broadcast ephemerides (IGS SSR)
=============  ==========================================================================================

The RTCM standard is not free of charge.  The layout of the messages was taken from the open source of RTKLIB (order, length and units of the fields), that
of 4076 from the document of the IGS.  Every message is decoded in the tests by two programs that know nothing of this one, RTKLIB and pyrtcm.

References
----------
* Takasu (2013): RTKLIB, the reference implementation for the messages 1006 to 1230
* IGS SSR (2020): message 4076

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C
from pygnsslab.gnss import frequency

#: light travels this far in a millisecond [m]
RANGE_MS = C * 1e-3
#: number of the MSM of a constellation without the last digit; signals by their place in the mask
MSM = {"G": 107, "R": 108, "E": 109, "S": 110, "J": 111, "C": 112, "I": 113}
SIGNALS = {
    "G": {2: "1C", 3: "1P", 4: "1W", 8: "2C", 9: "2P", 10: "2W", 15: "2S", 16: "2L", 17: "2X", 22: "5I", 23: "5Q", 24: "5X", 30: "1S", 31: "1L", 32: "1X"},
    "R": {2: "1C", 3: "1P", 8: "2C", 9: "2P"},
    "E": {2: "1C", 3: "1A", 4: "1B", 5: "1X", 6: "1Z", 8: "6C", 9: "6A", 10: "6B", 11: "6X", 12: "6Z", 14: "7I", 15: "7Q", 16: "7X", 18: "8I", 19: "8Q",
          20: "8X", 22: "5I", 23: "5Q", 24: "5X"},
    "J": {2: "1C", 9: "6S", 10: "6L", 11: "6X", 15: "2S", 16: "2L", 17: "2X", 22: "5I", 23: "5Q", 24: "5X", 30: "1S", 31: "1L", 32: "1X"},
    "S": {2: "1C", 22: "5I", 23: "5Q", 24: "5X"},
    "C": {2: "2I", 3: "2Q", 4: "2X", 8: "6I", 9: "6Q", 10: "6X", 14: "7I", 15: "7Q", 16: "7X"},
    "I": {22: "5A"},
}
#: numbers of the signals in the corrections (IGS SSR, IDF024)
SSR_SIGNALS = {
    "G": {"1C": 0, "1P": 1, "1W": 2, "1S": 3, "1L": 4, "2C": 5, "2D": 6, "2S": 7, "2L": 8, "2P": 10, "2W": 11, "5I": 14, "5Q": 15},
    "R": {"1C": 0, "1P": 1, "2C": 2, "2P": 3, "3I": 8, "3Q": 9},
    "E": {"1A": 0, "1B": 1, "1C": 2, "5I": 5, "5Q": 6, "7I": 8, "7Q": 9, "6A": 14, "6B": 15, "6C": 16},
    "J": {"1C": 0, "1S": 1, "1L": 2, "2S": 3, "2L": 4, "5I": 6, "5Q": 7, "6S": 9, "6L": 10},
    "C": {"2I": 0, "2Q": 1, "6I": 3, "6Q": 4, "7I": 6, "7Q": 7, "1D": 9, "1P": 10, "5D": 12, "5P": 13},
}
#: first number of the correction messages of a constellation
_SSR_BASE = {"G": 20, "R": 40, "E": 60, "J": 80, "C": 100}
_SSR_INTERVALS = (1, 2, 5, 10, 15, 30, 60, 120, 240, 300, 600, 900, 1800, 3600, 7200, 10800)
_URA = (2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24.0, 48.0, 96.0, 192.0, 384.0, 768.0, 1536.0, 3072.0, 6144.0)

_CRC = []
for _i in range(256):
    _v = _i << 16
    for _ in range(8):
        _v = (_v << 1) ^ (0x1864CFB if _v & 0x800000 else 0)
    _CRC.append(_v & 0xFFFFFF)


def crc24q(data: bytes) -> int:
    """Checksum of the frames."""
    crc = 0
    for b in data:
        crc = ((crc << 8) & 0xFFFFFF) ^ _CRC[(crc >> 16) ^ b]
    return crc


class Bits:
    """A message under construction."""

    def __init__(self):
        self._value, self._length = 0, 0

    def unsigned(self, value, length: int) -> Bits:
        value = int(value)
        if not 0 <= value < 1 << length:
            raise ValueError(f"{value} does not fit into {length} bits")
        self._value, self._length = self._value << length | value, self._length + length
        return self

    def signed(self, value, length: int) -> Bits:
        value = int(value)
        if not -(1 << length - 1) <= value < 1 << length - 1:
            raise ValueError(f"{value} does not fit into {length} signed bits")
        return self.unsigned(value & (1 << length) - 1, length)

    def magnitude(self, value, length: int) -> Bits:
        """Sign and magnitude, as GLONASS does."""
        value = int(value)
        return self.unsigned(value < 0, 1).unsigned(abs(value), length - 1)

    def scaled(self, value: float, unit: float, length: int) -> Bits:
        return self.signed(round(float(value) / unit), length)

    def text(self, value: str) -> Bits:
        data = value.encode("ascii", "replace")[:31]
        self.unsigned(len(data), 8)
        for b in data:
            self.unsigned(b, 8)
        return self

    def frame(self) -> bytes:
        """The message with preamble, length and checksum."""
        pad = -self._length % 8
        body = (self._value << pad).to_bytes((self._length + pad) // 8, "big")
        if len(body) > 1023:
            raise ValueError("a message is longer than 1023 bytes")
        head = bytes([0xD3, len(body) >> 8, len(body) & 0xFF]) + body
        return head + crc24q(head).to_bytes(3, "big")


# ---------------------------------------------------------------------------
# base station
# ---------------------------------------------------------------------------
def station_messages(number: int, xyz, height: float = 0.0, antenna: str = "", receiver: str = "", systems: str = "GRE") -> list[bytes]:
    """1006 and 1033: reference point of the antenna ``xyz`` [m] (Earth-fixed), its ``height`` above the marker [m], type of antenna and receiver."""
    b = Bits().unsigned(1006, 12).unsigned(number, 12).unsigned(0, 6)
    b.unsigned("G" in systems, 1).unsigned("R" in systems, 1).unsigned("E" in systems, 1).unsigned(0, 1)
    x, y, z = (round(float(v) / 1e-4) for v in xyz)
    b.signed(x, 38).unsigned(1, 1).unsigned(0, 1).signed(y, 38).unsigned(0, 2).signed(z, 38).unsigned(round(height / 1e-4), 16)
    d = Bits().unsigned(1033, 12).unsigned(number, 12).text(f"{antenna:<20}" if antenna else "").unsigned(0, 8).text("").text(receiver or "SIMULATED").text("").text("")
    return [b.frame(), d.frame()]


def glonass_bias_message(number: int) -> bytes:
    """1230: code and phase of GLONASS belong together, no biases."""
    b = Bits().unsigned(1230, 12).unsigned(number, 12).unsigned(1, 1).unsigned(0, 3).unsigned(15, 4)
    for _ in range(4):
        b.signed(0, 16)
    return b.frame()


# ---------------------------------------------------------------------------
# observations
# ---------------------------------------------------------------------------
def _epoch_field(letter: str, t) -> int:
    if letter == "R":
        moscow = gtime.gpst_to_utc(t) + np.timedelta64(3, "h")
        day = (int(moscow.astype("datetime64[D]").astype(int)) + 4) % 7                                 # 0: Sunday
        return day << 27 | round(float(gtime.seconds_of_day(moscow)) * 1000.0)
    if letter == "C":
        t = np.datetime64(t, "ns") - np.timedelta64(14, "s")
    _, sow = gtime.gps_week_sow(t)
    return round(float(sow) * 1000.0) % 604800000


def _lock(seconds: float, extended: bool) -> int:
    """Indicator of the time without interruption: 4 bits by powers of two, 10 bits with finer steps."""
    if not extended:
        k = 0
        while k < 15 and seconds >= 0.032 * 2**k:
            k += 1
        return k
    ms = int(seconds * 1000.0)
    if ms < 64:
        return max(ms, 0)
    k = min(int(ms).bit_length() - 6, 21)                                                                 # 64 to 127 ms: 1
    return min((ms >> k) + 32 * k, 704)


class ObservationMessages:
    """Observations as multiple signal messages; keeps the whole cycles that are subtracted from the phases, and the times without interruption.

    ``level``: 4 (code, phase, strength) or 7 (the same with finer steps, and the Doppler).
    """

    def __init__(self, observations, number: int = 1, level: int = 7):
        if level not in (4, 7):
            raise ValueError("only the MSM of the levels 4 and 7 are written")
        self.obs, self.number, self.level = observations, int(number), int(level)
        self._cycles: dict[tuple[str, str], float] = {}
        self._since: dict[tuple[str, str], np.datetime64] = {}
        channels = observations.header.glonass_slots or {}
        self._columns = {}
        for letter, table in observations.systems.items():
            place = {name: k for k, name in SIGNALS.get(letter, {}).items()}
            names = sorted({c[1:] for c in table.codes if c[1:] in place}, key=place.get)
            self._columns[letter] = [(place[n], n, *(table.codes.index(k + n) if k + n in table.codes else None for k in "CLDS")) for n in names]
        self._channels = channels

    def left_out(self) -> list[str]:
        """Signals that have no place in these messages."""
        return sorted(letter + c[1:] for letter, table in self.obs.systems.items() for c in table.codes
                      if c[0] == "C" and c[1:] not in SIGNALS.get(letter, {}).values())

    def epoch(self, k: int) -> list[bytes]:
        """The messages of epoch number ``k``."""
        t, found = self.obs.epochs[k], []
        for letter, table in self.obs.systems.items():
            columns = self._columns[letter]
            rows = np.flatnonzero(table.epoch_idx == k)
            if not columns or not rows.size:
                continue
            most = 64 // len(columns)
            rows = rows[np.argsort([int(str(table.sats[table.sat_idx[r]])[1:]) for r in rows])]
            for i in range(0, rows.size, most):
                found.append((letter, table, rows[i: i + most], columns))
        messages = [self._message(t, *f, more=j < len(found) - 1) for j, f in enumerate(found)]
        return [m for m in messages if m]

    def _message(self, t, letter: str, table, rows, columns, more: bool) -> bytes:
        fine = self.level == 7
        satellites, cells = [], []
        for r in rows:
            sat = str(table.sats[table.sat_idx[r]])
            values = {}
            for place, name, code, phase, doppler, strength in columns:
                get = lambda j: float(table.values[r, j]) if j is not None else np.nan                  # noqa: E731, B023
                p, l_, d, s = get(code), get(phase), get(doppler), get(strength)
                if np.isfinite(p) or np.isfinite(l_):
                    flag = int(table.lli[r, phase]) if phase is not None else 0
                    values[place] = (name, p, l_, d, s, flag)
            codes = [v[1] for v in values.values() if np.isfinite(v[1])]
            if codes:
                satellites.append((sat, codes[0], values))
        if not satellites:
            return b""
        used = [c[0] for c in columns if any(c[0] in v for _, _, v in satellites)]
        b = Bits().unsigned(MSM[letter] * 10 + self.level, 12).unsigned(self.number, 12).unsigned(_epoch_field(letter, t), 30).unsigned(more, 1)
        b.unsigned(0, 3).unsigned(0, 7).unsigned(0, 2).unsigned(0, 2).unsigned(0, 1).unsigned(0, 3)
        first = {"S": 119, "J": 0}.get(letter, 0)
        mask = 0
        for sat, *_ in satellites:
            mask |= 1 << 64 - (int(sat[1:]) + (0 if letter != "S" else 100 - first))
        b.unsigned(mask, 64).unsigned(sum(1 << 32 - p for p in used), 32)
        rough, rate, info = [], [], []
        for sat, code, values in satellites:
            for place in used:
                b.unsigned(place in values, 1)
            steps = round(code / RANGE_MS * 1024.0)
            rough.append(steps)
            speeds = [-v[3] * C / self._frequency(sat, v[0]) for v in values.values() if np.isfinite(v[3])]
            rate.append(round(0.5 * (min(speeds) + max(speeds))) if speeds else -8192)                       # the fine part covers 1.6 m/s only
            info.append(self._channels.get(sat, 8) + 7 if letter == "R" else 0)
            for place in used:
                if place in values:
                    cells.append(self._cell(t, sat, values[place], steps * RANGE_MS / 1024.0, rate[-1]))
        for v in rough:
            b.unsigned(v >> 10, 8)
        if fine:
            for v in info:
                b.unsigned(v, 4)
        for v in rough:
            b.unsigned(v & 1023, 10)
        if fine:
            for v in rate:
                b.signed(v, 14)
        for column, unit, length in ((0, 2.0**-29 if fine else 2.0**-24, 20 if fine else 15), (1, 2.0**-31 if fine else 2.0**-29, 24 if fine else 22)):
            for c in cells:
                v = c[column] / RANGE_MS / unit
                b.signed(round(v) if np.isfinite(v) and abs(v) < 1 << length - 1 else -(1 << length - 1), length)
        for c in cells:
            b.unsigned(_lock(c[4], fine), 10 if fine else 4)
        for c in cells:
            b.unsigned(c[5], 1)
        for c in cells:
            s = c[3] if np.isfinite(c[3]) else 0.0
            b.unsigned(min(round(s / 0.0625), 1023) if fine else min(round(s), 63), 10 if fine else 6)
        if fine:
            for c in cells:
                v = c[2] / 1e-4
                b.signed(round(v) if np.isfinite(v) and abs(v) < 16384 else -16384, 15)
        return b.frame()

    def _frequency(self, sat: str, name: str) -> float:
        return frequency(sat[0], name[0], self._channels.get(sat))

    def _cell(self, t, sat: str, value, rough: float, rate: float) -> tuple:
        name, code, phase, doppler, strength, flag = value
        wavelength, key = C / self._frequency(sat, name), (sat, name)
        fine_phase = np.nan
        if np.isfinite(phase):
            difference = phase * wavelength - rough
            old = self._cycles.get(key)
            if old is None or flag & 1 or abs(difference - old * wavelength) > 1171.0:
                self._cycles[key] = old = round(difference / wavelength)
                self._since[key] = t
            fine_phase = difference - old * wavelength
        else:
            self._cycles.pop(key, None)
        since = float((t - self._since.get(key, t)).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        return code - rough, fine_phase, -doppler * wavelength - rate, strength, since, bool(flag & 2)


# ---------------------------------------------------------------------------
# broadcast ephemerides
# ---------------------------------------------------------------------------
def _accuracy_index(value: float) -> int:
    if not np.isfinite(value):
        return 15
    return int(np.searchsorted(_URA, value - 1e-6))


def _galileo_accuracy(value: float) -> int:
    if not np.isfinite(value) or value < 0 or value > 6.0:
        return 255
    cm = round(value * 100.0)
    for low, first, step in ((200, 100, 16), (100, 75, 4), (50, 50, 2), (0, 0, 1)):
        if cm >= low:
            return first + (cm - low) // step
    return 255


def ephemeris_message(system: str, record: dict) -> bytes:
    """The message for one row of a navigation table of pygnsslab: 1019, 1020, 1042 or 1046; empty for others."""
    r = {k: (float(v) if not isinstance(v, (str, np.str_, np.datetime64)) else v) for k, v in record.items()}
    sat, kind = str(r["sat"]), str(r["msg"])
    prn = int(sat[1:])
    if system == "R":
        return _glonass_message(prn, r)
    if (system, kind) not in (("G", "LNAV"), ("E", "INAV"), ("C", "D1D2"), ("C", "D1"), ("C", "D2")):
        return b""
    pi = np.pi
    angle, motion = pi * 2.0**-31, pi * 2.0**-43
    week = int(r["week"])
    toc = r["toc"] - np.timedelta64(14 if system == "C" else 0, "s")
    toc = float(gtime.gps_week_sow(toc)[1])
    b = Bits()
    if system == "G":
        b.unsigned(1019, 12).unsigned(prn, 6).unsigned(week % 1024, 10).unsigned(_accuracy_index(r["sva"]), 4).unsigned(int(r["source"]), 2)
        b.scaled(r["idot"], motion, 14).unsigned(int(r["iode"]), 8).unsigned(round(toc / 16.0), 16)
        b.scaled(r["af2"], 2.0**-55, 8).scaled(r["af1"], 2.0**-43, 16).scaled(r["af0"], 2.0**-31, 22).unsigned(int(r["tgd2"]), 10)
        harmonic, radius, wide, toe = 2.0**-29, 2.0**-5, 16, (round(r["toe"] / 16.0), 16)
    elif system == "E":
        b.unsigned(1046, 12).unsigned(prn, 6).unsigned((week - 1024) % 4096, 12).unsigned(int(r["iode"]), 10).unsigned(_galileo_accuracy(r["sva"]), 8)
        b.scaled(r["idot"], motion, 14).unsigned(round(toc / 60.0), 14)
        b.scaled(r["af2"], 2.0**-59, 6).scaled(r["af1"], 2.0**-46, 21).scaled(r["af0"], 2.0**-34, 31)
        harmonic, radius, wide, toe = 2.0**-29, 2.0**-5, 16, (round(r["toe"] / 60.0), 14)
    else:
        b.unsigned(1042, 12).unsigned(prn, 6).unsigned(week % 8192, 13).unsigned(_accuracy_index(r["sva"]), 4)
        b.scaled(r["idot"], motion, 14).unsigned(int(r["iode"]), 5).unsigned(round(toc / 8.0), 17)
        b.scaled(r["af2"], 2.0**-66, 11).scaled(r["af1"], 2.0**-50, 22).scaled(r["af0"], 2.0**-33, 24).unsigned(int(np.nan_to_num(r["fit"])) % 32, 5)
        harmonic, radius, wide, toe = 2.0**-31, 2.0**-6, 18, (round(r["toe"] / 8.0), 17)
    b.scaled(r["crs"], radius, wide).scaled(r["dn"], motion, 16).scaled(_half(r["m0"]), angle, 32).scaled(r["cuc"], harmonic, wide)
    b.unsigned(round(r["e"] * 2.0**33), 32).scaled(r["cus"], harmonic, wide).unsigned(round(r["sqrta"] * 2.0**19), 32).unsigned(*toe)
    b.scaled(r["cic"], harmonic, wide).scaled(_half(r["omega0"]), angle, 32).scaled(r["cis"], harmonic, wide).scaled(_half(r["i0"]), angle, 32)
    b.scaled(r["crc"], radius, wide).scaled(_half(r["omega"]), angle, 32).scaled(r["omegadot"], motion, 24)
    if system == "G":
        b.scaled(r["tgd"], 2.0**-31, 8).unsigned(int(r["health"]), 6).unsigned(int(np.nan_to_num(r["flag"])), 1)
        b.unsigned(0 if np.nan_to_num(r["fit"]) <= 4.0 else 1, 1)
    elif system == "E":
        health = int(r["health"])
        b.scaled(r["tgd"], 2.0**-32, 10).scaled(r["tgd2"], 2.0**-32, 10)
        b.unsigned(health >> 7 & 3, 2).unsigned(health >> 6 & 1, 1).unsigned(health >> 1 & 3, 2).unsigned(health & 1, 1)
    else:
        b.scaled(r["tgd"], 1e-10, 10).scaled(r["tgd2"], 1e-10, 10).unsigned(int(r["health"]) & 1, 1)
    return b.frame()


def _half(angle: float) -> float:
    """The angle between -pi and pi, just below pi at most."""
    a = (angle + np.pi) % (2.0 * np.pi) - np.pi
    return min(a, np.pi * (1.0 - 2.0**-31))


def _glonass_message(prn: int, r: dict) -> bytes:
    moscow = gtime.gpst_to_utc(r["toe_time"]) + np.timedelta64(3, "h")
    seconds = float(gtime.seconds_of_day(moscow))
    year = int(gtime.calendar(moscow)[0])
    leap = np.datetime64(f"{year - year % 4}-01-01", "D")
    day = int((moscow.astype("datetime64[D]") - leap).astype(int)) + 1
    frame = (r["tk"] + 10800.0) % 86400.0 if np.isfinite(r["tk"]) else seconds                         # time of the message, UTC
    b = Bits().unsigned(1020, 12).unsigned(prn, 6).unsigned(int(r["freq"]) + 7, 5).unsigned(0, 4)
    b.unsigned(int(frame // 3600), 5).unsigned(int(frame % 3600 // 60), 6).unsigned(int(frame % 60 // 30), 1)
    b.unsigned(int(r["health"]) & 1, 1).unsigned(0, 1).unsigned(round(seconds / 900.0), 7)
    for a in "xyz":
        b.magnitude(round(r["v" + a] / 1e3 * 2.0**20), 24).magnitude(round(r[a] / 1e3 * 2.0**11), 27).magnitude(round(r["a" + a] / 1e3 * 2.0**30), 5)
    b.unsigned(0, 1).magnitude(round(r["af1"] * 2.0**40), 11).unsigned(0, 3).magnitude(round(-r["af0"] * 2.0**30), 22)                  # RINEX has -tau
    b.magnitude(0, 5).unsigned(int(r["age"]) % 32, 5).unsigned(0, 1).unsigned(0, 4).unsigned(day, 11).unsigned(1, 2)
    return b.unsigned(0, 1).unsigned(0, 11).unsigned(0, 32).unsigned(0, 5).unsigned(0, 22).unsigned(0, 1).unsigned(0, 7).frame()


# ---------------------------------------------------------------------------
# corrections of the state space representation
# ---------------------------------------------------------------------------
def _ssr_head(letter: str, kind: int, t, interval: float, more: bool) -> Bits:
    _, sow = gtime.gps_week_sow(t)
    seconds = round(float(sow))
    if letter == "R":
        seconds = round(float(gtime.gps_week_sow(gtime.gpst_to_utc(t))[1]))
    elif letter == "C":
        seconds -= 14
    b = Bits().unsigned(4076, 12).unsigned(1, 3).unsigned(_SSR_BASE[letter] + kind, 8).unsigned(seconds % 604800, 20)
    index = next((i for i, v in enumerate(_SSR_INTERVALS) if v >= interval - 1e-6), 15)
    return b.unsigned(index, 4).unsigned(more, 1).unsigned(0, 4).unsigned(0, 16).unsigned(0, 4)


def orbit_clock_message(letter: str, t, interval: float, corrections: list[tuple], more: bool = False) -> bytes:
    """IGM03: ``corrections`` rows (satellite, issue of data, orbit (radial, along, cross) [m], its rates [m/s], clock [m], its rate [m/s])."""
    b = _ssr_head(letter, 3, t, interval, more).unsigned(0, 1).unsigned(len(corrections), 6)
    for sat, issue, orbit, speed, clock, drift in corrections:
        b.unsigned(int(sat[1:]), 6).unsigned(int(issue) & 255, 8)
        b.scaled(orbit[0], 1e-4, 22).scaled(orbit[1], 4e-4, 20).scaled(orbit[2], 4e-4, 20)
        b.scaled(speed[0], 1e-6, 21).scaled(speed[1], 4e-6, 19).scaled(speed[2], 4e-6, 19)
        b.scaled(clock, 1e-4, 22).scaled(drift, 1e-6, 21).signed(0, 27)
    return b.frame()


def bias_message(letter: str, t, interval: float, rows: list[tuple], phase: bool, more: bool = False) -> bytes:
    """IGM05 (code) or IGM06 (phase): ``rows`` (satellite, {signal: bias to add to the observation [m]}, yaw angle [rad])."""
    b = _ssr_head(letter, 6 if phase else 5, t, interval, more)
    if phase:
        b.unsigned(0, 1).unsigned(1, 1)                                                                   # consistency indicators: dispersive, wide lanes
    b.unsigned(len(rows), 6)
    for sat, values, yaw in rows:
        known = {SSR_SIGNALS[letter][n]: v for n, v in values.items() if n in SSR_SIGNALS[letter]}
        b.unsigned(int(sat[1:]), 6).unsigned(len(known), 5)
        if phase:
            b.unsigned(round((yaw / np.pi % 2.0) * 256.0) % 512, 9).signed(0, 8)
        for k in sorted(known):
            b.unsigned(k, 5)
            if phase:
                b.unsigned(1, 1).unsigned(0, 2).unsigned(0, 4).scaled(known[k], 1e-4, 20)
            else:
                b.scaled(known[k], 0.01, 14)
    return b.frame()
