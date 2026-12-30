"""Bits of the navigation messages of GPS L1 C/A (LNAV), L2C and L5 (CNAV), and of Galileo E1-B (I/NAV) and E5a-I (F/NAV).

LNAV
    50 bits per second.  A subframe has ten words of 30 bits with six parity bits each and lasts six seconds; subframes 1 to 3 have clock and ephemeris and come
    again every 30 seconds.  Of subframe 4 only page 18 (ionosphere and UTC) has content; the other pages and subframe 5 are filled like those of unused
    satellites.
I/NAV
    A word of 128 bits is sent in two parts of one second each: 10 symbols of synchronisation and 240 symbols of a convolutional code, interleaved.  Words 1 to 4
    have ephemeris and clock, word 5 ionosphere, group delays, health and time, word 6 UTC.  In place of the almanac, the reduced ephemeris and the Reed-Solomon
    words the spare word 0 is sent, which has the time as well.

CNAV
    Messages of 300 bits with a checksum, 25 bits per second on L2C (12 seconds for a message) and 50 on L5 (6 seconds), with a convolutional code that runs on from
    message to message.  Types 30 (clock, group delays, ionosphere), 10 and 11 (ephemeris), and 33 (clock, UTC) are sent in turn.  The orbits are those of LNAV: the
    rates of the axis and of the mean motion, which only CNAV has, are zero, and the reference time is moved to a multiple of 300 s, which is exact for these elements.
    The inter-signal corrections are such that the clock of every signal is that of the simulation.
F/NAV
    A page of 238 bits lasts ten seconds: 12 symbols of synchronisation and 488 symbols of the convolutional code, interleaved.  Pages 1 to 4 have clock, group delay,
    ionosphere, health, ephemeris and UTC; in place of the almanac (pages 5 and 6) the dummy page 63 is sent.

The bits of a satellite follow its own time.  The ephemerides are those of the navigation file, with the numbers rounded to the units of the messages.

References
----------
* IS-GPS-200N (2022): 20.3.2 to 20.3.5, tables 20-I to 20-XIV; CNAV: 3.3.3.1.1, 30.3.3 to 30.3.5, figures 30-1, 30-2, 30-3 and 30-6
* IS-GPS-705J (2022): 3.3.3.1, 20.3.3, 20.3.4: the same messages on L5
* Galileo OS SIS ICD (2023): 4.1.4, 4.2, 4.3, 5.1; the numerical examples of annex D are tests

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import numpy as np
from pygnsslab import gtime
from pygnsslab.orbits.broadcast import BroadcastEphemeris

from .rtcm import Bits, _accuracy_index, _galileo_accuracy, _half, crc24q

#: bits of the word that go into the parity bits D25 to D30, and which of the last two bits of the word before (table 20-XIV)
_PARITY = (((1, 2, 3, 5, 6, 10, 11, 12, 13, 14, 17, 18, 20, 23), 0), ((2, 3, 4, 6, 7, 11, 12, 13, 14, 15, 18, 19, 21, 24), 1),
           ((1, 3, 4, 5, 7, 8, 12, 13, 14, 15, 16, 19, 20, 22), 0), ((2, 4, 5, 6, 8, 9, 13, 14, 15, 16, 17, 20, 21, 23), 1),
           ((1, 3, 5, 6, 7, 9, 10, 14, 15, 16, 17, 18, 21, 22, 24), 1), ((3, 5, 6, 8, 9, 10, 11, 13, 15, 19, 22, 23, 24), 0))
#: words of I/NAV on E1-B by the second of the half minute in which their first part begins (table 38); all other places get word 0
E1B_WORDS = {1: 2, 3: 4, 5: 6, 21: 1, 23: 3, 25: 5}
SYNCHRONISATION = "0101100000"
F_SYNCHRONISATION = "101101110000"
#: types of the messages of CNAV that are sent in turn (the order is free; receivers that wait for 10 and 11 have the clock then); reference values of the
#: axis [m] and of the rate of the node [rad/s] (table 30-I)
CNAV_TYPES = (30, 10, 11, 33)
A_REFERENCE, NODE_REFERENCE = 26559710.0, -2.6e-9 * np.pi
#: secondary synchronisation patterns by the second within six in which the second part of a page begins (table 83, table 38)
_PATTERNS = {2: 0b00000100, 4: 0b00101011, 0: 0b00101111}


def _split(value: int, length: int) -> list[int]:
    return [value >> length - 1 - i & 1 for i in range(length)]


# ---- LNAV ------------------------------------------------------------------------------
def parity(word: list[int], last: tuple[int, int]) -> list[int]:
    """The 30 transmitted bits for 24 bits of data; ``last``: bits 29 and 30 of the word before."""
    tail = [last[which] ^ (sum(word[i - 1] for i in places) & 1) for places, which in _PARITY]
    return [b ^ last[1] for b in word] + tail


def _solve(word: list[int], last: tuple[int, int]) -> list[int]:
    """Choose bits 23 and 24 so that the last two parity bits are zero (words 2 and 10)."""
    for a in (0, 1):
        for b in (0, 1):
            out = parity([*word[:22], a, b], last)
            if out[28:] == [0, 0]:
                return out
    raise AssertionError("no solution for the parity")


def subframe(number: int, count: int, data: Bits) -> list[int]:
    """300 bits; ``count``: time of week of the next subframe divided by six; ``data``: the 192 bits of words 3 to 10, of which the last two are chosen here."""
    if data._length != 192:
        raise ValueError(f"a subframe has 192 bits of data, not {data._length}")
    first = _split(0b10001011, 8) + [0] * 14 + [0, 0]
    second = _split(count, 17) + [0, 1] + _split(number, 3) + [0, 0]                                # alert, anti-spoofing on
    words, last, out = [first, second, *(_split(data._value >> 24 * (7 - i) & 0xFFFFFF, 24) for i in range(8))], (0, 0), []
    for i, w in enumerate(words):
        sent = _solve(w, last) if i in (1, 9) else parity(w, last)
        last = sent[28], sent[29]
        out += sent
    return out


def _lnav_data(number: int, r: dict, week: int, iono: list | None, utc: tuple | None, leap: int, page: int) -> Bits:
    """Words 3 to 10 of a subframe without parity."""
    pi, b = np.pi, Bits()
    angle, motion, harmonic = pi * 2.0**-31, pi * 2.0**-43, 2.0**-29
    if number == 1:
        toc, issue = float(gtime.gps_week_sow(r["toc"])[1]), int(r["tgd2"])
        b.unsigned(week % 1024, 10).unsigned(int(r["source"]) & 3, 2).unsigned(_accuracy_index(r["sva"]), 4).unsigned(int(r["health"]) & 63, 6)
        b.unsigned(issue >> 8, 2).unsigned(int(np.nan_to_num(r["flag"])) & 1, 1).unsigned(0, 23).unsigned(0, 24).unsigned(0, 24).unsigned(0, 16)
        b.scaled(r["tgd"], 2.0**-31, 8).unsigned(issue & 255, 8).unsigned(round(toc / 16.0), 16)
        b.scaled(r["af2"], 2.0**-55, 8).scaled(r["af1"], 2.0**-43, 16).scaled(r["af0"], 2.0**-31, 22).unsigned(0, 2)
    elif number == 2:
        b.unsigned(int(r["iode"]) & 255, 8).scaled(r["crs"], 2.0**-5, 16).scaled(r["dn"], motion, 16).scaled(_half(r["m0"]), angle, 32)
        b.scaled(r["cuc"], harmonic, 16).unsigned(round(r["e"] * 2.0**33), 32).scaled(r["cus"], harmonic, 16).unsigned(round(r["sqrta"] * 2.0**19), 32)
        b.unsigned(round(r["toe"] / 16.0), 16).unsigned(0 if np.nan_to_num(r["fit"]) <= 4.0 else 1, 1).unsigned(31, 5).unsigned(0, 2)
    elif number == 3:
        b.scaled(r["cic"], harmonic, 16).scaled(_half(r["omega0"]), angle, 32).scaled(r["cis"], harmonic, 16).scaled(_half(r["i0"]), angle, 32)
        b.scaled(r["crc"], 2.0**-5, 16).scaled(_half(r["omega"]), angle, 32).scaled(r["omegadot"], motion, 24).unsigned(int(r["iode"]) & 255, 8)
        b.scaled(r["idot"], motion, 14).unsigned(0, 2)
    elif number == 4 and page == 18:
        a = list(iono) if iono is not None else [0.0] * 8
        a0, a1, tot, wnt = utc or (0.0, 0.0, 0.0, week)
        b.unsigned(1, 2).unsigned(56, 6)
        for v, unit in zip(a, (2.0**-30, 2.0**-27, 2.0**-24, 2.0**-24, 2.0**11, 2.0**14, 2.0**16, 2.0**16), strict=True):
            b.signed(int(np.clip(round(v / unit), -128, 127)), 8)
        b.scaled(a1, 2.0**-50, 24).scaled(a0, 2.0**-30, 32).unsigned(int(tot // 4096) & 255, 8).unsigned(int(wnt) % 256, 8)
        b.signed(leap, 8).unsigned(week % 256, 8).unsigned(7, 8).signed(leap, 8).unsigned(0, 14).unsigned(0, 2)
    else:
        # pages of unused satellites: number 0, and ones and zeros in turn
        b.unsigned(1, 2).unsigned(0, 6)
        for i in range(182):
            b.unsigned(1 - i % 2, 1)
        b.unsigned(0, 2)
    return b


class Messages:
    """Navigation messages of the satellites of a navigation file."""

    def __init__(self, nav):
        self.nav = nav
        self._source = {"G": BroadcastEphemeris(nav, healthy_only=False), "E": BroadcastEphemeris(nav, healthy_only=False, galileo_msg=("INAV",))}

    def has(self, sat: str) -> bool:
        return sat[0] in self._source and self._source[sat[0]].has(sat)

    def _record(self, sat: str, t) -> dict:
        row = self._source[sat[0]]._select(sat, t)
        if row is None:
            raise ValueError(f"there is no broadcast ephemeris of {sat} for {t}")
        return self.nav[sat[0]].record(row)

    def _header(self, name: str):
        found = (getattr(self.nav.header, "iono", None) or {}).get(name)
        return None if found is None else [float(v) for v in found]

    def lnav(self, sat: str, first: np.datetime64, frames: int) -> np.ndarray:
        """Bits (0, 1) of ``frames`` frames of 30 s from the time of the satellite ``first``, a multiple of 30 s."""
        out = []
        for i in range(frames):
            t = first + np.timedelta64(30 * i, "s")
            week, sow = (float(v) for v in gtime.gps_week_sow(t))
            r = {k: (float(v) if not isinstance(v, (str, np.str_, np.datetime64)) else v) for k, v in self._record(sat, t).items()}
            alpha, beta = self._header("GPSA"), self._header("GPSB")
            iono = [*alpha[:4], *beta[:4]] if alpha and beta else None
            utc = (self.nav.header.time_corr or {}).get("GPUT")
            page, leap = int(sow // 30) % 25 + 1, int(gtime.gpst_minus_utc(t))
            for n in range(1, 6):
                count = int(sow // 6 + n) % 100800
                out += subframe(n, count, _lnav_data(n, r, int(week), iono, utc, leap, page))
        return np.array(out, dtype=np.uint8)

    # ---- CNAV ----------------------------------------------------------------------------
    def _elements(self, sat: str, t) -> dict:
        """The record of a satellite with reference times that are multiples of 300 s."""
        r = {k: (float(v) if not isinstance(v, (str, np.str_, np.datetime64)) else v) for k, v in self._record(sat, t).items()}
        toe, toc = r["toe"], float(gtime.gps_week_sow(r["toc"])[1])
        new = 300.0 * round(toe / 300.0)
        dt, axis = new - toe, r["sqrta"] ** 2
        r["m0"] += (np.sqrt(3.986005e14 / axis**3) + r["dn"]) * dt
        r["omega0"] += r["omegadot"] * dt
        r["i0"] += r["idot"] * dt
        r["toe"] = new % 604800.0
        new = 300.0 * round(toc / 300.0)
        dt = new - toc
        r["af0"], r["af1"] = r["af0"] + r["af1"] * dt + r["af2"] * dt * dt, r["af1"] + 2.0 * r["af2"] * dt
        r["toc_sow"], r["axis"] = new % 604800.0, axis
        return r

    def cnav_message(self, sat: str, kind: int, t, period: int) -> int:
        """The 300 bits of a message that begins at ``t`` and lasts ``period`` seconds."""
        week, sow = (int(v) for v in gtime.gps_week_sow(t))
        r = self._elements(sat, t)
        angle, motion = np.pi * 2.0**-32, np.pi * 2.0**-44
        begin = (int(r["toe"]) - 7200) % 604800                                                           # the data set was made before it is sent
        accuracy = _accuracy_index(r["sva"])
        b = Bits().unsigned(0b10001011, 8).unsigned(int(sat[1:]), 6).unsigned(kind, 6).unsigned((sow // period + 1) * period % 604800 // 6, 17).unsigned(0, 1)
        if kind == 10:
            b.unsigned(week % 8192, 13).unsigned(7 if int(r["health"]) else 0, 3).unsigned(begin // 300, 11).signed(accuracy, 5).unsigned(int(r["toe"]) // 300, 11)
            b.scaled(r["axis"] - A_REFERENCE, 2.0**-9, 26).unsigned(0, 25).scaled(r["dn"], motion, 17).unsigned(0, 23)
            b.scaled(_half(r["m0"]), angle, 33).unsigned(round(r["e"] * 2.0**34), 33).scaled(_half(r["omega"]), angle, 33).unsigned(0, 5)
        elif kind == 11:
            b.unsigned(int(r["toe"]) // 300, 11).scaled(_half(r["omega0"]), angle, 33).scaled(_half(r["i0"]), angle, 33)
            b.scaled(r["omegadot"] - NODE_REFERENCE, motion, 17).scaled(r["idot"], motion, 15)
            b.scaled(r["cis"], 2.0**-30, 16).scaled(r["cic"], 2.0**-30, 16).scaled(r["crs"], 2.0**-8, 24).scaled(r["crc"], 2.0**-8, 24)
            b.scaled(r["cus"], 2.0**-30, 21).scaled(r["cuc"], 2.0**-30, 21).unsigned(0, 7)
        elif kind in (30, 33):
            b.unsigned(begin // 300, 11).signed(accuracy, 5).unsigned(7, 3).unsigned(7, 3).unsigned(int(r["toc_sow"]) // 300, 11)
            b.scaled(r["af0"], 2.0**-35, 26).scaled(r["af1"], 2.0**-48, 20).scaled(r["af2"], 2.0**-60, 10)
            if kind == 30:
                tgd = float(np.nan_to_num(r["tgd"]))
                b.scaled(tgd, 2.0**-35, 13)
                for code, f in (("C1C", 1575.42e6), ("C2L", 1227.60e6), ("C5I", 1176.45e6), ("C5Q", 1176.45e6)):
                    b.scaled(tgd - self._delay(sat, t, f, code), 2.0**-35, 13)
                alpha, beta = self._header("GPSA"), self._header("GPSB")
                a = [*alpha[:4], *beta[:4]] if alpha and beta else [0.0] * 8
                for v, unit in zip(a, (2.0**-30, 2.0**-27, 2.0**-24, 2.0**-24, 2.0**11, 2.0**14, 2.0**16, 2.0**16), strict=True):
                    b.signed(int(np.clip(round(v / unit), -128, 127)), 8)
                b.unsigned((week - (1 if begin > sow else 0)) % 256, 8).unsigned(0, 12)
            else:
                a0, a1, tot, wnt = (self.nav.header.time_corr or {}).get("GPUT") or (0.0, 0.0, 0.0, week)
                leap = int(gtime.gpst_minus_utc(t))
                b.scaled(a0, 2.0**-35, 16).scaled(a1, 2.0**-51, 13).unsigned(0, 7).signed(leap, 8).unsigned(int(tot // 16) & 0xFFFF, 16).unsigned(int(wnt) % 8192, 13)
                b.unsigned(week % 8192, 13).unsigned(7, 4).signed(leap, 8).unsigned(0, 51)
        else:
            raise ValueError(f"CNAV: the message {kind} is not made here")
        if b._length != 276:
            raise AssertionError(f"message {kind} has {b._length} bits")
        return b._value << 24 | crc24q(b._value.to_bytes(35, "big"))

    def _delay(self, sat: str, t, f: float, code: str) -> float:
        """Group delay [s] of a signal as in the effect ``group-delay``; zero if it is unknown."""
        return float(np.nan_to_num(self._source[sat[0]].group_delays([sat], t, f, code)[0]))

    def cnav(self, sat: str, first: np.datetime64, count: int, period: int) -> np.ndarray:
        """Symbols (0, 1) of ``count`` messages of 12 s (L2C, 50 symbols per second) or 6 s (L5, 100 per second) from the time of the satellite ``first``, a multiple of
        this ``period``."""
        out: list[int] = []
        for i in range(-1, count):                                                                          # the code runs on from the message before
            t = first + np.timedelta64(period * i, "s")
            kind = CNAV_TYPES[int(gtime.gps_week_sow(t)[1]) // period % len(CNAV_TYPES)]
            out += _split(self.cnav_message(sat, kind, t, period), 300)
        return np.array(convolve(out, invert=False)[600:], dtype=np.uint8)

    # ---- F/NAV ----------------------------------------------------------------------------
    def fnav_word(self, sat: str, kind: int, t) -> int:
        """The 214 bits of the page ``kind`` that begins at ``t``, without checksum and tail."""
        week, sow = (int(v) for v in gtime.gps_week_sow(t))
        week, b = (week - 1024) % 4096, Bits().unsigned(kind, 6)
        if kind == 63:
            for i in range(208):
                b.unsigned(1 - i % 2, 1)
            return b._value
        r = {k: (float(v) if not isinstance(v, (str, np.str_, np.datetime64)) else v) for k, v in self._record(sat, t).items()}
        angle, motion, harmonic = np.pi * 2.0**-31, np.pi * 2.0**-43, 2.0**-29
        if kind == 1:
            a, health = (self._header("GAL") or [0.0, 0.0, 0.0])[:3], int(r["health"])
            b.unsigned(int(sat[1:]), 6).unsigned(int(r["iode"]), 10).unsigned(round(float(gtime.gps_week_sow(r["toc"])[1]) / 60.0), 14)
            b.scaled(r["af0"], 2.0**-34, 31).scaled(r["af1"], 2.0**-46, 21).scaled(r["af2"], 2.0**-59, 6).unsigned(_galileo_accuracy(r["sva"]), 8)
            b.unsigned(round(a[0] * 4.0), 11).scaled(a[1], 2.0**-8, 11).scaled(a[2], 2.0**-15, 14).unsigned(0, 5)
            # the group delay with which the clock of E5a is that of the simulation
            b.scaled(self._delay(sat, t, 1176.45e6, "C5Q") * (1176.45 / 1575.42) ** 2, 2.0**-32, 10)
            b.unsigned(health >> 4 & 3, 2).unsigned(week, 12).unsigned(sow, 20).unsigned(health >> 3 & 1, 1).unsigned(0, 26)
        elif kind == 2:
            b.unsigned(int(r["iode"]), 10).scaled(_half(r["m0"]), angle, 32).scaled(r["omegadot"], motion, 24).unsigned(round(r["e"] * 2.0**33), 32)
            b.unsigned(round(r["sqrta"] * 2.0**19), 32).scaled(_half(r["omega0"]), angle, 32).scaled(r["idot"], motion, 14).unsigned(week, 12).unsigned(sow, 20)
        elif kind == 3:
            b.unsigned(int(r["iode"]), 10).scaled(_half(r["i0"]), angle, 32).scaled(_half(r["omega"]), angle, 32).scaled(r["dn"], motion, 16)
            b.scaled(r["cuc"], harmonic, 16).scaled(r["cus"], harmonic, 16).scaled(r["crc"], 2.0**-5, 16).scaled(r["crs"], 2.0**-5, 16)
            b.unsigned(round(r["toe"] / 60.0), 14).unsigned(week, 12).unsigned(sow, 20).unsigned(0, 8)
        elif kind == 4:
            a0, a1, tot, wnt = (self.nav.header.time_corr or {}).get("GAUT") or (0.0, 0.0, 0.0, week + 1024)
            leap = int(gtime.gpst_minus_utc(t))
            b.unsigned(int(r["iode"]), 10).scaled(r["cic"], harmonic, 16).scaled(r["cis"], harmonic, 16)
            b.scaled(a0, 2.0**-30, 32).scaled(a1, 2.0**-50, 24).signed(leap, 8).unsigned(int(tot // 3600) & 255, 8).unsigned((int(wnt) - 1024) % 256, 8)
            b.unsigned(week % 256, 8).unsigned(7, 3).signed(leap, 8)
            b.unsigned(255, 8).unsigned(0xFFFF, 16).unsigned(0xFFF, 12).unsigned(63, 6)                       # offset to GPS time not available: all ones
            b.unsigned(sow, 20).unsigned(0, 5)
        else:
            raise ValueError(f"F/NAV: the page {kind} is not made here")
        return b._value

    def fnav(self, sat: str, first: np.datetime64, pages: int) -> np.ndarray:
        """Symbols (0, 1) of E5a-I, 50 per second, from the time of the satellite ``first``, a multiple of 10 s."""
        out: list[int] = []
        for i in range(pages):
            t = first + np.timedelta64(10 * i, "s")
            place = int(gtime.gps_week_sow(t)[1]) // 10 % 5
            word = self.fnav_word(sat, 63 if place == 4 else place + 1, t)
            check = crc24q(word.to_bytes(27, "big"))
            out += [int(c) for c in F_SYNCHRONISATION] + interleave(convolve(_split((word << 24 | check) << 6, 244)))
        return np.array(out, dtype=np.uint8)

    # ---- I/NAV ---------------------------------------------------------------------------
    def word(self, sat: str, kind: int, t) -> int:
        """The 128 bits of a word whose page begins at ``t``."""
        week, sow = (int(v) for v in gtime.gps_week_sow(t))
        week = (week - 1024) % 4096
        b = Bits().unsigned(kind, 6)
        if kind == 0:
            return b.unsigned(2, 2).unsigned(0, 88).unsigned(week, 12).unsigned(sow, 20)._value
        r = {k: (float(v) if not isinstance(v, (str, np.str_, np.datetime64)) else v) for k, v in self._record(sat, t).items()}
        angle, motion, harmonic = np.pi * 2.0**-31, np.pi * 2.0**-43, 2.0**-29
        if kind in (1, 2, 3, 4):
            b.unsigned(int(r["iode"]), 10)
        if kind == 1:
            b.unsigned(round(r["toe"] / 60.0), 14).scaled(_half(r["m0"]), angle, 32).unsigned(round(r["e"] * 2.0**33), 32)
            b.unsigned(round(r["sqrta"] * 2.0**19), 32).unsigned(0, 2)
        elif kind == 2:
            b.scaled(_half(r["omega0"]), angle, 32).scaled(_half(r["i0"]), angle, 32).scaled(_half(r["omega"]), angle, 32).scaled(r["idot"], motion, 14).unsigned(0, 2)
        elif kind == 3:
            b.scaled(r["omegadot"], motion, 24).scaled(r["dn"], motion, 16).scaled(r["cuc"], harmonic, 16).scaled(r["cus"], harmonic, 16)
            b.scaled(r["crc"], 2.0**-5, 16).scaled(r["crs"], 2.0**-5, 16).unsigned(_galileo_accuracy(r["sva"]), 8)
        elif kind == 4:
            b.unsigned(int(sat[1:]), 6).scaled(r["cic"], harmonic, 16).scaled(r["cis"], harmonic, 16)
            b.unsigned(round(float(gtime.gps_week_sow(r["toc"])[1]) / 60.0), 14)
            b.scaled(r["af0"], 2.0**-34, 31).scaled(r["af1"], 2.0**-46, 21).scaled(r["af2"], 2.0**-59, 6).unsigned(0, 2)
        elif kind == 5:
            a = (self._header("GAL") or [0.0, 0.0, 0.0])[:3]
            health = int(r["health"])
            b.unsigned(round(a[0] * 4.0), 11).scaled(a[1], 2.0**-8, 11).scaled(a[2], 2.0**-15, 14).unsigned(0, 5)
            b.scaled(np.nan_to_num(r["tgd"]), 2.0**-32, 10).scaled(np.nan_to_num(r["tgd2"]), 2.0**-32, 10)
            b.unsigned(health >> 7 & 3, 2).unsigned(health >> 1 & 3, 2).unsigned(health >> 6 & 1, 1).unsigned(health & 1, 1)
            b.unsigned(week, 12).unsigned(sow, 20).unsigned(0, 23)
        elif kind == 6:
            a0, a1, tot, wnt = (self.nav.header.time_corr or {}).get("GAUT") or (0.0, 0.0, 0.0, week + 1024)
            leap = int(gtime.gpst_minus_utc(t))
            b.scaled(a0, 2.0**-30, 32).scaled(a1, 2.0**-50, 24).signed(leap, 8).unsigned(int(tot // 3600) & 255, 8).unsigned((int(wnt) - 1024) % 256, 8)
            b.unsigned(week % 256, 8).unsigned(7, 3).signed(leap, 8).unsigned(sow, 20).unsigned(0, 3)
        else:
            raise ValueError(f"I/NAV: the word {kind} is not made here")
        return b._value

    def inav(self, sat: str, first: np.datetime64, seconds: int) -> np.ndarray:
        """Symbols (0, 1) of E1-B, 250 per second, from the time of the satellite ``first``, a whole second."""
        out, begin = [], int(gtime.gps_week_sow(first)[1])
        for i in range(seconds):
            sow, t = begin + i, first + np.timedelta64(i, "s")
            start = i - (1 - sow % 2)                                                                    # pages begin at odd seconds on E1-B
            page = first + np.timedelta64(start, "s")
            data = self.word(sat, E1B_WORDS.get((begin + start) % 30, 0), page)
            even = data >> 16                                                                             # even part, page type 0, 112 bits
            if sow % 2:
                part = even
            else:
                # odd part, page type 0, 16 bits, authentication, spare data of the search and rescue service, spare
                odd = Bits().unsigned(1, 1).unsigned(0, 1).unsigned(data & 0xFFFF, 16).unsigned(0, 40).unsigned(1, 1).unsigned(0, 21).unsigned(0, 2)._value
                check = crc24q((even << 82 | odd).to_bytes(25, "big"))
                part = odd << 32 | check << 8 | _PATTERNS[int(gtime.gps_week_sow(t)[1]) % 6]
            out += [int(c) for c in SYNCHRONISATION] + interleave(convolve(_split(part << 6, 120)))
        return np.array(out, dtype=np.uint8)


def convolve(bits: list[int], invert: bool = True) -> list[int]:
    """Convolutional code of rate 1/2 with the generators 171 and 133 (octal); with ``invert`` the second symbol is inverted, as Galileo does."""
    state, out = 0, []
    for b in bits:
        state = (state >> 1) | b << 6                                                                   # the newest bit has the highest place
        out += [(state & 0o171).bit_count() & 1, (state & 0o133).bit_count() & 1 ^ invert]
    return out


def interleave(symbols: list[int], rows: int = 8) -> list[int]:
    """Block interleaver: written column by column, read row by row."""
    return [symbols[i] for r in range(rows) for i in range(r, len(symbols), rows)]
