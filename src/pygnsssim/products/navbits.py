"""Bits of the navigation messages that the satellites send on GPS L1 C/A (LNAV) and Galileo E1-B (I/NAV).

LNAV
    50 bits per second.  A subframe has ten words of 30 bits with six parity bits each and lasts six seconds; subframes 1 to 3 have clock and ephemeris and come
    again every 30 seconds.  Of subframe 4 only page 18 (ionosphere and UTC) has content; the other pages and subframe 5 are filled like those of unused
    satellites.
I/NAV
    A word of 128 bits is sent in two parts of one second each: 10 symbols of synchronisation and 240 symbols of a convolutional code, interleaved.  Words 1 to 4
    have ephemeris and clock, word 5 ionosphere, group delays, health and time, word 6 UTC.  In place of the almanac, the reduced ephemeris and the Reed-Solomon
    words the spare word 0 is sent, which has the time as well.

The bits of a satellite follow its own time.  The ephemerides are those of the navigation file, with the numbers rounded to the units of the messages.

References
----------
* IS-GPS-200N (2022): 20.3.2 to 20.3.5, tables 20-I to 20-XIV
* Galileo OS SIS ICD (2023): 4.1.4, 4.3, 5.1; the numerical example of annex D is a test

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


def convolve(bits: list[int]) -> list[int]:
    """Convolutional code of rate 1/2 with the generators 171 and 133 (octal); the second symbol is inverted."""
    state, out = 0, []
    for b in bits:
        state = (state >> 1) | b << 6                                                                   # the newest bit has the highest place
        out += [(state & 0o171).bit_count() & 1, 1 - ((state & 0o133).bit_count() & 1)]
    return out


def interleave(symbols: list[int], rows: int = 8) -> list[int]:
    """Block interleaver: written column by column, read row by row."""
    return [symbols[i] for r in range(rows) for i in range(r, len(symbols), rows)]
