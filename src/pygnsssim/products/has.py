"""Corrections of the Galileo High Accuracy Service (HAS): messages of type 1 and the pages in which the satellites send them on E6-B.

A message has a mask (satellites and signals), corrections of the orbits in the directions of the motion, corrections of the clocks, and biases of code and phase, all
relative to the broadcast ephemerides I/NAV (Galileo) and LNAV (GPS).  Orbits, code and phase biases go into one message, the clocks into another one that is sent more
often.  A message of k pages of 424 bits is spread by a Reed-Solomon code over GF(256) onto 255 pages; any k different ones of them give the message back.
Every second each satellite sends one page of 448 bits, in a frame with checksum.

The file ``.has`` has one line for each page: time of the start, satellite, and the 492 bits of the frame (reserved bits, HAS page, checksum, tail) as hexadecimal text,
filled up with zeros to 496 bits.

References
----------
* Galileo HAS SIS ICD (2022): all tables and equations; the generator matrix and the example of its annexes serve as tests

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import C
from pygnsslab.gnss import frequency

from .rtcm import Bits, crc24q
from .stream import Corrections

#: table 20: signals of RINEX by their index in the signal mask
SIGNALS = {"E": {0: "1B", 1: "1C", 2: "1X", 3: "5I", 4: "5Q", 5: "5X", 6: "7I", 7: "7Q", 8: "7X", 9: "8I", 10: "8Q", 11: "8X", 12: "6B", 13: "6C", 14: "6X"},
           "G": {0: "1C", 3: "1S", 4: "1L", 5: "1X", 6: "2S", 7: "2L", 8: "2X", 9: "2P", 11: "5I", 12: "5Q", 13: "5X"}}
#: table 23: validity intervals [s]
VALIDITY = (5, 10, 15, 20, 30, 60, 90, 120, 180, 240, 300, 600, 900, 1800, 3600)
#: signals of the ionosphere-free combination to which the clocks of the navigation messages refer: LNAV and I/NAV
_CLOCK_PAIR = {"G": ("1", "2"), "E": ("1", "7")}
_IDENTIFIER = {"G": 0, "E": 2}


# ---- Reed-Solomon code -----------------------------------------------------------------
@lru_cache(maxsize=1)
def _field() -> tuple[np.ndarray, np.ndarray]:
    """Powers and logarithms of the primitive element of GF(256), polynomial x^8 + x^4 + x^3 + x^2 + 1."""
    power, log, v = np.zeros(512, dtype=int), np.zeros(256, dtype=int), 1
    for i in range(255):
        power[i] = power[i + 255] = v
        log[v] = i
        v = v << 1 ^ (0x11D if v & 0x80 else 0)
    return power, log


def _multiply(a, b) -> np.ndarray:
    power, log = _field()
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    return np.where((a == 0) | (b == 0), 0, power[log[a] + log[b]])


@lru_cache(maxsize=1)
def generator() -> np.ndarray:
    """Systematic generator matrix (255, 32) of the code RS(255, 32, 224), equation (15)."""
    power, _ = _field()
    g = np.array([1])                                                                       # coefficients, highest power first
    for i in range(1, 224):
        g = np.concatenate([g, [0]]) ^ np.concatenate([[0], _multiply(g, power[i])])
    out = np.zeros((255, 32), dtype=int)
    for column in range(32):
        rest = np.zeros(255, dtype=int)
        rest[column] = 1
        for i in range(32):
            if rest[i]:
                rest[i: i + 224] ^= _multiply(g, rest[i])
        out[32:, column] = rest[32:]
        out[column, column] = 1
    return out


def encode(message: bytes) -> np.ndarray:
    """The 255 encoded pages (255, 53) of a message whose length is a multiple of 53 bytes; those beyond its own length and up to 32 are zero and not sent."""
    m = np.frombuffer(message, dtype=np.uint8).astype(int).reshape(-1, 53)
    if len(m) > 32:
        raise ValueError("a HAS message has at most 32 pages")
    out = np.zeros((255, 53), dtype=int)
    for i, row in enumerate(m):
        out ^= _multiply(generator()[:, i][:, None], row[None])
    return out


def page(content, number: int, identifier: int, size: int, status: int = 1) -> bytes:
    """Frame of the message C/NAV (492 bits and four zeros) with an encoded page: tables 5 to 8.

    ``number`` of the page (1 to 255), ``identifier`` of the message (0 to 31), ``size``: number of pages of the message, ``status``: 0 test, 1 operational.
    The reserved bits are ones as in the example of annex C.
    """
    b = Bits().unsigned(0x3FFF, 14).unsigned(status, 2).unsigned(0, 2).unsigned(1, 2).unsigned(identifier, 5).unsigned(size - 1, 5).unsigned(number, 8)
    for v in content:
        b.unsigned(int(v), 8)
    # the checksum covers 462 bits; zeros in front of them do not change it
    return ((b._value << 24 | crc24q(b._value.to_bytes(58, "big"))) << 6 << 4).to_bytes(62, "big")


# ---- messages ------------------------------------------------------------------------------
def _pack(bits: Bits) -> bytes:
    """Fill up with 0101... to whole pages."""
    for i in range(-bits._length % 424):
        bits.unsigned(i % 2, 1)
    return bits._value.to_bytes(bits._length // 8, "big")


class HasCorrections(Corrections):
    """HAS messages of a simulation.

    ``interval`` [s] of the clocks, ``bias_interval`` of orbits and biases; ``signals``: system -> signals with biases, default: those of the first receiver.
    """

    def __init__(self, simulation, interval: float = 10.0, bias_interval: float = 50.0, signals: dict | None = None):
        super().__init__(simulation, interval, bias_interval)
        self.satellites = [s for s in self.satellites if s[0] in "GE"]
        chosen = signals or simulation.first.truth.links.signals
        self.signals = {}
        for letter in dict.fromkeys(s[0] for s in self.satellites):
            wanted = {("2P" if letter == "G" and s == "2W" else s) for s in chosen.get(letter, [])}
            self.signals[letter] = [i for i, name in SIGNALS[letter].items() if name in wanted]
        self._mask = self._set = 0
        self._known: tuple = ()

    def _offset(self, antenna, sat: str) -> np.ndarray:
        """Phase centre of the ionosphere-free combination of the clocks."""
        one, two = _CLOCK_PAIR[sat[0]]
        f1, f2 = (frequency(sat[0], b) ** 2 for b in (one, two))
        a, b = (np.asarray(antenna.pco(f"{sat[0]}0{x}")) for x in (one, two))
        return (f1 * a - f2 * b) / (f1 - f2)

    def issue(self, sat: str, t) -> int | None:
        row = self.broadcast._select(sat, t)
        return None if row is None else int(self.world.nav[sat[0]]["iode"][row]) & (1023 if sat[0] == "E" else 255)

    def _head(self, t, flags: str) -> Bits:
        hour = int(gtime.seconds_of_day(t)) % 3600
        return Bits().unsigned(hour, 12).unsigned(int(flags, 2), 6).unsigned(0, 4).unsigned(self._mask, 5).unsigned(self._set, 5)

    @staticmethod
    def _index(interval: float) -> int:
        """The shortest validity that lasts for two intervals."""
        return next((i for i, v in enumerate(VALIDITY) if v >= 2.0 * interval), len(VALIDITY) - 1)

    def _set_up(self, t) -> None:
        """Choose the satellites, and count the mask and the set of ephemerides when they change."""
        issues = {s: self.issue(s, t) for s in self.satellites}
        issues = {s: k for s, k in issues.items() if k is not None}
        ok = list(issues)
        if ok:
            orbit, clock = self.differences(ok, t, 0.0)
            ok = [s for s, o, c in zip(ok, orbit, clock, strict=True) if np.isfinite(o).all() and np.isfinite(c) and abs(o[0]) < 10.2 and np.abs(o[1:]).max() < 16.3
                  and abs(c) < 40.9]
        now = tuple((s, issues[s]) for s in ok)
        if now != self._known:
            if self._known:
                self._set = (self._set + 1) % 32
                if [s for s, _ in now] != [s for s, _ in self._known]:
                    self._mask = (self._mask + 1) % 32
            self._known = now

    def orbits_and_biases(self, t) -> bytes:
        """Message with mask, orbits and, if the truth has biases, biases."""
        self._set_up(t)
        names = [s for s, _ in self._known]
        data = self.products.bias
        with_bias = data is not None and any(self.signals.values())
        b = self._head(t, "110011" if with_bias else "110000")
        letters = [x for x in "GE" if any(s[0] == x for s in names)]
        b.unsigned(len(letters), 4)
        for x in letters:
            b.unsigned(_IDENTIFIER[x], 4)
            for i in range(1, 41):
                b.unsigned(f"{x}{i:02d}" in names, 1)
            for i in range(16):
                b.unsigned(i in self.signals[x], 1)
            b.unsigned(0, 1).unsigned(0, 3)
        b.unsigned(0, 6)
        b.unsigned(self._index(self.bias_interval), 4)
        ordered = [s for x in letters for s in sorted(n for n in names if n[0] == x)]
        orbit, _ = self.differences(ordered, t, 0.0)
        for s, o in zip(ordered, orbit, strict=True):
            b.unsigned(dict(self._known)[s], 10 if s[0] == "E" else 8)
            b.scaled(-o[0], 0.0025, 13).scaled(-o[1], 0.0080, 12).scaled(-o[2], 0.0080, 12)
        if with_bias:
            code = [[self._bias(data.find_code_osb, s, "C", i, t) for i in self.signals[s[0]]] for s in ordered]
            phase = [[self._bias(data.find_phase_osb, s, "L", i, t) for i in self.signals[s[0]]] for s in ordered]
            b.unsigned(self._index(self.bias_interval), 4)
            for v in (v for row in code for v in row):
                b.signed(-1024 if v is None or abs(v) > 20.46 else round(v / 0.02), 11)
            b.unsigned(self._index(self.bias_interval), 4)
            for s, row in zip(ordered, phase, strict=True):
                for i, v in zip(self.signals[s[0]], row, strict=True):
                    if v is not None:                                                             # whole cycles are ambiguities
                        v = v * frequency(s[0], SIGNALS[s[0]][i][0]) / C
                        v -= np.round(v)
                    b.signed(-1024 if v is None else round(v / 0.01), 11).unsigned(0, 2)
        return _pack(b)

    def _bias(self, find, sat: str, kind: str, index: int, t) -> float | None:
        name = SIGNALS[sat[0]][index]
        value = find(sat, kind + name, t, "strict")[0]
        if value is None and name == "2P":                                                       # the products have the P(Y) code tracked without its key
            value = find(sat, kind + "2W", t, "strict")[0]
        return None if value is None else -value

    def clocks(self, t) -> bytes:
        """Message with the clocks of all satellites of the mask."""
        names = [s for s, _ in self._known]
        letters = [x for x in "GE" if any(s[0] == x for s in names)]
        ordered = [s for x in letters for s in sorted(n for n in names if n[0] == x)]
        _, clock = self.differences(ordered, t, 0.0)
        issues = [self.issue(s, t) for s in ordered]
        b = self._head(t, "001000").unsigned(self._index(self.interval), 4)
        factor = {}
        for x in letters:
            largest = max((abs(c) for s, c in zip(ordered, clock, strict=True) if s[0] == x and np.isfinite(c)), default=0.0)
            factor[x] = min(max(int(np.ceil(largest / 10.235)), 1), 4)
            b.unsigned(factor[x] - 1, 2)
        for s, c, k in zip(ordered, clock, issues, strict=True):
            value = c / factor[s[0]]
            # corrections belong to the ephemerides of the message with the orbits
            usable = np.isfinite(value) and abs(value) < 10.235 and k == dict(self._known)[s]
            b.signed(round(value / 0.0025) if usable else -4096, 13)
        return _pack(b)

    def at(self, t) -> list[bytes]:
        """Messages that begin at ``t``."""
        seconds, out = float(gtime.seconds_of_day(t)), []
        if not self._known or abs(seconds / self.bias_interval - round(seconds / self.bias_interval)) < 1e-6:
            out.append(self.orbits_and_biases(t))
        if out or abs(seconds / self.interval - round(seconds / self.interval)) < 1e-6:
            out.append(self.clocks(t))
        return out


def pages(simulation, senders: list[str] | None = None, status: int = 1, **options):
    """Yield (time, satellite, frame) for every second of the scenario; ``senders``: Galileo satellites that send, at most 20."""
    corrections, scenario = HasCorrections(simulation, **options), simulation.scenario
    senders = list(senders or [s for s in simulation.world.nav.satellites if s[0] == "E"])[:20]
    if not senders:
        raise ValueError("HAS: there are no Galileo satellites to send the corrections")
    waiting, identifier, turn = [], -1, 0
    first, last = scenario.epochs[0].astype("datetime64[s]"), scenario.epochs[-1].astype("datetime64[s]")
    for t in np.arange(first, last + np.timedelta64(1, "s")).astype("datetime64[ns]"):
        for m in corrections.at(t):
            identifier = (identifier + 1) % 32
            size = len(m) // 53
            # own pages first, then those of the code; a new message of the same kind replaces the old one
            order = [*range(1, size + 1), *range(33, 256)]
            kind = m[1] & 0x0F                                                                     # flags of mask, orbits and clocks
            waiting = [w for w in waiting if w[0] != kind] + [[kind, encode(m), identifier, size, order, 0]]
        for s in senders:
            if not waiting:
                break
            w = waiting[turn % len(waiting)]
            turn += 1
            number = w[4][w[5] % len(w[4])]
            w[5] += 1
            yield t, s, page(w[1][number - 1], number, w[2], w[3], status)


def write_has(path, simulation, **options) -> Path:
    """The pages as a text file."""
    path = Path(path)
    with open(path, "w", encoding="ascii") as fh:
        fh.write("# SIMULATED DATA, NOT RECEIVED; GPS time, satellite, C/NAV frame of 492 bits\n")
        for t, s, data in pages(simulation, **options):
            fh.write(f"{np.datetime_as_string(t, unit='s')} {s} {data.hex()}\n")
    return path
