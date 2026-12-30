"""Digital samples of civil signals of GPS and Galileo on L1, L2 and L5 as a receiver records them, for software receivers.

The samples follow from the same truth as the observations.  At the time t of the receiver the signal of a satellite left it at the satellite time ``t - P / c`` with the
pseudorange P, and its phase is ``f t - L / wavelength`` with the carrier phase L in metres; P and L contain motion, clocks, atmosphere, antennas and biases, but no
noise.  From the time of transmission follow the chip of the code and the bit of the message; from the strength its amplitude against the thermal noise, which is
added here.

GPS L1 C/A (band L1)
    BPSK with the message LNAV.
Galileo E1 (band L1)
    ``s = (e_B (a x + b y) - e_C (a x - b y)) / sqrt(2)`` with a^2 = 10/11, b^2 = 1/11 and the square waves x, y of 1.023 and 6.138 MHz; e_B carries the
    symbols of I/NAV, e_C the secondary code.  The strength of the truth is that of the component C, both together have twice its power.
GPS L2C (band L2)
    BPSK; the chips of the code CM with the message CNAV and of the longer code CL without data are sent in turn.
GPS L5 (band L5)
    Two carriers in quadrature with 10.23 million chips per second: I5 with the message CNAV and the synchronisation code of 10 bits, Q5 with one of 20 bits and
    without data, which lags I5 by 90 degrees.
Galileo E5a (band L5)
    ``s = (e_I + j e_Q) / sqrt(2)``: E5a-I with F/NAV and the secondary code CS20, E5a-Q with CS100 and without data.  The satellites send E5a and E5b together as one
    signal (AltBOC); as the interface document permits, E5a is treated as a signal of its own here.
    For these signals the strength of the truth is that of the component without data, and all components together have twice its power.
reflections
    of the effect ``multipath`` arrive as copies of the signals with their own delay, phase and amplitude.

Front end: signals and noise are computed at a multiple of the sample rate, pass a filter, are sampled, amplified and quantised.  The step of the quantiser
is the one that loses least of a weak signal in Gaussian noise, ``max E[x Q(x)]^2 / E[Q(x)^2]``: 1.96, 0.55 and 0.17 dB for one, two and three bits.

Every band is a recording of its own; recordings of the same scenario belong together to the last nanosecond, with noise of their own.

The files are made for tests of receivers in software.  The package does not transmit them, and it does not contain other signals of these satellites (P(Y), M, L1C,
E5b, E6, PRS).

References
----------
* IS-GPS-200N (2022): 3.2.3, 3.3; IS-GPS-705J (2022): 3.3.1.5, 3.3.2, 3.3.3; Galileo OS SIS ICD (2023): 2.3.1, 2.3.3
* Kaplan and Hegarty (2017): front end, quantisation
* ION GNSS SDR Metadata Standard (2020): description of the files

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pygnsslab.constants import C

from ..signals.codes import E1C_SECONDARY, E5AI_SECONDARY, NH10, NH20, e5aq_secondary, galileo_e1, galileo_e5a, gps_ca, gps_l2c, gps_l5

#: carrier frequency [Hz] of the bands, and the sample rate that is used if none is given
BANDS = {"L1": 1575.42e6, "L2": 1227.60e6, "L5": 1176.45e6}
RATES = {"L1": 4e6, "L2": 4e6, "L5": 12.5e6}
#: constellation and band: signal of the truth (band and tracking attribute of RINEX), values of the code per second, power of all components against that of this signal
SIGNALS = {("G", "L1"): ("1C", 1.023e6, 1.0), ("E", "L1"): ("1C", 12.276e6, 2.0), ("G", "L2"): ("2L", 1.023e6, 2.0), ("G", "L5"): ("5Q", 10.23e6, 2.0),
           ("E", "L5"): ("5Q", 10.23e6, 2.0)}
#: effects that describe the tracking of a receiver or work on observations only
LEFT_OUT = ("noise", "tracking-noise", "phone-tracking", "multipath-random", "multipath", "cycle-slips", "receiver-bias", "data-gaps", "channels")
#: effects whose samples are not made here
REFUSED = ("scene", "land-mobile", "ground-reflection", "interference", "spoofing", "faults", "scintillation")
#: length of the pieces in which code and phase are straight lines [s]
PIECE = 1e-3


@dataclass(frozen=True)
class FrontEnd:
    """Properties of the recording.

    ``rate``: samples per second; ``intermediate``: frequency [Hz] at which the carrier lies in the samples; ``bandwidth`` [Hz] of the filter, default: 0.8 of the rate
    (0.4 for real samples); ``bits`` per value: 1 to 16, or 32 for floating point numbers; ``real``: only one value per sample, which needs an intermediate frequency;
    ``oversampling``: computing rate divided by the sample rate; ``gain`` [dB]: error of the amplifier against the best level.
    """

    rate: float = 4e6
    intermediate: float = 0.0
    bandwidth: float | None = None
    bits: int = 8
    real: bool = False
    oversampling: int = 4
    gain: float = 0.0

    def __post_init__(self):
        if self.bits not in (*range(1, 17), 32):
            raise ValueError("I/Q: bits must be 1 to 16, or 32 for floating point numbers")
        if self.rate <= 0 or self.oversampling < 1 or int(self.oversampling) != self.oversampling:
            raise ValueError("I/Q: the rate must be positive and the oversampling a whole number")
        half = 0.5 * self.width
        if self.real and not (half <= abs(self.intermediate) <= 0.5 * self.rate - half):
            raise ValueError("I/Q: real samples need an intermediate frequency with the whole band between zero and half of the rate")
        if abs(self.intermediate) + half > 0.5 * self.rate:
            raise ValueError("I/Q: the band of the filter does not fit into the sample rate")
        if abs(self.rate * PIECE - round(self.rate * PIECE)) > 1e-9:
            raise ValueError("I/Q: the rate must be a multiple of 1 kHz")

    @property
    def width(self) -> float:
        return float(self.bandwidth) if self.bandwidth else (0.4 if self.real else 0.8) * self.rate

    def taps(self) -> np.ndarray:
        """Impulse response of the filter at the computing rate: a low pass with a Hamming window, moved to the intermediate frequency."""
        fast = self.rate * self.oversampling
        n = 2 * int(round(2.0 * fast / (0.1 * self.rate + 1.0))) + 1
        x = np.arange(n) - n // 2
        h = np.sinc(self.width / fast * x) * self.width / fast * np.hamming(n)
        return (h / h.sum()) * np.exp(2j * np.pi * self.intermediate / fast * x)

    @property
    def dtype(self):
        return np.float32 if self.bits == 32 else np.int8 if self.bits <= 8 else np.int16


# ---- quantiser ---------------------------------------------------------------------------------
def _levels(x: np.ndarray, step: float, bits: int) -> np.ndarray:
    """Odd numbers for up to 4 bits (-1, 1; -3, -1, 1, 3; ...), and for more bits as well as whole steps."""
    half = 1 << bits - 1
    if bits <= 4:
        return 2.0 * np.clip(np.floor(x / step), -half, half - 1) + 1.0
    return np.clip(np.round(x / step), -half, half - 1)


@lru_cache(maxsize=32)
def best_step(bits: int) -> tuple[float, float]:
    """Step of the quantiser relative to the standard deviation of the noise, and the loss of a weak signal [dB]."""
    x = np.linspace(-8.0, 8.0, 160001)
    p = np.exp(-0.5 * x**2)
    p /= p.sum()

    def quality(step):
        q = _levels(x, step, bits)
        return np.sum(p * x * q) ** 2 / np.sum(p * q**2)

    low, high = np.log(0.2 / 2 ** (bits - 1)), np.log(3.0)
    grid = np.exp(np.linspace(low, high, 200))
    values = [quality(s) for s in grid]
    k = int(np.argmax(values))
    fine = np.linspace(grid[max(k - 1, 0)], grid[min(k + 1, 199)], 60)
    values = [quality(s) for s in fine]
    k = int(np.argmax(values))
    return float(fine[k]), float(-10.0 * np.log10(values[k]))


# ---- signals -------------------------------------------------------------------------------------
@dataclass
class _Track:
    """One wave: delay and phase at the epochs, and amplitude."""

    letter: str
    number: int
    #: seconds after the beginning (K,), delay [m], phase [m] and its rate, amplitude against the thermal noise density [sqrt(Hz)]; nan where it is not received
    delay: np.ndarray
    phase: np.ndarray
    rate: np.ndarray
    strength: np.ndarray
    #: symbols of the message, and the satellite time [s after the beginning] of the first one
    symbols: np.ndarray
    begin: float
    band: str = "L1"


def _signs(bits: np.ndarray) -> np.ndarray:
    return 1.0 - 2.0 * bits.astype(np.float32)


def _table(track: _Track, first: int, last: int) -> np.ndarray:
    """Values of the signal number ``first`` to ``last`` since the beginning of the symbols: one for every chip, for E1 for every twelfth of a chip."""
    if track.letter == "E" and track.band == "L1":
        i = np.arange(first // 12, last // 12 + 1)
        period = i // 4092
        b = 1.0 - 2.0 * (galileo_e1(track.number, "B")[i % 4092] ^ track.symbols[period]).astype(np.float32)
        c = 1.0 - 2.0 * (galileo_e1(track.number, "C")[i % 4092] ^ E1C_SECONDARY[period % 25]).astype(np.float32)
        part = np.arange(12)
        x, y = np.where(part < 6, 1.0, -1.0) * np.sqrt(10.0 / 11.0), np.where(part % 2 == 0, 1.0, -1.0) * np.sqrt(1.0 / 11.0)
        out = np.sqrt(0.5) * (b[:, None] * (x + y) - c[:, None] * (x - y))
        return out.astype(np.float32).ravel()[first % 12: first % 12 + last - first + 1]
    if track.band == "L5":
        return _pair(track, first, last)
    i = np.arange(first, last + 1)
    if track.band == "L1":
        return _signs(gps_ca(track.number)[i % 1023] ^ track.symbols[i // 20460])
    if track.band == "L2":                                                                            # the chips of both codes in turn, CM first
        chip = i // 2
        return _signs(np.where(i % 2 == 0, gps_l2c(track.number, "M")[chip % 10230] ^ track.symbols[chip // 10230], gps_l2c(track.number, "L")[chip % 767250]))


def _pair(track: _Track, first: int, last: int) -> np.ndarray:
    """L5 and E5a: chips with and without data together."""
    out = np.empty(last - first + 1, dtype=np.complex64)
    data, pilot = _components(track.letter, track.number)
    for period in range(first // 10230, last // 10230 + 1):                                           # periods of 1 ms
        a, b = max(first, period * 10230), min(last + 1, (period + 1) * 10230)
        if track.letter == "G":
            signs = NH10[period % 10] ^ track.symbols[period // 10], NH20[period % 20]
        else:
            signs = E5AI_SECONDARY[period % 20] ^ track.symbols[period // 20], e5aq_secondary(track.number)[period % 100]
        part = slice(a - period * 10230, b - period * 10230)
        out[a - first: b - first] = (-data[part] if signs[0] else data[part]) + (-pilot[part] if signs[1] else pilot[part])
    return out


@lru_cache(maxsize=128)
def _components(letter: str, number: int) -> tuple[np.ndarray, np.ndarray]:
    """One period of the components with and without data of L5 (Q5 a quarter of a turn behind I5) or of E5a (E5a-Q in front of E5a-I)."""
    code, turn = (gps_l5, -1j) if letter == "G" else (galileo_e5a, 1j)
    return tuple((np.sqrt(0.5) * factor * _signs(code(number, c))).astype(np.complex64) for c, factor in (("I", 1.0), ("Q", turn)))


def _wave(track: _Track, seconds: np.ndarray, piece: int, n: int, fast: float) -> np.ndarray | None:
    """Samples of one wave in piece number ``piece``; amplitude for a noise of power one per hertz."""
    begin = piece * PIECE
    k = min(int(np.searchsorted(seconds, begin + 0.5 * PIECE, side="right")) - 1, seconds.size - 2)
    if k < 0 or not (np.isfinite(track.strength[k]) and np.isfinite(track.strength[k + 1])):
        return None
    h = seconds[k + 1] - seconds[k]
    ends = (begin - seconds[k]) / h, (begin + PIECE - seconds[k]) / h
    phase = []
    for u in ends:
        # cubic polynomial with the rates of the phase at both epochs
        phase.append((1 + 2 * u) * (1 - u) ** 2 * track.phase[k] + u * (1 - u) ** 2 * h * track.rate[k] + u**2 * (3 - 2 * u) * track.phase[k + 1]
                     + u**2 * (u - 1) * h * track.rate[k + 1])
    difference = track.delay - track.phase
    delay = [p + (1 - u) * difference[k] + u * difference[k + 1] for p, u in zip(phase, ends, strict=True)]
    strength = (1 - ends[0]) * track.strength[k] + ends[0] * track.strength[k + 1]
    grid = _counter(n)
    unit, carrier_frequency = SIGNALS[track.letter, track.band][1], BANDS[track.band]
    start = (begin - delay[0] / C - track.begin) * unit
    slope = (1.0 - (delay[1] - delay[0]) / PIECE / C) * unit
    first, last = int(np.floor(start)), int(np.floor(start + slope * PIECE)) + 1
    # numbers of the parts of chips in fixed-point arithmetic, 40 bits after the point
    index = (int((start - first) * 2.0**40) + int(slope / fast * 2.0**40) * grid) >> 40
    values = _table(track, first, last)[index]
    # carrier: product of a coarse and a fine table
    turns, speed = -phase[0] * carrier_frequency / C, -(phase[1] - phase[0]) / PIECE * carrier_frequency / C
    m = 128
    fine = np.exp(2j * np.pi * speed * np.arange(m) / fast).astype(np.complex64)
    coarse = np.exp(2j * np.pi * ((turns % 1.0) + speed * m * np.arange(-(-n // m)) / fast)).astype(np.complex64)
    carrier = (coarse[:, None] * fine[None]).ravel()[:n]
    carrier *= np.float32(strength) * values
    return carrier


@lru_cache(maxsize=4)
def _counter(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64)


def _filter(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Convolution by blocks (overlap and save); the output has the length and the time of ``x``."""
    size, half = 16384, taps.size // 2
    useful = size - taps.size + 1
    count = -(-x.size // useful)
    padded = np.concatenate([np.zeros(half, dtype=np.complex64), x, np.zeros(half + count * useful - x.size, dtype=np.complex64)])
    blocks = np.lib.stride_tricks.sliding_window_view(padded, size)[::useful][:count]
    response = np.fft.fft(taps, size).astype(np.complex64)
    out = np.fft.ifft(np.fft.fft(blocks, axis=1) * response, axis=1)[:, taps.size - 1:]
    return out.ravel()[: x.size]


def _chunk(args) -> np.ndarray:
    """Samples of the pieces ``first`` to ``last`` (exclusive) as they are written to the file."""
    tracks, seconds, end, seed, first, last, scale, noisy, band = args
    os_ = int(end.oversampling)
    fast, n = end.rate * os_, int(round(end.rate * os_ * PIECE))
    taps = end.taps()
    half = taps.size // 2
    margin = -(-half // n)                                                               # pieces before and after, for the filter
    out = np.empty((last - first + 2 * margin, n), dtype=np.complex64)
    for row, piece in enumerate(range(first - margin, last + margin)):
        x = np.zeros(n, dtype=np.complex64)
        for track in tracks:
            wave = _wave(track, seconds, piece, n, fast)
            if wave is not None:
                x += wave
        if end.intermediate:
            x *= np.exp(2j * np.pi * (piece * PIECE * end.intermediate % 1.0 + end.intermediate * np.arange(n) / fast)).astype(np.complex64)
        if noisy:
            rng = np.random.default_rng([seed, 7, piece + 10] + ([] if band == "L1" else [int(band[1])]))
            w = rng.standard_normal((2, n), dtype=np.float32) * np.float32(np.sqrt(0.5 * fast))
            x += w[0] + 1j * w[1]
        out[row] = x
    y = _filter(out.ravel(), taps)[margin * n: out.size - margin * n: os_]
    values = np.sqrt(2.0) * y.real if end.real else np.column_stack([y.real, y.imag]).ravel()
    if end.bits == 32:
        return (values * scale).astype(np.float32)
    return _levels(values, 1.0 / scale, end.bits).astype(end.dtype)


# ---- from a scenario to a file ---------------------------------------------------------------------
def _symbols(messages, sat: str, band: str, whole: np.datetime64, last: float) -> tuple[np.ndarray, np.datetime64]:
    """Symbols of the message from before the first signal arrives, ``whole`` second, until ``last`` seconds after it, and the time of the first one."""
    sow = int(np.floor((whole - np.datetime64("1980-01-06", "ns")).astype(np.int64) / 1e9)) - 1
    if (sat[0], band) == ("E", "L1"):
        start = whole - np.timedelta64(1, "s")
        return messages.inav(sat, start, int(last) + 4), start
    length = {("G", "L1"): 30, ("G", "L2"): 12, ("G", "L5"): 6, ("E", "L5"): 10}[sat[0], band]                        # of a frame, message or page [s]
    start, count = whole - np.timedelta64(1 + sow % length, "s"), int(last // length) + 3
    if band == "L1":
        return messages.lnav(sat, start, count), start
    return (messages.cnav(sat, start, count, length) if sat[0] == "G" else messages.fnav(sat, start, count)), start


def _tracks(sim, receiver: str | None, reflections, messages, band: str = "L1") -> tuple[list[_Track], np.ndarray]:
    data = sim[receiver] if receiver else sim.first
    truth, k = data.truth, data.truth.links
    code, phase, rate = truth.total("code"), truth.total("phase"), truth.total("rate")
    seconds, first, carrier = k.seconds, k.epochs[0], BANDS[band]
    whole = first.astype("datetime64[s]").astype("datetime64[ns]")
    out = []
    detour = amplitude = None
    if reflections is not None:
        frame = k.antenna_frame
        detour, amplitude = reflections.reflections(k.enu, np.full(len(k), C / carrier), frame)
    for j, sat in enumerate(k.satellites):
        rows = k.rows_of_satellite(j)
        if not rows.size or (sat[0], band) not in SIGNALS or not messages.has(sat):
            continue
        signal, _, power = SIGNALS[sat[0], band]
        n = k.signals[sat[0]].index(signal)
        at = k.epoch_index[rows]
        columns = {name: np.full(seconds.size, np.nan) for name in ("delay", "phase", "rate", "strength")}
        ok = ~truth.lost[rows, n]
        if not ok.any():                                                                                  # this satellite does not send the signal
            continue
        columns["delay"][at], columns["phase"][at], columns["rate"][at] = code[rows, n], phase[rows, n], rate[rows, n]
        columns["strength"][at] = np.where(ok, 10.0 ** (k.cn0[rows, n] / 20.0) * np.sqrt(power), np.nan)
        symbols, start = _symbols(messages, sat, band, whole, float(seconds[-1]))
        begin = float((start - first).astype("timedelta64[ns]").astype(np.int64)) / 1e9
        out.append(_Track(sat[0], int(sat[1:]), **columns, symbols=symbols, begin=begin, band=band))
        for i in range(0 if detour is None else detour.shape[1]):
            if not np.any(np.abs(amplitude[rows, i]) > 0):
                continue
            extra, a = np.full(seconds.size, np.nan), np.full(seconds.size, np.nan, dtype=complex)
            extra[at], a[at] = detour[rows, i], amplitude[rows, i]
            turn = -np.unwrap(np.nan_to_num(np.angle(a))) * C / carrier / (2.0 * np.pi)
            copy = {"delay": columns["delay"] + extra, "phase": columns["phase"] + extra + turn, "strength": columns["strength"] * np.abs(a)}
            copy["rate"] = columns["rate"] + np.gradient(extra + turn, seconds)
            out.append(_Track(sat[0], int(sat[1:]), **copy, symbols=symbols, begin=begin, band=band))
    if not out:
        raise ValueError(f"I/Q: no satellite of GPS or Galileo is received on {band}")
    return out, seconds


def simulate_signals(scenario, receiver: str | None = None, bands: tuple[str, ...] = ("L1",)):
    """Simulation of the scenario with the signals of these ``bands``, as it is used for the samples, and the effect ``multipath`` or None."""
    import copy as copies

    from ..effects import create
    from ..engine import simulate
    from ..scenario.config import Scenario

    if isinstance(scenario, (str, Path)):
        scenario = Scenario.read(scenario)
    folder = scenario.folder if isinstance(scenario, Scenario) else Path()
    d = scenario.to_dict() if isinstance(scenario, Scenario) else copies.deepcopy(scenario)
    d["receiver"] = [r for i, r in enumerate(d["receiver"]) if (r.get("name") == receiver if receiver else i == 0)]
    if not d["receiver"]:
        raise ValueError(f"I/Q: there is no receiver {receiver!r}")
    wrong = [b for b in bands if b not in BANDS]
    if wrong:
        raise ValueError(f"I/Q: there is no band {wrong[0]!r}; available: {', '.join(BANDS)}")
    signals = {s: [SIGNALS[s, b][0] for b in bands if (s, b) in SIGNALS] for s in "GE"}
    d["receiver"][0]["signals"] = signals
    d["space"] = {**d.get("space", {}), "systems": "".join(s for s in d.get("space", {}).get("systems", "GE") if signals.get(s))}
    d.pop("products", None)
    scenario = Scenario.from_dict(d, folder)
    if scenario.interval > 1.0:
        raise ValueError("I/Q: the interval of the scenario must not be longer than 1 s")
    options = scenario.effect_options(scenario.receivers[0])
    for name in REFUSED:
        if name in options:
            raise ValueError(f"I/Q: the effect {name!r} is not available for samples")
    sim = simulate(scenario, without=tuple(n for n in LEFT_OUT if n in options))
    reflections = None
    if "multipath" in options:
        reflections = create("multipath", options["multipath"])
        reflections.prepare(sim.world, scenario.receivers[0])
    return sim, reflections


def write_iq(path, scenario, front_end: FrontEnd | None = None, receiver: str | None = None, noise: bool = True, workers: int | None = None, band: str = "L1") -> Path:
    """Write the samples of one ``band`` ("L1", "L2" or "L5") for the whole duration of a scenario, and a metadata file (``.sdrx``).

    Complex samples are written as pairs I, Q.  Values of 1 to 8 bits take one byte each, 9 to 16 bits two bytes (little endian), 32 bits are floating point
    numbers.  ``noise``: with thermal noise.  Returns the path of the samples.
    """
    from .navbits import Messages

    end, path = front_end or FrontEnd(rate=RATES.get(band, 4e6)), Path(path)
    sim, reflections = simulate_signals(scenario, receiver, (band,))
    tracks, seconds = _tracks(sim, receiver and sim.scenario.receivers[0].name, reflections, Messages(sim.world.nav), band)
    pieces = int(np.floor(seconds[-1] / PIECE + 1e-9))
    if pieces < 1:
        raise ValueError("I/Q: the scenario is too short")
    # level: thermal noise in the band of the filter, and the signals
    power = np.sum(np.abs(end.taps()) ** 2) * end.rate * end.oversampling if noise else 0.0
    power += sum(float(np.nan_to_num(np.nanmean(t.strength**2) if np.isfinite(t.strength).any() else 0.0)) for t in tracks)
    # each of the two values has half of the power; the only value of real samples has all of it
    sigma = np.sqrt(power if end.real else 0.5 * power)
    scale = (1.0 if end.bits == 32 else 1.0 / best_step(end.bits)[0]) / sigma * 10.0 ** (end.gain / 20.0)
    size = max(min(200, -(-pieces // (4 * (os.cpu_count() or 1)))), 20)
    jobs = [(tracks, seconds, end, sim.scenario.seed, a, min(a + size, pieces), scale, noise, band) for a in range(0, pieces, size)]
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        if workers == 1:
            for job in jobs:
                fh.write(_chunk(job).tobytes())
        else:
            with ProcessPoolExecutor(workers) as pool:
                for part in pool.map(_chunk, jobs):
                    fh.write(part.tobytes())
    write_metadata(path.with_suffix(".sdrx"), path, end, sim.scenario.epochs[0], band)
    return path


def write_metadata(path, samples: Path, end: FrontEnd, start, band: str = "L1") -> Path:
    """Description of the samples after the ION GNSS SDR Metadata Standard (2020).

    The values are described as they are stored, as numbers in two's complement with 8 or 16 bits or as floating point numbers; how many levels the quantiser has is a
    comment.
    """
    from pygnsslab import gtime

    size = end.dtype().itemsize
    count = 1 if end.real else 2
    text = f"""<?xml version="1.0" encoding="UTF-8"?>
<metadata xmlns="http://www.ion.org/standards/sdrwg/schema/metadata.xsd">
  <system id="PyGNSSSim">
    <comment format="text">SIMULATED DATA, NOT RECEIVED</comment>
    <freqbase format="Hz">{end.rate:.6f}</freqbase>
    <equipment>PyGNSSSim</equipment>
    <source id="Simulator">
      <type>Simulator</type>
      <polarization>RHCP</polarization>
    </source>
  </system>
  <band id="{band}">
    <centerfreq format="Hz">{BANDS[band]:.6f}</centerfreq>
    <translatedfreq format="Hz">{end.intermediate:.6f}</translatedfreq>
    <delaybias format="sec">0.0</delaybias>
    <bandwidth format="Hz">{end.width:.6f}</bandwidth>
  </band>
  <lane id="{band}">
    <bandsrc idband="{band}" idsrc="Simulator"/>
    <system id="PyGNSSSim"/>
    <block>
      <cycles>0</cycles>
      <sizeheader>0</sizeheader>
      <sizefooter>0</sizefooter>
      <chunk>
        <sizeword>{size}</sizeword>
        <countwords>{count}</countwords>
        <endian>Little</endian>
        <padding>None</padding>
        <wordshift>Left</wordshift>
        <lump>
          <stream id="{band}">
            <comment format="text">quantiser: {'none' if end.bits == 32 else f'{end.bits} bits'}</comment>
            <ratefactor>1</ratefactor>
            <quantization>{8 * size}</quantization>
            <packedbits>{8 * size * count}</packedbits>
            <alignment>Undefined</alignment>
            <shift>Left</shift>
            <format>{'IF' if end.real else 'IQ'}</format>
            <encoding>{'FP' if end.bits == 32 else 'TC'}</encoding>
            <band id="{band}"/>
          </stream>
        </lump>
      </chunk>
    </block>
  </lane>
  <file>
    <url>{samples.name}</url>
    <timestamp>{np.datetime_as_string(gtime.gpst_to_utc(start), unit='us')}Z</timestamp>
    <lane id="{band}"/>
  </file>
</metadata>
"""
    path = Path(path)
    path.write_text(text, encoding="utf-8")
    return path
