"""The signals of all constellations: modulation, strength, and the satellites that send them.

Strength
    ``a + b sin(E) + c sin(E)^2`` is the median carrier-to-noise density [dB-Hz] at ten stations with geodetic receivers of four makes; it was measured
    with ``validation/signal_strength.py`` (results in ``validation/results/signal_strength.txt``).  Signals that the stations do not observe have the
    values of a similar one.

Satellites
    By the type of the satellite in the antenna file of the IGS.  Satellites of unknown type are supposed to send everything.

References
----------
* IS-GPS-200N (2022), IS-GPS-705J (2022): signals and codes of GPS
* Galileo OS SIS ICD (2023): signals of Galileo
* Romero (2020): names of the signals (RINEX 3.05, tables 5 to 11)
* Meurer and Antreich (2017): modulations of all constellations

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from .modulation import ALTBOC, MBOC, Modulation, bpsk

_P = bpsk(10)
_CA = bpsk(1)

#: constellation and band -> modulation; single tracking modes that differ are in :data:`_MODES`
_BANDS = {
    "G1": _CA, "G2": _CA, "G5": _P,
    "E1": MBOC, "E5": _P, "E7": _P, "E8": ALTBOC, "E6": bpsk(5),
    "C2": bpsk(2), "C1": MBOC, "C5": _P, "C7": _P, "C8": ALTBOC, "C6": _P,
    "R1": bpsk(0.5), "R2": bpsk(0.5), "R3": _P, "R4": _CA, "R6": _CA,
    "J1": _CA, "J2": _CA, "J5": _P, "J6": bpsk(5),
    "I5": _CA, "I9": _CA, "I1": _CA, "S1": _CA, "S5": _P,
}
_MODES = {
    **{f"G1{m}": MBOC for m in "SLX"}, **{f"G1{m}": _P for m in "PWYM"}, **{f"G2{m}": _P for m in "PWYMDN"},
    **{f"J1{m}": MBOC for m in "SLX"}, "R1P": bpsk(5), "R2P": bpsk(5), **{f"C7{m}": bpsk(2) for m in "IQX"},
}

#: a, b, c of the strength
_STRENGTH = {
    "G1C": (33.7, 25.1, -7.7), "G1L": (34.6, 25.6, -10.5), "G1W": (15.9, 52.8, -14.8), "G1X": (34.2, 25.2, -6.6),
    "G2L": (31.1, 24.6, -7.5), "G2S": (37.2, 20.9, -4.6), "G2W": (19.7, 49.1, -15.2), "G2X": (34.3, 18.2, 0.3), "G5Q": (39.6, 20.7, -5.4), "G5X": (40.2, 17.8, 0.5),
    "E1C": (36.2, 22.4, -9.7), "E1X": (33.5, 28.1, -9.3), "E5Q": (34.5, 29.6, -11.6), "E5X": (37.2, 21.0, -2.8), "E7Q": (35.4, 27.5, -9.8),
    "E7X": (37.7, 20.7, -2.1), "E8Q": (39.2, 20.8, -4.4), "E8X": (40.9, 21.1, -2.9), "E6B": (34.7, 22.7, -3.2), "E6C": (38.7, 21.5, -4.3), "E6X": (35.7, 26.0, -9.4),
    "C1P": (33.4, 30.0, -12.7), "C1X": (32.7, 27.1, -7.1), "C2I": (33.3, 30.2, -10.8), "C5P": (37.4, 21.9, -5.4), "C5X": (38.2, 20.2, -2.1),
    "C6I": (34.9, 24.0, -6.0), "C7D": (34.8, 22.9, -4.6),
    "R1C": (36.1, 31.9, -15.2), "R1P": (34.6, 32.6, -14.6), "R2C": (35.7, 24.0, -8.5), "R2P": (35.1, 25.6, -9.8), "R3Q": (34.7, 18.4, -0.7),
}
#: factor and slope of the code noise, factor and slope of the phase noise against the formulas; measured with ``validation/zero_baseline.py``
NOISE: dict[str, tuple[float, float, float, float]] = {
    "G1C": (1.63, 0.95, 1.49, 1.00), "G2W": (1.69, 0.75, 0.52, 0.45), "G5Q": (3.45, 1.15, 0.78, 1.05),
    "E1C": (2.63, 1.00, 1.10, 1.10), "E5Q": (2.50, 1.25, 0.69, 1.05), "E7Q": (2.74, 1.25, 0.72, 1.05), "E8Q": (3.49, 2.00, 0.69, 1.15),
    "C2I": (3.02, 0.70, 1.64, 0.75), "C6I": (2.59, 1.05, 0.59, 1.05), "C1P": (2.98, 0.90, 1.21, 1.00), "C5P": (2.89, 1.30, 0.73, 1.10),
}
#: signals whose strength follows from a link budget: those of own constellations, see :mod:`pygnsssim.signals.custom`
LINKS: dict = {}
#: for bands without a measured signal
_SIMILAR = {"G1": "G1C", "G2": "G2L", "G5": "G5Q", "E1": "E1C", "E5": "E5Q", "E7": "E7Q", "E8": "E8Q", "E6": "E6C", "C1": "C1P", "C2": "C2I", "C5": "C5P",
            "C6": "C6I", "C7": "C7D", "C8": "E8Q", "R1": "R1C", "R2": "R2C", "R3": "R3Q", "R4": "G1C", "R6": "G2L", "J1": "G1C", "J2": "G2L", "J5": "G5Q", "J6": "E6C",
            "I5": "G5Q", "I9": "G5Q", "I1": "G1C", "S1": "G1C", "S5": "G5Q"}

_GPS_OLD = ("1C", "1W", "1P", "2W", "2P", "1Y", "2Y", "2D")
_GPS_L2C = ("2S", "2L", "2X", "2C", "1M", "2M")
_L5 = ("5I", "5Q", "5X")
_L1C = ("1S", "1L", "1X")
_BDS2 = ("2I", "2Q", "2X", "7I", "7Q", "7X", "6I", "6Q", "6X")
_BDS3 = ("2I", "2Q", "2X", "1D", "1P", "1X", "5D", "5P", "5X", "7D", "7P", "7Z", "8D", "8P", "8X", "6I", "6Q", "6X", "6D", "6P", "6Z")
_GLO = ("1C", "1P", "2C", "2P")

#: beginning of the type of the satellite -> signals that it sends
SENT = (
    ("BLOCK IIR-M", _GPS_OLD + _GPS_L2C), ("BLOCK IIR", _GPS_OLD), ("BLOCK IIF", _GPS_OLD + _GPS_L2C + _L5), ("BLOCK IIA", _GPS_OLD),
    ("BLOCK III", _GPS_OLD + _GPS_L2C + _L5 + _L1C),
    ("BEIDOU-2", _BDS2), ("BEIDOU-3", _BDS3),
    ("GLONASS-M", _GLO), ("GLONASS-K", _GLO + ("3I", "3Q", "3X", "4A", "4B", "4X", "6A", "6B", "6X")),
)


def modulation(system: str, signal: str) -> Modulation:
    """Modulation of a signal, e.g. ``modulation("G", "5Q")``."""
    return _MODES.get(system + signal) or _BANDS.get(system + signal[0]) or _CA


def strength(system: str, signal: str) -> tuple[float, float, float]:
    """Coefficients a, b, c of the carrier-to-noise density of a geodetic receiver."""
    name = system + signal
    return _STRENGTH.get(name) or _STRENGTH[_SIMILAR.get(name[:2], "G1C")]


def noise_correction(system: str, signal: str) -> tuple[float, float, float, float]:
    """Factor and slope of the noise of code and of phase, see :data:`NOISE`."""
    name = system + signal
    if name in NOISE:
        return NOISE[name]
    if modulation(system, signal) is _P and signal[0] in "12":                                   # codeless tracking of the encrypted signals
        return NOISE.get("G2W", (1.0, 1.0, 1.0, 1.0))
    return NOISE.get(_SIMILAR.get(name[:2], "G1C"), NOISE.get("G1C", (1.0, 1.0, 1.0, 1.0)))


def of_signal(table: dict, name: str) -> dict | tuple:
    """Entry of ``table`` for a signal such as ``G2L``, or for its band ``G2``; empty if there is none."""
    return table.get(name) or table.get(name[:2]) or {}


def sends(kind: str, signal: str) -> bool:
    """Whether a satellite of the type ``kind`` (antenna file) sends the signal."""
    for start, signals in SENT:
        if kind.startswith(start):
            return signal in signals
    return True
