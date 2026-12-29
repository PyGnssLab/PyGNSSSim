"""Ranging codes of GPS L1 C/A and Galileo E1.

The C/A code is the sum modulo two of two shift registers of ten stages; the satellites differ in the two stages of the second register that are added up.
The codes of Galileo E1-B and E1-C were found by optimisation and are stored in memory: ``e1_codes.bin`` has 50 codes of 4092 bits for each component, filled up to
512 bytes per code.  They belong to the interface document of the European Union, which permits their use in software; the file was made from the copy in the source of
GNSS-SDR.  All of them have as many ones as zeros and an autocorrelation of zero at a delay of one chip, which a single wrong bit would change.

A chip or bit of zero stands for the level +1, one for -1.

References
----------
* IS-GPS-200N (2022): 3.3.2.3, table 3-Ia
* Galileo OS SIS ICD (2023): 2.3.3 (modulation), 3.4 (codes), table 20 (secondary code CS25_1), annex C

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources

import numpy as np

#: stages of the second register that are added up, and the first ten chips as an octal number: PRN 1 to 32
CA_CODES = (
    (2, 6, 0o1440), (3, 7, 0o1620), (4, 8, 0o1710), (5, 9, 0o1744), (1, 9, 0o1133), (2, 10, 0o1455), (1, 8, 0o1131), (2, 9, 0o1454), (3, 10, 0o1626), (2, 3, 0o1504),
    (3, 4, 0o1642), (5, 6, 0o1750), (6, 7, 0o1764), (7, 8, 0o1772), (8, 9, 0o1775), (9, 10, 0o1776), (1, 4, 0o1156), (2, 5, 0o1467), (3, 6, 0o1633), (4, 7, 0o1715),
    (5, 8, 0o1746), (6, 9, 0o1763), (1, 3, 0o1063), (4, 6, 0o1706), (5, 7, 0o1743), (6, 8, 0o1761), (7, 9, 0o1770), (8, 10, 0o1774), (1, 6, 0o1127), (2, 7, 0o1453),
    (3, 8, 0o1625), (4, 9, 0o1712))
#: secondary code of E1-C, one chip for each period of the primary code (4 ms)
E1C_SECONDARY = np.array([int(c) for c in "0011100000001010110110010"], dtype=np.uint8)


@lru_cache(maxsize=32)
def gps_ca(prn: int) -> np.ndarray:
    """The 1023 chips (0, 1) of the C/A code; 1.023 Mcps."""
    if not 1 <= prn <= 32:
        raise ValueError(f"there is no C/A code of a GPS satellite with the number {prn}")
    a, b, _ = CA_CODES[prn - 1]
    g1, g2, out = [1] * 10, [1] * 10, np.empty(1023, dtype=np.uint8)
    for i in range(1023):
        out[i] = g1[9] ^ g2[a - 1] ^ g2[b - 1]
        g1 = [g1[2] ^ g1[9], *g1[:9]]
        g2 = [g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9], *g2[:9]]
    return out


@lru_cache(maxsize=1)
def _memory_codes() -> np.ndarray:
    data = np.frombuffer(resources.files("pygnsssim.signals").joinpath("e1_codes.bin").read_bytes(), dtype=np.uint8)
    return np.unpackbits(data.reshape(2, 50, 512), axis=2)[:, :, :4092]


def galileo_e1(number: int, component: str = "B") -> np.ndarray:
    """The 4092 chips (0, 1) of the primary code of E1-B or E1-C; 1.023 Mcps."""
    if not 1 <= number <= 50 or component not in ("B", "C"):
        raise ValueError(f"there is no code E1-{component} with the number {number}")
    return _memory_codes()["BC".index(component), number - 1]
