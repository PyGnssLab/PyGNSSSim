"""Ranging codes of GPS L1 C/A, L2C and L5, and of Galileo E1 and E5a.

The C/A code is the sum modulo two of two shift registers of ten stages; the satellites differ in the two stages of the second register that are added up.
The codes of Galileo E1-B and E1-C were found by optimisation and are stored in memory: ``e1_codes.bin`` has 50 codes of 4092 bits for each component, filled up to
512 bytes per code.  They belong to the interface document of the European Union, which permits their use in software; the file was made from the copy in the source of
GNSS-SDR.  All of them have as many ones as zeros and an autocorrelation of zero at a delay of one chip, which a single wrong bit would change.

L2C has two codes from one shift register of 27 stages with different initial states, CM of 10230 chips (20 ms) and CL of 767250 chips (1.5 s).  Their chips are sent
in turn.  L5 has a code with data (I5) and one without (Q5); each is the sum of the sequences XA and XB of 13 stages, of which XB starts at another place for every
satellite.  The codes of E5a (I with data, Q without) are sums of two sequences of 14 stages, the second one with an initial state for every satellite.  Synchronisation
(Neuman-Hofman) and secondary codes multiply the periods of the codes.

A chip or bit of zero stands for the level +1, one for -1.

References
----------
* IS-GPS-200N (2022): 3.3.2.3, table 3-Ia; L2C: 3.3.2.4, table 3-IIa
* IS-GPS-705J (2022): 3.3.2.2, 3.3.2.3, 3.3.3.1.2, table 3-Ia
* Galileo OS SIS ICD (2023): 2.3.3 (modulation), 3.4 (codes), tables 15 to 17, tables 20 and 22 (secondary codes), annex C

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
#: initial states of the register of L2C as octal numbers, for CM and CL: PRN 1 to 37
L2C_STATES = (
    (0o742417664, 0o624145772), (0o756014035, 0o506610362), (0o002747144, 0o220360016), (0o066265724, 0o710406104), (0o601403471, 0o001143345), (0o703232733,
    0o053023326), (0o124510070, 0o652521276), (0o617316361, 0o206124777), (0o047541621, 0o015563374), (0o733031046, 0o561522076), (0o713512145, 0o023163525),
    (0o024437606, 0o117776450), (0o021264003, 0o606516355), (0o230655351, 0o003037343), (0o001314400, 0o046515565), (0o222021506, 0o671511621), (0o540264026,
    0o605402220), (0o205521705, 0o002576207), (0o064022144, 0o525163451), (0o120161274, 0o266527765), (0o044023533, 0o006760703), (0o724744327, 0o501474556),
    (0o045743577, 0o743747443), (0o741201660, 0o615534726), (0o700274134, 0o763621420), (0o010247261, 0o720727474), (0o713433445, 0o700521043), (0o737324162,
    0o222567263), (0o311627434, 0o132765304), (0o710452007, 0o746332245), (0o722462133, 0o102300466), (0o050172213, 0o255231716), (0o500653703, 0o437661701),
    (0o755077436, 0o717047302), (0o136717361, 0o222614207), (0o756675453, 0o561123307), (0o435506112, 0o240713073))
#: chips by which the sequence XB of L5 is advanced, for I5 and Q5: PRN 1 to 37
L5_ADVANCE = (
    (266, 1701), (365, 323), (804, 5292), (1138, 2020), (1509, 5429), (1559, 7136), (1756, 1041), (2084, 5947), (2170, 4315), (2303, 148), (2527, 535), (2687, 1939),
    (2930, 5206), (3471, 5910), (3940, 3595), (4132, 5135), (4332, 6082), (4924, 6990), (5343, 3546), (5443, 1523), (5641, 4548), (5816, 4484), (5898, 1893), (5918,
    3961), (5955, 7106), (6243, 5299), (6345, 4660), (6477, 276), (6518, 4389), (6875, 3783), (7168, 1591), (7187, 1601), (7329, 749), (7577, 1387), (7720, 1661),
    (7777, 3210), (8057, 708))
#: codes that multiply the periods of 1 ms of I5 (ten of them are one symbol) and Q5
NH10, NH20 = (np.array([int(c) for c in s], dtype=np.uint8) for s in ("0000110101", "00000100110101001110"))
#: initial states of the second register of E5a as octal numbers, for I and Q: 1 to 50
E5A_STATES = (
    (0o30305, 0o25652), (0o14234, 0o05142), (0o27213, 0o24723), (0o20577, 0o31751), (0o23312, 0o27366), (0o33463, 0o24660), (0o15614, 0o33655), (0o12537, 0o27450),
    (0o01527, 0o07626), (0o30236, 0o01705), (0o27344, 0o12717), (0o07272, 0o32122), (0o36377, 0o16075), (0o17046, 0o16644), (0o06434, 0o37556), (0o15405, 0o02477),
    (0o24252, 0o02265), (0o11631, 0o06430), (0o24776, 0o25046), (0o00630, 0o12735), (0o11560, 0o04262), (0o17272, 0o11230), (0o27445, 0o00037), (0o31702, 0o06137),
    (0o13012, 0o04312), (0o14401, 0o20606), (0o34727, 0o11162), (0o22627, 0o22252), (0o30623, 0o30533), (0o27256, 0o24614), (0o01520, 0o07767), (0o14211, 0o32705),
    (0o31465, 0o05052), (0o22164, 0o27553), (0o33516, 0o03711), (0o02737, 0o02041), (0o21316, 0o34775), (0o35425, 0o05274), (0o35633, 0o37356), (0o24655, 0o16205),
    (0o14054, 0o36270), (0o27027, 0o06600), (0o06604, 0o26773), (0o31455, 0o17375), (0o34465, 0o35267), (0o25273, 0o36255), (0o20763, 0o12044), (0o31721, 0o26442),
    (0o17312, 0o21621), (0o13277, 0o25411))
#: secondary code of E5a-I (CS20_1), and those of E5a-Q (CS100_1 to CS100_50) as hexadecimal numbers
E5AI_SECONDARY = np.array([int(c) for c in f"{0x842E9:020b}"], dtype=np.uint8)
_CS100 = (
    "83F6F69D8F6E15411FB8C9B1C", "66558BD3CE0C7792E83350525", "59A025A9C1AF0651B779A8381", "D3A32640782F7B18E4DF754B7", "B91FCAD7760C218FA59348A93",
    "BAC77E933A779140F094FBF98", "537785DE280927C6B58BA6776", "EFCAB4B65F38531ECA22257E2", "79F8CAE838475EA5584BEFC9B", "CA5170FEA3A810EC606B66494",
    "1FC32410652A2C49BD845E567", "FE0A9A7AFDAC44E42CB95D261", "B03062DC2B71995D5AD8B7DBE", "F6C398993F598E2DF4235D3D5", "1BB2FB8B5BF24395C2EF3C5A1",
    "2F920687D238CC7046EF6AFC9", "34163886FC4ED7F2A92EFDBB8", "66A872CE47833FB2DFD5625AD", "99D5A70162C920A4BB9DE1CA8", "81D71BD6E069A7ACCBEDC66CA",
    "A654524074A9E6780DB9D3EC6", "C3396A101BEDAF623CFC5BB37", "C3D4AB211DF36F2111F2141CD", "3DFF25EAE761739265AF145C1", "994909E0757D70CDE389102B5",
    "B938535522D119F40C25FDAEC", "C71AB549C0491537026B390B7", "0CDB8C9E7B53F55F5B0A0597B", "61C5FA252F1AF81144766494F", "626027778FD3C6BB4BAA7A59D",
    "E745412FF53DEBD03F1C9A633", "3592AC083F3175FA724639098", "52284D941C3DCAF2721DDB1FD", "73B3D8F0AD55DF4FE814ED890", "94BF16C83BD7462F6498E0282",
    "A8C3DE1AC668089B0B45B3579", "E23FFC2DD2C14388AD8D6BEC8", "F2AC871CDF89DDC06B5960D2B", "06191EC1F622A77A526868BA1", "22D6E2A768E5F35FFC8E01796",
    "25310A06675EB271F2A09EA1D", "9F7993C621D4BEC81A0535703", "D62999EACF1C99083C0B4A417", "F665A7EA441BAA4EA0D01078C", "46F3D3043F24CDEABD6F79543",
    "E2E3E8254616BD96CEFCA651A", "E548231A82F9A01A19DB5E1B2", "265C7F90A16F49EDE2AA706C8", "364A3A9EB0F0481DA0199D7EA", "9810A7A898961263A0F749F56")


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


def _register(taps: tuple, state: list[int], count: int) -> np.ndarray:
    """``count`` chips of a shift register: the last stage is sent, the sum modulo two of the stages ``taps`` goes into the first one."""
    s, out = list(state), np.empty(count, dtype=np.uint8)
    for i in range(count):
        out[i] = s[-1]
        s = [sum(s[t - 1] for t in taps) & 1, *s[:-1]]
    return out


@lru_cache(maxsize=80)
def gps_l2c(prn: int, component: str = "M") -> np.ndarray:
    """The chips (0, 1) of the moderate (``"M"``, 10230) or the long code (``"L"``, 767250) of L2C; 511.5 kcps each."""
    if not 1 <= prn <= len(L2C_STATES) or component not in ("M", "L"):
        raise ValueError(f"there is no code L2 C{component} of a GPS satellite with the number {prn}")
    count = 10230 if component == "M" else 767250
    register, out = L2C_STATES[prn - 1]["ML".index(component)], np.zeros(count, dtype=np.uint8)
    known = 27
    for i in range(known):
        out[i] = register & 1
        register = register >> 1 ^ (0o445112474 if register & 1 else 0)
    # the sequence satisfies s(n) = sum of s(n - e) for the exponents e of the polynomial 1112225171 (octal); so it does with all e multiplied by a power of two
    exponents, factor = (3, 4, 5, 6, 9, 11, 13, 16, 19, 21, 24, 27), 1
    while known < count:
        while known >= 54 * factor:
            factor *= 2
        size = min(3 * factor, count - known)
        out[known: known + size] = np.bitwise_xor.reduce([out[known - e * factor: known - e * factor + size] for e in exponents])
        known += size
    return out


@lru_cache(maxsize=1)
def _l5_sequences() -> tuple[np.ndarray, np.ndarray]:
    ones = [1] * 13
    return _register((9, 10, 12, 13), ones, 8190), _register((1, 3, 4, 6, 7, 8, 12, 13), ones, 8191)


@lru_cache(maxsize=80)
def gps_l5(prn: int, component: str = "I") -> np.ndarray:
    """The 10230 chips (0, 1) of the code I5 or Q5; 10.23 Mcps."""
    if not 1 <= prn <= len(L5_ADVANCE) or component not in ("I", "Q"):
        raise ValueError(f"there is no code {component}5 of a GPS satellite with the number {prn}")
    a, b = _l5_sequences()
    i = np.arange(10230)
    return a[i % 8190] ^ b[(i + L5_ADVANCE[prn - 1]["IQ".index(component)]) % 8191]


@lru_cache(maxsize=100)
def galileo_e5a(number: int, component: str = "I") -> np.ndarray:
    """The 10230 chips (0, 1) of the primary code of E5a-I or E5a-Q; 10.23 Mcps."""
    if not 1 <= number <= 50 or component not in ("I", "Q"):
        raise ValueError(f"there is no code E5a-{component} with the number {number}")
    first, second = (tuple(j for j in range(1, 15) if value >> j & 1) for value in (0o40503, 0o50661))
    start = E5A_STATES[number - 1]["IQ".index(component)]
    return _register(first, [1] * 14, 10230) ^ _register(second, [start >> i & 1 for i in range(14)], 10230)


@lru_cache(maxsize=50)
def e5aq_secondary(number: int) -> np.ndarray:
    """The 100 chips (0, 1) of the secondary code of E5a-Q, one for each period of the primary code (1 ms)."""
    return np.array([int(c) for c in f"{int(_CS100[number - 1], 16):0100b}"], dtype=np.uint8)
