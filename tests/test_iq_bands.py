"""Codes, messages and samples of GPS L2C and L5 and of Galileo E5a against the values that the interface documents print."""

import numpy as np
import pytest
from pygnsslab import gtime, io
from pygnsslab.constants import C
from pygnsslab.orbits.broadcast import BroadcastEphemeris

from pygnsssim.cli import main
from pygnsssim.products import iq, navbits
from pygnsssim.products.navbits import Messages
from pygnsssim.products.rtcm import crc24q
from pygnsssim.signals.codes import L2C_STATES, NH10, NH20, e5aq_secondary, galileo_e5a, gps_l2c, gps_l5

#: states of the register of L2C after the last chip of CM and CL (IS-GPS-200N, table 3-IIa), PRN 1 to 37
L2C_ENDS = (
    (0o552566002, 0o267724236), (0o034445034, 0o167516066), (0o723443711, 0o771756405), (0o511222013, 0o047202624), (0o463055213, 0o052770433), (0o667044524,
    0o761743665), (0o652322653, 0o133015726), (0o505703344, 0o610611511), (0o520302775, 0o352150323), (0o244205506, 0o051266046), (0o236174002, 0o305611373),
    (0o654305531, 0o504676773), (0o435070571, 0o272572634), (0o630431251, 0o731320771), (0o234043417, 0o631326563), (0o535540745, 0o231516360), (0o043056734,
    0o030367366), (0o731304103, 0o713543613), (0o412120105, 0o232674654), (0o365636111, 0o641733155), (0o143324657, 0o730125345), (0o110766462, 0o000316074),
    (0o602405203, 0o171313614), (0o177735650, 0o001523662), (0o630177560, 0o023457250), (0o653467107, 0o330733254), (0o406576630, 0o625055726), (0o221777100,
    0o476524061), (0o773266673, 0o602066031), (0o100010710, 0o012412526), (0o431037132, 0o705144501), (0o624127475, 0o615373171), (0o154624012, 0o041637664),
    (0o275636742, 0o100107264), (0o644341556, 0o634251723), (0o514260662, 0o257012032), (0o133501670, 0o703702423))
#: first 13 chips of the sequences XB for I5 and Q5, the rightmost one is sent first (IS-GPS-705J, table 3-Ia), PRN 1 to 37
XB_STARTS = (
    ("0101011100100", "1001011001100"), ("1100000110101", "0100011110110"), ("0100000001000", "1111000100011"), ("1011000100110", "0011101101010"),
    ("1110111010111", "0011110110010"), ("0110011111010", "0101010101001"), ("1010010011111", "1111110000001"), ("1011110100100", "0110101101000"),
    ("1111100101011", "1011101000011"), ("0111111011110", "0010010000110"), ("0000100111010", "0001000000101"), ("1110011111001", "0101011000101"),
    ("0001110011100", "0100110100101"), ("0100000100111", "1010000111111"), ("0110101011010", "1011110001111"), ("0001111001001", "1101001011111"),
    ("0100110001111", "1110011001000"), ("1111000011110", "1011011100100"), ("1100100011111", "0011001011011"), ("0110101101101", "1100001110001"),
    ("0010000001000", "0110110010000"), ("1110111101111", "0010110001110"), ("1000011111110", "1000101111101"), ("1100010110100", "0110111110011"),
    ("1101001101101", "0100010011011"), ("1010110010110", "0101010111100"), ("0101011011110", "1000011111010"), ("0111101010110", "1111101000010"),
    ("0101111100001", "0101000100100"), ("1000010110111", "1000001111001"), ("0001010011110", "0101111100101"), ("0000010111001", "1001000101010"),
    ("1101010000001", "1011001000100"), ("1101111111001", "1111001000100"), ("1111011011100", "0110010110011"), ("1001011001000", "0011110101111"),
    ("0011010010000", "0010011010001"))
#: first 24 chips of E5a-I and E5a-Q (Galileo OS SIS ICD 2.1, tables 16 and 17), 1 to 50
E5A_STARTS = {"I": (
    "3CEA9D", "9D8CF1", "45D1C8", "7A0133", "64D423", "23300D", "91CEF2", "AA82DC", "F2A17D", "3D84AE", "446D38", "C514F2", "0C0184", "8767E0", "CB8EFF", "93EBCD",
    "5D55CE", "B19B7C", "5805FC", "F99EA1", "B23CE5", "8515E8", "436822", "30F77B", "A7D629", "9BFAC7", "18A25B", "69A39F", "39B27D", "454598", "F2BC62", "9DDBC6",
    "332827", "6E2FCA", "22C6D5", "E881D9", "74C4DB", "13AB03", "119323", "594886", "9F4D89", "47A3C0", "C9ED53", "334994", "1B2A30", "5513F3", "7831C1", "30B93A",
    "84D5B4", "A5029C"), "Q": (
    "515537", "D67539", "58B2E5", "305914", "442710", "593CF8", "214AD7", "435EA6", "C1A7D5", "F0E94A", "A8C239", "2EB63B", "8F0A46", "896DD4", "0245F1", "EB0160",
    "ED28B3", "CB9F5B", "576592", "A88811", "DD3649", "B59F42", "FF81F6", "CE8128", "DCD55C", "79E450", "B63460", "6D562B", "3A9010", "59CD72", "C0211A", "28EB96",
    "D7554B", "425126", "E0DAFB", "EF79F2", "18085D", "D50CD8", "0447B9", "8DE877", "0D1FA0", "C9FCF7", "48116D", "840BCC", "152004", "0D4897", "AF6D25", "4B7593",
    "71BB1B", "53DA0E")}


def _step(register: int) -> int:
    return register >> 1 ^ (0o445112474 if register & 1 else 0)


# ---- codes ---------------------------------------------------------------------------
def test_codes_of_l2c():
    """The register of the document gives every chip of CM and ends in the printed state; from the printed end of CL it gives the last chips."""
    for prn, (states, ends) in enumerate(zip(L2C_STATES, L2C_ENDS, strict=True), 1):
        register, chips = states[0], []
        for _ in range(10230):
            last = register
            chips.append(register & 1)
            register = _step(register)
        assert last == ends[0] and np.array_equal(gps_l2c(prn, "M"), chips), prn
        assert gps_l2c(prn, "L").size == 767250 and gps_l2c(prn, "L")[-1] == ends[1] & 1
    # the whole long code of one satellite by the register
    register, chips = L2C_STATES[4][1], np.empty(767250, dtype=np.uint8)
    for i in range(767250):
        last = register
        chips[i] = register & 1
        register = _step(register)
    assert last == L2C_ENDS[4][1] and np.array_equal(gps_l2c(5, "L"), chips)
    with pytest.raises(ValueError, match="number 38"):
        gps_l2c(38)


def test_codes_of_l5():
    for prn, starts in enumerate(XB_STARTS, 1):
        for component, start in zip("IQ", starts, strict=True):
            # XA begins with 13 ones, so the first chips are the complement of XB
            assert "".join(str(1 - c) for c in gps_l5(prn, component)[:13]) == start[::-1], (prn, component)
    codes = np.array([1.0 - 2.0 * gps_l5(p, c) for p in range(1, 38) for c in "IQ"])
    f = np.fft.fft(codes, axis=1)
    own = np.fft.ifft(np.abs(f) ** 2, axis=1).real
    assert codes.shape == (74, 10230) and np.abs(own[:, 1:]).max() < 0.05 * 10230 and np.abs(np.fft.ifft(f[0] * np.conj(f[1:]), axis=1)).max() < 0.05 * 10230
    assert "".join(map(str, NH10)) == "0000110101" and "".join(map(str, NH20)) == "00000100110101001110"


def test_codes_of_e5a():
    for component, starts in E5A_STARTS.items():
        for number, start in enumerate(starts, 1):
            assert np.packbits(galileo_e5a(number, component)[:24]).tobytes().hex().upper() == start, (number, component)
    s = np.array([1.0 - 2.0 * galileo_e5a(n, c) for n in (1, 11, 36) for c in "IQ"])
    assert np.abs(np.fft.ifft(np.abs(np.fft.fft(s, axis=1)) ** 2, axis=1).real[:, 1:]).max() < 0.05 * 10230
    assert "".join(map(str, e5aq_secondary(1)[:12])) == f"{0x83F:012b}" and len({e5aq_secondary(n).tobytes() for n in range(1, 51)}) == 50


# ---- messages -------------------------------------------------------------------------
def _bits(text: str, count: int) -> list[int]:
    return [int(c) for c in f"{int(text, 16):0{4 * len(text)}b}"][:count]


def test_example_of_the_code_of_fnav():
    """Annex D.1 of the interface document of Galileo: 244 bits, their code, and the symbols after the interleaver."""
    source = "FFF0CCAA000F3355E3ECDF8A1C13207555616263AA9E9D9C1C230D39DCEC0"
    coded = ("8C1AAA73315A6F597895558CCEA590A68402021B99EB5C18BBFDFDE46614A3E7A6666B101C1D51AE"
             "39E994EFE3E2AE51FD3DF0A9D8323F84929624AB4E")
    mixed = ("A05F8CF3817EB9D0BD4033CB12ED404EA1413EF877BD8CBBC437C83D43DD8E7981FE02DD2DA1C13E"
             "C13EE69961B5D825D22F84781B636C839C64DB3A42")
    out = navbits.convolve(_bits(source, 244))
    assert out == _bits(coded, 488) and navbits.interleave(out) == _bits(mixed, 488)


@pytest.fixture(scope="module")
def messages():
    from conftest import NAV

    return Messages(io.read_rinex_nav(NAV))


def _decode(symbols, inverted: bool, state: int = 0) -> tuple[list[int], int]:
    """Bits of a convolutional code without errors; ``state``: the six bits before."""
    bits = []
    for i in range(0, len(symbols), 2):
        for b in (0, 1):
            trial = state >> 1 | b << 6
            if (trial & 0o171).bit_count() & 1 == symbols[i] and (trial & 0o133).bit_count() & 1 ^ inverted == symbols[i + 1]:
                bits.append(b)
                state = trial
                break
        else:
            raise AssertionError("not a code word")
    return bits, state


class _Fields:
    """Numbers of a message by the bits that the figures of the documents name, counted from one."""

    def __init__(self, bits):
        self.bits = bits

    def __call__(self, first: int, length: int, unit: float = 1.0, signed: bool = False) -> float:
        v = int("".join(map(str, self.bits[first - 1: first - 1 + length])), 2)
        return (v - (1 << length) if signed and v >> length - 1 else v) * unit


def _orbit(ten: _Fields, eleven: _Fields, tk: float) -> np.ndarray:
    """Position from the messages 10 and 11 with the algorithm of IS-GPS-200N, table 30-II."""
    semi, turn = np.pi, 7.2921151467e-5
    axis = 26559710.0 + ten(82, 26, 2.0**-9, True) + ten(108, 25, 2.0**-21, True) * tk
    motion = np.sqrt(3.986005e14 / (26559710.0 + ten(82, 26, 2.0**-9, True)) ** 3) + semi * (ten(133, 17, 2.0**-44, True) + 0.5 * ten(150, 23, 2.0**-57, True) * tk)
    m, e = semi * ten(173, 33, 2.0**-32, True) + motion * tk, ten(206, 33, 2.0**-34)
    anomaly = m
    for _ in range(20):
        anomaly = m + e * np.sin(anomaly)
    latitude = np.arctan2(np.sqrt(1 - e * e) * np.sin(anomaly), np.cos(anomaly) - e) + semi * ten(239, 33, 2.0**-32, True)
    s, c = np.sin(2 * latitude), np.cos(2 * latitude)
    u = latitude + eleven(228, 21, 2.0**-30, True) * s + eleven(249, 21, 2.0**-30, True) * c
    r = axis * (1 - e * np.cos(anomaly)) + eleven(180, 24, 2.0**-8, True) * s + eleven(204, 24, 2.0**-8, True) * c
    i = semi * eleven(83, 33, 2.0**-32, True) + semi * eleven(133, 15, 2.0**-44, True) * tk + eleven(148, 16, 2.0**-30, True) * s + eleven(164, 16, 2.0**-30, True) * c
    rate = semi * (-2.6e-9 + eleven(116, 17, 2.0**-44, True))
    node = semi * eleven(50, 33, 2.0**-32, True) + (rate - turn) * tk - turn * eleven(39, 11, 300.0)
    x, y = r * np.cos(u), r * np.sin(u)
    return np.array([x * np.cos(node) - y * np.cos(i) * np.sin(node), x * np.sin(node) + y * np.cos(i) * np.cos(node), y * np.sin(i)])


@pytest.mark.parametrize("sat, period", [("G05", 12), ("G08", 6), ("G17", 12)])
def test_cnav(messages, sat, period):
    """Checksum, time, orbit, clock and group delays, read as a receiver does; the reference time of G08 and G17 is no multiple of 300 s."""
    first = np.datetime64("2024-04-09T00:14:48", "ns")
    symbols = [int(v) for v in messages.cnav(sat, first, 8, period)]
    assert len(symbols) == 8 * 600
    # the six bits before the first message are the end of the message before
    before = messages.cnav_message(sat, navbits.CNAV_TYPES[(173688 // period - 1) % 4], first - np.timedelta64(period, "s"), period)
    bits, _ = _decode(symbols, False, sum((before >> i & 1) << 6 - i for i in range(6)))
    found = {}
    for n in range(8):
        f = _Fields(bits[300 * n: 300 * n + 300])
        assert crc24q(int("".join(map(str, f.bits[:276])), 2).to_bytes(35, "big")) == f(277, 24)
        assert f(1, 8) == 0b10001011 and f(9, 6) == int(sat[1:]) and f(38, 1) == 0
        assert f(21, 17) * 6 == 173688 + period * (n + 1)                                              # time at the start of the next message
        found.setdefault(int(f(15, 6)), []).append(f)
    assert sorted(found) == [10, 11, 30, 33] and all(len(v) == 2 for v in found.values())
    ten, eleven, clock, utc = (found[k][0] for k in (10, 11, 30, 33))
    r = messages._record(sat, first)
    assert ten(39, 13) == 2309 and ten(71, 11, 300.0) == eleven(39, 11, 300.0) == 172800.0 and (float(r["toe"]) == 172800.0) == (sat == "G05")
    assert 0 <= 173688 - ten(55, 11, 300.0) < 604800
    source = BroadcastEphemeris(messages.nav, healthy_only=False)
    for later in (0.0, 1800.0, 7000.0):
        tk = 173688.0 - 172800.0 + later
        xyz, clk = source.state([sat], first, later)[:2]
        assert np.linalg.norm(_orbit(ten, eleven, tk) - xyz[0]) < 0.01
    # clock of every signal: that of the satellite less TGD plus the inter-signal correction, which is what the group delays of the simulation say
    dt = 173688.0 - clock(61, 11, 300.0)
    own = clock(72, 26, 2.0**-35, True) + clock(98, 20, 2.0**-48, True) * dt + clock(118, 10, 2.0**-60, True) * dt**2
    ago = 173688.0 - float(gtime.gps_week_sow(r["toc"])[1])
    assert own == pytest.approx(float(r["af0"]) + float(r["af1"]) * ago, abs=3e-11) and utc(72, 26) == clock(72, 26) and utc(164, 8) == utc(218, 8) == 18
    tgd = clock(128, 13, 2.0**-35, True)
    for place, code, f in ((141, "C1C", 1575.42e6), (154, "C2L", 1227.60e6), (180, "C5Q", 1176.45e6)):
        delay = float(np.nan_to_num(source.group_delays([sat], first, f, code)[0]))
        assert tgd - clock(place, 13, 2.0**-35, True) == pytest.approx(delay, abs=3.1e-11)


def test_fnav(messages):
    """Synchronisation, interleaver, checksum and the contents of the pages."""
    first = np.datetime64("2024-04-09T00:15:00", "ns")
    symbols, r, found = messages.fnav("E02", first, 10), messages._record("E02", first), {}
    assert symbols.size == 5000
    for n in range(10):
        page = symbols[500 * n: 500 * n + 500]
        assert "".join(map(str, page[:12])) == "101101110000"
        s = [0] * 488
        for i, v in enumerate(page[12:]):
            s[i % 61 * 8 + i // 61] = int(v)
        bits, _ = _decode(s, True)
        f = _Fields(bits)
        assert bits[-6:] == [0] * 6 and crc24q(int("".join(map(str, bits[:214])), 2).to_bytes(27, "big")) == f(215, 24)
        kind = int(f(1, 6))
        found.setdefault(kind, []).append(n)
        if kind == 1:
            assert (f(7, 6), f(13, 10)) == (2, int(r["iode"])) and f(23, 14, 60.0) == float(gtime.gps_week_sow(r["toc"])[1])
            assert f(37, 31, 2.0**-34, True) == pytest.approx(float(r["af0"]), abs=3e-11)
            assert (f(168, 20), f(156, 12), f(188, 1)) == (173700 + 10 * n, 2309 - 1024, 0)
            source = BroadcastEphemeris(messages.nav, healthy_only=False, galileo_msg=("INAV",))
            delay = float(source.group_delays(["E02"], first, 1176.45e6, "C5Q")[0])
            assert f(144, 10, 2.0**-32, True) * (1575.42 / 1176.45) ** 2 == pytest.approx(delay, abs=2.2e-10)
        elif kind == 2:
            assert f(17, 32, np.pi * 2.0**-31, True) == pytest.approx(navbits._half(float(r["m0"])), abs=2e-9)
            assert f(105, 32, 2.0**-19) == pytest.approx(float(r["sqrta"]), abs=1e-6)
        elif kind == 3:
            assert f(161, 14, 60.0) == float(r["toe"]) and f(145, 16, 2.0**-5, True) == pytest.approx(float(r["crs"]), abs=0.016) and f(187, 20) == 173700 + 10 * n
        elif kind == 4:
            assert f(17, 16, 2.0**-29, True) == pytest.approx(float(r["cic"]), abs=1e-9) and f(105, 8) == 18 and f(190, 20) == 173700 + 10 * n
    assert found == {1: [0, 5], 2: [1, 6], 3: [2, 7], 4: [3, 8], 63: [4, 9]}


# ---- samples ---------------------------------------------------------------------------
def _replica(sat: str, component: str) -> tuple[np.ndarray, float]:
    """Levels of one component without its message, with the secondary code, and their number per second."""
    n = int(sat[1:])
    if component == "CL":
        out = np.zeros(2 * 767250)
        out[1::2] = 1.0 - 2.0 * gps_l2c(n, "L")
        return out, 1.023e6
    code, second = {("G", "Q"): (gps_l5, NH20), ("E", "Q"): (galileo_e5a, e5aq_secondary(n))}[sat[0], component]
    return np.kron(1.0 - 2.0 * second, 1.0 - 2.0 * code(n, "Q")), 10.23e6


@pytest.mark.parametrize("band, rate", [("L2", 4e6), ("L5", 12.5e6)])
def test_samples_of_the_bands(baseline, tmp_path, band, rate):
    """Every satellite has the delay, the frequency, the strength and the phase of the truth: correlation with the components without data over 100 ms."""
    baseline["scenario"].update(duration=0.4, interval=0.2)
    baseline["receiver"] = [{"name": "A", "position": [46.8771, 7.4653, 956.4], "elevation_mask": 40}]
    end = iq.FrontEnd(rate=rate, bits=32)
    x = np.fromfile(iq.write_iq(tmp_path / "a.bin", baseline, end, band=band), dtype=np.complex64)
    sim, _ = iq.simulate_signals(baseline, bands=(band,))
    t, k = sim.first.truth, sim.first.truth.links
    assert x.size == round(0.4 * rate) and set(k.system) == ({"G"} if band == "L2" else {"G", "E"})
    wave = C / iq.BANDS[band]
    number = round(0.1 * rate)
    # share of the spectrum of the code that passes the filter
    chips = 1.023e6 if band == "L2" else 10.23e6
    inside = np.sum(np.sinc(np.linspace(-0.5, 0.5, 20001) * end.width / chips) ** 2) / 20001 * end.width / chips
    signals = np.sum(2.0 * 10 ** (k.cn0[k.rows_of_epoch[1], 0] / 10))
    for r in range(*k.rows_of_epoch[1].indices(len(k))):
        sat = str(k.names[r])
        levels, per_second = _replica(sat, "CL" if band == "L2" else "Q")
        delay, speed, phase = (float(t.total(kind)[r, 0]) for kind in ("code", "rate", "phase"))
        after = np.arange(number) / rate                                                                # the recording from 0.2 s on
        seconds = 173700.2 + after - (delay + speed * after) / C
        place = seconds * per_second % levels.size
        turns = (phase + speed * after) / wave
        wiped = x[round(0.2 * rate): round(0.2 * rate) + number] * np.exp(2j * np.pi * turns)
        found = [np.sum(wiped * levels[np.floor(place - d).astype(int) % levels.size]) for d in (-0.5, 0.0, 0.5)]
        power = np.abs(found) ** 2
        assert np.argmax(power) == 1 and power[0] == pytest.approx(power[2], rel=0.35), sat
        # density of the noise of the samples, whose power is two; CL is sent half of the time with twice the power
        density = 2.0 / (np.sum(np.abs(end.taps()) ** 2) * rate * end.oversampling + signals)
        expected = 10 ** (k.cn0[r, 0] / 10) * density * number**2 * (0.5 if band == "L2" else 1.0) * inside**2
        assert 10 * np.log10(power[1] / expected) == pytest.approx(0.0, abs=0.7), sat
        # Q5 lags I5 by a quarter of a turn, E5a-Q leads E5a-I
        quadrature = 1.0 if band == "L2" else -1j if sat[0] == "G" else 1j
        assert abs(np.angle(found[1] / quadrature)) < 0.25, sat


def test_bands_of_the_command(tmp_path, capsys):
    from conftest import NAV

    text = ("[scenario]\nstart = 2024-04-09T00:15:00\nduration = 0.05\ninterval = 0.05\n[space]\nsystems = \"GE\"\n"
            f"nav = \"{NAV.as_posix()}\"\n[[receiver]]\nposition = [46.9, 7.5, 900]\n")
    (tmp_path / "s.toml").write_text(text)
    assert main(["iq", str(tmp_path / "s.toml"), "-o", str(tmp_path / "s.bin"), "--band", "L1", "L2", "L5", "--bits", "2"]) == 0
    assert {p.name: p.stat().st_size for p in tmp_path.glob("*.bin")} == {"s_L1.bin": 400000, "s_L2.bin": 400000, "s_L5.bin": 1250000}
    assert "<centerfreq format=\"Hz\">1176450000.000000<" in (tmp_path / "s_L5.sdrx").read_text() and 'id="L2"' in (tmp_path / "s_L2.sdrx").read_text()
    with pytest.raises(ValueError, match="no band 'L6'"):
        iq.write_iq(tmp_path / "x.bin", tmp_path / "s.toml", band="L6")
