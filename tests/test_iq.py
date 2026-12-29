"""Codes, message bits and digital samples."""

import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest
from pygnsslab import io
from pygnsslab.constants import C

from pygnsssim.cli import main
from pygnsssim.products import iq, navbits
from pygnsssim.products.navbits import Messages
from pygnsssim.signals.codes import CA_CODES, galileo_e1, gps_ca

L1 = C / 1575.42e6


# ---- codes -------------------------------------------------------------------------
def test_ca_codes():
    """First ten chips of IS-GPS-200, and the correlation of Gold codes."""
    s = np.array([1.0 - 2.0 * gps_ca(p) for p in range(1, 33)])
    assert all(int("".join(str(c) for c in gps_ca(p)[:10]), 2) == CA_CODES[p - 1][2] for p in range(1, 33))
    f = np.fft.fft(s, axis=1)
    own = np.round(np.fft.ifft(np.abs(f) ** 2, axis=1).real)
    assert np.all(own[:, 0] == 1023) and set(np.unique(own[:, 1:])) == {-65, -1, 63}
    other = np.round(np.fft.ifft(f[0] * np.conj(f[1:]), axis=1).real)
    assert set(np.unique(other)) == {-65, -1, 63}
    with pytest.raises(ValueError, match="number 33"):
        gps_ca(33)


def test_codes_of_galileo():
    """As many ones as zeros, and an autocorrelation of zero at one chip: any wrong bit would show."""
    codes = np.array([galileo_e1(n, x) for x in "BC" for n in range(1, 51)])
    s = 1.0 - 2.0 * codes
    assert codes.shape == (100, 4092) and np.all(s.sum(axis=1) == 0) and np.all(np.sum(s * np.roll(s, 1, axis=1), axis=1) == 0)
    assert np.packbits(galileo_e1(1, "B")[:32]).tobytes().hex().upper() == "F5D71013" and len({x.tobytes() for x in codes}) == 100
    assert np.abs(np.fft.ifft(np.abs(np.fft.fft(s, axis=1)) ** 2, axis=1).real[:, 1:]).max() < 250


# ---- messages -------------------------------------------------------------------------
def test_example_of_the_code_of_inav():
    """Annex D.2 of the interface document of Galileo, and the encoded patterns of its table 83."""
    source = "111111111111000011001100101010100000000000001111001100110101010111100011111011001101111110001010000111000001001101000000"
    coded = ("100011000001101010101010011100110011000101011010011011110101100101111000100101010101010110001100110011101010010110010000101001101000010000000010"
             "000000100001101110011001111010110101110000011000101110111111110111111101111001000101001100100010")
    mixed = ("101000000101111110001100111100000101111010100000000110011110001110101000010100000100111101010111011110001000011011111010111001111001100000011111"
             "111000100000100111110110000010011100011101100000100101110100100011000110110110010000011100111010")
    out = navbits.convolve([int(c) for c in source])
    assert "".join(map(str, out)) == coded and "".join(map(str, navbits.interleave(out))) == mixed
    ends = ["".join(map(str, navbits.convolve([0] * 100 + navbits._split(v, 8) + [0] * 6)[-16:])) for v in (0b00000100, 0b00101011, 0b00101111)]
    assert ends == ["1110100100100101", "0110110001001110", "1101000000111110"]


@pytest.fixture(scope="module")
def messages():
    from conftest import NAV

    return Messages(io.read_rinex_nav(NAV))


def _words(bits):
    """Check and remove the parity of a subframe with the masks that receivers use (IS-GPS-200, table 20-XIV, written as sums of bits)."""
    masks = (0x2EC7CD2, 0x1763E69, 0x2BB1F34, 0x15D8F9A, 0x1AEC7CD, 0x22DEA27)
    out, before = [], 0
    for i in range(10):
        word = int("".join(map(str, bits[30 * i: 30 * i + 30])), 2)
        both = before << 30 | word                                                                    # bits 29* and 30* in front
        data = (both ^ 0x3FFFFFC0 if both >> 30 & 1 else both) >> 6
        check = 0
        for m in masks:
            check = check << 1 | (data & m).bit_count() & 1
        assert check == word & 63, f"word {i + 1}"
        out.append(data & 0xFFFFFF)
        before = word & 3
    return out


def test_lnav(messages):
    """Parity, time and ephemeris of two frames, read as a receiver does."""
    bits = messages.lnav("G05", np.datetime64("2024-04-09T00:15:00", "ns"), 2)
    assert bits.size == 3000
    r = messages._record("G05", np.datetime64("2024-04-09T00:15:00", "ns"))
    for k in range(10):
        w = _words(bits[300 * k: 300 * k + 300])
        assert w[0] >> 16 == 0b10001011 and w[1] >> 2 & 7 == k % 5 + 1 and (w[1] >> 7) * 6 == 173700 + 6 * (k + 1)
        assert [int(b) for b in bits[300 * k + 58: 300 * k + 60]] == [0, 0]

        def number(length, *parts, w=w):
            value = 0
            for word, low, size in parts:
                value = value << size | w[word - 1] >> low & (1 << size) - 1
            return value - (1 << length) if value >> length - 1 and length else value

        if k == 0:
            assert w[2] >> 14 == 2309 % 1024 and number(16, (9, 0, 16)) * 2.0**-43 == pytest.approx(r["af1"], abs=1e-15)
            assert number(22, (10, 2, 22)) * 2.0**-31 == pytest.approx(r["af0"], abs=1e-12)
        if k == 1:
            assert w[2] >> 16 == int(r["iode"]) and number(32, (4, 0, 8), (5, 0, 24)) * 2.0**-31 * np.pi == pytest.approx(r["m0"], abs=1e-9)
            assert (((w[7] & 0xFF) << 24) | w[8]) * 2.0**-19 == pytest.approx(r["sqrta"], abs=1e-6) and (w[9] >> 8) * 16 == r["toe"]
        if k == 2:
            assert number(24, (9, 0, 24)) * 2.0**-43 * np.pi == pytest.approx(r["omegadot"], abs=1e-15)


def _page(symbols):
    """Undo interleaver and code of one part of a page: without errors the first symbols give the bits."""
    s = [0] * 240
    for i, v in enumerate(symbols):
        s[i % 30 * 8 + i // 30] = int(v)
    bits, state = [], 0
    for i in range(120):
        for b in (0, 1):
            trial = state >> 1 | b << 6
            if (trial & 0o171).bit_count() & 1 == s[2 * i] and 1 - ((trial & 0o133).bit_count() & 1) == s[2 * i + 1]:
                bits.append(b)
                state = trial
                break
        else:
            raise AssertionError("not a code word")
    return bits


def test_inav(messages):
    """Pages with checksum, words and time in the order of the document."""
    from pygnsssim.products.rtcm import crc24q

    first = np.datetime64("2024-04-09T00:15:00", "ns")
    symbols = messages.inav("E02", first, 61).reshape(61, 250)
    r, found = messages._record("E02", first), {}
    assert "".join(map(str, symbols[7, :10])) == "0101100000"
    for s in range(1, 60, 2):
        even, odd = (_page(symbols[s + i, 10:]) for i in (0, 1))
        assert even[:2] == [0, 0] and odd[:2] == [1, 0] and even[-6:] == odd[-6:] == [0] * 6
        text = even[:114] + odd[:82]
        assert crc24q(int("".join(map(str, text)), 2).to_bytes(25, "big")) == int("".join(map(str, odd[82:106])), 2)
        word = int("".join(map(str, even[2:114] + odd[2:18])), 2)
        kind = word >> 122
        found.setdefault(kind, []).append((s, word))
        if kind == 0:
            assert word & 0xFFFFF == 173700 + s and word >> 20 & 0xFFF == 2309 - 1024
    assert set(found) == {0, 1, 2, 3, 4, 5, 6} and [s % 30 for s, _ in found[1]] == [21, 21] and [s % 30 for s, _ in found[2]] == [1, 1]
    one, four = found[1][0][1], found[4][0][1]
    assert one >> 112 & 1023 == int(r["iode"]) and (one >> 98 & 0x3FFF) * 60 == r["toe"] and (one >> 2 & 0xFFFFFFFF) * 2.0**-19 == pytest.approx(r["sqrta"], abs=1e-6)
    af0 = four >> 29 & 0x7FFFFFFF
    assert four >> 106 & 63 == 2 and (af0 - (1 << 31) if af0 >> 30 else af0) * 2.0**-34 == pytest.approx(r["af0"], abs=1e-10)


# ---- front end ----------------------------------------------------------------------------
@pytest.mark.parametrize("bits, loss", [(1, 1.961), (2, 0.549), (3, 0.166), (4, 0.050), (8, 0.0)])
def test_quantiser(bits, loss):
    """Known losses of the best uniform quantisers; one bit: 2 / pi."""
    step, found = iq.best_step(bits)
    assert found == pytest.approx(loss, abs=0.002)
    if bits == 1:
        assert found == pytest.approx(-10 * np.log10(2 / np.pi), abs=1e-3)
    values = np.unique(iq._levels(np.linspace(-9, 9, 1001), step, bits))
    assert len(values) == 2**bits if bits <= 4 else values.min() >= -128


def test_filter():
    end = iq.FrontEnd(rate=4e6, intermediate=0.5e6, bandwidth=2e6)
    h, f = end.taps(), np.array([-1.2e6, 0.0, 0.5e6, 1.0e6, 2.5e6])
    response = np.abs(np.exp(-2j * np.pi * np.outer(f / 16e6, np.arange(h.size))) @ h)
    assert response[1:4] == pytest.approx(1, abs=0.01) and response[[0, 4]].max() < 0.01
    x = np.random.default_rng(1).normal(size=50000).astype(np.complex64)
    assert iq._filter(x, h) == pytest.approx(np.convolve(x, h, "same"), abs=1e-4)
    for options, text in (({"bits": 0}, "bits"), ({"real": True}, "intermediate"), ({"intermediate": 1.9e6}, "does not fit"), ({"rate": 4.0001e6}, "1 kHz")):
        with pytest.raises(ValueError, match=text):
            iq.FrontEnd(**options)


# ---- samples ---------------------------------------------------------------------------------
@pytest.fixture
def short(baseline):
    baseline["scenario"].update(duration=1.0, interval=0.5)
    baseline["receiver"] = [{"name": "A", "position": [46.8771, 7.4653, 956.4], "elevation_mask": 40}]
    return baseline


def _correlate(x, rate, sat, delay, change, begin, shifts=(0.0,), number=60, secondary=True):
    """Correlation of samples with the code of a satellite: ``number`` periods of the code; ``delay`` [m] at the sample time ``begin`` [s] and its ``change`` [m/s]."""
    code = 1.0 - 2.0 * (gps_ca(int(sat[1:])) if sat[0] == "G" else galileo_e1(int(sat[1:]), "C"))
    period = code.size / 1.023e6
    sow = 173700.0
    sent = sow + begin - delay / C
    begin += (np.ceil(sent / period) * period - sent) * (1 + change / C)                              # start with a period of the code
    n, out = int(round(period * rate)), []
    for m in range(number):
        i = int(np.ceil((begin + m * period * (1 + change / C)) * rate))
        t = np.arange(i, i + n) / rate
        phase = ((sow + t - (delay + change * (t - (sent - sow + delay / C))) / C) * 1.023e6) % code.size
        rows = []
        for d in shifts:
            p = (phase - d) % code.size
            rows.append(code[np.floor(p).astype(int)] * (1.0 if sat[0] == "G" else np.where(p % 1 < 0.5, 1.0, -1.0)))
        out.append(np.array(rows) @ (x[i: i + n] * np.exp(2j * np.pi * change / L1 * t)))
    return np.array(out)


def test_samples(short, tmp_path):
    """Delay, frequency and strength of every signal, and the bits of the message."""
    end = iq.FrontEnd(rate=5e6, bits=32, bandwidth=4e6)
    path = iq.write_iq(tmp_path / "a.bin", short, end)
    x = np.fromfile(path, dtype=np.complex64)
    assert x.size == 5000000 and x.real.std() == pytest.approx(1, abs=0.02)
    sim, _ = iq.simulate_signals(short)
    t, k = sim.first.truth, sim.first.truth.links
    rows = np.arange(*k.rows_of_epoch[1].indices(len(k)))                                             # half a second after the beginning
    assert {s[0] for s in k.names[rows]} == {"G", "E"}
    signals = np.sum(10 ** (k.cn0[rows, 0] / 10) * np.where(k.system[rows] == "E", 2.0, 1.0))
    band = np.sum(np.abs(end.taps()) ** 2) * end.rate * end.oversampling
    for r in rows:
        c = _correlate(x, end.rate, k.names[r], t.total("code")[r, 0], t.total("rate")[r, 0], 0.5, (-0.25, 0.0, 0.25), 60)
        power = np.mean(np.abs(c) ** 2, axis=0)
        assert np.argmax(power) == 1 and power[0] == pytest.approx(power[2], rel=0.25)
        # noise density of the samples: power 2 in total, less the part of the signals
        n = round((0.001 if k.names[r][0] == "G" else 0.004) * end.rate)
        density = 2.0 * band / (band + signals) / band
        inside = 0.955 if k.names[r][0] == "G" else 0.90                                              # share of the spectrum within 4 MHz
        expected = 10 ** (k.cn0[r, 0] / 10) * density * n**2 * inside**2 * (1.0 if k.names[r][0] == "G" else 10 / 11) + density * end.rate * n * inside
        assert 10 * np.log10(power[1] / expected) == pytest.approx(0, abs=0.7)
    # the bits: signs of 20 periods of the code each
    sat = str(max((s for s in k.names[rows] if s[0] == "G"), key=lambda s: k.cn0[rows[k.names[rows] == s], 0][0]))
    r = rows[k.names[rows] == sat][0]
    c = _correlate(x, end.rate, sat, t.total("code")[r, 0], t.total("rate")[r, 0], 0.5, (0.0,), 400)[:, 0]
    sent = 0.5 - t.total("code")[r, 0] / C
    first = int(np.ceil(sent * 1000 - 1e-9))
    bits = Messages(sim.world.nav).lnav(sat, np.datetime64("2024-04-09T00:14:30", "ns"), 2)
    truth = 1.0 - 2.0 * bits[(30000 + first + np.arange(400)) // 20]
    turn = c * truth
    # one wrong bit of 20 would take away a tenth
    assert np.abs(np.sum(turn)) > 0.94 * np.abs(turn).sum() and len(set(truth)) == 2


def test_reflected_copy(short, tmp_path):
    """Without noise the correlation at the delay of the direct signal is one plus the reflection."""
    short["space"]["systems"] = "G"
    short["receiver"][0]["elevation_mask"] = 60
    end, out = iq.FrontEnd(rate=8e6, bits=32), []
    for planes in ([], [{"kind": "ground", "height": 3.0, "surface": "metal"}]):
        short["effects"] = {"multipath": {"planes": planes, "shielding": 0.0}} if planes else {}
        out.append(np.fromfile(iq.write_iq(tmp_path / "a.bin", short, end, noise=False), dtype=np.complex64))
    sim, reflections = iq.simulate_signals(short)
    t, k = sim.first.truth, sim.first.truth.links
    detour, amplitude = reflections.reflections(k.enu, np.full(len(k), L1))
    rows = np.arange(*k.rows_of_epoch[1].indices(len(k)))
    r = rows[np.argmax(k.elevation[rows])]
    a, b = (_correlate(x, end.rate, k.names[r], t.total("code")[r, 0], t.total("rate")[r, 0], 0.5, (0.0,), 5)[:, 0] for x in out)
    level = np.sqrt((1 + np.abs(amplitude[rows, 0]) ** 2) @ 10 ** (k.cn0[rows, 0] / 10) / np.sum(10 ** (k.cn0[rows, 0] / 10)))          # of the amplifier
    delayed = 1 - detour[r, 0] / C * 1.023e6                                                         # correlation function at the detour
    expected = 1 + amplitude[r, 0] * np.exp(-2j * np.pi * detour[r, 0] / L1) * delayed
    assert abs(amplitude[r, 0]) > 0.02 and np.mean(b / a) * level == pytest.approx(expected, abs=0.02)


def test_kinds_of_files(short, tmp_path):
    """Whole numbers, real samples at an intermediate frequency, metadata, the same numbers in every run."""
    short["scenario"].update(duration=0.1, interval=0.05)
    two = iq.write_iq(tmp_path / "two.bin", short, iq.FrontEnd(rate=2e6, bits=2), workers=1)
    x = np.fromfile(two, dtype=np.int8)
    assert x.size == 2 * 200000 and set(np.unique(x)) == {-3, -1, 1, 3} and np.mean(np.abs(x) == 1) == pytest.approx(0.68, abs=0.03)
    again = iq.write_iq(tmp_path / "again.bin", short, iq.FrontEnd(rate=2e6, bits=2), workers=2)
    assert again.read_bytes() == two.read_bytes()
    real = iq.write_iq(tmp_path / "real.bin", short, iq.FrontEnd(rate=8e6, bits=12, intermediate=2e6, bandwidth=2.4e6, real=True))
    y = np.fromfile(real, dtype="<i2").astype(float)
    spectrum = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(y.size, 1 / 8e6)
    inside = np.abs(f - 2e6) < 1.1e6
    assert y.size == 800000 and spectrum[inside].mean() > 100 * spectrum[np.abs(f - 2e6) > 1.5e6].mean()
    tree = ElementTree.parse(tmp_path / "real.sdrx").getroot()
    name = "{http://www.ion.org/standards/sdrwg/schema/metadata.xsd}"
    values = {e.tag.replace(name, ""): e.text for e in tree.iter()}
    assert (float(values["freqbase"]), float(values["translatedfreq"]), values["quantization"], values["packedbits"], values["url"]) == (8e6, 2e6, "16", "16", "real.bin")
    assert values["timestamp"] == "2024-04-09T00:14:42.000000Z" and (values["sizeword"], values["format"], values["encoding"]) == ("2", "IF", "TC")
    # every attribute that the standard requires
    assert {"cycles", "sizeword", "countwords", "wordshift", "ratefactor", "quantization", "packedbits", "alignment", "shift", "format", "encoding"} <= set(values)


def test_command_and_mistakes(short, tmp_path):
    short["scenario"].update(duration=0.05, interval=0.05)
    text = ("[scenario]\nstart = 2024-04-09T00:15:00\nduration = 0.05\ninterval = 0.05\n[space]\nsystems = \"G\"\n"
            f"nav = \"{short['space']['nav']}\"\n[[receiver]]\nposition = [46.9, 7.5, 900]\n")
    (tmp_path / "s.toml").write_text(text)
    assert main(["iq", str(tmp_path / "s.toml"), "-o", str(tmp_path / "s.bin"), "--rate", "2e6", "--bits", "4"]) == 0
    assert (tmp_path / "s.bin").stat().st_size == 200000 and (tmp_path / "s.sdrx").exists()
    for changes, text in (({"effects": {"scene": {}}}, "not available"), ({"scenario": {**short["scenario"], "duration": 60, "interval": 30}}, "1 s"),
                          ({"receiver": [{**short["receiver"][0], "elevation_mask": 89}]}, "no satellite")):
        with pytest.raises(ValueError, match=text):
            iq.write_iq(tmp_path / "x.bin", {**short, **changes})
