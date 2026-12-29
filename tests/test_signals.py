"""Spectra, correlation functions and tracking noise against closed forms."""

import numpy as np
import pytest

from pygnsssim.receiver.tracking import TrackingNoise, phase_noise, rate_noise
from pygnsssim.scenario.config import DEFAULT_SIGNALS
from pygnsssim.signals.catalog import modulation, noise_correction, sends, strength
from pygnsssim.signals.modulation import ALTBOC, F0, MBOC, boc, bpsk

WIDE = 1e9


@pytest.mark.parametrize("m", [bpsk(1), bpsk(10), boc(1, 1), boc(15, 10), boc(6, 1), MBOC, ALTBOC], ids=lambda m: m.name)
def test_spectrum_has_unit_power(m):
    f = (np.arange(4_000_000) + 0.5) * 500.0
    assert 2 * np.sum(m.spectrum(f)) * 500.0 == pytest.approx(1.0, abs=2e-2 if m.name.startswith(("BOC(15", "BOC(6")) else 1e-2)


def test_correlation_of_rectangular_chips_is_a_triangle():
    chip = 1.0 / F0
    d = np.linspace(0, 1.5, 16) * chip
    assert bpsk(1).correlation(d, WIDE) == pytest.approx(np.maximum(1 - d / chip, 0.0), abs=2e-3)


def test_correlation_of_boc():
    """BOC(1,1): one, minus one half after half a chip, zero after one chip, straight lines in between."""
    chip = 1.0 / F0
    x = np.array([0.0, 0.25, 1 / 3, 0.5, 0.75, 1.0, 1.4])
    assert boc(1, 1).correlation(x * chip, WIDE) == pytest.approx([1.0, 0.25, 0.0, -0.5, -0.25, 0.0, 0.0], abs=5e-3)
    assert MBOC.correlation(0.02 * chip, WIDE) < boc(1, 1).correlation(0.02 * chip, WIDE)                                # sharper peak


@pytest.mark.parametrize("d", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("cn0", [30.0, 45.0])
def test_code_noise_is_the_known_formula(d, cn0):
    """Van Dierendonck et al. (1992) for the C/A code and unlimited bandwidth: B d / (2 C/N0) (1 + 2 / ((2 - d) T C/N0)) in chips squared."""
    loop, integration = 0.5, 0.02
    p = 10 ** (cn0 / 10)
    expected = 299792458.0 / F0 * np.sqrt(loop * (1 - 0.5 * loop * integration) * d / (2 * p) * (1 + 2 / ((2 - d) * integration * p)))
    assert bpsk(1).code_noise(cn0, loop, d / F0, integration, WIDE) == pytest.approx(expected, rel=0.01)


def test_loop_noise():
    """15 Hz at 45 dB-Hz: sqrt(15 / 31623) rad = 1.25 degrees, 0.66 mm on L1."""
    assert phase_noise(45.0, 0.19029, 15.0, 0.02) == pytest.approx(0.19029 * np.sqrt(15 / 10**4.5) / (2 * np.pi), rel=1e-3)
    assert rate_noise(45.0, 0.19029, 1.0, 0.02) == pytest.approx(0.19029 / (2 * np.pi * 0.02) * np.sqrt(4 / 10**4.5), rel=2e-3)


def test_catalog():
    for system, names in DEFAULT_SIGNALS.items():
        for signal in names:
            a, b, c = strength(system, signal)
            assert 25 < a + b * np.sin(np.radians(20)) < 50 and 45 < a + b + c < 60
            assert modulation(system, signal).chip > 0 and len(noise_correction(system, signal)) == 4
    assert modulation("G", "1C") == bpsk(1) and modulation("G", "1W") == bpsk(10) and modulation("G", "5Q") == bpsk(10)
    assert modulation("E", "1C") is MBOC and modulation("E", "8Q") is ALTBOC and modulation("C", "2I") == bpsk(2) and modulation("R", "1P") == bpsk(5)


@pytest.mark.parametrize("kind, signal, sent", [
    ("BLOCK IIR-A", "5Q", False), ("BLOCK IIR-A", "2W", True), ("BLOCK IIR-M", "2L", True), ("BLOCK IIR-M", "5Q", False), ("BLOCK IIF", "5Q", True),
    ("BLOCK IIF", "1L", False), ("BLOCK IIIA", "1L", True), ("BEIDOU-2M", "1P", False), ("BEIDOU-3M-CAST", "1P", True), ("GALILEO-2", "5Q", True), ("", "5Q", True)])
def test_which_satellite_sends_what(kind, signal, sent):
    assert sends(kind, signal) is sent


def test_calibrated_noise():
    effect = TrackingNoise()
    code, phase = effect.sigma("G", "1C", 0.19029, np.array([35.0, 45.0]))
    assert code[0] / code[1] == pytest.approx(10 ** (0.95 / 2)) and phase[0] / phase[1] == pytest.approx(10**0.5)
    plain = TrackingNoise(calibrated=False).sigma("G", "1C", 0.19029, 45.0)
    assert code[1] / plain[0] == pytest.approx(1.63) and phase[1] / plain[1] == pytest.approx(1.49)
