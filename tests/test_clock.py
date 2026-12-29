"""The receiver clock against the theory of its model."""

import numpy as np
import pytest

from pygnsssim.receiver.clock import OSCILLATORS, Oscillator, ReceiverClock, two_state_noise


def allan(x, m, dt):
    d = x[2 * m:] - 2.0 * x[m:-m] + x[:-2 * m]
    return np.sqrt(np.mean(d**2) / 2.0) / (m * dt)


@pytest.mark.parametrize("name", sorted(OSCILLATORS))
def test_allan_deviation(name, rng):
    """The Allan deviation of the simulated offsets is the one of the noise levels: sqrt(h0 / (2 tau) + 2 pi^2 h-2 tau / 3)."""
    osc = OSCILLATORS[name]
    t = np.arange(200_000) * 1.0
    x, _ = two_state_noise(t, osc, rng)
    for m in (1, 4, 16, 64, 256):
        expected = np.sqrt(osc.h0 / (2.0 * m) + 2.0 * np.pi**2 * osc.h2 * m / 3.0)
        assert osc.allan_deviation(m) == pytest.approx(expected)
        assert allan(x, m, 1.0) == pytest.approx(expected, rel=0.1)


def test_statistics_do_not_depend_on_the_interval():
    """Covariance after 100 s, reached in one step and in many."""
    osc = Oscillator(2e-19, 2e-20)
    q1, q2 = osc.diffusion
    theory = np.array([[q1 * 100 + q2 * 100**3 / 3, q2 * 100**2 / 2], [q2 * 100**2 / 2, q2 * 100]])
    for n in (1, 7, 50):
        rng = np.random.default_rng(n)
        end = np.array([[v[-1] for v in two_state_noise(np.linspace(0, 100, n + 1), osc, rng)] for _ in range(6000)])
        assert np.cov(end.T) / theory == pytest.approx(np.ones((2, 2)), abs=0.08)


def test_deterministic_part_and_errors():
    x, y = ReceiverClock("none", 1e-3, 1e-7, 1e-12).simulate(np.array([0.0, 100.0]), None)
    assert x == pytest.approx([1e-3, 1e-3 + 1e-5 + 0.5e-8])
    assert y == pytest.approx([1e-7, 1e-7 + 1e-10])
    assert ReceiverClock({"h0": 1e-20, "h2": 0.0}).oscillator.h0 == 1e-20
    with pytest.raises(ValueError, match="unknown oscillator"):
        ReceiverClock("sundial")
