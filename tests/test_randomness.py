import numpy as np
import pytest

from pygnsssim.randomness import RandomStreams, correlated_noise


def test_streams_are_repeatable_and_independent():
    a = RandomStreams(5)
    x = a("noise", "ISTA", "G05").normal(size=2000)
    assert np.array_equal(x, RandomStreams(5).child("noise", "ISTA")("G05").normal(size=2000))
    others = [a("noise", "ISTA", "G06"), a("noise", "ANKR", "G05"), a("clock", "ISTA", "G05"), RandomStreams(6)("noise", "ISTA", "G05")]
    for other in others:
        assert abs(np.corrcoef(x, other.normal(size=2000))[0, 1]) < 0.09                       # four standard deviations


def test_names_are_not_joined_ambiguously():
    s = RandomStreams(1)
    assert s("ab", "c").integers(2**60) != s("a", "bc").integers(2**60)


def test_streams_do_not_change_between_versions():
    # simulations must be repeatable with later versions; if this fails, the seeding was changed
    assert [int(v) for v in RandomStreams(42)("noise", "ISTA", "G05").integers(0, 10**6, 3)] == [954896, 52912, 570425]


@pytest.mark.parametrize("seed", [-1, 1.5])
def test_bad_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        RandomStreams(seed)


@pytest.mark.parametrize("step", [1.0, 30.0])
def test_gauss_markov_process(rng, step):
    """Standard deviation and correlation do not depend on the sampling."""
    t = np.arange(400_000) * step
    x = correlated_noise(rng, t, 2.0, 100.0)
    assert x.std() == pytest.approx(2.0, rel=0.05)
    lag = int(60 / step)
    assert np.mean(x[lag:] * x[:-lag]) / x.var() == pytest.approx(np.exp(-0.6), abs=0.03)


def test_no_correlation_time_means_white_noise(rng):
    x = correlated_noise(rng, np.arange(50_000), 3.0, 0.0)
    assert x.std() == pytest.approx(3.0, rel=0.02)
    assert abs(np.mean(x[1:] * x[:-1])) / 9 < 0.02
    assert correlated_noise(rng, np.zeros(0), 1.0, 1.0).size == 0
