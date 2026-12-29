"""NeQuick G, turbulence and scintillation against published values, theory and Monte Carlo."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.propagation.scintillation import correlation, detection_error, fading, rice_factor
from pygnsssim.propagation.turbulence import SPECTRUM, TurbulentAir


# ---- NeQuick G --------------------------------------------------------------
@pytest.mark.network
def test_nequick_verification_data(data):
    """All 108 values of annex E of the official document."""
    from pygnsssim.propagation.nequick import load

    model = load()
    r = np.loadtxt(data / "nequick_g_verification.csv", delimiter=",", comments="#")
    assert len(r) == 108
    for c in np.unique(r[:, :3], axis=0):
        rows = r[np.all(r[:, :3] == c, axis=1)]
        for month in np.unique(rows[:, 3]):
            m = rows[rows[:, 3] == month]
            az = model.ionisation(c, m[:, 6], m[:, 5])
            stec = model.stec(int(month), m[:, 4], az, m[:, [6, 5, 7]], m[:, [9, 8, 10]])
            assert stec == pytest.approx(m[:, 11], abs=0.15)


@pytest.mark.network
def test_nequick_as_an_effect(baseline):
    baseline["effects"] = {"ionosphere": {"model": "nequick"}}
    baseline["scenario"]["duration"] = "5min"
    t = ps.simulate(baseline).first.truth
    assert 0.5 < t.code["ionosphere"][:, 0].min() and t.code["ionosphere"][:, 0].max() < 15


# ---- turbulence -----------------------------------------------------------
def _structure_function(rho, c=1.99e-7, h=2000.0, n=400):
    """Equation (4) of Treuhaft and Lanyi (1986) for the zenith."""
    z = (np.arange(n) + 0.5) * h / n
    d = np.abs(z[:, None] - z[None, :])
    return c**2 * np.sum((rho**2 + d**2) ** (1 / 3) - d ** (2 / 3)) * (h / n) ** 2


def test_spectrum_constant():
    assert SPECTRUM == pytest.approx(0.0330, abs=5e-5)


@pytest.mark.parametrize("seconds", [30, 300, 3600])
def test_structure_function_of_the_zenith_delay(seconds):
    """Squared differences of the simulated delay after some time against the integral of the structure function of the refractivity."""
    wind = np.array([8.0, 0.0])
    total = []
    for seed in range(12):
        air = TurbulentAir(np.random.default_rng(seed), scale=2e7, waves=3000)
        t = np.random.default_rng(100 + seed).uniform(0, 3e5, 1500)
        up = np.tile([0.0, 0.0, 1.0], (t.size, 1))
        a, b = (air.delay(np.column_stack([-wind[0] * (t + s), np.zeros((t.size, 2))]), up, 2000.0)[0] for s in (0.0, seconds))
        total.append(np.mean((b - a) ** 2))
    assert np.sqrt(np.mean(total)) == pytest.approx(np.sqrt(_structure_function(8.0 * seconds)), rel=0.12)


def test_daily_scatter_is_the_one_of_goldstone():
    """The constant C was derived from 1.67 cm of zenith delay within a day, with the structure function that does not saturate."""
    t = np.arange(0, 86400, 300.0)
    up = np.tile([0.0, 0.0, 1.0], (t.size, 1))
    place = np.column_stack([-8.0 * t, np.zeros((t.size, 2))])
    std = {}
    for scale in (4e7, 2e6):
        runs = [TurbulentAir(np.random.default_rng(k), scale=scale, waves=2000).delay(place, up, 2000.0)[0].std() for k in range(60)]
        std[scale] = np.sqrt(np.mean(np.square(runs)))
    assert std[4e7] == pytest.approx(0.0167, rel=0.10)
    # with the saturation of equation (15), L = 2000 km, the same integral gives 1.46 cm
    assert std[2e6] == pytest.approx(0.0146, rel=0.10)


def test_rate_and_neighbours():
    air = TurbulentAir(np.random.default_rng(4))
    d = np.array([[0.6, 0.0, 0.8]])
    wind = np.array([5.0, -3.0])
    at = lambda s: air.delay(np.array([[-wind[0] * s, -wind[1] * s, 0.0]]), d, 2000.0, wind)                                   # noqa: E731
    assert at(100.0)[1] == pytest.approx((at(100.002)[0] - at(99.998)[0]) / 0.004, rel=1e-4)
    near = air.delay(np.array([[1.0, 0, 0]]), d, 2000.0)[0] - air.delay(np.zeros((1, 3)), d, 2000.0)[0]
    assert abs(near[0]) < 1e-4                                                                     # one metre away the air is the same


def test_receivers_share_the_air(baseline):
    baseline["effects"] = {"turbulence": {}}
    baseline["receiver"][1]["position"] = [46.87711, 7.4653, 956.4]                                 # a metre apart
    sim = ps.simulate(baseline)
    a, b = sim["BASE"].truth.code["turbulence"], sim["ROVE"].truth.code["turbulence"]
    assert a == pytest.approx(b, abs=2e-4) and a.std() > 5e-4
    baseline["receiver"][1]["position"] = [47.2, 7.9, 500.0]                                        # 50 km apart
    far = ps.simulate(baseline)["ROVE"].truth
    assert np.std(far.code["turbulence"][:50] - a[:50]) > 1e-3


# ---- scintillation ----------------------------------------------------------
@pytest.mark.parametrize("s4", [0.2, 0.5, 0.8, 1.0])
def test_intensity_and_correlation(s4, rng):
    tau0 = 0.8
    z, _ = fading(np.arange(400_000) * 0.1, s4, tau0, rng)
    p = np.abs(z) ** 2
    assert p.mean() == pytest.approx(1.0, abs=0.03)
    assert p.std() / p.mean() == pytest.approx(s4, rel=0.05)
    x = z - z.mean()
    assert np.real(np.mean(x[8:] * np.conj(x[:-8]))) / np.mean(np.abs(x) ** 2) == pytest.approx(np.exp(-1), abs=0.03)
    k = rice_factor(s4)
    assert np.sqrt(1 + 2 * k) / (1 + k) == pytest.approx(s4, abs=1e-9)


def test_statistics_do_not_depend_on_the_sampling(rng):
    z, _ = fading(np.arange(20_000) * 30.0, 0.6, 0.5, rng)
    p = np.abs(z) ** 2
    assert p.std() / p.mean() == pytest.approx(0.6, rel=0.05)
    x = z - z.mean()
    assert abs(np.mean(x[1:] * np.conj(x[:-1]))) / np.mean(np.abs(x) ** 2) < 0.03


def test_derivative(rng):
    z, dz = fading(np.arange(200) * 1e-4, 0.7, 0.4, rng)
    assert dz[1:-1] == pytest.approx((z[2:] - z[:-2]) / 2e-4, abs=0.12)


@pytest.mark.parametrize("cn0, s4, tau0", [(30, 0.8, 0.2), (35, 1.0, 0.1), (27, 0.5, 0.5)])
def test_error_of_differential_detection(cn0, s4, tau0, rng):
    """The closed form against a simulated detector."""
    n, t = 400_000, 0.01
    k, r = rice_factor(s4), correlation(t, tau0)
    w = (rng.normal(size=(4, n)) + 1j * rng.normal(size=(4, n))) / np.sqrt(2)
    x = np.sqrt(k / (1 + k)) + np.sqrt(1 / (1 + k)) * np.stack([w[0], r * w[0] + np.sqrt(1 - r**2) * w[1]])
    y = x * np.sqrt(10 ** (cn0 / 10) * t) + w[2:]
    assert np.mean(np.real(y[1] * np.conj(y[0])) < 0) == pytest.approx(detection_error(cn0, s4, tau0, t), rel=0.06)


def test_scintillation_in_a_simulation(baseline):
    baseline["scenario"].update(interval=1, duration="10min")
    baseline["effects"] = {"scintillation": {"s4": 0.8, "tau0": 0.3, "satellites": ["G05", "G30"], "start": 120, "end": 480}}
    r = ps.simulate(baseline).first
    t, k = r.truth, r.truth.links
    quiet = (k.names != "G05") & (k.names != "G30") | (k.seconds[k.epoch_index] < 120)
    assert not t.phase["scintillation"][quiet].any() and not t.slip[quiet].any()
    active = (k.names == "G30") & (k.seconds[k.epoch_index] >= 120) & (k.seconds[k.epoch_index] <= 480)
    assert k.cn0[active, 0].std() > 4 and t.phase["scintillation"][active, 0].std() > 0.01
    assert t.slip[active].any() and np.array_equal(t.slip, np.round(t.slip))
    with pytest.raises(ValueError, match="s4"):
        ps.simulate({**baseline, "effects": {"scintillation": {"s4": 1.5}}})
