import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim import effects
from pygnsssim.effects import Contribution, Effect


def test_every_effect_has_a_description():
    text = effects.describe()
    for name in effects.names():
        assert name in text
        assert effects.get(name).__doc__, name
        assert effects.get(name).stage in effects.STAGES


def test_unknown_names_and_options():
    with pytest.raises(ValueError, match="unknown effect 'magic'.*troposphere"):
        effects.create("magic")
    with pytest.raises(ValueError, match="no option 'modell'.*model"):
        effects.create("troposphere", {"modell": "niell"})
    with pytest.raises(ValueError, match="exists already"):
        effects.register("troposphere")(type("X", (Effect,), {}))
    with pytest.raises(ValueError, match="unknown stage"):
        effects.register("other")(type("X", (Effect,), {"stage": "nowhere"}))


def test_own_effect(baseline):
    """An effect of the user is used by its name, and its rate reaches the Doppler."""

    @effects.register("test-delay", replace=True)
    class Delay(Effect):
        """One metre at the zenith."""

        def __init__(self, zenith=1.0):
            self.zenith = zenith

        def __call__(self, links, random):
            d = self.zenith / np.sin(links.elevation)
            return Contribution(code=d, phase=-d)

    try:
        reference = ps.simulate(baseline)
        baseline["effects"] = {"test-delay": {"zenith": 2.0}}
        changed = ps.simulate(baseline)
        k = changed.first.truth.links
        code = changed.first.observations.systems["G"].values - reference.first.observations.systems["G"].values
        g = k.system == "G"
        codes = changed.first.observations.systems["G"].codes
        delay = 2.0 / np.sin(k.elevation[g])
        assert code[:, codes.index("C1C")] == pytest.approx(delay, abs=1e-6)
        lam = 299792458 / 1575.42e6
        assert code[:, codes.index("L1C")] * lam == pytest.approx(-delay, abs=1e-6)
        # rate of 1 / sin(E) from the positions of the epochs before and after
        rate = changed.first.truth.rate["test-delay"][g]
        rows = np.flatnonzero(k.names[g] == "G05")
        numeric = -(delay[rows][2:] - delay[rows][:-2]) / 60.0
        assert rate[rows][1:-1] == pytest.approx(numeric, rel=0.02, abs=1e-6)
    finally:
        effects._REGISTRY.pop("test-delay")


def test_shapiro_delay(quiet):
    """12.6 mm for a satellite at the zenith (closed form with r = 6371 km and 26560 km), more at the horizon."""
    t = quiet.first.truth
    gps = t.links.system == "G"
    high = gps & (t.links.elevation > np.radians(75))
    low = gps & (t.links.elevation < np.radians(10))
    expected = 2 * 3.986004418e14 / 299792458**2 * np.log((26.56 + 6.371 + 20.189) / (26.56 + 6.371 - 20.189))
    assert t.code["shapiro"][high] == pytest.approx(expected, abs=5e-4)
    assert 0.0175 < t.code["shapiro"][low].mean() < 0.0195


def test_ionosphere_is_dispersive(quiet):
    t = quiet.first.truth
    code, phase = t.code["ionosphere"], t.phase["ionosphere"]
    assert np.array_equal(code, -phase)
    ratio = (t.links.frequency[:, 0] / t.links.frequency[:, 1]) ** 2
    assert code[:, 1] / code[:, 0] == pytest.approx(ratio, rel=1e-12)
    assert code[:, 0].min() > 1.0                                                     # 5 ns are the least of the model


def test_ionosphere_map(baseline, data):
    """The slant delay of the map, computed here with the single-layer model."""
    baseline["space"]["ionex"] = str(data / "COD0OPSFIN_20241000000_GIM_sample.INX.gz")
    baseline["effects"] = {"ionosphere": {"model": "ionex"}}
    sim = ps.simulate(baseline)
    t, maps = sim.first.truth, sim.world.ionex()
    lat, lon, _ = t.links.geodetic
    i = len(t.links) // 2
    el, az = t.links.elevation[i], t.links.azimuth[i]
    s = maps.base_radius / (maps.base_radius + maps.height) * np.cos(el)
    psi = np.pi / 2 - el - np.arcsin(s)
    plat = np.arcsin(np.sin(lat[0]) * np.cos(psi) + np.cos(lat[0]) * np.sin(psi) * np.cos(az))
    plon = lon[0] + np.arcsin(np.sin(psi) * np.sin(az) / np.cos(plat))
    tec = maps.vtec(t.links.epochs[t.links.epoch_index[i]], plat, plon)
    assert t.code["ionosphere"][i, 0] == pytest.approx(40.3082e16 * tec / np.sqrt(1 - s**2) / t.links.frequency[i, 0] ** 2, rel=1e-6)


def test_troposphere(quiet):
    t = quiet.first.truth
    el = t.links.elevation
    zenith = t.links.notes["zenith-delay"].sum(axis=1)
    assert 2.0 < zenith[0] < 2.3                                                      # 956 m above the ellipsoid
    high = el > np.radians(60)
    assert t.code["troposphere"][high] * np.sin(el[high]) == pytest.approx(zenith[0], rel=2e-3)
    assert t.code["troposphere"][:, None] * np.ones((1, 2)) == pytest.approx(t.table("phase")["troposphere"])


def test_noise_level(baseline):
    baseline["scenario"].update(duration="2h", start="2024-04-09T00:00:00", interval=10)
    t = ps.simulate(baseline).first.truth
    scale = np.sqrt(1 + 1 / np.sin(t.links.elevation) ** 2)[:, None]
    for table, sigma in ((t.code, 0.3), (t.phase, 0.003), (t.rate, 0.03)):
        x = table["noise"] / scale
        assert x.std() == pytest.approx(sigma, rel=0.02)
        assert abs(x.mean()) < 4 * sigma / np.sqrt(x.size)
    assert abs(np.corrcoef(t.code["noise"][:, 0], t.code["noise"][:, 1])[0, 1]) < 0.03


def test_signal_strength(baseline):
    baseline["effects"] = {"signal-strength": {"signals": {"G2W": [55.0, 20.0]}}}
    t = ps.simulate(baseline).first.truth
    s = np.sin(t.links.elevation)
    g = t.links.system == "G"
    assert t.links.cn0[g, 1] == pytest.approx(20 + 35 * s[g])
    assert t.links.cn0[~g, 1] == pytest.approx(34 + 18 * s[~g])
