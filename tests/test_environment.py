"""Surfaces, reflections and the horizon against tables of the ITU and closed forms."""

import numpy as np
import pytest
from pygnsslab.constants import C

import pygnsssim as ps
from pygnsssim.environment.multipath import Multipath, combine, fresnel
from pygnsssim.environment.surfaces import permittivity, soil, water
from pygnsssim.signals.modulation import F0, bpsk

L1 = 1575.42e6
WAVE = C / L1


# ---- surfaces ---------------------------------------------------------------
def test_water():
    """Static permittivity 77.66 at 300 K; sea water of 15 degrees and 35 g/kg conducts 4.29 S/m."""
    assert water(1e-6, 26.85).real == pytest.approx(77.66, abs=0.01)
    assert -water(1e-3, 15.0, 35.0).imag * 1e-3 / 18.0 == pytest.approx(4.29, abs=0.01)
    assert water(1.5, 15.0).real == pytest.approx(81.0, abs=1.0)
    assert water(1.5, 15.0, 35.0).real < water(1.5, 15.0).real


def test_continuity_of_water_without_salt():
    """The terms of the salt vanish with the salinity."""
    assert water(1.5, 15.0, 1e-9) == pytest.approx(water(1.5, 15.0), rel=1e-6)


def test_soil_gets_more_water():
    values = [soil(1.5, m) for m in (0.05, 0.15, 0.30, 0.45)]
    assert all(a.real < b.real for a, b in zip(values, values[1:], strict=False))
    assert 3 < values[0].real < 5 and 12 < values[2].real < 22
    assert all(v.imag < 0 for v in values)


def test_materials():
    assert permittivity("concrete", 1e9) == pytest.approx(5.24 - 1j * 17.98 * 0.0462, rel=2e-3)
    assert permittivity("snow", L1).real == pytest.approx(1.57, abs=0.01)
    assert permittivity({"kind": "soil", "moisture": 0.2, "texture": "sandy loam"}, L1) == soil(1.57542, 0.2, "sandy loam")
    assert permittivity({"permittivity": 4.0, "conductivity": 0.1}, 1e9) == pytest.approx(4 - 1.8j)
    for wrong in ("cheese", {"kind": "cheese"}):
        with pytest.raises(ValueError, match="available"):
            permittivity(wrong, L1)


# ---- reflection ----------------------------------------------------------------
def test_fresnel_limits():
    e = 5.24 - 0.5j
    h, v = fresnel(1.0, e)                                               # from above: opposite signs, the sense of a circular wave is reversed
    n = np.sqrt(e)
    assert h == pytest.approx((1 - n) / (1 + n)) and v == pytest.approx(-h)
    h, v = fresnel(1e-9, e)                                              # grazing: a mirror for both polarisations
    assert h == pytest.approx(-1, abs=1e-6) and v == pytest.approx(-1, abs=1e-6)
    h, v = fresnel(np.sin(np.radians(30)), 1e9 - 0j)                    # a perfect conductor
    assert h == pytest.approx(-1, abs=1e-3) and v == pytest.approx(1, abs=1e-3)
    assert fresnel(1 / np.sqrt(1 + 4.0), 4.0 + 0j)[1] == pytest.approx(0, abs=1e-12)             # the angle of Brewster


def _directions(rng, n=50, lowest=0.05):
    z, a = rng.uniform(lowest, 1, n), rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - z**2)
    return np.column_stack([s * np.cos(a), s * np.sin(a), z])


def test_turnstile(rng):
    """Gains (1 + cos z) / 2 and (1 - cos z) / 2 for right- and left-handed waves; a turned antenna sees the phase turned."""
    from pygnsssim.environment.multipath import Antenna, circular

    u = _directions(rng)
    across = np.cross(-u, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across, axis=1)[:, None]
    waves, antenna = circular(across, -u), Antenna(shielding=0.0)
    right, left = (antenna.response(w, -u) for w in waves)
    assert np.abs(right) == pytest.approx((1 + u[:, 2]) / 2) and np.abs(left) == pytest.approx((1 - u[:, 2]) / 2)
    a = 0.7
    frame = np.tile(np.array([[np.sin(a), np.cos(a), 0], [np.cos(a), -np.sin(a), 0], [0, 0, -1]]).T[:, [0, 1, 2]], (len(u), 1, 1))
    turned = antenna.response(waves[0], -u, frame) / right
    assert np.abs(turned) == pytest.approx(1.0) and np.ptp(np.angle(turned)) < 1e-9 and abs(np.angle(turned[0])) == pytest.approx(a)


def test_reflection_with_field_vectors(rng):
    """The amplitudes against a direct calculation: fields of both polarisations, reflected separately, projected on the dipoles."""
    u = _directions(rng)
    e = 8.0 - 1.0j
    for plane, normal in (({"kind": "ground", "height": 1.0}, np.array([0, 0, 1.0])), ({"kind": "wall", "distance": 3.0, "azimuth": 30.0},
                                                                                       -np.array([0.5, np.sqrt(0.75), 0]))):
        plane["surface"] = {"permittivity": e.real, "conductivity": -e.imag * L1 / 1e9 / 18.0}
        _, got = Multipath(planes=[plane], shielding=0.0).reflections(u, np.full(len(u), WAVE))
        for v, value in zip(u, got[:, 0], strict=True):
            s = v @ normal
            if s < 1e-3:
                assert value == 0
                continue
            k = -v
            north = np.array([0.0, 1.0, 0.0]) - k[1] * k
            north /= np.linalg.norm(north)
            field = (north - 1j * np.cross(k, north)) / np.sqrt(2)                                   # right-handed, any orientation of its axes
            h = np.cross(k, normal) / np.linalg.norm(np.cross(k, normal))
            back = k + 2 * s * normal
            rh, rv = fresnel(s, e)
            mirrored = rh * (field @ h) * h + rv * (field @ np.cross(h, k)) * np.cross(h, back)
            dipoles = np.array([1j, 1.0, 0.0])
            assert value == pytest.approx((mirrored @ dipoles) / (field @ dipoles), rel=1e-9)


def _reflect(detour, amplitude, spacing=0.1 / F0, bandwidth=2e8):
    detour = np.atleast_1d(np.asarray(detour, dtype=float))
    return combine(detour[:, None], np.full((detour.size, 1), amplitude, dtype=complex), np.full(detour.size, WAVE), bpsk(1), spacing, bandwidth)


def test_phase_error_is_the_known_formula():
    """tan(psi) = a sin(theta) / (1 + a cos(theta)) for a short detour (Georgiadou and Kleusberg, 1988); at most a quarter of a wavelength."""
    a, detour = 0.4, 1.0 + np.linspace(0, WAVE, 40)
    theta = 2 * np.pi * detour / WAVE
    _, phase, power = _reflect(detour, a, spacing=1.0 / F0)
    assert phase == pytest.approx(WAVE / (2 * np.pi) * np.arctan2(a * np.sin(theta), 1 + a * np.cos(theta)), abs=1e-4)
    assert power == pytest.approx(20 * np.log10(np.abs(1 + a * np.exp(1j * theta))), abs=0.05)
    assert np.abs(_reflect(detour, 0.99)[1]).max() < WAVE / 4


@pytest.mark.parametrize("a", [0.1, 0.5])
@pytest.mark.parametrize("d", [0.1, 0.5])
def test_code_error_reaches_the_envelope(a, d):
    """In phase and in opposite phase the error is +a d / 2 and -a d / 2 chips for detours in the middle range (Van Dierendonck et al., 1992)."""
    chip = C / F0
    whole = np.round(0.5 * chip / WAVE) * WAVE
    code, _, _ = _reflect([whole, whole + WAVE / 2], a, spacing=d / F0, bandwidth=1e9)
    assert code[0] == pytest.approx(a * d / 2 * chip, rel=0.02) and code[1] == pytest.approx(-a * d / 2 * chip, rel=0.02)
    # the late correlator is the last one that sees the reflection, up to a detour of 1 + d / 2 chips
    beyond, inside = _reflect([(1 + d / 2 + 0.02) * chip, (1 + d / 2 - 0.1) * chip], a, spacing=d / F0, bandwidth=1e9)[0]
    assert beyond == pytest.approx(0, abs=0.02) and abs(inside) > 0.1


def test_ground_reflection_oscillates_with_the_height():
    """The strength oscillates with 2 h / lambda cycles per unit of the sine of the elevation: the basis of reflectometry."""
    h = 2.0
    s = np.linspace(np.sin(np.radians(5)), np.sin(np.radians(25)), 2000)
    enu = np.column_stack([np.sqrt(1 - s**2), np.zeros(s.size), s])
    effect = Multipath(planes=[{"kind": "ground", "height": h, "surface": "wet soil"}], shielding=0.0)
    detour, amplitude = effect.reflections(enu, np.full(s.size, WAVE))
    assert detour[:, 0] == pytest.approx(2 * h * s)
    _, _, cn0 = combine(detour, amplitude, np.full(s.size, WAVE), bpsk(1), 5e-8, 4e7)
    x = 10 ** (cn0 / 20)
    x = x - np.polyval(np.polyfit(s, x, 3), s)
    heights = np.arange(0.5, 4, 0.01)
    power = np.abs(np.exp(-2j * np.pi * 2 * heights[:, None] * s / WAVE) @ x)
    assert heights[np.argmax(power)] == pytest.approx(h, abs=0.05)


def test_wall_and_roughness():
    a = np.radians(90.0)                                                    # satellite in the west, wall in the east
    enu = np.array([[-np.cos(0.5), 0, np.sin(0.5)], [np.cos(0.5), 0, np.sin(0.5)]])
    smooth = Multipath(planes=[{"kind": "wall", "distance": 10.0, "azimuth": np.degrees(a), "surface": "glass"}])
    detour, amplitude = smooth.reflections(enu, np.full(2, WAVE))
    assert detour[0, 0] == pytest.approx(20 * np.cos(0.5)) and abs(amplitude[0, 0]) > 0.01
    assert amplitude[1, 0] == 0                                              # behind the wall there is no reflection
    rough = Multipath(planes=[{"kind": "wall", "distance": 10.0, "azimuth": 90.0, "surface": "glass", "roughness": 0.1}])
    assert abs(rough.reflections(enu, np.full(2, WAVE))[1][0, 0]) < 1e-3 * abs(amplitude[0, 0])


def test_wrong_planes():
    for plane, text in (({"kind": "roof"}, "ground"), ({"kind": "wall"}, "distance"), ({"kind": "ground", "height": 1, "surface": "x"}, "available")):
        with pytest.raises(ValueError, match=text):
            Multipath(planes=[plane])


def test_multipath_in_a_simulation(baseline):
    baseline["effects"] = {"multipath": {"planes": [{"kind": "ground", "height": 1.5}]}, "multipath-random": {}}
    t = ps.simulate(baseline).first.truth
    low = t.links.elevation < np.radians(25)
    assert 0.0005 < t.phase["multipath"][low].std() < 0.02 and 0.02 < t.code["multipath"][low].std() < 2
    # the Doppler belongs to the change of the phase
    j = t.links.rows_of_satellite(0)
    steps = np.diff(t.phase["multipath"][j, 0]) / 30
    assert np.mean(t.rate["multipath"][j, 0]) == pytest.approx(steps.mean(), abs=2e-4)
    size = [t.code["multipath-random"][m].std() for m in (low, t.links.elevation > np.radians(50))]
    assert size[0] > 1.5 * size[1]


# ---- horizon ----------------------------------------------------------------------
def test_horizon(baseline):
    baseline["effects"] = {"horizon": {"profile": [[0, 10], [90, 40], [180, 10], [270, 10]], "tunnels": [[600, 720]]}}
    r = ps.simulate(baseline).first
    k = r.truth.links
    az, el, time = np.degrees(k.azimuth) % 360, np.degrees(k.elevation), k.seconds[k.epoch_index]
    line = np.where(az < 90, 10 + az / 3, np.where(az < 180, 40 - (az - 90) / 3, 10))
    tunnel = (time >= 600) & (time <= 720)
    assert np.array_equal(r.truth.lost[:, 0], (el < line) | tunnel)
    baseline["effects"]["horizon"] = {"profile": [[0, 30]], "attenuation": 12.0}
    weak = ps.simulate(baseline).first.truth.links
    full = ps.simulate(baseline, without=("horizon",)).first.truth.links
    assert (full.cn0 - weak.cn0)[:, 0] == pytest.approx(np.where(el < 30, 12.0, 0.0))
