"""Responses of antennas to reflected waves."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.analysis.reflectometry import reflection_phases
from pygnsssim.environment.multipath import Antenna, antenna_of, computed, fresnel, reflect
from pygnsssim.environment.surfaces import permittivity

C = 299792458.0


def direction(degrees):
    e = np.radians(np.asarray(degrees, dtype=float))
    return np.column_stack([np.cos(e) * 0.6, np.cos(e) * 0.8, np.sin(e)])


def wave(antenna, degrees, surface="sea water", f=1.2276e9):
    eps = complex(permittivity(surface, f))
    return reflect(direction(degrees), [([0.0, 0.0, 1.0], lambda s: fresnel(s, eps))], np.full(len(degrees), C / f), antenna)


def test_computed_antennas():
    """Right-handed waves from the zenith are received fully, left-handed ones not at all; little comes from below, less with a resistive ground plane."""
    assert set(computed()) == {"geodetic", "patch-10", "patch-15", "patch-20"}
    for name, (f, e, table) in computed().items():
        assert f[0] == pytest.approx(1.17645e9) and f[-1] == pytest.approx(1.602e9) and e[0] == -90.0 and e[-1] == 90.0
        assert np.abs(table[:, -1, 0] - 1.0).max() < 2e-3 and np.abs(table[:, -1, 1]).max() < 0.01, name
        right, left = np.abs(table[..., 0]), np.abs(table[..., 1])
        assert np.all(right[:, e >= 60.0] > 0.6) and np.all(right[:, np.abs(e + 30.0) < 1.0] < 0.35) and np.all(left[:, np.abs(e + 30.0) < 1.0] < 0.5)
        # the phase of the wanted waves is flat against the phase centre
        high = e >= 10.0
        assert np.degrees(np.std(np.unwrap(np.angle(table[:, high, 0]), axis=1), axis=1)).max() < 10.0, name
    with pytest.raises(ValueError, match="available: turnstile"):
        Antenna(kind="helix")


def test_phase_against_calibration():
    """The robot of Geo++ measured this antenna for the IGS (igs20.atx, TRM57971.00 without radome); nothing was adjusted to it."""
    e = np.arange(90.0, -1.0, -5.0)
    s, high = np.sin(np.radians(e)), e >= 10.0
    measured = {1575.42e6: (64.24, (0.0, -0.05, -0.22, -0.48, -0.84, -1.27, -1.74, -2.19, -2.55, -2.79, -2.84, -2.71, -2.4, -1.91, -1.21, -0.22, 1.21, 3.17, 5.66)),
                1227.60e6: (58.27, (0.0, -0.1, -0.37, -0.76, -1.21, -1.69, -2.19, -2.69, -3.15, -3.48, -3.56, -3.28, -2.65, -1.75, -0.7, 0.45, 1.81, 3.69, 6.4)),
                1176.45e6: (59.66, (0.0, -0.05, -0.21, -0.49, -0.89, -1.4, -1.98, -2.56, -3.01, -3.23, -3.16, -2.81, -2.24, -1.58, -0.84, 0.04, 1.34, 3.38, 6.39))}
    for f, (up, variations) in measured.items():
        right = Antenna(kind="geodetic")._gains(s, 299792458.0 / f)[0]
        d = -np.unwrap(np.angle(right)) * 299792458.0 / (2e-3 * np.pi * f) - (np.array(variations) - up * s)
        d -= np.polyval(np.polyfit(s[high], d[high], 1), s)
        assert np.sqrt(np.mean(d[high] ** 2)) < 0.4 and np.abs(d).max() < 1.5


def test_tables_with_phases():
    """A table with gains and phases of a computed antenna gives the same waves; without phases it does not."""
    f, e, table = computed()["geodetic"]
    i = int(np.argmin(np.abs(f - 1.2276e9)))
    size, phase = 20.0 * np.log10(np.maximum(np.abs(table[i]), 1e-6)), np.degrees(np.angle(table[i]))
    rows = [[float(v) for v in row] for row in np.column_stack([e, size, phase])]
    d = np.array([6.0, 12.0, 25.0, 50.0])
    known = wave(Antenna(kind="geodetic"), d)
    assert wave(antenna_of(None, "turnstile", gain=rows), d) == pytest.approx(known, abs=0.01)
    assert np.abs(wave(antenna_of(None, "turnstile", gain=[r[:3] for r in rows]), d) - known).max() > 0.05
    for wrong in ([[0.0, 1.0]], [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0]]):
        with pytest.raises(ValueError, match="3 numbers"):
            antenna_of(None, "turnstile", gain=wrong)


def test_frequencies():
    """Between the frequencies of the table the response lies between its neighbours, outside of it the nearest one counts."""
    a, d = Antenna(kind="geodetic"), np.array([15.0])
    one, middle, two = (complex(wave(a, d, "metal", f)[0]) for f in (1.2276e9, 1.2461e9, 1.27875e9))
    assert abs(middle - one) < abs(two - one) and abs(middle - two) < abs(two - one)
    assert complex(wave(a, d, "metal", 5.0e9)[0]) == pytest.approx(complex(wave(a, d, "metal", 1.602e9)[0]), abs=1e-3)
    both = reflect(direction([15.0, 15.0]), [([0.0, 0.0, 1.0], "metal")], C / np.array([1.2276e9, 1.57542e9]), a)
    assert both[0] == pytest.approx(one, abs=1e-4) and both[1] == pytest.approx(complex(wave(a, d, "metal", 1.57542e9)[0]), abs=1e-4)


def test_choice_of_the_antenna():
    assert antenna_of(None, "geodetic").kind == "geodetic" and antenna_of("patch-15", "geodetic").kind == "patch-15"
    old = antenna_of(None, "geodetic", turn=-90.0)
    assert old.kind == "turnstile" and old.turn == -90.0 and old.shielding == 10.0 and antenna_of("turnstile", "geodetic") == Antenna()
    with pytest.raises(ValueError, match="'turn' belongs to antenna = 'turnstile'"):
        antenna_of("geodetic", "turnstile", turn=0.0)


def test_moisture_without_adjustment(baseline):
    """The computed antenna was not adjusted to reflectometry; still wetter soil turns the phase forward and makes the oscillation weaker, as observations have it."""
    baseline["scenario"].update(duration="121min", start="2024-04-09T00:05:00", interval=60)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 3.0, "signals": {"G": ["1C", "2L"]}}]
    found = []
    for water in (0.08, 0.30):
        baseline["effects"] = {"noise": {"enabled": False}, "landscape": {"height": 2.0, "ground": {"surface": {"kind": "soil", "moisture": water}}}}
        t = ps.simulate(baseline).first.truth
        found.append({(p.satellite, p.signal, round(p.azimuth)): (p.phase, p.amplitude) for p in reflection_phases(t, 2.0)})
    dry, wet = found
    for signal in ("1C", "2L"):
        keys = [k for k in dry if k[1] == signal and k in wet]
        assert 8.0 < np.median([(wet[k][0] - dry[k][0] + 180.0) % 360.0 - 180.0 for k in keys]) < 35.0
        assert 0.6 < np.median([wet[k][1] / dry[k][1] for k in keys]) < 0.95


def test_products_of_parallel_days(baseline, tmp_path):
    """Days that are computed at the same time do not write over the product files of each other."""
    from pygnsssim.experiments.campaign import file_name, run

    baseline["scenario"].update(start="2024-04-08T23:10:00", duration="80min", interval=600)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = baseline["receiver"][:1]
    baseline["products"] = {"files": ["nav"]}
    files = run(baseline, tmp_path, workers=2)
    assert len(files) == 2 and all("_10M_MO" in p.name for p in files)
    products = sorted(p.name for p in tmp_path.glob("*.nav"))
    assert products == ["2024-04-08_baseline.nav", "2024-04-09_baseline.nav"] and not list(tmp_path.glob(".*")) and len(list(tmp_path.iterdir())) == 4
    scenario = ps.Scenario.from_dict({**baseline, "scenario": {**baseline["scenario"], "interval": 3600}})
    assert file_name("base", scenario).endswith("_01H_MO")


def test_noise_of_reported_strengths(baseline):
    """The profile of geodetic receivers has the noise and the steps of real ones."""
    baseline["scenario"].update(level="realistic", duration="30min", interval=1)
    baseline["space"]["systems"] = "G"
    baseline["receiver"] = [{**baseline["receiver"][0], "elevation_mask": 30.0}]
    baseline.pop("effects", None)
    t = ps.simulate(baseline).first.truth
    v = next(x[np.isfinite(x)] for j in range(len(t.links.satellites)) for x in t.reported_strength[t.links.rows_of_satellite(j)].T if np.isfinite(x).sum() > 900)
    assert np.allclose(np.mod(v / 0.0625, 1.0), 0.0) and np.std(v[2:] - 2.0 * v[1:-1] + v[:-2]) / np.sqrt(6.0) == pytest.approx(0.072, abs=0.012)
