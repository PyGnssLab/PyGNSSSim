"""Closed loops with pygnsslab: the position that comes out is the one that went in."""

import numpy as np
import pytest

import pygnsssim as ps
from pygnsssim.analysis.budget import budget, format_budget
from pygnsssim.analysis.closure import close_rtk, close_spp


def test_spp_without_errors(baseline):
    """pygnsslab does not correct the Shapiro delay in point positioning; without it nothing remains."""
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    c = close_spp(sim)
    assert np.nanmax(np.abs(c.epochs)) < 1e-4
    assert "SPP of BASE" in str(c)


@pytest.mark.parametrize("systems, bands", [("G", {"G": ("1",)}), ("E", {"E": ("1",)}), ("G", {"G": ("2",)})])
def test_spp_with_one_frequency(baseline, systems, bands):
    """The group delays and the ionosphere of a single frequency are corrected with the broadcast values."""
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    c = close_spp(sim, systems=systems, bands=bands, ionosphere="klobuchar")
    assert np.nanmax(np.abs(c.epochs)) < 1e-4


def test_spp_of_a_moving_receiver(baseline):
    baseline["receiver"] = [{"name": "CAR", "antenna_delta": [1.5, 0, 0],
                             "trajectory": [[0, 46.9, 7.4, 500], [600, 46.95, 7.45, 550], [1200, 46.95, 7.5, 530], [1800, 46.9, 7.5, 500]]}]
    c = close_spp(ps.simulate(baseline, without=("noise", "shapiro")))
    assert np.nanmax(np.abs(c.epochs)) < 1e-4


def test_spp_with_noise(simulated):
    c = close_spp(simulated)
    assert np.all(np.abs(c.mean) < 4 * c.rms / np.sqrt(len(c.epochs)) + 0.01)
    assert np.all(c.rms < [1.5, 2.5, 5.0])


def test_baseline_without_noise(quiet):
    c = close_rtk(quiet, "ROVE", "BASE")
    assert c.fixed > 0.95
    assert np.all(np.abs(c.final) < 1.5e-3)


def test_baseline_with_an_antenna_height(baseline):
    """The result of a baseline refers to the marker."""
    baseline["receiver"][1]["antenna_delta"] = [1.5, 0.1, -0.2]
    c = close_rtk(ps.simulate(baseline, without=("noise",)), "ROVE", "BASE")
    assert np.all(np.abs(c.final) < 1.5e-3)


def test_baseline_with_noise(simulated):
    c = close_rtk(simulated, "ROVE", "BASE")
    assert c.fixed > 0.9
    assert np.all(np.abs(c.final) < [6e-3, 6e-3, 15e-3])


def test_budget(quiet):
    """The budget predicts what happens to a position if an effect is not corrected."""
    lines = {b.name: b for b in budget(quiet.first.truth)}
    text = format_budget(list(lines.values()), "title")
    assert "troposphere" in text and "range" not in text
    c = close_spp(quiet, bands={"G": ("1",), "E": ("1",)}, ionosphere="klobuchar")                # the Shapiro delay remains
    assert lines["shapiro"].position_mean == pytest.approx(c.mean, abs=1e-3)
    assert lines["ionosphere"].position_mean[2] > 1.0


def test_ppp_with_integer_ambiguities(precise):
    """Everything together: antennas, wind-up, tides, biases, clocks.  The position comes back to a tenth of a millimetre."""
    from pygnsssim.analysis.closure import close_ppp

    c = close_ppp(precise, ambiguity_resolution=True)
    assert c.solution.info["final_fixed"]
    assert np.all(np.abs(c.final) < 1.5e-4)


def test_ppp_with_noise_and_with_an_effect_left_out(zimm):
    from pygnsssim.analysis.closure import close_ppp

    c = close_ppp(ps.simulate(zimm), ambiguity_resolution=True)
    assert np.all(np.abs(c.final) < [3e-3, 3e-3, 8e-3])
    wrong = close_ppp(ps.simulate(zimm, without=("noise", "phase-windup")))
    assert np.linalg.norm(wrong.final) > 4e-3


def test_ppp_with_errors_of_the_products(zimm):
    """Orbit and clock errors of a real product line give centimetres after three hours, not millimetres."""
    from pygnsssim.analysis.closure import close_ppp

    zimm["products"]["accuracy"] = "final"
    c = close_ppp(ps.simulate(zimm, without=("noise",)))
    assert 1e-3 < np.linalg.norm(c.final) < 0.06


def test_glonass_and_the_other_constellations(baseline):
    """Point positions with every constellation, GLONASS with its channels."""
    baseline["space"]["systems"] = "GREC"
    sim = ps.simulate(baseline, without=("noise", "shapiro"))
    for systems in ("GR", "GC"):
        assert np.nanmax(np.abs(close_spp(sim, systems=systems).epochs)) < 1e-3
