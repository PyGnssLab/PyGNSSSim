import numpy as np
import pytest

from pygnsssim.analysis.sky import format_sky, sky
from pygnsssim.cli import main


class FourSatellites:
    """One satellite at the zenith and three at the horizon, 120 degrees apart: the DOP values are known in closed form."""

    epochs = np.datetime64("2024-01-01", "ns") + np.arange(3) * np.timedelta64(60, "s")
    system = np.array(["G"] * 12)
    enu = np.tile([[0, 0, 1], [0, 1, 0], [np.sqrt(3) / 2, -0.5, 0], [-np.sqrt(3) / 2, -0.5, 0]], (3, 1))
    rows_of_epoch = [slice(0, 4), slice(4, 8), slice(8, 11)]


def test_closed_form():
    s = sky(FourSatellites())
    assert s.total.tolist() == [4, 4, 3]
    assert s.gdop[0] == pytest.approx(np.sqrt(3)) and s.pdop[0] == pytest.approx(np.sqrt(8 / 3))
    assert s.hdop[0] == pytest.approx(np.sqrt(4 / 3)) and s.vdop[0] == pytest.approx(np.sqrt(4 / 3)) and s.tdop[0] == pytest.approx(np.sqrt(1 / 3))
    assert np.isnan(s.pdop[2])


def test_real_satellites(quiet):
    links = quiet.first.truth.links
    one, each = sky(links), sky(links, clocks="each")
    assert set(one.satellites) == {"G", "E"} and np.array_equal(one.total, one.satellites["G"] + one.satellites["E"])
    assert np.all(each.pdop >= one.pdop) and 0.7 < one.pdop.mean() < 2.0
    a, b, pdop = one.best_time(10)
    assert b - a == np.timedelta64(600, "s") and one.pdop.min() <= pdop <= one.pdop.mean()
    with pytest.raises(ValueError, match="longer"):
        one.best_time(600)
    assert "PDOP" in format_sky(one)


def test_command(data, capsys):
    nav = str(data / "BRDC00IGS_R_20241000000_02H_MN.rnx.gz")
    assert main(["sky", "46.9", "7.4", "--date", "2024-04-09T00:00:00", "--duration", "1h", "--nav", nav, "--session", "20"]) == 0
    assert "best session of 20 minutes" in capsys.readouterr().out
    assert main(["sky", "46.9", "--date", "2024-04-09"]) == 1
