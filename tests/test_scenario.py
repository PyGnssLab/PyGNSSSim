import numpy as np
import pytest

from pygnsssim import Receiver, Scenario
from pygnsssim.cli import TEMPLATE
from pygnsssim.scenario.config import seconds_of


@pytest.mark.parametrize("text, seconds", [(30, 30), ("45s", 45), ("90 min", 5400), ("1.5h", 5400), ("2d", 172800)])
def test_durations(text, seconds):
    assert seconds_of(text) == seconds


def test_epochs():
    r = [Receiver(position=[0, 0, 0])]
    e = Scenario(duration="1min", interval=0.1, receivers=r).epochs
    assert e.size == 601 and e[-1] - e[0] == np.timedelta64(60, "s")
    assert np.all(np.diff(e) == np.timedelta64(100, "ms"))
    assert Scenario(duration=0, receivers=r).epochs.size == 1


@pytest.mark.parametrize("change, message", [
    ({"scenario": {"intervall": 3}}, "unknown setting 'intervall'"),
    ({"scenario": {"duration": "3 weeks"}}, "not a duration"),
    ({"scenario": {"interval": 0}}, "interval must be positive"),
    ({"space": {"orbit": "x"}}, "unknown setting 'orbit'"),
    ({"receivers": []}, "unknown section"),
    ({"receiver": []}, "at least one receiver"),
    ({"receiver": [{"name": "A"}]}, "exactly one of position"),
    ({"receiver": [{"name": "A", "position": [0, 0, 0], "xyz": [1, 2, 3]}]}, "exactly one of position"),
    ({"receiver": [{"name": "A", "position": [0, 0, 0]}] * 2}, "same name"),
])
def test_mistakes_are_explained(baseline, change, message):
    with pytest.raises(ValueError, match=message):
        Scenario.from_dict({**baseline, **change})


def test_file_and_dictionary(tmp_path):
    (tmp_path / "s.toml").write_text(TEMPLATE)
    s = Scenario.read(tmp_path / "s.toml")
    assert s.start == np.datetime64("2024-04-09T00:00:00") and s.duration == 3600 and s.folder == tmp_path
    again = Scenario.from_dict(s.to_dict())
    assert again.to_dict() == s.to_dict()


def test_effect_options(baseline):
    baseline["effects"] = {"noise": {"code": 1.0, "phase": 0.01}, "shapiro": {"enabled": False}}
    baseline["receiver"][1]["effects"] = {"noise": {"code": 2.0}, "shapiro": {"enabled": True}}
    s = Scenario.from_dict(baseline)
    a, b = (s.effect_options(r) for r in s.receivers)
    assert a["noise"] == {"code": 1.0, "phase": 0.01} and "shapiro" not in a
    assert b["noise"] == {"code": 2.0, "phase": 0.01} and "shapiro" in b


def test_paths_start_at_the_folder_of_the_scenario(tmp_path, baseline):
    s = Scenario.from_dict(baseline, tmp_path)
    assert s.path("a/b.nav") == tmp_path / "a/b.nav"
    assert str(s.path("/c.nav")) == "/c.nav"
