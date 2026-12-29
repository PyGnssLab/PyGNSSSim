import pytest

from pygnsssim.cli import main

EXAMPLE = "examples/baseline.toml"


@pytest.fixture(autouse=True)
def at_the_project(monkeypatch, request):
    monkeypatch.chdir(request.config.rootpath)


def test_run(tmp_path, capsys):
    assert main(["run", EXAMPLE, "-o", str(tmp_path), "--truth", "none", "--seed", "9"]) == 0
    assert len(capsys.readouterr().out.split()) == 3
    assert (tmp_path / "baseline_BASE.rnx").read_text().startswith("     3.05")


def test_budget_close_effects(capsys):
    assert main(["budget", EXAMPLE, "--kind", "phase"]) == 0
    assert main(["close", EXAMPLE]) == 0
    assert main(["close", EXAMPLE, "--engine", "rtk", "--without", "noise"]) == 0
    assert main(["effects"]) == 0
    out = capsys.readouterr().out
    for word in ("troposphere", "SPP of BASE", "RTK of ROVE", "zenith_scale"):
        assert word in out


def test_new_and_mistakes(tmp_path, capsys):
    path = str(tmp_path / "s.toml")
    assert main(["new", path]) == 0
    assert main(["new", path]) == 1
    assert main(["run", str(tmp_path / "none.toml")]) == 1
    assert main(["run", EXAMPLE, "--without", "magic"]) == 1
    err = capsys.readouterr().err
    assert "exists already" in err and "unknown effect 'magic'" in err
