"""The code of the notebooks runs."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "notebooks").glob("*.ipynb")), ids=lambda p: p.stem)
def test_notebook(path, monkeypatch, capsys):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.chdir(ROOT)
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    assert cells[0]["cell_type"] == "markdown" and all(not c.get("outputs") for c in cells)
    space: dict = {}
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), f"{path.name}, cell {i}", "exec"), space)
    text = capsys.readouterr().out
    assert re.search(r"\d", text) and "nan" not in text.lower().replace("nanosecond", "")
    import matplotlib.pyplot as plt

    plt.close("all")
