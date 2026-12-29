"""The documentation belongs to the software: sources, models and examples are checked."""

import re
from pathlib import Path

import pytest

from pygnsssim import __version__, effects

ROOT = Path(__file__).parents[1]
REFERENCES = (ROOT / "docs" / "references.md").read_text(encoding="utf-8")
MODULES = sorted((ROOT / "src" / "pygnsssim").rglob("*.py"))


def _listed(name: str, year: str) -> bool:
    """An entry whose first words are ``name`` and that has this year."""
    return any(line[2:].lower().startswith(name.lower()) and f"({year})" in line for line in REFERENCES.splitlines() if line.startswith("* "))


@pytest.mark.parametrize("path", [p for p in MODULES if "References\n----------" in p.read_text(encoding="utf-8")], ids=lambda p: p.stem)
def test_cited_sources_are_listed(path):
    block = path.read_text(encoding="utf-8").split("References\n----------")[1].split('"""')[0].split("Full entries")[0]
    people = r"(?<!de )(?<!van )([A-ZÀ-Ý][\w'\- .À-ÿ]*?)(?: et al\.| and [A-Z][\w'\-À-ÿ]+(?: [A-Z][\w]+)?)?"
    cited = re.findall(people + r" \((\d{4}[a-z]?(?:, \d{4}[a-z])*)\)", block)
    cited += re.findall(r"(de Boor|van \w+) \((\d{4})\)", block)
    assert cited, f"{path.name} has a list of references without names"
    for name, years in cited:
        for year in years.split(", "):
            assert _listed(name.strip().split(" (")[0], year), f"{path.name}: {name} ({year}) is not in docs/references.md"


def test_every_effect_is_in_the_table_of_models():
    table = (ROOT / "docs" / "models.md").read_text(encoding="utf-8")
    for name in effects.names():
        assert f"`{name}`" in table, name


def test_no_effect_module_without_sources():
    for path in MODULES:
        text = path.read_text(encoding="utf-8")
        if "@register(" in text and path.name not in ("effects.py", "strength.py", "horizon.py", "ground.py"):   # own measurement; tables
            assert "References\n----------" in text, path.name


def test_version_is_the_same_everywhere():
    assert f'version = "{__version__}"' in (ROOT / "pyproject.toml").read_text()
    assert f"## {__version__} (" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_examples_of_the_guide(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "docs" / "guide.md").read_text(encoding="utf-8"), re.S)
    assert len(blocks) >= 6
    code = "\n".join(blocks).replace('"out', f'"{tmp_path.as_posix()}/out')
    try:
        exec(compile(code, "guide.md", "exec"), {})
    finally:
        for name in set(effects._REGISTRY) - set(BUILTIN):
            effects._REGISTRY.pop(name)


BUILTIN = tuple(effects.names())


def test_links_between_the_documents():
    for page in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *(ROOT / "docs").glob("*.md")]:
        for target in re.findall(r"\]\((?!https?://|#)([^)#]+)", page.read_text(encoding="utf-8")):
            assert (page.parent / target).exists(), f"{page.name}: {target}"
