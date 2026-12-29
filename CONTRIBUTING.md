# Contributing

Questions, ideas and reports of problems are welcome as [issues](https://github.com/PyGnssLab/PyGNSSSim/issues).

```bash
git clone https://github.com/PyGnssLab/PyGNSSSim.git
cd PyGNSSSim
pip install -e ".[dev]"
pytest -n auto                       # no network needed; tests with RTKLIB are skipped if it is not installed
ruff check src tests docs validation
python docs/check_references.py      # compares the references with Crossref, needs internet
```

## Rules

- **Sources.** Every formula and every number has a source: a standard, a publication, or a measurement that a script in `validation/` repeats. It is named in the
  documentation of the module, listed in `docs/references.md`, and was opened, not remembered. Numbers that are only a choice are called a choice.
- **Models.** `docs/models.md` has one line for every effect: model, source, code, check.
- **Tests.** A new effect is tested against something that does not use its code: a closed form, a published value, another program, real data. A closed loop alone is not enough.
- **Independence.** An effect returns only its own contribution and draws random numbers only from its own streams.
- **Reuse.** What pygnsslab has is not written again.
- Code, comments and documents are written in English. Numbers have a decimal point.

`main` has released versions, `develop` the work in progress.
