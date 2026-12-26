# Contributing

Thanks for your interest. This project asks when a symbolic search can rediscover conservation laws
(energy, angular momentum, the Runge–Lenz vector) from noisy two-body orbits. Contributions of any size
are welcome: tests, docs, bug fixes, new experiments.

## Getting started

```bash
git clone https://github.com/<your-username>/conservation-law-discovery
cd conservation-law-discovery
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,app]"
pytest                                              # all 41 tests should pass in under a minute
```

You do **not** need PySR or Julia for most work. The tests, the Gradio explorer (`python app.py`) and the
figure scripts read the stored results in `results/`. Only `scripts/run_search.py` needs
`pip install -e ".[search]"`, which installs Julia on first use.

## Finding something to work on

- Issues labelled **good first issue** are small and self-contained, with the files to touch named in the issue.
- Issues labelled **help wanted** are larger or more open-ended.
- Comment on an issue to say you are taking it, so two people don't work on the same thing. If you go quiet
  for a week, someone else may pick it up.
- Have an idea that isn't in an issue? Open one first so we can agree on the approach.

## Making a change

1. Fork the repo and create a branch: `git checkout -b short-description`.
2. Keep each pull request to one change. Small PRs get reviewed faster.
3. Add or update a test in `tests/` for any change in behaviour.
4. Run `pytest` before you push. CI runs the same tests on Python 3.10–3.12.
5. Open a pull request, fill in the template, and link the issue (`Closes #12`).

## Style

- Plain NumPy/SciPy, no new required dependencies without discussion. Optional extras go in
  `[project.optional-dependencies]` in `pyproject.toml`.
- Short docstrings that say *why*, not only *what*; see `src/conslaw/selection.py` for the tone.
- Units: positions in AU, velocities in AU/yr, GM = 4π² for one solar mass.
- Don't hand-edit files in `results/`. They are written by the scripts; if a result changes, say which
  script you re-ran in the PR.

## Reporting bugs

Open an issue with the bug template: what you ran, what you expected, what happened, and your Python
version and OS.

## Code of conduct

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Contact

Maintainer: [@abhinav343](https://github.com/abhinav343). For questions, open an issue or mention @abhinav343 in one.
