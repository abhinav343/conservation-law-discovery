# Conservation-law discovery from noisy orbits

**Live demo:** [huggingface.co/spaces/Stephen343/conservation-law-discovery](https://huggingface.co/spaces/Stephen343/conservation-law-discovery) (runs in the browser and reads the stored results in this repository).

Given only noisy snapshots of planets orbiting a Sun-like star (positions and velocities at irregular times), can a
search over formulas find a quantity that stays constant along each orbit, with no physics supplied? The textbook
answers are the specific energy `E = (vx² + vy²)/2 − GM/r`, the angular momentum `L = x·vy − y·vx`, and the
less familiar Laplace–Runge–Lenz vector, which points at perihelion. This project asks when a symbolic search
(PySR) actually recovers them, and what makes it fail.

**Short answer:**

* On generic orbits it finds angular momentum every time, from 0% to 3% noise and in all three seeds tried at 1%.
* It never finds energy.
* On orbits that all share one angular momentum, it finds nothing conserved from the raw coordinates. Given the
  distance r as an extra input, it finds a component of the **Runge–Lenz vector**. I had not built that answer into
  the evaluation, and found it only because the candidate was conserved but matched neither E nor L.

![Pareto fronts at 1% noise](figures/pareto_noise1pct.svg)

## The data

Two-body orbits in AU and years around one solar mass, so GM = 4π² AU³/yr² for every orbit
(`src/conslaw/simulate.py`). Each run has 40 orbits with 60 samples at random times over two periods. Gaussian noise
is a fraction of each orbit's typical |r| and |v|.

* **Dataset A, generic orbits.** Semi-major axis 0.5–5 AU, eccentricity 0–0.8, random orientation, prograde or
  retrograde.
* **Dataset B, equal angular momentum.** Every orbit has L = 8 AU²/yr and is prograde, so L cannot tell orbits apart.
  Orbits differ in eccentricity (hence energy) and orientation. This tests whether the search can find anything
  other than L.

## How a candidate is scored

For a formula f(x, y, vx, vy), evaluated on every sample:

    drift ρ = mean within-orbit variance of f / total variance of f

ρ → 0 means f is constant along each orbit while differing between orbits. A random function of the state gives
ρ ≈ 0.6. ρ is scale-free and smooth in f's constants, so PySR can tune constants by gradient. It is passed to PySR
as a custom Julia objective. The same definition in Python (`src/conslaw/invariance.py`) scores held-out data, and
the two agree to the printed precision.

**Why every orbit has the same central mass.** "Constant within orbits, different between orbits" only tests
conservation if nothing else is constant within an orbit. With a different mass per orbit, any function of the mass
passes. Worse, a formula such as `mu + 1e-10·x` scores almost perfectly. Fixing the mass removes that loophole. It also
means the search has to find the number 4π² itself to write the energy.

### What went wrong on the way (kept because it is the useful part)

| Version | Problem the search exploited or hit |
|---|---|
| per-orbit masses, denominator = variance of f(state) − f(other state) | `mu + 1e-10·x` and `(…)^64 − c/mu`: tiny or extreme state terms riding on a per-orbit constant |
| Float32 one-pass variance | negative "variances" from cancellation, so the search optimised rounding error |
| rank-based score | no gradient for constants: partial answers like `r²·(v² + c)` and no energy |
| no `sqrt` operator | energy (needs 1/r) could not be written at all |
| fixed mass + plain variance ratio + `sqrt` (current) | works; failures are now about search budget, noise and representation |

Three bugs in my own evaluation code also came up while finishing the runs:

* The units check expanded every formula fully. A candidate such as `square(square(square(square(a + b + c))))`
  turned into tens of thousands of terms and killed two runs by running out of memory. Products are still multiplied
  out but powers of sums are not. All 126 stored verdicts were unchanged, and there is a regression test.
* The identification step used reference states with several samples per orbit. A conserved candidate's nearest
  neighbours were then its own orbit-mates, which share its value, so any conserved quantity could look like "a
  function of energy". It now uses one state from each of 2,000 orbits. Every stored candidate was re-labelled
  (`scripts/relabel.py`; the searches were not re-run), and no selected candidate changed category.
* The selection rule, explained below, rejected the Runge–Lenz components through no fault of theirs.

## Evaluation

* **Held out in time**: the search sees the first of two orbital periods. Drift is also measured on the second.
* **Held out in initial conditions**: 40 new orbits from a different random seed, at the same noise.
* **Noise sweep**: 0, 0.1%, 1% and 3%. Three seeds at 1%.
* **Identification**: a candidate counts as "energy" or "angular momentum" if a nearest-neighbour fit on that quantity
  predicts the candidate's value on 2,000 noise-free reference states (one per orbit) with R² ≥ 0.995. Any function of
  an invariant is itself conserved (`L + 75/L` is as conserved as L), so the question is "is it determined by L?", not
  "is it equal to L?". For dataset B the same test is run against the Runge–Lenz components (A_x, A_y)
  (`scripts/check_runge_lenz.py`).
* **Units**: x, y in AU, velocities in AU/yr. The search sometimes writes GM = 4π² or its reciprocal as a number.
  A fitted constant within 2% of ±0.25, ±0.5, ±1, ±2 or ±4 times either quantity takes its units.
  Other constants are dimensionless. Both `v²/2 − 39.48/r` and `0.012665 v² − 1/r` pass. `x + vx` fails.
* **Selection**: the reported candidate is the knee of each run's Pareto front: the largest drop in log loss per added
  node, on the fit data only. Minimum drift is not used because with noise, convoluted functions of L beat L itself on
  raw drift. In dataset A the knee must pass the units check. In dataset B the units filter is dropped. Every B orbit
  shares L = 8, so a conserved formula can legitimately contain GM/L = 4.935, which is a velocity, as a fitted number.
  The units check knows only GM, so it reads that number as dimensionless and rejects the formula.
* **Baseline**: the best linear combination of polynomial features up to degree 3. This is a generalised eigenproblem
  (like LDA with orbits as classes), solved in closed form. It can represent L exactly but not E.

## Results

PySR 200 iterations, 15 populations of 50, maximum 20 nodes, operators `+ − × ÷ square sqrt`. About 3 minutes per
run on one CPU core.

| data | noise | seed | selected candidate (knee) | nodes | identified as | drift, new orbits | drift, later times | polynomial baseline |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | `y·vx − vy·x` | 7 | angular momentum | 2.5e-22 | 2.7e-22 | 7.6e-19 |
| A | 0.1% | 0 | `vx·y − x·vy` | 7 | angular momentum | 2.8e-06 | 2.5e-06 | 3.1e-06 |
| A | 1% | 0 | `vy·x − vx·y` | 7 | angular momentum | 2.8e-04 | 2.5e-04 | 3.1e-04 |
| A | 1% | 1 | `y·vx − x·vy` | 7 | angular momentum | 2.9e-04 | 2.9e-04 | 3.0e-04 |
| A | 1% | 2 | `y·vx − vy·x` | 7 | angular momentum | 2.9e-04 | 2.9e-04 | 3.0e-04 |
| A | 3% | 0 | `y·vx − x·vy` | 7 | angular momentum | 2.5e-03 | 2.2e-03 | 2.8e-03 |
| B | 0 | 0 | `vx + y/0.433` | 5 | none | 2.7e-01 | 1.4e-01 | 5.4e-02 |
| B | 0.1% | 0 | `x − vy/2.51` | 5 | none | 1.7e-01 | 1.4e-01 | 6.9e-02 |
| B | 1% | 0 | `x − 0.398·vy` | 5 | none | 1.7e-01 | 1.4e-01 | 6.7e-02 |
| B | 1% | 1 | `2.39·y + vx` | 5 | none | 1.3e-01 | 1.5e-01 | 1.4e-02 |
| B | 1% | 2 | `−0.438·vx − y` | 5 | none | 1.5e-01 | 1.3e-01 | 2.2e-02 |
| B | 3% | 0 | `0.397·vy − x` | 5 | none | 1.8e-01 | 1.4e-01 | 5.2e-02 |
| B, given r | 0 | 0 | `vx + y/(0.2026·r)` | 7 | Runge–Lenz component | 3.9e-21 | 5.1e-22 | 5.4e-02 |
| B, given r | 0.1% | 0 | `x/(0.2026·r) − vy` | 7 | Runge–Lenz component | 1.4e-05 | 1.5e-05 | 6.9e-02 |
| B, given r | 1% | 0 | `1/((vy − (x/r + 0.644)/0.2007)^128 + 0.12)`, see below | 20 | none | 1.2e-02 | (degenerate) | 6.7e-02 |
| B, given r | 3% | 0 | `vy/4.957 − x/r` | 7 | Runge–Lenz component | 1.3e-02 | 1.3e-02 | 5.2e-02 |

Full expressions are in [results/table.md](results/table.md). Every candidate on every front, with its scores, is in
`results/runs.json`, `results/runs_with_r.json` and `results/runge_lenz_check.json`.

![Noise sweep](figures/noise_sweep.svg)

What the results say:

* **Angular momentum is easy; energy is never found.** In dataset A the search returns `x·vy − y·vx` at every noise
  level and seed. Its drift sits on the noise floor of the true L, and it holds on later times and on new orbits. The
  polynomial baseline does just as well, because L is a degree-2 polynomial. Energy never appeared on any Pareto front,
  in either dataset: writing `vx² + vy² − 78.96/√(x² + y²)` takes 14 nodes and a constant the search must find by itself.
* **Taking L away does not make the search find energy.** In dataset B, with L the same for every orbit, the knee is a
  five-node linear formula such as `vx + 2.39·y`. It is not conserved (drift 0.13–0.27, worse than the polynomial
  baseline's 0.014–0.069). But it is not random either: on noise-free orbits it tracks a Runge–Lenz component with
  R² ≈ 0.94. It is the best straight-line stand-in for `vx + 4.935·y/r` when 1/r cannot be afforded.
* **Give the search r, and it finds the Runge–Lenz vector.** With `r = √(x² + y²)` as an extra input, the knee at
  0%, 0.1% and 3% noise is a seven-node formula such as `vx + y/(0.2026·r)`. The fitted 1/0.2026 = 4.935 is exactly
  GM/L = 4π²/8. Since every orbit has L = 8, this is −A_y/L, a component of the Laplace–Runge–Lenz vector
  A = v × L − GM·r̂, which points at perihelion and so differs between these orbits. Its drift on new orbits matches
  the floor of the exact formula with the true constant (dash-dot line in the noise sweep). Nobody asked for this: the
  evaluation was built for E and L, and the candidate surfaced as "conserved but neither". So the bottleneck was
  representation, not the objective. The same search, with one derived input, went from nothing to an exact law.
* **One miss.** At 1% noise with r, the Runge–Lenz component sits on the front at 7–15 nodes (drift 1.4e-3, close to
  its noise floor of 1.2e-3), but the knee rule picked a 20-node formula. That formula is
  `1/((vy − (x/r + 0.644)/0.2007)^128 + 0.12)`: a Runge–Lenz component pushed through a function that squashes almost
  every value to the same constant. Its "drift on later times" of 1e-17 measures that squashing, not conservation. A
  selection rule that penalises such saturation would fix this run. I report the rule as it was set before the run.
  `knee(run, max_saturation=0.5)` is such a rule, added afterwards and off by default: with it, this run selects the
  seven-node Runge–Lenz component `x/(0.2024·r) − vy`, and the other 15 selections stay the same.

## Try it

```bash
pip install -e ".[dev,app]"
pytest                                  # tests: simulator, score, loopholes, units, identification, selection
python app.py                           # Gradio explorer of the stored results; no Julia needed
```

Re-run the search (needs PySR, which installs Julia on first use):

```bash
pip install -e ".[search]"
python scripts/run_search.py --noise 0 0.001 0.01 0.03 --seeds 0 --stability-noise 0.01 --stability-seeds 1 2 --niterations 200
python scripts/run_search.py --datasets B --noise 0 0.001 0.01 0.03 --stability-seeds --niterations 200 --add-r --out results/runs_with_r.json
python scripts/relabel.py               # identification labels with the current classifier
python scripts/add_saturation.py        # how far each stored candidate squashes its values (new runs have it already)
python scripts/check_runge_lenz.py      # dataset B candidates against the Runge-Lenz vector
python scripts/check_drift_interval.py  # how often a 95% interval for the drift contains the drift of a very large set
python scripts/figures.py               # figures/ and results/table.md
```

## Layout

```
src/conslaw/   simulate.py (orbits), invariance.py (drift score, Python and Julia), symbolic.py (parsing, units,
               identification), selection.py (knee of the Pareto front), baselines.py (polynomial invariant)
scripts/       run_search.py, relabel.py, add_saturation.py, check_runge_lenz.py, check_drift_interval.py, figures.py
results/       runs.json, runs_with_r.json (every candidate with its scores), runge_lenz_check.json, table.md, logs
```

## Limitations and next steps

* Two dimensions, one central mass, simulated noise. `simulate(dim=3)` makes tilted 3D orbits, but the search and the
  checks still read 2D states. Real orbital data would add selection effects and correlated errors.
* One search budget. Energy might appear with more iterations or a larger node limit; I did not test that.
* "Given r" is a hint. The next step is to see whether the search can build r itself with a larger budget, or with a
  small library of derived features chosen without knowing the answer.
* The units check knows GM but not other constants a dataset might fix (like L in dataset B).
  `dimension_check(equation, infer_constants=True)` infers each fitted constant's units from where it appears, and
  reports 4.935 as a velocity. It is not used to select formulas, because it is a weak test: it accepts 127 of the 153
  stored candidates that the default check rejects.

## Contributing

Contributions are welcome, including first ones. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup (no Julia
needed for most work) and look for issues labelled **good first issue**. Please follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Licence

MIT.
