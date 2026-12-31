"""Search for conserved quantities in noisy two-body orbits with PySR, and evaluate them on held-out data.

Two datasets per noise level:
  A  "generic"   - random orbits (sizes, eccentricities, senses), all with the same central mass
  B  "fixed-L"   - every orbit has the same specific angular momentum and sense, so L cannot
                    explain differences between orbits and the search has to find something else.
Held-out evaluation: new orbits (new initial conditions, seed+1000) and the same orbits at
later times (second half of each run's time span is never used for fitting).

    python scripts/run_search.py --noise 0 0.001 0.01 0.03 --seeds 0 --stability-noise 0.01 --stability-seeds 1 2 --niterations 200
    python scripts/run_search.py --datasets B --noise 0 0.001 0.01 0.03 --stability-seeds --niterations 200 --add-r --out results/runs_with_r.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conslaw.baselines import PolynomialInvariant  # noqa: E402
from conslaw.invariance import drift_ratio, julia_loss, saturation  # noqa: E402
from conslaw.io import save_runs  # noqa: E402
from conslaw.simulate import FOUR_PI2, simulate, true_invariants, validate_noise  # noqa: E402
from conslaw.symbolic import classify, dimension_check, to_sympy  # noqa: E402

N_ORBITS, SAMPLES = 40, 60


def fixed_L_orbits(noise, seed, n=N_ORBITS, L0=8.0):
    """Orbits sharing specific angular momentum L0 (AU^2/yr), all prograde: energy varies through eccentricity."""
    validate_noise(noise)
    rng = np.random.default_rng(seed + 500)
    from conslaw.simulate import OrbitSet, _rhs  # noqa: F401
    from scipy.integrate import solve_ivp
    Xs, ids, ts = [], [], []
    k = 0
    while k < n:
        mu = FOUR_PI2
        e = rng.uniform(0.0, 0.8)
        p = L0 ** 2 / mu              # semi-latus rectum
        rp = p / (1 + e)
        vp = L0 / rp
        a = p / (1 - e ** 2)
        w = rng.uniform(0, 2 * np.pi)
        s0 = [rp * np.cos(w), rp * np.sin(w), -vp * np.sin(w), vp * np.cos(w)]
        P = 2 * np.pi * np.sqrt(a ** 3 / mu)
        t = np.sort(rng.uniform(0, 2 * P, SAMPLES))
        sol = solve_ivp(_rhs, (0, t[-1]), s0, t_eval=t, args=(mu,), method="DOP853", rtol=1e-11, atol=1e-12)
        st = sol.y.T
        if noise > 0:
            rs = np.median(np.hypot(st[:, 0], st[:, 1]))
            vs = np.median(np.hypot(st[:, 2], st[:, 3]))
            st = st + rng.normal(0, 1, st.shape) * noise * np.array([rs, rs, vs, vs])
        Xs.append(np.column_stack([st, np.full(len(t), mu)]))
        ids.append(np.full(len(t), k))
        ts.append(t / P)
        k += 1
    from conslaw.simulate import OrbitSet as OS
    return OS(np.vstack(Xs), np.concatenate(ids), np.concatenate(ts), np.zeros(n))


def make(dataset, noise, seed):
    if dataset == "A":
        return simulate(N_ORBITS, SAMPLES, noise, seed)
    if dataset == "B":
        return fixed_L_orbits(noise, seed)
    raise ValueError(f"unknown dataset {dataset!r}: expected 'A' or 'B'")


def run_pysr(X, orbit, seed, niterations, max_size=20, add_r=False):
    from pysr import PySRRegressor
    names = ["x", "y", "vx", "vy", "mu"]
    if add_r:  # hand the search the distance r = sqrt(x^2 + y^2) as a ready-made input
        X = np.column_stack([X, np.hypot(X[:, 0], X[:, 1])])
        names = names + ["r"]
    model = PySRRegressor(
        niterations=niterations, populations=15, population_size=50, maxsize=max_size,
        binary_operators=["+", "-", "*", "/"], unary_operators=["square", "sqrt"],
        loss_function=julia_loss(), parsimony=1e-4, batching=False,
        precision=64, random_state=seed, deterministic=True, parallelism="serial", progress=False, verbosity=0,
        temp_equation_file=True, model_selection="best")
    model.fit(X, orbit.astype(float), variable_names=names)
    return model.equations_


def evaluate_expr(expr, splits):
    f = to_sympy(expr)
    fn = f["fn"]
    out = {}
    for name, (X, orbit) in splits.items():
        out[name] = drift_ratio(fn, X, orbit)
    return out


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Search for conserved quantities in noisy two-body orbits with "
            "PySR, and evaluate them on held-out data (new orbits and later "
            "times). Two datasets per noise level: A \"generic\" (random "
            "orbits) and B \"fixed-L\" (every orbit shares the same specific "
            "angular momentum, so L cannot explain differences between "
            "orbits). Results are written as JSON."
        ),
        epilog=(
            "Examples:\n"
            "  python scripts/run_search.py --noise 0 0.001 0.01 0.03 "
            "--seeds 0 --stability-noise 0.01 --stability-seeds 1 2 --niterations 200\n"
            "  python scripts/run_search.py --datasets B --noise 0 0.001 0.01 0.03 --stability-seeds --niterations 200 "
            "--add-r --out results/runs_with_r.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--noise", nargs="+", type=float, default=[0.0, 0.001, 0.01, 0.03],
                    help="noise levels to run, as fractions "
                         "(default: 0 0.001 0.01 0.03)")
    ap.add_argument("--datasets", nargs="+", choices=["A", "B"], default=["A", "B"],
                    help="datasets to run: A (generic) and/or B (fixed-L) (default: A B)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0],
                    help="random seeds for the main runs (default: 0)")
    ap.add_argument("--stability-noise", type=float, default=0.01,
                    help="noise level for the extra stability runs (default: 0.01)")
    ap.add_argument("--stability-seeds", nargs="*", type=int, default=[0, 1, 2],
                    help="random seeds for the stability runs; pass with no values to skip them (default: 0 1 2)")
    ap.add_argument("--niterations", type=int, default=60,
                    help="PySR iterations per search (default: 60)")
    ap.add_argument("--add-r", action="store_true", help="also give the search r = sqrt(x^2 + y^2) as an input")
    ap.add_argument("--out", type=Path, default=ROOT / "results/runs.json",
                    help="path of the JSON results file; existing results are kept and finished jobs skipped (default: results/runs.json)")
    args = ap.parse_args()

    jobs = [(d, nz, s) for d in args.datasets for nz in args.noise for s in args.seeds]
    jobs += [(d, args.stability_noise, s) for d in args.datasets for s in args.stability_seeds
             if (d, args.stability_noise, s) not in jobs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.out.read_text()) if args.out.exists() else []
    raw_inputs = "x y vx vy mu"
    inputs = raw_inputs + (" r" if args.add_r else "")
    # The original stored runs predate the inputs field and used raw coordinates.
    done = {(r["dataset"], r["noise"], r["seed"], r.get("inputs", raw_inputs)) for r in results}
    for dataset, noise, seed in jobs:
        if (dataset, noise, seed, inputs) in done:
            print(f"[{dataset} noise={noise} seed={seed}] skipped (already completed; inputs={inputs})",
                  flush=True)
            continue
        data = make(dataset, noise, seed)
        early = data.t < 1.0                      # first of two periods: used for fitting
        Xfit, ofit = data.X[early], data.orbit[early]
        held = make(dataset, noise, seed + 1000)  # new initial conditions, same noise
        late = ~early
        clean_new = make(dataset, 0.0, seed + 1000)
        splits = {"fit": (Xfit, ofit), "later_times": (data.X[late], data.orbit[late]),
                  "new_orbits": (held.X, held.orbit), "new_orbits_noise_free": (clean_new.X, clean_new.orbit)}

        t0 = time.time()
        eqs = run_pysr(Xfit, ofit, seed, args.niterations, add_r=args.add_r)
        secs = time.time() - t0
        cands = []
        for _, row in eqs.iterrows():
            sc = evaluate_expr(row["equation"], splits)
            cl = classify(row["equation"])
            cands.append({"equation": row["equation"], "complexity": int(row["complexity"]),
                          "loss": float(row["loss"]), **{f"rho_{k}": v for k, v in sc.items()},
                          "saturation": saturation(to_sympy(row["equation"])["fn"], held.X),
                          "matches": cl, "dimensions": dimension_check(row["equation"])})
        poly = PolynomialInvariant().fit(Xfit, ofit)
        poly_scores = {k: drift_ratio(poly, X, o) for k, (X, o) in splits.items()}
        truth = {name: {k: drift_ratio(lambda X, n=name: true_invariants(X)[n], Xs, o)
                        for k, (Xs, o) in splits.items()} for name in ["energy", "angular_momentum"]}
        rec = {"dataset": dataset, "noise": noise, "seed": seed, "inputs": inputs,
               "seconds": secs, "candidates": cands,
               "polynomial": {"expression": poly.describe(), **{f"rho_{k}": v for k, v in poly_scores.items()}},
               "true_invariants": truth}
        results.append(rec)
        save_runs(args.out, results)
        best = min(cands, key=lambda c: c["rho_new_orbits"])
        print(f"[{dataset} noise={noise} seed={seed}] {secs:.0f}s  best new-orbit rho={best['rho_new_orbits']:.2e} "
              f"{best['equation']}  -> {best['matches']}", flush=True)


if __name__ == "__main__":
    main()
