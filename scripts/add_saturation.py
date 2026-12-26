"""Add the saturation of every stored candidate to the result files.

run_search.py stores it for new runs (see invariance.saturation and selection.knee). For older files this
script rebuilds the same held-out orbits from each run's dataset, noise and seed, and writes the number back.
The search is not repeated. The stored drift on new orbits is recomputed as well: if it does not match, the
orbits are not the ones the run was evaluated on, and the script stops without writing.

    python scripts/add_saturation.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from conslaw.invariance import drift_ratio, saturation  # noqa: E402
from conslaw.io import save_runs  # noqa: E402
from conslaw.symbolic import to_sympy  # noqa: E402
from run_search import make  # noqa: E402


def add_saturation(runs):
    for r in runs:
        held = make(r["dataset"], r["noise"], r["seed"] + 1000)
        for c in r["candidates"]:
            fn = to_sympy(c["equation"])["fn"]
            rho = drift_ratio(fn, held.X, held.orbit)
            # drifts near 1e-20 are rounding noise and differ between machines
            if not np.isclose(rho, c["rho_new_orbits"], rtol=1e-2, atol=1e-12):
                raise SystemExit(f"{r['dataset']} noise={r['noise']} seed={r['seed']}: drift {rho:.4g}, stored "
                                 f"{c['rho_new_orbits']:.4g}  {c['equation'][:70]}")
            c["saturation"] = saturation(fn, held.X)


def main():
    for name in ("runs.json", "runs_with_r.json"):
        f = ROOT / "results" / name
        if not f.exists():
            continue
        runs = json.loads(f.read_text())
        add_saturation(runs)
        save_runs(f, runs)
        print(f"{name}: saturation added to {sum(len(r['candidates']) for r in runs)} candidates")


if __name__ == "__main__":
    main()
