"""Is a candidate from dataset B a function of the Laplace-Runge-Lenz vector?

In dataset B every orbit has the same angular momentum L0 and the same GM, but the orbits point in
different directions. The Runge-Lenz vector A = v x L - GM r/|r| is conserved and points at perihelion:

    A_x =  vy*L - GM*x/r        A_y = -vx*L - GM*y/r

With L fixed, one component divided by L0 is as short as  vx + (GM/L0)*y/r, so a search over formulas
can find it. The E/L classifier in symbolic.py cannot recognise it (it is not a function of E or L).
This script asks, on noise-free held-out B orbits, how well a nearest-neighbour fit on
(A_x, A_y) predicts each candidate (since |A|^2 = GM^2 + 2 E L0^2, this also covers functions of E).

    python scripts/check_runge_lenz.py            # writes results/runge_lenz_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from conslaw.io import save_runs  # noqa: E402
from conslaw.selection import knee  # noqa: E402
from conslaw.symbolic import _knn_r2, to_sympy  # noqa: E402
from run_search import fixed_L_orbits  # noqa: E402

THRESHOLD = 0.995


def runge_lenz(X):
    x, y, vx, vy, mu = X.T
    L = x * vy - y * vx
    r = np.hypot(x, y)
    return vy * L - mu * x / r, -vx * L - mu * y / r


def energy(X):
    x, y, vx, vy, mu = X.T
    return 0.5 * (vx ** 2 + vy ** 2) - mu / np.hypot(x, y)


def check(equation, X):
    v = to_sympy(equation)["fn"](X)
    if not np.all(np.isfinite(v)) or np.std(v) == 0:
        return None
    Ax, Ay = runge_lenz(X)
    return {"r2_runge_lenz": float(_knn_r2(v, np.column_stack([Ax, Ay]))),
            "r2_energy": float(_knn_r2(v, energy(X)[:, None]))}


def label(res):
    if res is None:
        return "invalid"
    if res["r2_energy"] >= THRESHOLD:
        return "energy"
    if res["r2_runge_lenz"] >= THRESHOLD:
        return "Runge-Lenz vector"
    return "none"


def main():
    d = fixed_L_orbits(0.0, 4242, n=2000)          # noise-free, unseen orbits
    ref = d.X[np.unique(d.orbit, return_index=True)[1]]   # one state per orbit (see symbolic._reference_states)
    out = []
    for fname in ("runs.json", "runs_with_r.json"):
        f = ROOT / "results" / fname
        if not f.exists():
            continue
        for run in json.loads(f.read_text()):
            if run["dataset"] != "B":
                continue
            k = knee(run, require_consistent=False)   # see selection.knee: B needs GM/L0 as a fitted number
            # chosen on the fit data only: the most conserved candidate on the training orbits (end of the front)
            fin = [c for c in run["candidates"] if np.isfinite(c["loss"])]
            lowest = min(fin, key=lambda c: (c["loss"], c["complexity"])) if fin else None
            row = {"inputs": run.get("inputs", "x y vx vy mu"), "noise": run["noise"], "seed": run["seed"]}
            for tag, c in (("knee", k), ("lowest_fit_loss", lowest)):
                if c is None:
                    row[tag] = None
                    continue
                res = check(c["equation"], ref)
                row[tag] = {"equation": c["equation"], "complexity": c["complexity"],
                            "rho_new_orbits": c["rho_new_orbits"],
                            "dimensionally_consistent": c["dimensions"].get("consistent"),
                            **(res or {}), "identified_as": label(res)}
            out.append(row)
            for tag in ("knee", "lowest_fit_loss"):
                c = row[tag]
                print(f"{row['inputs']:16s} noise={row['noise']:<6g} seed={row['seed']} {tag:15s} drift(new) "
                      f"{c['rho_new_orbits']:.1e}  R2 RL {c.get('r2_runge_lenz', float('nan')):.3f} "
                      f"-> {c['identified_as']:18s} {c['equation'][:80]}")
    save_runs(ROOT / "results/runge_lenz_check.json", out)


if __name__ == "__main__":
    main()
