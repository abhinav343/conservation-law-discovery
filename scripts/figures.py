"""Figures and the results table for the README, from results/runs.json.

    python scripts/figures.py
    python scripts/figures.py --max-saturation 0.5 --out-dir /tmp/trial   # leave saturated formulas out of the
                                                                          # selection, keep the README files
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sys  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conslaw.selection import knee  # noqa: E402
from conslaw.simulate import fixed_L_orbits  # noqa: E402
RUNS = json.loads((ROOT / "results/runs.json").read_text())
_R = ROOT / "results/runs_with_r.json"
RUNS_R = json.loads(_R.read_text()) if _R.exists() else []   # dataset B, search also given r = sqrt(x^2 + y^2)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                     "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "svg.hashsalt": "conslaw"})
FLOOR = 1e-7
_ap = argparse.ArgumentParser(description="Figures and the results table for the README.")
_ap.add_argument("--max-saturation", type=float, default=None,
                 help="limit passed to selection.knee; overwrites the README files unless --out-dir is given "
                      "(default: no limit)")
_ap.add_argument("--out-dir", type=Path, default=None,
                 help="write the figures, table.md and stability.json to this folder, created if needed "
                      "(default: figures/ and results/)")
_args = _ap.parse_args()
MAX_SAT = _args.max_saturation
FIGURES = _args.out_dir or ROOT / "figures"
TABLES = _args.out_dir or ROOT / "results"
FIGURES.mkdir(parents=True, exist_ok=True)


_RL = ROOT / "results/runge_lenz_check.json"   # written by scripts/check_runge_lenz.py
RL = {(r["inputs"], r["noise"], r["seed"]): r["knee"] for r in json.loads(_RL.read_text())} if _RL.exists() else {}


def best_physical(run):
    """Dataset A: knee among dimensionally consistent candidates. Dataset B: knee without the units filter
    (selection.knee explains why), identified against the Runge-Lenz vector by check_runge_lenz.py."""
    if run["dataset"] == "B":
        k = knee(run, require_consistent=False, max_saturation=MAX_SAT)
        if k is not None and MAX_SAT is not None:   # runge_lenz_check.json holds the choice without a limit
            return dict(k, matches=rl_label(check(k["equation"], REF_B)))
        rl = RL.get((run.get("inputs", "x y vx vy mu"), run["noise"], run["seed"]))
        return None if k is None else dict(k, matches=rl["identified_as"] if rl else k["matches"])
    return knee(run, max_saturation=MAX_SAT)


# 1. Pareto front: drift on new orbits vs complexity, noise 1%
sys.path.insert(0, str(ROOT / "scripts"))
from check_runge_lenz import check, label as rl_label  # noqa: E402
_d = fixed_L_orbits(0.0, 4242, n=2000)
REF_B = _d.X[np.unique(_d.orbit, return_index=True)[1]]
panels = [("A: generic orbits", RUNS, "A"), ("B: equal L", RUNS, "B"), ("B: equal L, search also given r", RUNS_R, "B")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
for ax, (title, pool, ds) in zip(axes, panels):
    run = next((r for r in pool if r["dataset"] == ds and r["noise"] == 0.01 and r["seed"] == 0), None)
    if run is None:
        ax.set_visible(False)
        continue
    sel = best_physical(run)
    cs = sorted(run["candidates"], key=lambda c: c["complexity"])
    x = [c["complexity"] for c in cs]
    y = [max(c["rho_new_orbits"], FLOOR) if np.isfinite(c["rho_new_orbits"]) else np.nan for c in cs]
    ax.plot(x, y, color="#bbbbbb", lw=1, zorder=1)
    ok = np.array([c["dimensions"].get("consistent", False) for c in cs])
    xa, ya = np.array(x), np.array(y)
    ax.plot(xa[ok], ya[ok], "o", color="#1f5f8b", ms=5, zorder=2)
    ax.plot(xa[~ok], ya[~ok], "o", color="#b0b0b0", ms=5, zorder=2)
    seen = set()
    for c, yy in zip(cs, y):
        name = c["matches"] if ds == "A" else rl_label(check(c["equation"], REF_B))
        if name in ("energy", "angular_momentum", "Runge-Lenz vector") and name not in seen:
            seen.add(name)
            ax.annotate(name.replace("_", " "), (c["complexity"], yy),
                        textcoords="offset points", xytext=(4, -22), fontsize=7, color="#1f5f8b")
    if sel is not None:
        ax.scatter([sel["complexity"]], [max(sel["rho_new_orbits"], FLOOR)], s=110, facecolors="none",
                   edgecolors="#c8742f", lw=1.5, zorder=3, label="selected (knee)")
    if ds == "A":
        ax.axhline(max(run["true_invariants"]["angular_momentum"]["new_orbits"], FLOOR), color="#4c8c4a", ls="--",
                   lw=1, label="true L")
    else:
        ax.axhline(max(run["true_invariants"]["energy"]["new_orbits"], FLOOR), color="#4c8c4a", ls=":", lw=1,
                   label="true energy")
    ax.axhline(max(run["polynomial"]["rho_new_orbits"], FLOOR), color="#c8742f", lw=1, ls="--",
               label="polynomial baseline")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Expression complexity (nodes)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
axes[0].set_ylabel("Drift ratio on new orbits")
fig.suptitle("Pareto fronts at 1% noise (lower = more conserved; grey = fails the units check)", x=0.01, ha="left",
             fontsize=10)
fig.tight_layout()
fig.savefig(FIGURES / "pareto_noise1pct.svg")

# 2. noise sweep
fig, ax = plt.subplots(figsize=(10.5, 4.0))
for ds, mk in [("A", "o"), ("B", "s")]:
    rs = sorted([r for r in RUNS if r["dataset"] == ds and r["seed"] == 0], key=lambda r: r["noise"])
    nz = [max(r["noise"], 3e-4) for r in rs]
    ax.plot(nz, [max(best_physical(r)["rho_new_orbits"], FLOOR) if best_physical(r) else np.nan for r in rs],
            marker=mk, color="#1f5f8b", label=f"symbolic search, dataset {ds}")
    ax.plot(nz, [max(r["polynomial"]["rho_new_orbits"], FLOOR) for r in rs], marker=mk, color="#c8742f",
            ls="--", label=f"polynomial baseline, dataset {ds}")
    if ds == "B" and RUNS_R:
        rr = sorted([r for r in RUNS_R if r["seed"] == 0], key=lambda r: r["noise"])
        ax.plot([max(r["noise"], 3e-4) for r in rr],
                [max(best_physical(r)["rho_new_orbits"], FLOOR) if best_physical(r) else np.nan for r in rr],
                marker="^", color="#7a4fa0", label="symbolic search, dataset B, also given r")
    if ds == "B":   # the invariant the search finds in B: one Runge-Lenz component, on the same held-out orbits
        from conslaw.invariance import drift_ratio
        held = [fixed_L_orbits(r["noise"], r["seed"] + 1000) for r in rs]
        # -A_y / L0 = vx + (GM/L0) y/r with the dataset's exact L0 = 8, i.e. the form the search writes
        rl = lambda X: X[:, 2] + X[:, 4] / 8.0 * X[:, 1] / np.hypot(X[:, 0], X[:, 1])  # noqa: E731
        ax.plot(nz, [max(drift_ratio(rl, h.X, h.orbit), FLOOR) for h in held],
                marker=mk, color="#4c8c4a", ls="-.", label="true Runge-Lenz component, dataset B (noise floor)")
    key = "angular_momentum" if ds == "A" else "energy"
    ax.plot(nz, [max(r["true_invariants"][key]["new_orbits"], FLOOR) for r in rs], marker=mk, color="#4c8c4a",
            ls=":", label=f"true {key.replace('_', ' ')}, dataset {ds} (floor set by noise)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
ax.set_xlabel("Measurement noise (fraction of typical |r| and |v|; 0 plotted at 3e-4)")
ax.set_ylabel("Drift ratio on new orbits")
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
ax.set_title("How noise limits recovery", loc="left")
fig.tight_layout()
fig.savefig(FIGURES / "noise_sweep.svg")

# 3. markdown table
def drift(b, key):
    return f"{b[key]:.1e}" if b else "-"


rows = []
for r in sorted(RUNS, key=lambda r: (r["dataset"], r["noise"], r["seed"])) + sorted(RUNS_R, key=lambda r: r["noise"]):
    b = best_physical(r)
    label = r["dataset"] + (" + r" if r.get("inputs", "").endswith(" r") else "")
    rows.append(f"| {label} | {r['noise']:g} | {r['seed']} | `{b['equation'] if b else '-'}` | {b['complexity'] if b else '-'} | "
                f"{b['matches'] if b else '-'} | {drift(b, 'rho_new_orbits')} | {drift(b, 'rho_later_times')} | "
                f"{r['polynomial']['rho_new_orbits']:.1e} | {r['seconds']:.0f} |")
table = ("| data | noise | seed | selected candidate (knee of the front) | complexity | identified as | drift (new orbits) | "
         "drift (later times) | polynomial drift | search s |\n|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
(TABLES / "table.md").write_text(table)
stab = defaultdict(list)
for r in RUNS:
    b = best_physical(r)
    stab[(r["dataset"], r["noise"])].append(b["matches"] if b else "-")
(TABLES / "stability.json").write_text(json.dumps({f"{k[0]}@{k[1]}": v for k, v in stab.items()}, indent=1))
print(table)
