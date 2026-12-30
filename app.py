"""Explore the search results: pick a dataset and noise level, see what was found and how well it holds on new orbits.

    pip install -e ".[app]" && python app.py      # reads results/runs.json, no Julia needed
"""
from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from conslaw.simulate import simulate  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from run_search import fixed_L_orbits  # noqa: E402
from conslaw.selection import knee  # noqa: E402
from conslaw.symbolic import to_sympy  # noqa: E402

ROOT = Path(__file__).resolve().parent
RUNS = json.loads((ROOT / "results/runs.json").read_text())
_R = ROOT / "results/runs_with_r.json"
RUNS_R = json.loads(_R.read_text()) if _R.exists() else []
_RL = ROOT / "results/runge_lenz_check.json"   # dataset B candidates checked against the Runge-Lenz vector
RL = {(r["inputs"], r["noise"], r["seed"]): r["knee"] for r in json.loads(_RL.read_text())} if _RL.exists() else {}
NOISES = sorted({r["noise"] for r in RUNS})


def show(dataset, noise):
    pool = RUNS_R if "given r" in dataset else RUNS
    run = next((r for r in pool if r["dataset"] == dataset[0] and r["noise"] == noise and r["seed"] == 0), None)
    if run is None:
        return "No run for this setting.", None, []
    cands = sorted(run["candidates"], key=lambda c: c["complexity"])
    table = [[c["complexity"], c["equation"], f"{c['rho_new_orbits']:.2e}", f"{c['rho_later_times']:.2e}",
              "yes" if c["dimensions"].get("consistent") else "no", c["matches"]] for c in cands]
    if run["dataset"] == "B":   # no units filter in B: a conserved formula may contain GM/L0 (see README)
        best = knee(run, require_consistent=False)
        rl = RL.get((run.get("inputs", "x y vx vy mu"), run["noise"], run["seed"]))
        if best is not None and rl:
            best = dict(best, matches=rl["identified_as"])
    else:
        best = knee(run)
    # plot the best candidate along a few new noisy orbits
    if run["dataset"] == "B":
        d = fixed_L_orbits(noise, 777, n=4)
    else:
        d = simulate(n_orbits=4, samples=80, noise=noise, seed=777)
    fig = plt.figure(figsize=(6.5, 3.6))
    try:
        ax = fig.subplots()
        if best is not None:
            fn = to_sympy(best["equation"])["fn"]
            v = fn(d.X)
            for k in range(4):
                m = d.orbit == k
                ax.plot(d.t[m], v[m], ".-", ms=3, lw=0.8, label=f"orbit {k + 1}")
            ax.set_title(f"{best['equation']}", loc="left", fontsize=9)
        ax.set_xlabel("time (orbital periods)")
        ax.set_ylabel("candidate value")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        txt = (f"**Selected candidate (knee of the Pareto front):** `{best['equation']}`  \n"
               f"identified as: **{best['matches']}**; drift on new orbits {best['rho_new_orbits']:.2e} "
               f"(true energy {run['true_invariants']['energy']['new_orbits']:.2e}, "
               f"true angular momentum {run['true_invariants']['angular_momentum']['new_orbits']:.2e}); "
               f"polynomial baseline {run['polynomial']['rho_new_orbits']:.2e}" if best else "No valid candidate.")
        return txt, fig, table
    finally:
        # The returned Figure can still be drawn; remove only its pyplot manager.
        plt.close(fig)


with gr.Blocks(title="Conservation-law discovery") as demo:
    gr.Markdown("# Rediscovering conservation laws from noisy orbits\nA symbolic search looks for an expression in "
                "(x, y, vx, vy, mu) that stays constant along each orbit but differs between orbits. "
                "Flat lines in the plot = conserved on orbits the search never saw.")
    with gr.Row():
        choices = ["A: generic orbits", "B: equal angular momentum"] + (
            ["B: equal angular momentum, search also given r"] if RUNS_R else [])
        ds = gr.Radio(choices, value="A: generic orbits", label="Dataset")
        nz = gr.Dropdown(NOISES, value=NOISES[min(2, len(NOISES) - 1)], label="Noise (fraction of |r|, |v|)")
    txt, plot = gr.Markdown(), gr.Plot()
    tab = gr.Dataframe(headers=["complexity", "equation", "drift new orbits", "drift later times",
                                "dimensionally consistent", "identified as"], wrap=True)
    for w in (ds, nz):
        w.change(show, [ds, nz], [txt, plot, tab])
    demo.load(show, [ds, nz], [txt, plot, tab])

if __name__ == "__main__":
    demo.launch()
