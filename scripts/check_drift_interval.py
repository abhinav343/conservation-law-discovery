"""How often does a 95% drift_interval() contain the drift of a very large set of orbits?

Draws many sets of orbits, makes an interval from each, and counts how many contain the drift of a large reference
set. "log scale" is another interval, estimate * exp(+-1.96 standard errors of the log), shown for comparison.
Prints a table and writes nothing.

    python scripts/check_drift_interval.py
    python scripts/check_drift_interval.py --sets 200 --reference 50000      # quick look

simulate() integrates every orbit, which is too slow for this many. Here Kepler's equation gives the states directly,
with the same distribution of orbits, times and noise.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from conslaw.invariance import _drift_from_statistics, _orbit_statistics, drift_interval  # noqa: E402
from conslaw.simulate import FOUR_PI2, true_invariants  # noqa: E402

QUANTITIES = ("angular_momentum", "energy")


def kepler_orbits(n_orbits, rng, samples=60, noise=0.01):
    """X and orbit ids like simulate() with its default ranges, but from Kepler's equation."""
    a = rng.uniform(0.5, 5.0, (n_orbits, 1))
    e = rng.uniform(0.0, 0.8, (n_orbits, 1))
    w = rng.uniform(0, 2 * np.pi, (n_orbits, 1))
    sense = rng.choice([-1, 1], (n_orbits, 1))
    M = rng.uniform(0, 4 * np.pi, (n_orbits, samples))          # two periods
    E = M + e * np.sin(M)
    for _ in range(50):
        step = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= step
        if np.abs(step).max() < 1e-13:
            break
    else:
        raise RuntimeError("Kepler's equation did not converge")
    b = a * np.sqrt(1 - e ** 2)
    rate = np.sqrt(FOUR_PI2 / a ** 3) / (1 - e * np.cos(E))     # dE/dt
    px, py = a * (np.cos(E) - e), sense * b * np.sin(E)
    pvx, pvy = -a * np.sin(E) * rate, sense * b * np.cos(E) * rate
    c, s = np.cos(w), np.sin(w)
    state = np.stack([c * px - s * py, s * px + c * py, c * pvx - s * pvy, s * pvx + c * pvy], axis=-1)
    if noise > 0:
        scale = [np.median(np.hypot(state[..., i], state[..., i + 1]), axis=1) for i in (0, 2)]
        scale = np.stack([scale[0], scale[0], scale[1], scale[1]], axis=-1)[:, None]
        state = state + rng.normal(0, 1, state.shape) * noise * scale
    X = np.column_stack([state.reshape(-1, 4), np.full(n_orbits * samples, FOUR_PI2)])
    return X, np.repeat(np.arange(n_orbits), samples)


def reference_drift(n_orbits, rng, noise, chunk=5000):
    """Drift of both quantities on n_orbits orbits, in parts so that the samples need not fit in memory."""
    parts = {q: [] for q in QUANTITIES}
    for start in range(0, n_orbits, chunk):
        X, orbit = kepler_orbits(min(chunk, n_orbits - start), rng, noise=noise)
        inv = true_invariants(X)
        for q in QUANTITIES:
            parts[q].append(_orbit_statistics(inv[q], orbit))
    out = {}
    for q in QUANTITIES:
        n, mean, ss = (np.concatenate(v) for v in zip(*parts[q]))
        out[q] = _drift_from_statistics(np.ones((1, len(n))), n, mean, ss)[0]
    return out


def log_interval(f, orbit, draws, seed):
    n, mean, ss = _orbit_statistics(f, orbit)
    k = len(n)
    times = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)
    estimate = _drift_from_statistics(np.ones((1, k)), n, mean, ss)[0]
    half = 1.96 * np.std(np.log(_drift_from_statistics(times, n, mean, ss)))
    return estimate * np.exp(-half), estimate * np.exp(half)


def coverage(n_orbits, sets, truth, rng, noise, draws):
    """For each interval and quantity: how many sets contain the true drift, lie above it, and lie below it."""
    count = {(kind, q): np.zeros(3, int) for kind in ("percentiles", "log scale") for q in QUANTITIES}
    for i in range(sets):
        X, orbit = kepler_orbits(n_orbits, rng, noise=noise)
        inv = true_invariants(X)
        for q in QUANTITIES:
            ends = {"percentiles": drift_interval(lambda _, f=inv[q]: f, X, orbit, draws=draws, seed=i),
                    "log scale": log_interval(inv[q], orbit, draws, seed=i)}
            for kind, (low, high) in ends.items():
                count[kind, q] += [low <= truth[q] <= high, low > truth[q], high < truth[q]]
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", type=int, default=1000)
    p.add_argument("--orbits", type=int, nargs="+", default=[40, 200])
    p.add_argument("--reference", type=int, default=1_000_000, help="orbits in the reference set")
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    truth = reference_drift(args.reference, rng, args.noise)
    print(f"Drift on {args.reference} orbits at {args.noise:.1%} noise: "
          + ", ".join(f"{q} {v:.3g}" for q, v in truth.items()))
    print(f"{args.sets} sets per row\n")
    print("| Orbits | Interval | Quantity | Contains it | Too high | Too low |\n|---|---|---|---|---|---|")
    for n_orbits in args.orbits:
        for (kind, q), c in coverage(n_orbits, args.sets, truth, rng, args.noise, args.draws).items():
            hit, above, below = c / args.sets
            print(f"| {n_orbits} | {kind} | {q.replace('_', ' ')} | {hit:.1%} | {above:.1%} | {below:.1%} |")


if __name__ == "__main__":
    main()
