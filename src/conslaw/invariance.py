"""How conserved is a candidate quantity f(x, y, vx, vy)?

    rho = (mean within-orbit variance of f) / (total variance of f)

rho -> 0 for a quantity that is constant along each orbit and differs between orbits; a
quantity unrelated to the orbits gives rho near 1. It is scale-free (multiplying f by a
constant or adding one changes nothing) and smooth in f's constants, so a symbolic search
can tune them by gradient. A constant is rejected (total variance ~ 0).

Every orbit shares the same central mass (see simulate.py). That is what keeps the score
honest: with a per-orbit mass, any function of the mass would be "conserved", and an
expression could hide a vanishing state term behind it. Two lessons from development:
a variance-of-differences denominator and a rank-based score were both gameable (huge
powers, rounding edges) or gave the optimiser no gradient; this simple form with a fixed
mass is neither.
"""
from __future__ import annotations

import numpy as np

STATE = [0, 1, 2, 3]  # x, y, vx, vy columns; column 4 is mu (fixed)


def drift_ratio(f_fn, X: np.ndarray, orbit: np.ndarray) -> float:
    with np.errstate(all="ignore"):
        f = np.asarray(f_fn(X), dtype=float)
    if f.shape != (len(X),) or not np.all(np.isfinite(f)):
        return np.inf
    tot = np.var(f)
    if not np.isfinite(tot) or tot <= 1e-20 * max(1.0, float(np.mean(f ** 2))):
        return np.inf
    within = sum(np.sum((f[orbit == k] - f[orbit == k].mean()) ** 2) for k in np.unique(orbit))
    return float(within / len(f) / tot)


def drift_interval(f_fn, X: np.ndarray, orbit: np.ndarray, level: float = 0.95, draws: int = 2000,
                   seed: int = 0) -> tuple[float, float]:
    """Low and high end of a bootstrap interval for drift_ratio(f_fn, X, orbit).

    The score depends on which orbits were drawn, so whole orbits are drawn again with replacement. Samples of one
    orbit belong together: drawing single samples would treat them as independent and give a far too narrow
    interval. An orbit that is drawn twice counts as two orbits. The ends are percentiles of the draws.

    It is somewhat too narrow. With 40 or 200 orbits at 1% noise, a 95% interval contains the drift of a very large
    set in about 95% of the cases for angular momentum, but only in about 90% for energy, where most misses are too
    low. A few very eccentric orbits carry much of the energy's drift, and a set that lacks them can't show that.
    scripts/check_drift_interval.py measures this.

    Returns (inf, inf) where drift_ratio gives inf."""
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level!r}")
    if draws < 1:
        raise ValueError(f"draws must be at least 1, got {draws!r}")
    if not np.isfinite(drift_ratio(f_fn, X, orbit)):
        return np.inf, np.inf
    f = np.asarray(f_fn(X), dtype=float)
    n, mean, ss = _orbit_statistics(f, orbit)
    k = len(n)
    times = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=draws)
    drifts = np.sort(_drift_from_statistics(times, n, mean, ss))
    tail = (1 - level) / 2
    # No interpolation: a draw that happens to be constant gives inf, and inf - inf is not a number.
    return float(drifts[int(np.floor(tail * (draws - 1)))]), float(drifts[int(np.ceil((1 - tail) * (draws - 1)))])


def _orbit_statistics(f, orbit):
    """Number of samples, mean and sum of squares around the mean, per orbit. The drift needs nothing else."""
    _, idx = np.unique(orbit, return_inverse=True)
    n = np.bincount(idx)
    mean = np.bincount(idx, f) / n
    return n, mean, np.bincount(idx, (f - mean[idx]) ** 2)


def _drift_from_statistics(times, n, mean, ss):
    """drift_ratio of sets in which orbit j occurs times[i, j] times, one value per row of times."""
    N = times @ n
    centre = mean.mean()                       # subtracted first, so that a large offset costs no digits
    d = mean - centre
    within = times @ ss
    offset = times @ (n * d) / N
    tot = (within + times @ (n * d ** 2)) / N - offset ** 2
    square = tot + (centre + offset) ** 2      # mean of f^2, for the same test for constants as in drift_ratio
    constant = ~np.isfinite(tot) | (tot <= 1e-20 * np.maximum(1.0, square))
    return np.where(constant, np.inf, within / N / np.where(constant, 1.0, tot))


def saturation(f_fn, X: np.ndarray, bins: int = 100) -> float | None:
    """How far f squashes its values onto a few levels: 1 for a constant, near 0 for well-spread values.

    The range of f is cut into 100 equal bins. The result is the chance that two random samples fall in the
    same bin, so a formula with two equally common levels gives 0.5. Near-constant formulas with a few
    outliers and step functions both score high; comparing percentiles with the range misses the steps.
    A power such as y^4 also scores high (0.6), because most of its values lie close to zero.

    Pass states from many orbits together: along one orbit a true invariant is constant, and only the spread
    between orbits tells it apart from a saturated formula. A range that is zero up to rounding counts as a
    constant and gives 1. That includes L on noise-free dataset B, where every orbit has the same L. Returns
    None when f is not finite everywhere."""
    with np.errstate(all="ignore"):
        f = np.asarray(f_fn(X), dtype=float)
    if f.shape != (len(X),) or not np.all(np.isfinite(f)):
        return None
    if np.ptp(f) <= 1e-8 * np.abs(f).max():
        return 1.0
    p = np.histogram(f / np.abs(f).max(), bins)[0] / len(f)
    return float(np.sum(p ** 2))


JULIA_LOSS_TEMPLATE = """
function invariance_loss(tree, dataset::Dataset{T,L}, options)::L where {T,L}
    f, ok = eval_tree_array(tree, dataset.X, options)
    (!ok || !all(isfinite, f)) && return L(Inf)
    n = length(f)
    mf = sum(f) / n
    tot = sum((f .- mf) .^ 2) / n
    (!isfinite(tot) || tot <= T(1e-20) * max(one(T), sum(f .^ 2) / n)) && return L(Inf)
    ids = dataset.y
    K = Int(round(maximum(ids))) + 1
    s = zeros(T, K); c = zeros(T, K)
    @inbounds for i in 1:n
        k = Int(round(ids[i])) + 1
        s[k] += f[i]; c[k] += 1
    end
    w = zero(T)
    @inbounds for i in 1:n
        k = Int(round(ids[i])) + 1
        w += (f[i] - s[k] / c[k])^2
    end
    return L((w / n) / tot)
end
"""


def julia_loss() -> str:
    """The same score as a PySR objective. Orbit ids are passed to PySR as the target y."""
    return JULIA_LOSS_TEMPLATE
