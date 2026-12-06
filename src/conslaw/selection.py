"""Which candidate on a run's Pareto front to report."""
from __future__ import annotations

import numpy as np


def knee(run: dict, require_consistent: bool = True):
    """The largest drop in log(drift) per added node along the Pareto front (fit data), among
    dimensionally consistent candidates. Picking the minimum drift instead rewards convoluted
    functions of an invariant that happen to suit the noise.

    require_consistent=False drops the units filter. Dataset B needs that: there every orbit has the same
    angular momentum L0, so a conserved quantity may contain GM/L0 (a velocity) as a fitted number, which
    the dimension check, knowing only GM, reads as a bare number added to a velocity."""
    cs = sorted([c for c in run["candidates"] if np.isfinite(c["loss"]) and c["loss"] > 0],
                key=lambda c: c["complexity"])
    best, best_score, prev = None, -np.inf, None
    for c in cs:
        if prev is not None and (c["dimensions"].get("consistent") or not require_consistent):
            score = -(np.log(c["loss"]) - np.log(prev["loss"])) / (c["complexity"] - prev["complexity"])
            if score > best_score:
                best, best_score = c, score
        prev = c
    return best
