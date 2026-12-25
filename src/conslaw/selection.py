"""Which candidate on a run's Pareto front to report."""
from __future__ import annotations

import numpy as np


def knee(run: dict, require_consistent: bool = True, max_saturation: float | None = None):
    """The largest drop in log(drift) per added node along the Pareto front (fit data), among
    dimensionally consistent candidates. Picking the minimum drift instead rewards convoluted
    functions of an invariant that happen to suit the noise.

    require_consistent=False drops the units filter. Dataset B needs that: there every orbit has the same
    angular momentum L0, so a conserved quantity may contain GM/L0 (a velocity) as a fitted number, which
    the dimension check, knowing only GM, reads as a bare number added to a velocity.

    max_saturation drops candidates whose stored "saturation" (invariance.saturation, on held-out orbits) is
    above the limit, before the front is scored. Their loss is low because they squash almost every state to
    the same few values. 0.5 is a reasonable limit: on the stored runs energy and L stay below 0.1, except
    for L on noise-free dataset B, where L is the same for every orbit and scores 1. Off by default.
    Candidates without a stored value are kept; scripts/add_saturation.py adds it to older result files."""
    cs = sorted([c for c in run["candidates"] if np.isfinite(c["loss"]) and c["loss"] > 0
                 and not (max_saturation is not None and c.get("saturation") is not None
                          and c["saturation"] > max_saturation)],
                key=lambda c: c["complexity"])
    best, best_score, prev = None, -np.inf, None
    for c in cs:
        if prev is not None and (c["dimensions"].get("consistent") or not require_consistent):
            score = -(np.log(c["loss"]) - np.log(prev["loss"])) / (c["complexity"] - prev["complexity"])
            if score > best_score:
                best, best_score = c, score
        prev = c
    return best
