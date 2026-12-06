"""Write results compactly: floats to 5 significant figures, one line per run. Equation strings are kept exactly."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _round(v):
    if isinstance(v, float):
        return v if (v == 0 or not math.isfinite(v)) else float(f"{v:.5g}")
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_round(x) for x in v]
    return v


def save_runs(path, runs):
    lines = [json.dumps(_round(r), separators=(",", ":"), default=float) for r in runs]
    Path(path).write_text("[\n" + ",\n".join(lines) + "\n]\n")
