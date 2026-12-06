"""Re-run the identification step (symbolic.classify) on every stored candidate.

The search itself is not repeated: only the label saying which known invariant a candidate is a function
of. Used after the classifier's reference set was changed to one state per orbit (see
symbolic._reference_states); prints every label that changed.

    python scripts/relabel.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from conslaw.io import save_runs  # noqa: E402
from conslaw.symbolic import classify  # noqa: E402

for name in ("runs.json", "runs_with_r.json"):
    f = ROOT / "results" / name
    if not f.exists():
        continue
    runs = json.loads(f.read_text())
    changed = 0
    for r in runs:
        for c in r["candidates"]:
            new = classify(c["equation"])
            if new != c["matches"]:
                changed += 1
                print(f"{name} {r['dataset']} noise={r['noise']} seed={r['seed']}: {c['matches']!r} -> {new!r}  {c['equation'][:70]}")
            c["matches"] = new
    save_runs(f, runs)
    print(f"{name}: {changed} labels changed")
