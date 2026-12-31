"""The scripts keep going when knee() selects no formula for a run."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    """A copy of the repository in which the first dataset B run has a single candidate, too few for knee()."""
    for folder in ("src", "scripts", "results"):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    path = tmp_path / "results/runs.json"
    runs = json.loads(path.read_text())
    run = next(r for r in runs if r["dataset"] == "B")
    run["candidates"] = run["candidates"][:1]
    path.write_text(json.dumps(runs))
    return tmp_path, run


def run_script(repo, name):
    done = subprocess.run([sys.executable, str(repo / "scripts" / name)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_check_runge_lenz(repo):
    folder, run = repo
    lines = run_script(folder, "check_runge_lenz.py")
    assert [line for line in lines if "no formula selected" in line] == [
        f"{'x y vx vy mu':16s} noise={run['noise']:<6g} seed={run['seed']} {'knee':15s} no formula selected"]
    rows = json.loads((folder / "results/runge_lenz_check.json").read_text())
    assert [row["noise"] for row in rows if row["knee"] is None] == [run["noise"]]


def test_figures(repo):
    folder, run = repo
    run_script(folder, "figures.py")
    table = (folder / "results/table.md").read_text().splitlines()
    [line] = [line for line in table if line.startswith(f"| B | {run['noise']:g} | {run['seed']} |")]
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert cells[3:8] == ["`-`", "-", "-", "-", "-"]
    assert cells[8] == f"{run['polynomial']['rho_new_orbits']:.1e}"
