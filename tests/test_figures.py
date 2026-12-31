import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"pareto_noise1pct.svg", "noise_sweep.svg", "table.md", "stability.json"}


def readme_files():
    return {path: path.read_bytes() for folder in ("figures", "results") for path in (ROOT / folder).iterdir()}


def test_out_dir_leaves_the_readme_files_alone(tmp_path):
    before = readme_files()
    out = tmp_path / "new" / "folder"

    subprocess.run([sys.executable, str(ROOT / "scripts/figures.py"), "--max-saturation", "0.5",
                    "--out-dir", str(out)], check=True, capture_output=True)

    assert {path.name for path in out.iterdir()} == FILES
    # the limit changes the selection, so this is not a copy of the stored table
    assert (out / "table.md").read_bytes() != before[ROOT / "results/table.md"]
    assert readme_files() == before
