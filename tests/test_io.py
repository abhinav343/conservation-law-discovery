import json
import math

from conslaw.io import save_runs


def test_save_runs_rounds_numeric_values_but_preserves_equations(tmp_path):
    equations = ["x +  1.234567", "  y**2 - 0.0001234567  "]
    runs = [
        {"equation": equations[0], "metrics": {"drift": 1.234567, "rank": 2}},
        {"equation": equations[1], "residuals": [-98765.4321, 0.0001234567]},
    ]
    path = tmp_path / "runs.json"
    save_runs(path, runs)

    with path.open(encoding="utf-8") as file:
        restored = json.load(file)

    assert restored == [
        {"equation": equations[0], "metrics": {"drift": 1.2346, "rank": 2}},
        {"equation": equations[1], "residuals": [-98765.0, 0.00012346]},
    ]


def test_save_runs_preserves_nonfinite_values_and_signed_zero(tmp_path):
    path = tmp_path / "special.json"
    save_runs(path, [{"values": [math.inf, -math.inf, math.nan, 0.0, -0.0]}])

    with path.open(encoding="utf-8") as file:
        positive, negative, nan, zero, negative_zero = json.load(file)[0]["values"]

    assert positive == math.inf
    assert negative == -math.inf
    assert math.isnan(nan)
    assert math.copysign(1, zero) == 1 and zero == 0.0
    assert math.copysign(1, negative_zero) == -1 and negative_zero == 0.0
