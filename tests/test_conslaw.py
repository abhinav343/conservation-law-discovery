import numpy as np
import pytest
from scipy.integrate import solve_ivp

from conslaw.baselines import PolynomialInvariant
from conslaw.invariance import drift_ratio, julia_loss
from conslaw.simulate import FOUR_PI2, _rhs, simulate, true_invariants
from conslaw.symbolic import classify, dimension_check


@pytest.fixture(scope="module")
def clean():
    return simulate(n_orbits=20, samples=40, noise=0.0, seed=3)


def test_simulator_conserves_energy_and_angular_momentum(clean):
    inv = true_invariants(clean.X)
    for name, v in inv.items():
        for k in np.unique(clean.orbit):
            seg = v[clean.orbit == k]
            assert np.ptp(seg) < 1e-7 * max(1.0, np.abs(seg).max()), name


def test_true_invariants_score_near_zero(clean):
    for name in ("energy", "angular_momentum"):
        assert drift_ratio(lambda X, n=name: true_invariants(X)[n], clean.X, clean.orbit) < 1e-4


def test_3d_simulator_conserves_energy_and_every_component_of_angular_momentum():
    d = simulate(n_orbits=20, samples=40, noise=0.0, seed=3, dim=3)
    assert d.names == ("x", "y", "z", "vx", "vy", "vz", "mu")
    assert d.X.shape == (20 * 40, 7)
    inv = true_invariants(d.X)
    assert list(inv) == ["energy", "angular_momentum_x", "angular_momentum_y", "angular_momentum_z"]
    for name, v in inv.items():
        for k in np.unique(d.orbit):
            assert np.ptp(v[d.orbit == k]) < 1e-7, name
        assert np.ptp(v) > 1, name                          # differs between orbits, so conservation says something
        assert drift_ratio(lambda X, n=name: true_invariants(X)[n], d.X, d.orbit) < 1e-4, name


def test_3d_orbits_are_tilted_in_every_direction():
    d = simulate(n_orbits=1000, samples=1, noise=0.0, seed=5, dim=3)
    inv = true_invariants(d.X)
    L = np.column_stack([inv[f"angular_momentum_{c}"] for c in "xyz"])
    n = L / np.linalg.norm(L, axis=1, keepdims=True)
    # on a uniform sphere each component is uniform in [-1, 1]: mean 0, mean square 1/3
    assert np.all(np.abs(n.mean(axis=0)) < 0.06)
    assert np.all(np.abs((n ** 2).mean(axis=0) - 1 / 3) < 0.04)
    # the tilt changes no lengths: perihelion and aphelion stay in the range of a and e
    r = np.linalg.norm(d.X[:, :3], axis=1)
    assert 0.5 * (1 - 0.8) <= r.min() and r.max() <= 5.0 * (1 + 0.8)


def test_3d_noise_reaches_every_component():
    clean3 = simulate(n_orbits=1, samples=4000, noise=0.0, seed=2, dim=3).X
    noisy = simulate(n_orbits=1, samples=4000, noise=0.01, seed=2, dim=3).X
    rs, vs = (np.median(np.linalg.norm(clean3[:, c], axis=1)) for c in (slice(0, 3), slice(3, 6)))
    assert (noisy - clean3)[:, :6].std(axis=0) == pytest.approx([0.01 * rs] * 3 + [0.01 * vs] * 3, rel=0.1)
    assert np.all(noisy[:, 6] == clean3[:, 6])


OLD_2D = [[-0.3009146771036531, -3.3619841900540073, -3.456209841602885, -0.42803461378638386],
          [-0.7983072443295691, 1.827921520423336, -5.373389109544549, -0.08119475239746926]]


def test_2d_output_is_unchanged_by_the_3d_option():
    # values from before the option existed: stored results are tied to their seeds
    d = simulate(n_orbits=3, samples=2, noise=0.01, seed=0)
    assert d.names == ("x", "y", "vx", "vy", "mu")
    assert d.X[[0, 5], :4] == pytest.approx(np.array(OLD_2D), rel=1e-6)


def _runge_lenz_x(X):
    x, y, vx, vy, mu = X.T
    return vy * (x * vy - y * vx) - mu * x / np.hypot(x, y)


@pytest.mark.parametrize("dim", [2, 3])
def test_zero_precession_changes_nothing(dim):
    a = simulate(n_orbits=3, samples=5, noise=0.01, seed=1, dim=dim)
    b = simulate(n_orbits=3, samples=5, noise=0.01, seed=1, dim=dim, precession=0.0)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.t, b.t)
    for name, v in true_invariants(a.X).items():
        assert np.array_equal(v, true_invariants(a.X, precession=0.0)[name]), name


@pytest.mark.parametrize("dim", [2, 3])
def test_precession_keeps_angular_momentum_and_the_matching_energy(dim):
    d = simulate(n_orbits=20, samples=40, noise=0.0, seed=3, dim=dim, precession=1e-4)
    for name in true_invariants(d.X):
        assert drift_ratio(lambda X, n=name: true_invariants(X, precession=1e-4)[n], d.X, d.orbit) < 1e-15, name
    # without the extra term the energy is not conserved
    assert drift_ratio(lambda X: true_invariants(X)["energy"], d.X, d.orbit) > 1e-10


def test_runge_lenz_drift_grows_with_the_precession():
    drift = []
    for k in (0.0, 1e-6, 1e-5, 1e-4):
        d = simulate(n_orbits=20, samples=40, noise=0.0, seed=3, precession=k)
        drift.append(drift_ratio(_runge_lenz_x, d.X, d.orbit))
    assert drift[0] < 1e-15
    assert all(b > 30 * a for a, b in zip(drift, drift[1:]))    # a small turn grows with k, its square with k^2


def test_ellipse_turns_by_the_angle_of_the_formula():
    k, a, e, mu = 1e-5, 1.0, 0.5, FOUR_PI2
    rp = a * (1 - e)
    at_pericentre = lambda _, s, *args: s[0] * s[2] + s[1] * s[3]    # noqa: E731
    at_pericentre.direction = 1
    s0 = [rp, 0, 0, np.sqrt(mu * (1 + e) / rp)]
    sol = solve_ivp(_rhs, (0.3, 6), s0, args=(mu, k), method="DOP853", rtol=1e-12, atol=1e-13, events=at_pericentre)
    turn = np.diff([np.arctan2(s[1], s[0]) for s in sol.y_events[0]])
    assert len(turn) >= 3
    assert turn == pytest.approx(6 * np.pi * k / (a * (1 - e ** 2)) ** 2, rel=1e-3)


@pytest.mark.parametrize("k", [-1e-6, float("nan"), float("inf")])
def test_simulate_rejects_a_precession_that_is_no_strength(k):
    with pytest.raises(ValueError, match="zero or a positive number"):
        simulate(n_orbits=1, samples=2, precession=k)


# the limits of k / p^2, found by integrating orbits: a wide ellipse can take a little more than a circle
@pytest.mark.parametrize("e, below, above", [(0.0, 0.0773, 0.0774), (0.8, 0.0831, 0.0832)])
def test_simulate_rejects_orbits_that_fall_into_the_centre(e, below, above):
    p = 1 - e ** 2
    orbit = dict(n_orbits=1, samples=40, a_range=(1, 1), e_range=(e, e))
    r = np.hypot(*simulate(**orbit, precession=below * p ** 2).X[:, :2].T)
    assert r.min() > 0.1 * p
    with pytest.raises(ValueError, match="would fall into the centre"):
        simulate(**orbit, precession=above * p ** 2)


@pytest.mark.parametrize("dim", [1, 4, "3"])
def test_simulate_rejects_other_dimensions(dim):
    with pytest.raises(ValueError, match="dim must be 2 or 3"):
        simulate(n_orbits=1, samples=1, dim=dim)


@pytest.mark.parametrize("f", [
    lambda X: np.full(len(X), 3.0),        # constant
    lambda X: X[:, 4],                     # mu is the same for every orbit
])
def test_trivial_quantities_are_rejected(clean, f):
    assert drift_ratio(f, clean.X, clean.orbit) == np.inf


@pytest.mark.parametrize("f", [
    lambda X: X[:, 0],
    lambda X: (X[:, 3] * X[:, 0] / X[:, 4]) ** 16 - 0.13 / X[:, 4],   # a huge power cannot game the score
    lambda X: 1.0 + 1e-6 * X[:, 0],                                   # the score is scale-free
])
def test_non_invariants_score_high(clean, f):
    assert drift_ratio(f, clean.X, clean.orbit) > 0.3


def test_polynomial_baseline_finds_angular_momentum(clean):
    p = PolynomialInvariant().fit(clean.X, clean.orbit)
    assert drift_ratio(p, clean.X, clean.orbit) < 1e-3
    assert classify_poly(p) == "angular_momentum"


def classify_poly(p):
    # the fitted combination should rank states the same way L does (up to functions of mu)
    from scipy.stats import spearmanr
    d = simulate(n_orbits=30, samples=10, noise=0.0, seed=9)
    L = true_invariants(d.X)["angular_momentum"]
    return "angular_momentum" if abs(spearmanr(p(d.X), L).statistic) > 0.95 else "other"


def test_symbolic_helpers():
    assert classify("x*vy - y*vx") == "angular_momentum"
    assert classify("0.5*(vx*vx + vy*vy) - 39.478/sqrt(x*x + y*y)") == "energy"
    assert dimension_check("x*vy - y*vx")["consistent"]
    assert not dimension_check("x + vx")["consistent"]


def test_julia_loss_matches_python_definition():
    s = julia_loss()
    assert "invariance_loss" in s and "(w / n) / tot" in s


def test_dimension_check_treats_4pi2_as_gm():
    assert dimension_check("0.5*(vx*vx + vy*vy) - 39.48/sqrt(x*x + y*y)")["consistent"]
    assert not dimension_check("vx*vx + 3.0/sqrt(x*x + y*y)")["consistent"]


def test_derived_r_input_is_expanded():
    from conslaw.symbolic import to_sympy
    X = np.array([[3.0, 4.0, 1.0, 2.0, 39.478]])
    assert to_sympy("r")["fn"](X)[0] == pytest.approx(5.0)
    assert classify("square(vx) + square(vy) - 78.957/r") == "energy"
    assert dimension_check("square(vx) + square(vy) - 78.957/r")["consistent"]


def test_dimension_check_does_not_expand_nested_powers():
    # fully expanding this has tens of thousands of terms and once ran a search out of memory
    eq = "square(square(square(square(square((x * vy) - (y * vx) + 9.59 + vx + y)))))"
    assert dimension_check(eq)["consistent"] is False


def test_knee_prefers_the_big_drop_over_a_tiny_later_gain():
    from conslaw.selection import knee
    ok = {"consistent": True}
    run = {"candidates": [
        {"equation": "x", "complexity": 1, "loss": 0.6, "dimensions": ok},
        {"equation": "L", "complexity": 7, "loss": 1e-6, "dimensions": ok},
        {"equation": "L + junk", "complexity": 19, "loss": 5e-7, "dimensions": ok},
    ]}
    assert knee(run)["equation"] == "L"


SATURATED = "1/(((vy - (x/r + 0.6438)/0.20068)**128) + 0.12194)"   # picked in dataset B at 1% noise, given r


def _dataset_b(noise):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_search import fixed_L_orbits
    return fixed_L_orbits(noise, seed=1000).X


def _saturation(equation, X):
    from conslaw.invariance import saturation
    from conslaw.symbolic import to_sympy
    return saturation(to_sympy(equation)["fn"], X)


def test_saturation_separates_squashed_formulas_from_invariants(clean):
    from conslaw.invariance import saturation
    for name in ("energy", "angular_momentum"):
        assert saturation(lambda X, n=name: true_invariants(X)[n], clean.X) < 0.2, name
    X = _dataset_b(0.01)
    assert _saturation(SATURATED, X) > 0.7
    assert _saturation("vy - x/(0.2026*r)", X) < 0.1            # the Runge-Lenz component inside it
    # one level with a few outliers, and two levels that are both common
    v = np.zeros(1000)
    v[:3] = 1.0
    assert saturation(lambda X: v, np.zeros((1000, 5))) > 0.99
    v[:500] = 1.0
    assert saturation(lambda X: v, np.zeros((1000, 5))) == pytest.approx(0.5)


@pytest.mark.parametrize("values, expected", [
    (np.zeros(4), 1.0),
    (np.full(4, 8.0), 1.0),
    (8.0 + 1e-10 * np.arange(4), 1.0),                     # rounding noise is not a spread
    (np.array([0.0, 1.0, 2.0, 3.0]), 0.25),
    (np.array([0.0, 1.0, 2.0, 3.0]) * 1e-300, 0.25),       # the scale does not matter
    (np.array([0.0, 1.0, np.inf, 3.0]), None),
])
def test_saturation_edge_cases(values, expected):
    from conslaw.invariance import saturation
    assert saturation(lambda X: values, np.zeros((4, 5))) == expected


def test_saturation_in_dataset_b():
    # every orbit has the same L: without noise its range is zero up to rounding, which counts as a constant
    L, energy = "x*vy - y*vx", "0.5*(vx*vx + vy*vy) - mu/r"
    X = _dataset_b(0.0)
    assert np.ptp(true_invariants(X)["angular_momentum"]) < 1e-7
    assert _saturation(L, X) == 1.0
    assert _saturation(energy, X) < 0.2
    # with noise the range of L is only the noise; it is well spread, and the drift is what rejects L
    noisy = _dataset_b(0.01)
    assert _saturation(L, noisy) < 0.1
    assert _saturation(energy, noisy) < 0.1


def test_knee_max_saturation():
    from conslaw.selection import knee
    X = _dataset_b(0.01)
    ok = {"consistent": True}
    front = [("vy - x/0.3988", 5, 0.149), ("vy - x/(0.2026*r)", 7, 1.46e-3), (SATURATED, 20, 1.1e-21)]
    run = {"candidates": [{"equation": eq, "complexity": c, "loss": loss, "dimensions": ok,
                           "saturation": _saturation(eq, X)} for eq, c, loss in front]}
    assert knee(run)["equation"] == SATURATED                      # off by default
    assert knee(run, max_saturation=0.5)["complexity"] == 7

    # older result files have no saturation, and a value that is not finite has none: both are kept
    for c in run["candidates"]:
        c["saturation"] = None
    assert knee(run, max_saturation=0.5)["equation"] == SATURATED
    for c in run["candidates"]:
        del c["saturation"]
    assert knee(run, max_saturation=0.5)["equation"] == SATURATED


def test_stored_runs_change_only_where_a_saturated_formula_was_picked():
    import json
    from pathlib import Path
    from conslaw.selection import knee
    changed = []
    for name in ("runs.json", "runs_with_r.json"):
        for r in json.loads((Path(__file__).resolve().parents[1] / "results" / name).read_text()):
            assert all("saturation" in c for c in r["candidates"])
            units = r["dataset"] == "A"
            if knee(r, units) != knee(r, units, max_saturation=0.5):
                changed.append((name, r["noise"], knee(r, units, max_saturation=0.5)["complexity"]))
    assert changed == [("runs_with_r.json", 0.01, 7)]


def test_knee_edge_cases():
    from conslaw.selection import knee
    ok = {"consistent": True}
    bad = {"consistent": False}

    # Empty front
    assert knee({"candidates": []}) is None

    # One-candidate front
    assert knee({"candidates": [
        {"equation": "L", "complexity": 7, "loss": 1e-6, "dimensions": ok},
    ]}) is None

    # Front with a nan loss (and zero loss): skipped, leaving <2 usable candidates
    assert knee({"candidates": [
        {"equation": "x", "complexity": 1, "loss": 0.5, "dimensions": ok},
        {"equation": "bad_nan", "complexity": 3, "loss": float("nan"), "dimensions": ok},
        {"equation": "bad_zero", "complexity": 5, "loss": 0.0, "dimensions": ok},
    ]}) is None

    # Front with a nan loss skipped while two usable candidates still yield a knee
    assert knee({"candidates": [
        {"equation": "x", "complexity": 1, "loss": 0.6, "dimensions": ok},
        {"equation": "bad_nan", "complexity": 4, "loss": float("nan"), "dimensions": ok},
        {"equation": "L", "complexity": 7, "loss": 1e-6, "dimensions": ok},
    ]})["equation"] == "L"

    # require_consistent=True returns None when no candidate is dimensionally consistent
    inconsistent_run = {"candidates": [
        {"equation": "x", "complexity": 1, "loss": 0.6, "dimensions": bad},
        {"equation": "L", "complexity": 7, "loss": 1e-6, "dimensions": bad},
    ]}
    assert knee(inconsistent_run, require_consistent=True) is None
    assert knee(inconsistent_run, require_consistent=False)["equation"] == "L"


def _constants(equation):
    d = dimension_check(equation, infer_constants=True)
    assert d["consistent"], equation
    return [(c["value"], c["length"], c["time"]) for c in d["constants"]]


def test_fitted_constants_can_carry_units():
    # dataset B fixes L = 8, so GM/L = 4.935 AU/yr turns up as a fitted number (README, "Limitations")
    assert not dimension_check("vx + 4.935*y/r")["consistent"]
    assert _constants("vx + 4.935*y/r") == [(4.935, 1, -1)]
    assert _constants("vx + y/(0.2026*r)") == [(0.2026, -1, 1)]
    assert _constants("square(x*vy - y*vx + 9.59)") == [(9.59, 2, -1)]
    assert _constants("vx*vx + sqrt(2.5)*vy/x") == [(2.5, 4, -2)]
    d = dimension_check("vx + 4.935*y/r", infer_constants=True)
    assert (d["length"], d["time"]) == (1, -1)


@pytest.mark.parametrize("equation", [
    "x + vx",                      # no constant that could absorb the difference
    "3.1*(x + vx)",                # one constant cannot have two units
    "square(x + vx + 2.5)",
    "2*x + vx",                    # an integer is part of the formula, not a fitted constant
    "2.5*x + vx + y",
])
def test_inferred_units_do_not_excuse_inconsistent_formulas(equation):
    assert not dimension_check(equation, infer_constants=True)["consistent"]


def test_inferring_units_changes_nothing_for_consistent_formulas():
    for equation in ("x*vy - y*vx", "0.5*(vx*vx + vy*vy) - 39.48/sqrt(x*x + y*y)", "(x + vx) - vx"):
        assert dimension_check(equation, infer_constants=True) == dimension_check(equation)
