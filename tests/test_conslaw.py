import numpy as np
import pytest

from conslaw.baselines import PolynomialInvariant
from conslaw.invariance import drift_ratio, julia_loss
from conslaw.simulate import simulate, true_invariants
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
