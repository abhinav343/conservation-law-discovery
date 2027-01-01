import sys
from pathlib import Path

import numpy as np
import pytest

from conslaw.invariance import _drift_from_statistics, _orbit_statistics, drift_interval, drift_ratio
from conslaw.simulate import simulate, true_invariants

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_drift_interval import kepler_orbits, reference_drift  # noqa: E402


@pytest.fixture(scope="module")
def noisy():
    return simulate(n_orbits=20, samples=30, noise=0.01, seed=5)


def quantity(name):
    return lambda X: true_invariants(X)[name]


@pytest.mark.parametrize("f", [quantity("energy"), quantity("angular_momentum"), lambda X: X[:, 0],
                               lambda X: 1e6 + quantity("energy")(X)])
def test_statistics_per_orbit_give_the_same_drift(noisy, f):
    # A set in which orbits occur 0, 1, 2 or 3 times, against drift_ratio on the samples written out.
    times = np.arange(20) % 4
    rows, ids, new = [], [], 0
    for k, m in enumerate(times):
        for _ in range(m):
            rows.append(noisy.X[noisy.orbit == k])
            ids.append(np.full(len(rows[-1]), new))
            new += 1
    expected = drift_ratio(f, np.vstack(rows), np.concatenate(ids))
    got = _drift_from_statistics(times[None], *_orbit_statistics(f(noisy.X), noisy.orbit))
    np.testing.assert_allclose(got, [expected], rtol=1e-8)


def test_orbits_of_different_length(noisy):
    keep = np.random.default_rng(0).random(len(noisy.X)) < 0.6
    X, orbit = noisy.X[keep], noisy.orbit[keep]
    f = quantity("energy")
    got = _drift_from_statistics(np.ones((1, 20)), *_orbit_statistics(f(X), orbit))
    np.testing.assert_allclose(got, [drift_ratio(f, X, orbit)], rtol=1e-10)


def test_interval_holds_the_estimate_and_depends_only_on_the_seed(noisy):
    f = quantity("angular_momentum")
    low, high = drift_interval(f, noisy.X, noisy.orbit, seed=1)
    assert 0 < low < drift_ratio(f, noisy.X, noisy.orbit) < high < 1
    assert drift_interval(f, noisy.X, noisy.orbit, seed=1) == (low, high)
    assert drift_interval(f, noisy.X, noisy.orbit, seed=2) != (low, high)


def test_order_of_the_rows_does_not_matter(noisy):
    f = quantity("energy")
    p = np.random.default_rng(0).permutation(len(noisy.X))
    np.testing.assert_allclose(drift_interval(f, noisy.X[p], noisy.orbit[p]),
                               drift_interval(f, noisy.X, noisy.orbit), rtol=1e-10)


def test_higher_level_is_wider_and_more_orbits_are_narrower():
    f = quantity("angular_momentum")

    def width(n_orbits, level=0.95):
        X, orbit = kepler_orbits(n_orbits, np.random.default_rng(0))
        low, high = drift_interval(f, X, orbit, level=level)
        return high - low

    assert width(40, 0.5) < width(40, 0.95)
    assert width(1000) < 0.5 * width(40)


def test_infinite_where_the_drift_is(noisy):
    for f in (lambda X: np.ones(len(X)), lambda X: np.full(len(X), np.nan)):
        assert drift_interval(f, noisy.X, noisy.orbit) == (np.inf, np.inf)


def test_draws_without_spread_give_inf_and_no_nan():
    # Two orbits, each constant: half of the draws hold one orbit twice, and a constant has no drift.
    X, orbit = np.array([[0.0], [0.0], [1.0], [1.0]]), np.array([0, 0, 1, 1])
    assert drift_interval(lambda X: X[:, 0], X, orbit) == (0.0, np.inf)


@pytest.mark.parametrize("kwargs", [{"level": 0}, {"level": 1}, {"level": 95}, {"draws": 0}])
def test_rejects_bad_arguments(noisy, kwargs):
    with pytest.raises(ValueError):
        drift_interval(quantity("energy"), noisy.X, noisy.orbit, **kwargs)


def test_kepler_orbits_are_orbits_and_match_the_simulator():
    X, orbit = kepler_orbits(50, np.random.default_rng(0), noise=0)
    inv = true_invariants(X)
    for name in ("energy", "angular_momentum", "runge_lenz_x", "runge_lenz_y"):
        v = inv[name].reshape(50, -1)
        assert np.ptp(v, axis=1).max() < 1e-9 * np.abs(v).max(), name
    # Same spread of the noisy drift as simulate(), which integrates the orbits instead.
    d = simulate(n_orbits=300, noise=0.01, seed=0)
    truth = reference_drift(5000, np.random.default_rng(1), 0.01)
    assert drift_ratio(quantity("angular_momentum"), d.X, d.orbit) == pytest.approx(truth["angular_momentum"], rel=0.15)
