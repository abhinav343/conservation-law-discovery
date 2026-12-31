import numpy as np
import pytest

from conslaw.simulate import fixed_L_orbits, simulate


@pytest.mark.parametrize("name, value", [
    ("n_orbits", 0),
    ("n_orbits", -1),
    ("n_orbits", 1.5),
    ("samples", 0),
    ("samples", -1),
    ("samples", 1.5),
    ("periods", 0),
    ("periods", -0.5),
    ("periods", np.inf),
    ("periods", np.nan),
    ("a_range", (0.0, 1.0)),
    ("a_range", (-1.0, 1.0)),
    ("a_range", (5.0, 0.5)),
    ("a_range", (1.0, np.inf)),
    ("a_range", (np.nan, 1.0)),
    ("m_range", (0.0, 1.0)),
    ("m_range", (-1.0, 1.0)),
    ("m_range", (2.0, 1.0)),
    ("m_range", (1.0, np.inf)),
    ("m_range", (np.nan, 1.0)),
    ("e_range", (-0.5, -0.2)),
    ("e_range", (0.0, 1.0)),
    ("e_range", (1.0, 1.2)),
    ("e_range", (0.6, 0.2)),
    ("e_range", (0.0, np.inf)),
    ("e_range", (np.nan, 0.5)),
])
def test_simulate_reports_invalid_argument_and_value(name, value):
    kwargs = {"n_orbits": 1, "samples": 1, name: value}
    with pytest.raises(ValueError, match=rf"^{name}\b") as exc:
        simulate(**kwargs)
    assert repr(value) in str(exc.value)


def test_simulate_accepts_fixed_circular_orbit_with_one_sample():
    d = simulate(n_orbits=np.int64(1), samples=np.int64(1), a_range=(2.0, 2.0),
                 e_range=(0.0, 0.0), m_range=(1.5, 1.5), periods=0.5)

    assert d.X.shape == (1, 5)
    assert d.orbit.tolist() == [0]
    assert np.linalg.norm(d.X[0, :2]) == pytest.approx(2.0)
    assert d.X[0, -1] == pytest.approx(4 * np.pi**2 * 1.5)
    assert d.period == pytest.approx([np.sqrt(2.0**3 / 1.5)])
    assert 0 <= d.t[0] <= 0.5


@pytest.mark.parametrize("noise, states, times", [
    (0.0, [[1.27879112, 0.87555573, -2.90461356, 4.26719336], [-0.96108901, -1.2231237, 4.06955177, -3.14480216]],
     [0.00895547, 1.97119318]),
    (0.01, [[1.28976261, 0.88900078, -2.89352349, 4.26528605], [-0.37666707, -1.33830238, 5.59309102, -1.11778756]],
     [0.00895547, 1.94752936]),
])
def test_fixed_L_orbits_still_match_their_seeds(noise, states, times):
    # First and last sample of dataset B for seed 1000, from before the function moved here out of run_search.py.
    # The stored results belong to these draws, so a change in their order must not go unnoticed.
    data = fixed_L_orbits(noise, seed=1000)
    assert data.X.shape == (2400, 5)
    np.testing.assert_allclose(data.X[[0, -1], :4], states, rtol=1e-6)
    np.testing.assert_allclose(data.t[[0, -1]], times, rtol=1e-6)


def test_fixed_L_orbits_takes_its_size_from_the_arguments():
    data = fixed_L_orbits(0.0, 0, 3, 5.0, 7)          # noise, seed, n, L0, samples
    assert data.X.shape == (21, 5)
    np.testing.assert_allclose(data.X[:, 0] * data.X[:, 3] - data.X[:, 1] * data.X[:, 2], 5.0, rtol=1e-8)
