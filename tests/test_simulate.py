import numpy as np
import pytest

from conslaw.simulate import simulate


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
