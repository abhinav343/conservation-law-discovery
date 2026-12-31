"""Two-body (Kepler) orbits with known units and controlled noise.

Relative motion of two bodies reduces to one body in a 1/r potential:
    d2r/dt2 = -mu r / |r|^3,   mu = G (M1 + M2)
Units: AU and years, with a total mass of 1 solar mass, so mu = GM_sun = 4 pi^2 AU^3/yr^2
for every orbit (a planet around a Sun-like star). Keeping mu fixed means "constant along each
orbit but different between orbits" can only be met by a real conserved quantity; with a
per-orbit mass, any function of the mass would also pass. The search must therefore find the
constant 4 pi^2 itself. Each orbit has its own eccentricity, semi-major axis, orientation and
sense, and is sampled at irregular times. Noise is Gaussian, as a fraction of each orbit's
typical |r| (for positions) and |v| (for velocities).

Conserved quantities:
    specific energy   E = |v|^2 / 2 - mu / |r|
    angular momentum  L = x vy - y vx
    Runge-Lenz vector A = (vy L - mu x/r, -vx L - mu y/r), pointing at pericentre
(A's length is fixed by E and L, so it adds one new quantity per orbit: its direction.)

Orbits lie in the x-y plane by default. With dim=3 every orbit gets its own randomly tilted plane, and L is a
vector whose three components are each conserved. Only this module knows 3D so far: the search, the unit
check and the classifier read 2D states.

With precession=k > 0 the potential gets a small extra term, V(r) = -mu/r - k mu/r^3 with k in AU^2, so the
ellipse turns by about 6 pi k / p^2 per orbit, p = a (1 - e^2). E with the extra term and L stay conserved, the
Runge-Lenz vector doesn't: a test of whether the score notices. General relativity has the same term with
k = L^2/c^2. Here k is one number for all orbits, because with a k per orbit the energy would not be one formula of
the columns of X.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.integrate import solve_ivp

FOUR_PI2 = 4 * np.pi ** 2


@dataclass
class OrbitSet:
    """Container for simulated two-body orbit data.

    X is an (N, 5) array of 2D states (x, y, vx, vy, mu) or (N, 7) array of 3D states (x, y, z, vx, vy, vz, mu),
    with positions in AU, velocities in AU/yr, and mu = GM = 4pi^2 AU^3/yr^2 for 1 solar mass.
    orbit is an (N,) integer array of orbit IDs.
    t is an (N,) float array of sample times in units of each orbit's period.
    period is an (n_orbits,) float array of orbital periods in years."""
    X: np.ndarray        # columns: x, y, vx, vy, mu, or x, y, z, vx, vy, vz, mu with dim=3
    orbit: np.ndarray    # orbit index of each sample
    t: np.ndarray        # time of each sample in units of the orbit's period
    period: np.ndarray   # orbital period per orbit (yr)

    @property
    def names(self) -> tuple[str, ...]:
        """Column names of X."""
        return ("x", "y", "vx", "vy", "mu") if self.X.shape[1] == 5 else ("x", "y", "z", "vx", "vy", "vz", "mu")


def _rhs(_, s, mu, k=0.0):
    x, y, vx, vy = s
    r2 = x * x + y * y
    r3 = r2 ** 1.5
    f = 1 + 3 * k / r2                         # exactly 1 without the extra term, so the output keeps every digit
    return [vx, vy, -mu * x / r3 * f, -mu * y / r3 * f]


def _rhs_3d(_, s, mu, k=0.0):
    x, y, z, vx, vy, vz = s
    r2 = x * x + y * y + z * z
    r3 = r2 ** 1.5
    f = 1 + 3 * k / r2
    return [vx, vy, vz, -mu * x / r3 * f, -mu * y / r3 * f, -mu * z / r3 * f]


def _falls_in(a, e, k) -> bool:
    """Does an orbit that starts at the pericentre of the ellipse (a, e) reach r = 0 with the extra term k?

    In u = p/r the start is u0 = 1 + e. Energy and angular momentum allow the orbit to be where
    (u - u0) g(u) <= 0, with g(u) = (u + u0)/2 - 1 - q (u^2 + u u0 + u0^2) and q = k/p^2."""
    q, u0 = k / (a * (1 - e ** 2)) ** 2, 1 + e
    if q == 0 or e > 3 * q * u0 ** 2:          # g(u0) > 0: it moves outwards first and always turns back at u0
        return False
    # otherwise it moves inwards, and turns only if g has a root beyond u0
    b = 0.5 - q * u0
    return b ** 2 <= 4 * q * (q * u0 ** 2 - u0 / 2 + 1) or b / (2 * q) <= u0


def _random_plane(rng) -> np.ndarray:
    """Two perpendicular unit vectors (as columns) spanning a random plane. A uniform cos(inclination) makes
    every direction of the plane's normal equally likely; a uniform inclination would crowd them at the poles."""
    ci = rng.uniform(-1, 1)
    si = np.sqrt(1 - ci ** 2)
    node = rng.uniform(0, 2 * np.pi)
    return np.array([[np.cos(node), -ci * np.sin(node)], [np.sin(node), ci * np.cos(node)], [0.0, si]])


def validate_noise(noise: float) -> None:
    if not np.isfinite(noise) or noise < 0:
        raise ValueError(f"noise must be finite and non-negative, got {noise!r}")


def simulate(n_orbits: int = 40, samples: int = 60, noise: float = 0.0, seed: int = 0,
             a_range=(0.5, 5.0), e_range=(0.0, 0.8), m_range=(1.0, 1.0), periods: float = 2.0,
             dim: int = 2, precession: float = 0.0) -> OrbitSet:
    """Random orbits, observed at random times.

    n_orbits: number of orbits to simulate (default 40).
    samples: number of sample points per orbit (default 60).
    noise: Gaussian noise scale as a fraction of median position |r| (AU) and velocity |v| (AU/yr) (default 0.0).
    seed: random seed for reproducibility (default 0).
    a_range: (min, max) semi-major axis in AU (default (0.5, 5.0)).
    e_range: (min, max) orbital eccentricity (default (0.0, 0.8)).
    m_range: (min, max) central mass in solar masses (default (1.0, 1.0)), scaling mu = GM = 4pi^2 * m (AU^3/yr^2).
    periods: observation duration for each orbit in units of its orbital period (default 2.0).
    dim: 2 for planar motion, 3 to tilt each orbit's plane at random in 3D (default 2).
    precession: strength k (AU^2) of the extra 1/r^3 term that makes the ellipses turn, see the top of this file
        (default 0.0). It draws no random numbers, and a, e and the period describe the orbit without it.

    Returns an OrbitSet containing N = n_orbits * samples total samples. X has shape (N, 5) for dim=2
    (x, y, vx, vy, mu) or (N, 7) for dim=3 (x, y, z, vx, vy, vz, mu). Positions are in AU, velocities in AU/yr."""
    for name, count in (("n_orbits", n_orbits), ("samples", samples)):
        try:
            valid_count = index(count) >= 1
        except TypeError:
            valid_count = False
        if not valid_count:
            raise ValueError(f"{name} must be an integer >= 1, got {count!r}")
    if not 0 < periods < np.inf:
        raise ValueError(f"periods must be finite and positive, got {periods!r}")
    for name, bounds in (("a_range", a_range), ("m_range", m_range)):
        low, high = bounds
        if not 0 < low <= high < np.inf:
            raise ValueError(f"{name} must have finite bounds with 0 < min <= max, got {bounds!r}")
    low, high = e_range
    if not 0 <= low <= high < 1:
        raise ValueError(f"e_range must satisfy 0 <= min <= max < 1, got {e_range!r}")
    validate_noise(noise)
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, not {dim!r}")
    if not 0 <= precession < np.inf:
        raise ValueError(f"precession must be zero or a positive number, not {precession!r}")
    rng = np.random.default_rng(seed)
    Xs, ids, ts, Ps = [], [], [], []
    for k in range(n_orbits):
        a = rng.uniform(*a_range)
        e = rng.uniform(*e_range)
        mu = FOUR_PI2 * rng.uniform(*m_range)
        if _falls_in(a, e, precession):
            raise ValueError(f"precession={precession!r} is too large: an orbit with a={a:.3g} and e={e:.3g} "
                             "would fall into the centre")
        w = rng.uniform(0, 2 * np.pi)          # orientation
        sense = rng.choice([-1, 1])            # prograde or retrograde
        rp = a * (1 - e)                       # start at pericentre
        vp = np.sqrt(mu * (1 + e) / rp)
        s0 = [rp * np.cos(w), rp * np.sin(w), -sense * vp * np.sin(w), sense * vp * np.cos(w)]
        if dim == 3:
            plane = _random_plane(rng)
            s0 = np.concatenate([plane @ s0[:2], plane @ s0[2:]])
        P = 2 * np.pi * np.sqrt(a ** 3 / mu)
        t = np.sort(rng.uniform(0, periods * P, samples))
        rhs = _rhs if dim == 2 else _rhs_3d
        sol = solve_ivp(rhs, (0, t[-1]), s0, t_eval=t, args=(mu, precession), method="DOP853",
                        rtol=1e-11, atol=1e-12)
        st = sol.y.T
        if noise > 0:
            rs = np.median(_length(st[:, :dim]))
            vs = np.median(_length(st[:, dim:]))
            st = st + rng.normal(0, 1, st.shape) * noise * np.repeat([rs, vs], dim)
        Xs.append(np.column_stack([st, np.full(len(t), mu)]))
        ids.append(np.full(len(t), k))
        ts.append(t / P)                       # time in units of the orbit's own period
        Ps.append(P)
    return OrbitSet(np.vstack(Xs), np.concatenate(ids), np.concatenate(ts), np.array(Ps))


def _length(v):
    return np.hypot(v[:, 0], v[:, 1]) if v.shape[1] == 2 else np.linalg.norm(v, axis=1)


def true_invariants(X, precession: float = 0.0):
    """Energy, angular momentum and the Runge-Lenz vector of each state in X.

    In 2D, L is the signed component normal to the plane and A lies in the plane.
    In 3D we return all three components of L and A = v x L - mu r/|r|.
    Pass the precession that the orbits were simulated with: the energy needs the matching extra term. The
    Runge-Lenz vector is returned without a correction, because it isn't conserved on such orbits.
    """
    if X.shape[1] == 7:
        r, v, mu = X[:, :3], X[:, 3:6], X[:, 6]
        L = np.cross(r, v)
        d = _length(r)
        mu_over_r = mu / d
        A = np.cross(v, L) - mu_over_r[:, None] * r
        return {"energy": 0.5 * np.sum(v ** 2, axis=1) - mu_over_r - precession * mu / d ** 3,
                "angular_momentum_x": L[:, 0], "angular_momentum_y": L[:, 1], "angular_momentum_z": L[:, 2],
                "runge_lenz_x": A[:, 0], "runge_lenz_y": A[:, 1], "runge_lenz_z": A[:, 2]}
    x, y, vx, vy, mu = X.T
    r = np.hypot(x, y)
    L = x * vy - y * vx
    return {"energy": 0.5 * (vx ** 2 + vy ** 2) - mu / r - precession * mu / r ** 3, "angular_momentum": L,
            "runge_lenz_x": vy * L - mu * x / r, "runge_lenz_y": -vx * L - mu * y / r}
