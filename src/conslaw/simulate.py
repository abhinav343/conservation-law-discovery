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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

FOUR_PI2 = 4 * np.pi ** 2


@dataclass
class OrbitSet:
    X: np.ndarray        # columns: x, y, vx, vy, mu
    orbit: np.ndarray    # orbit index of each sample
    t: np.ndarray        # time of each sample (yr)
    period: np.ndarray   # orbital period per orbit (yr)
    names = ("x", "y", "vx", "vy", "mu")


def _rhs(_, s, mu):
    x, y, vx, vy = s
    r3 = (x * x + y * y) ** 1.5
    return [vx, vy, -mu * x / r3, -mu * y / r3]


def simulate(n_orbits: int = 40, samples: int = 60, noise: float = 0.0, seed: int = 0,
             a_range=(0.5, 5.0), e_range=(0.0, 0.8), m_range=(1.0, 1.0), periods: float = 2.0) -> OrbitSet:
    rng = np.random.default_rng(seed)
    Xs, ids, ts, Ps = [], [], [], []
    for k in range(n_orbits):
        a = rng.uniform(*a_range)
        e = rng.uniform(*e_range)
        mu = FOUR_PI2 * rng.uniform(*m_range)
        w = rng.uniform(0, 2 * np.pi)          # orientation
        sense = rng.choice([-1, 1])            # prograde or retrograde
        rp = a * (1 - e)                       # start at pericentre
        vp = np.sqrt(mu * (1 + e) / rp)
        s0 = [rp * np.cos(w), rp * np.sin(w), -sense * vp * np.sin(w), sense * vp * np.cos(w)]
        P = 2 * np.pi * np.sqrt(a ** 3 / mu)
        t = np.sort(rng.uniform(0, periods * P, samples))
        sol = solve_ivp(_rhs, (0, t[-1]), s0, t_eval=t, args=(mu,), method="DOP853", rtol=1e-11, atol=1e-12)
        st = sol.y.T
        if noise > 0:
            rs = np.median(np.hypot(st[:, 0], st[:, 1]))
            vs = np.median(np.hypot(st[:, 2], st[:, 3]))
            st = st + rng.normal(0, 1, st.shape) * noise * np.array([rs, rs, vs, vs])
        Xs.append(np.column_stack([st, np.full(len(t), mu)]))
        ids.append(np.full(len(t), k))
        ts.append(t / P)                       # time in units of the orbit's own period
        Ps.append(P)
    return OrbitSet(np.vstack(Xs), np.concatenate(ids), np.concatenate(ts), np.array(Ps))


def true_invariants(X):
    x, y, vx, vy, mu = X.T
    return {"energy": 0.5 * (vx ** 2 + vy ** 2) - mu / np.hypot(x, y), "angular_momentum": x * vy - y * vx}
