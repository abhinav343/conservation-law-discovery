"""Polynomial-feature baseline.

Look for the linear combination w . phi(x) of polynomial features (degree <= 3 in
x, y, vx, vy) that is most nearly conserved. With
    W = within-orbit scatter matrix of phi,  D = total scatter matrix of phi,
minimising w'Ww / w'Dw is a generalised eigenvalue problem (the same idea as linear
discriminant analysis with orbits as classes). Closed form, no search.

It can represent angular momentum (degree 2) exactly but not energy, which needs 1/r.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.linalg import eigh


NAMES = ["x", "y", "vx", "vy", "mu"]


def poly_features(X, degree=3):
    """Generate monomial features in (x, y, vx, vy) up to a given degree.

    X is an (N, 4) or (N, 5) float array with columns x, y (AU), vx, vy (AU/yr), and optional mu;
    2D states only. degree is the maximum monomial degree (default 3).
    Returns a tuple (features, names) where features is an (N, P) float
    array of polynomial terms and names is a list of P term name strings (e.g. "x*vy")."""
    if X.ndim != 2 or X.shape[1] not in (4, 5):
        raise ValueError("poly_features supports only 2D states with shape (N, 4) or (N, 5)")
    cols, names = [], []
    n = 4  # x, y, vx, vy (mu is the same for every orbit)
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n), d):
            cols.append(np.prod(X[:, combo], axis=1))
            names.append("*".join(NAMES[i] for i in combo))
    return np.column_stack(cols), names


class PolynomialInvariant:
    """Finds the linear combination w . phi(x) of polynomial features (degree <= degree in x, y, vx, vy)
    that is most nearly conserved across orbits via a generalised eigenvalue problem."""

    def __init__(self, degree: int = 3, ridge: float = 1e-9):
        self.degree, self.ridge = degree, ridge

    def fit(self, X, orbit):
        """Fit feature weights w to minimise within-orbit scatter relative to total scatter.

        X is an (N, 5) array of 2D states (x, y, vx, vy, mu). 3D states are not supported.
        Positions are in AU and velocities in AU/yr.
        orbit is an (N,) integer array of orbit IDs. Solves a generalised eigenvalue decomposition and
        returns self with fitted w (shape (P,)), scale, names, and train_ratio."""
        F, self.names = poly_features(X, self.degree)
        self.scale = F.std(axis=0) + 1e-12
        F = F / self.scale
        Fc = F.copy()
        for k in np.unique(orbit):
            m = orbit == k
            Fc[m] -= F[m].mean(axis=0)
        W = Fc.T @ Fc / len(F)
        Fm = F - F.mean(axis=0)
        D = Fm.T @ Fm / len(F)
        p = D.shape[0]
        vals, vecs = eigh(W + self.ridge * np.eye(p), D + self.ridge * np.eye(p))
        self.w = vecs[:, 0] / self.scale
        self.train_ratio = float(vals[0])
        return self

    def __call__(self, X):
        return poly_features(X, self.degree)[0] @ self.w

    def describe(self, top: int = 6):
        """Format the top non-zero terms of the fitted polynomial invariant as a string equation.

        top (default 6) is the maximum number of terms to return. Normalises weights so the largest coefficient
        magnitude is 1.0, omitting terms with weight magnitude <= 1e-3. Returns a formatted string."""
        w = self.w / np.max(np.abs(self.w))
        idx = np.argsort(-np.abs(w))[:top]
        return " + ".join(f"{w[i]:+.3g}*{self.names[i]}" for i in idx if abs(w[i]) > 1e-3)
