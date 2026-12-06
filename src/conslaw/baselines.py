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
    cols, names = [], []
    n = 4  # x, y, vx, vy (mu is the same for every orbit)
    for d in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(n), d):
            cols.append(np.prod(X[:, combo], axis=1))
            names.append("*".join(NAMES[i] for i in combo))
    return np.column_stack(cols), names


class PolynomialInvariant:
    def __init__(self, degree: int = 3, ridge: float = 1e-9):
        self.degree, self.ridge = degree, ridge

    def fit(self, X, orbit):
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
        w = self.w / np.max(np.abs(self.w))
        idx = np.argsort(-np.abs(w))[:top]
        return " + ".join(f"{w[i]:+.3g}*{self.names[i]}" for i in idx if abs(w[i]) > 1e-3)
