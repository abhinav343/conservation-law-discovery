"""Parse, check and identify candidate expressions.

* to_sympy: PySR equation string -> sympy expression + numpy function of X (x, y, vx, vy, mu).
* dimension_check: with x, y in length L, velocities in L/T and mu in L^3/T^2, and every
  numeric constant dimensionless, is the expression dimensionally consistent? (Adding a
  length to a velocity is not.) With infer_constants=True a fitted constant may carry units instead,
  and the units it would need are reported.
* classify: which known invariant (energy or angular momentum), if any, the candidate is a function of.
  Uses a nearest-neighbour fit on one noise-free state from each of 2,000 new orbits, so it accepts any
  function of the invariant (e.g. -2E, L + 75/L). The Runge-Lenz check is in scripts/check_runge_lenz.py.
  A fitted constant within 2% of a simple multiple of 4 pi^2 is treated as GM_sun (units of mu)
  before the dimension check, since with mu fixed the search may write the number instead of the symbol.
"""
from __future__ import annotations

import ast

import numpy as np
import sympy as sp

SYMS = sp.symbols("x y vx vy mu", real=True)
DIMS = {"x": (1, 0), "y": (1, 0), "vx": (1, -1), "vy": (1, -1), "mu": (3, -2)}  # (length, time) exponents


def to_sympy(equation: str) -> dict:
    x, y = SYMS[0], SYMS[1]
    # "r" is an optional derived input (see run_search.py --add-r); expand it so every check sees x and y only
    local = {s.name: s for s in SYMS} | {"square": lambda a: a ** 2, "r": sp.sqrt(x ** 2 + y ** 2)}
    expr = sp.sympify(equation, locals=local)
    f = sp.lambdify(SYMS, expr, "numpy")

    def fn(X):
        with np.errstate(all="ignore"):
            v = f(*[X[:, i] for i in range(5)])
        return np.broadcast_to(np.asarray(v, dtype=float), (len(X),)).copy()

    return {"expr": expr, "fn": fn}


class _Inconsistent(Exception):
    pass


def _dims(e):
    if e.is_Number:
        return (0, 0)
    if e.is_Symbol:
        return DIMS[e.name]
    if e.is_Add:
        ds = {_dims(a) for a in e.args}
        if len(ds) > 1:
            raise _Inconsistent(str(e))
        return ds.pop()
    if e.is_Mul:
        L = T = 0
        for a in e.args:
            dl, dt = _dims(a)
            L, T = L + dl, T + dt
        return (L, T)
    if e.is_Pow:
        base, ex = e.args
        if not ex.is_Number:
            if _dims(ex) != (0, 0) or _dims(base) != (0, 0):
                raise _Inconsistent(str(e))
            return (0, 0)
        dl, dt = _dims(base)
        return (dl * float(ex), dt * float(ex))
    # any other function (exp, log, ...) needs a dimensionless argument
    for a in e.args:
        if _dims(a) != (0, 0):
            raise _Inconsistent(str(e))
    return (0, 0)


def _constants_to_mu(expr):
    """A fitted constant close to a simple multiple of 4 pi^2 is GM_sun in AU^3/yr^2: give it mu's units."""
    mu = SYMS[4]
    reps = {}
    for c in expr.atoms(sp.Float):
        ratio = float(c) / (4 * np.pi ** 2)
        for simple in (1, -1, 2, -2, 0.5, -0.5):
            if abs(ratio - simple) <= 0.02 * abs(simple):
                reps[c] = sp.Float(simple) * mu
    return expr.xreplace(reps)


def _infer_constant_dims(equation: str) -> dict:
    """Find units for the fitted constants that make the formula consistent, if there are any.

    Each decimal number gets unknown length and time exponents. Terms of a sum must agree and functions
    need a plain number, which gives linear equations in those unknowns. This reads the formula as written
    instead of the expanded one: in 3.1*(x + vx) a single constant would need two units, and multiplying
    it out would hide that. Integers are part of the formula, not fitted, and stay dimensionless.
    """
    constants, equations = [], []  # equations: (length, time) pairs that must both be zero

    def number(node):
        """Value of an exponent written with numbers only, else None."""
        if any(isinstance(n, (ast.Name, ast.Call)) for n in ast.walk(node)):
            return None
        return sp.nsimplify(ast.unparse(node), rational=True)

    def plus(a, b, factor=1):
        return (a[0] + factor * b[0], a[1] + factor * b[1])

    def times(a, factor):
        return (a[0] * factor, a[1] * factor)

    def dims(node):
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, float):
                return (sp.Integer(0), sp.Integer(0))
            i = len(constants)
            constants.append((node.value, *sp.symbols(f"L{i} T{i}")))
            return constants[-1][1:]
        if isinstance(node, ast.Name):
            return tuple(map(sp.Integer, (1, 0) if node.id == "r" else DIMS[node.id]))
        if isinstance(node, ast.UnaryOp):
            return dims(node.operand)
        if isinstance(node, ast.BinOp):
            a = dims(node.left)
            if isinstance(node.op, ast.Pow) and (power := number(node.right)) is not None:
                return times(a, power)
            b = dims(node.right)
            if isinstance(node.op, (ast.Mult, ast.Div)):
                return plus(a, b, 1 if isinstance(node.op, ast.Mult) else -1)
            if isinstance(node.op, ast.Pow):
                equations.extend([a, b])
                return (sp.Integer(0), sp.Integer(0))
            equations.append(plus(a, b, -1))
            # a sum has the units of either side
            return a
        name = node.func.id
        if name in ("square", "sqrt"):
            return times(dims(node.args[0]), 2 if name == "square" else sp.Rational(1, 2))
        equations.extend(dims(a) for a in node.args)
        return (sp.Integer(0), sp.Integer(0))

    total = dims(ast.parse(equation.strip().replace("^", "**"), mode="eval").body)
    unknowns = [u for c in constants for u in c[1:]]
    solutions = sp.linsolve([e for pair in equations for e in pair], unknowns) if unknowns else sp.EmptySet
    if solutions is sp.EmptySet:
        return {"consistent": False}
    # Constants that the formula leaves open, such as an overall factor, are reported as dimensionless.
    free = dict.fromkeys(unknowns, 0)
    units = {u: v.subs(free) for u, v in zip(unknowns, next(iter(solutions)))}
    return {"consistent": True, "length": float(total[0].subs(units)), "time": float(total[1].subs(units)),
            "constants": [{"value": c, "length": float(units[l]), "time": float(units[t])}
                          for c, l, t in constants]}


def dimension_check(equation: str, infer_constants: bool = False) -> dict:
    """Is the formula dimensionally consistent, and what are its units?

    By default a fitted constant is dimensionless unless it matches GM. With infer_constants=True a formula
    that fails that test passes if its constants can carry units that make it consistent, and "constants"
    lists those units in order of appearance. That is a weaker test: almost any sum with a constant in each
    term can pass, so use it to read a formula, not to filter a search.
    """
    # multiply out products so cancelling terms disappear, but never expand powers of sums:
    # a candidate like square(square(square(square(a + b + c)))) would become tens of thousands of terms
    expr = sp.expand(to_sympy(equation)["expr"], multinomial=False)
    expr = sp.expand(_constants_to_mu(expr), multinomial=False)
    try:
        d = _dims(expr)
        return {"consistent": True, "length": d[0], "time": d[1]}
    except _Inconsistent as ex:
        failed = {"consistent": False, "where": str(ex)[:80]}
    inferred = _infer_constant_dims(equation) if infer_constants else failed
    return inferred if inferred["consistent"] else failed


def _reference_states(seed=4242):
    """One noise-free state from each of 2,000 orbits. One per orbit matters: with several samples of the
    same orbit, a conserved candidate's nearest neighbours are its own orbit-mates, which share its value,
    and the leave-one-out fit below would score any conserved quantity as a function of anything."""
    from .simulate import simulate
    d = simulate(n_orbits=2000, samples=1, noise=0.0, seed=seed)
    return d.X


def reference_quantities(X):
    x, y, vx, vy, mu = X.T
    E = 0.5 * (vx ** 2 + vy ** 2) - mu / np.hypot(x, y)
    L = x * vy - y * vx
    return {"energy": E, "angular_momentum": L, "eccentricity_squared": 1 + 2 * E * L ** 2 / mu ** 2,
            "L_squared_times_energy": E * L ** 2}


_REF = None


def _knn_r2(v, Q, k=5):
    """How well does a k-nearest-neighbour average over the reference quantities Q predict v?"""
    from scipy.spatial import cKDTree
    Qs = (Q - Q.mean(axis=0)) / Q.std(axis=0)
    _, idx = cKDTree(Qs).query(Qs, k=k + 1)
    pred = v[idx[:, 1:]].mean(axis=1)  # leave the point itself out
    return 1 - np.mean((v - pred) ** 2) / np.var(v)


def classify(equation: str, threshold: float = 0.995) -> str:
    """Is the candidate a function of L, of E, or of both? (nearest-neighbour R^2 on noise-free orbits)

    Any function of a conserved quantity is itself conserved (L + 75/L, E^2 ...), so we ask whether the
    candidate's value is determined by L alone, E alone, or the pair, not whether it equals them.
    """
    global _REF
    if _REF is None:
        _REF = _reference_states()
    v = to_sympy(equation)["fn"](_REF)
    if not np.all(np.isfinite(v)) or np.std(v) == 0:
        return "invalid"
    q = reference_quantities(_REF)
    E, L = q["energy"], q["angular_momentum"]
    r2 = {"angular_momentum": _knn_r2(v, L[:, None]), "energy": _knn_r2(v, E[:, None])}
    best = max(r2, key=r2.get)
    if r2[best] >= threshold:
        return best
    if _knn_r2(v, np.column_stack([E, L])) >= 0.98:  # 2-D neighbours are sparser
        return "function of energy and angular momentum"
    return f"none (best: {best}, R2 {r2[best]:.3f})"
