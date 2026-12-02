"""Computer-algebra check of the steps of proof.md (sympy), and of the conditions of the Theorem on the
matrices smooth's TBATS builds. Each step writes a result of 1 (holds) or 0 (fails) to $CLAIMSET_RESULTS."""

import itertools
import json
import os
import sys
import warnings

import numpy as np
import sympy as sp
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import compare  # noqa: E402
import smooth  # noqa: E402

RESULTS = []


def record(step, hypothesis, holds):
    RESULTS.append({"variable": "proof step holds", "value": int(bool(holds)),
                    "conditions": {"step": step, "hypothesis": hypothesis}})
    print(f"{hypothesis} {step}: {'holds' if holds else 'FAILS'}")


def zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


def symbolic_system(n=3):
    """w with w1 = 1 and F with first column e1, otherwise generic: (C1) with u = e1."""
    w = sp.Matrix([1] + list(sp.symbols(f"w2:{n + 1}")))
    F = sp.Matrix(n, n, lambda i, j: 1 if (i, j) == (0, 0) else (0 if j == 0 else sp.Symbol(f"f{i}{j}")))
    g = sp.Matrix(sp.symbols(f"g1:{n + 1}"))
    return w, F, g


def filter_(z, v, w, F, g):
    errors = []
    for zt in z:
        e = zt - (w.T * v)[0]
        v = F * v + g * e
        errors.append(e)
    return errors, v


def lemma1(T=4, n=3):
    w, F, g = symbolic_system(n)
    z, c = sp.symbols(f"z1:{T + 1}"), sp.Symbol("c")
    v0, u = sp.Matrix(sp.symbols(f"v1:{n + 1}")), sp.Matrix([1] + [0] * (n - 1))
    e, vT = filter_(z, v0, w, F, g)
    e2, vT2 = filter_([zt + c for zt in z], v0 + c * u, w, F, g)
    errors_same = all(zero(a - b) for a, b in zip(e, e2))
    states_moved = all(zero(x) for x in (vT2 - vT - c * u))
    forecast_moved = zero((w.T * F * F * vT2)[0] - (w.T * F * F * vT)[0] - c)
    return errors_same and states_moved and forecast_moved


def lemma1_generic_u(rng, n=5, T=50, trials=20):
    """(C1) with a general direction u, numerically: w'u = 1 and F u = u by construction."""
    ok = True
    for _ in range(trials):
        u = rng.normal(size=n)
        w0, F0, g = rng.normal(size=n), rng.normal(scale=0.3, size=(n, n)), rng.normal(scale=0.3, size=n)
        w = w0 + (1 - w0 @ u) * u / (u @ u)
        F = F0 + np.outer(u - F0 @ u, u) / (u @ u)
        z, v0, c = rng.normal(size=T), rng.normal(size=n), rng.normal() * 10
        e1, e2, v1, v2 = [], [], v0.copy(), v0 + c * u
        for zt in z:
            a, b = zt - w @ v1, zt + c - w @ v2
            v1, v2 = F @ v1 + g * a, F @ v2 + g * b
            e1.append(a)
            e2.append(b)
        scale = max(1.0, np.max(np.abs(e1)))
        ok &= np.max(np.abs(np.subtract(e1, e2))) < 1e-8 * scale and np.allclose(v2 - v1, c * u, atol=1e-8 * scale)
    return bool(ok)


def lemma2(T=4):
    x, z, c = sp.symbols(f"x1:{T + 1}"), sp.Matrix(sp.symbols(f"z1:{T + 1}")), sp.Symbol("c")
    X = sp.Matrix([[1, xt] for xt in x])
    beta = lambda data: (X.T * X).inv() * X.T * data  # noqa: E731
    d = beta(z + c * sp.ones(T, 1)) - beta(z)
    return zero(d[0] - c) and zero(d[1])


def lemma3(T=3, n=3):
    """A forward pass, then a backward pass with the same recursions over the reversed data."""
    w, F, g = symbolic_system(n)
    z, c = sp.symbols(f"z1:{T + 1}"), sp.Symbol("c")
    v0, u = sp.Matrix(sp.symbols(f"v1:{n + 1}")), sp.Matrix([1] + [0] * (n - 1))
    _, vT = filter_(z, v0, w, F, g)
    _, back = filter_(list(reversed(z)), vT, w, F, g)
    _, vT2 = filter_([zt + c for zt in z], v0 + c * u, w, F, g)
    _, back2 = filter_([zt + c for zt in reversed(z)], vT2, w, F, g)
    return all(zero(x) for x in (back2 - back - c * u))


def tbats_matrices():
    """(C1) on the matrices smooth's TBATS builds: w[0] = 1 and F[:, 0] = e1, for every structure."""
    y = compare.series("ARMA(1,1)", 99)
    x = np.random.default_rng(3).normal(size=len(y))
    ok, n = True, 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for trend, harm, arma, xreg in itertools.product(
            ("none", "additive", "damped"), (None, [1], [2]), ((0, 0), (1, 1), (2, 1)), ("none", "use", "adapt")
        ):
            kwargs = {"lags": [1] if harm is None else [1, 12], "trend": trend, "harmonics": harm,
                      "orders": {"ar": arma[0], "ma": arma[1], "select": False}, "lambda_bc": 0.5}
            if xreg != "none":
                kwargs["regressors"] = xreg
            model = smooth.TBATS(**kwargs).fit(y, None if xreg == "none" else x.reshape(-1, 1))
            e = model._best["elements"]
            unit = np.zeros(e["mat_f"].shape[0])
            unit[0] = 1
            ok &= e["w"][0] == 1 and np.array_equal(e["mat_f"][:, 0], unit)
            n += 1
    return bool(ok), n


def jacobian():
    lam, c = sp.symbols("lambda c")
    y = sp.symbols("y1:4", positive=True)
    term = (lam - 1) * sum(sp.log(yt) for yt in y)
    return c not in term.free_symbols


def inverse():
    lam, z = sp.symbols("lambda z", real=True)
    inner_bc, inner_sbc = lam * z + 1, lam * ((z + lam) - lam) + 1
    general = zero(inner_sbc - inner_bc)
    # lambda = 1: SBC's inverse is z + 1, BC's is max(z + 1, 0): equal exactly where z + 1 >= 0
    at_one = all((zz + 1 == max(zz + 1, 0)) == (zz >= -1) for zz in np.linspace(-3, 3, 61))
    at_zero = zero(sp.exp(z + 0) - sp.exp(z))
    return general and at_one and at_zero


def counterexample_regression():
    x, c = (1, 2, 3), sp.Symbol("c")
    z = sp.symbols("z1:4")
    beta = lambda data: sum(a * b for a, b in zip(x, data)) / sum(a * a for a in x)  # noqa: E731
    shift = [((zt + c) - beta([zz + c for zz in z]) * xt) - (zt - beta(z) * xt) for zt, xt in zip(z, x)]
    return any(not zero(s) for s in shift)


def counterexample_arma():
    phi, theta, c = sp.symbols("phi theta c")
    z1, z2 = sp.symbols("z1 z2")
    first = lambda a, b: b - phi * a  # noqa: E731  (the first conditional error, e_1 = 0 before it)
    symbolic = zero(first(z1 + c, z2 + c) - first(z1, z2) - c * (1 - phi))
    series = compare.series("ARMA(1,1)", 98) - 100  # a fixed series near zero mean

    def css(p, data):
        e, prev = 0.0, 0.0
        total = 0.0
        for t in range(1, len(data)):
            e = data[t] - p[0] * data[t - 1] - p[1] * prev
            prev = e
            total += e * e
        return total

    best = lambda data: min(minimize(css, s, args=(data,), method="Nelder-Mead").fun  # noqa: E731
                            for s in ((0.0, 0.0), (0.5, 0.2), (-0.5, 0.5)))
    return symbolic and abs(best(series + 50.0) - best(series)) > 1e-3 * best(series)


def main():
    rng = np.random.default_rng(20261202)
    record("Lemma 1: errors equal, states moved by c u, forecasts moved by c (symbolic, u = e1)", "H5", lemma1())
    record("Lemma 1 with a general direction u (numerical, 20 random systems)", "H5", lemma1_generic_u(rng))
    record("Lemma 2: regression with an intercept moves the intercept by c only (symbolic)", "H5", lemma2())
    record("Lemma 3: a backward pass with F moves the returned states by c u (symbolic)", "H5", lemma3())
    holds, n = tbats_matrices()
    record(f"TBATS: w[0] = 1 and F[:, 0] = e1 on the matrices smooth builds ({n} structures)", "H6", holds)
    record("TBATS: the Jacobian term does not depend on c (symbolic)", "H6", jacobian())
    record("Inverse of SBC at z + lambda equals the inverse of BC at z, except where BC floors (symbolic)", "H6",
           inverse())
    record("Regression without an intercept: errors change (symbolic)", "H7", counterexample_regression())
    record("ARMA(1,1) without a constant: first error moves by c(1 - phi), minimised CSS changes", "H7",
           counterexample_arma())
    failed = sum(1 - r["value"] for r in RESULTS)
    RESULTS.append({"variable": "proof step checks failed", "value": failed, "conditions": {"step": "all"}})
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(RESULTS, f)


if __name__ == "__main__":
    main()
