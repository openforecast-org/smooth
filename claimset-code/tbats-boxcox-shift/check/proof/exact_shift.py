"""Exact (rational arithmetic) checks of the shift lemmas and of the counterexamples.

Part 1: the lagged filter of ADAM (cells with lags), forward and backward passes with the
trend flip and zero-error turns, in Fractions: with w[0] = 1 and the first column of F
equal to e_1 the errors are identical and every state of the level row moves by c, for
any number of passes; with w[0] != 1 or F[1, 0] != 0 the errors change (controls).
Part 2 (sympy): regression without an intercept; ARMA(1,1) in the single-source-of-error
form with free initial state; the conditional sum of squares of ARMA(1,1)."""

import json
import os
import random
from fractions import Fraction as Fr

import numpy as np
import sympy as sp
from scipy.optimize import minimize

results = []


def add(variable, value, **conditions):
    results.append({"variable": variable, "value": float(value), "conditions": conditions})


# Part 1 ------------------------------------------------------------------------------
LAGS = [1, 1, 1, 1, 2, 3]  # level, trend, harmonic pair (lag 1, lag 2), an ARMA-like row of lag 3


def random_model(rng, break_w=False, break_f=False):
    n = len(LAGS)
    F = [[Fr(rng.randint(-5, 5), 7) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        F[i][0] = Fr(0)
    F[0][0] = Fr(1)
    if break_f:
        F[1][0] = Fr(1, 3)
    w = [Fr(rng.randint(-5, 5), 3) for _ in range(n)]
    w[0] = Fr(2) if break_w else Fr(1)
    g = [Fr(rng.randint(-5, 5), 11) for _ in range(n)]
    return F, w, g


def cells_of(profile, t):
    return [profile[j][(t - 1) % LAGS[j]] for j in range(len(LAGS))]


def step(profile, t, F, w, g, z, flip=False):
    """One step at time t: the error and the update of the cells of the profile."""
    v = cells_of(profile, t)
    e = z - sum(wj * vj for wj, vj in zip(w, v))
    new = [sum(F[i][j] * v[j] for j in range(len(v))) + g[i] * e for i in range(len(v))]
    for i in range(len(v)):
        profile[i][(t - 1) % LAGS[i]] = new[i]
    return e


def zero_turn(profile, t0, steps, direction, F):
    """The cells moved by zero-error steps with F (the turn of the backcast)."""
    for k in range(steps):
        t = t0 + direction * k
        v = cells_of(profile, t)
        new = [sum(F[i][j] * v[j] for j in range(len(v))) for i in range(len(v))]
        for i in range(len(v)):
            profile[i][(t - 1) % LAGS[i]] = new[i]


def backcast(profile, z, F, w, g, passes=3):
    """Forward and backward passes; returns the errors of the last forward pass and the
    profile it starts from."""
    n_obs = len(z)
    for p in range(passes):
        start = [row[:] for row in profile]
        errors = [step(profile, t, F, w, g, z[t - 1]) for t in range(1, n_obs + 1)]
        if p == passes - 1:
            return errors, start, profile
        zero_turn(profile, n_obs + 1, max(LAGS), 1, F)
        profile[1][0] = -profile[1][0]  # the trend flip
        for t in range(n_obs, 0, -1):
            step(profile, t, F, w, g, z[t - 1])
        zero_turn(profile, 0, max(LAGS), -1, F)
        profile[1][0] = -profile[1][0]
    return None


def experiment(seed, c, break_w=False, break_f=False):
    rng = random.Random(seed)
    F, w, g = random_model(rng, break_w, break_f)
    z = [Fr(rng.randint(-50, 50), 5) for _ in range(30)]
    init = [[Fr(rng.randint(-9, 9), 4) for _ in range(l)] for l in LAGS]
    out = []
    for shift in (Fr(0), c):
        prof = [row[:] for row in init]
        prof[0][0] += shift
        # forward only (Lemma 1)
        p1 = [row[:] for row in prof]
        e1 = [step(p1, t, F, w, g, zt + shift) for t, zt in enumerate(z, 1)]
        # backcasting (Lemma 3)
        e2, start, end = backcast([row[:] for row in prof], [zt + shift for zt in z], F, w, g)
        out.append((e1, p1, e2, start, end))
    (e1a, p1a, e2a, sa, ea), (e1b, p1b, e2b, sb, eb) = out
    forward_same = e1a == e1b
    forward_states = all(
        p1b[i][k] - p1a[i][k] == (c if i == 0 and k == 0 else 0)
        for i in range(len(LAGS))
        for k in range(LAGS[i])
    )
    back_same = e2a == e2b
    back_states = all(
        eb[i][k] - ea[i][k] == (c if i == 0 else 0)
        for i in range(len(LAGS))
        for k in range(LAGS[i])
    )
    return forward_same, forward_states, back_same, back_states


ok = [experiment(s, Fr(17, 3)) for s in range(200)]
add("random models with identical errors and level shifted by c after a forward pass", sum(a and b for a, b, _, _ in ok), of=200)
add("random models with identical errors and level shifted by c after backcasting", sum(c and d for _, _, c, d in ok), of=200)
bad_w = [experiment(s, Fr(17, 3), break_w=True) for s in range(200)]
add("control, w'u != 1: models with identical errors after a forward pass", sum(a for a, _, _, _ in bad_w), of=200)
bad_f = [experiment(s, Fr(17, 3), break_f=True) for s in range(200)]
add("control, Fu != u: models with identical errors after a forward pass", sum(a for a, _, _, _ in bad_f), of=200)

# Part 2 ------------------------------------------------------------------------------
c, phi, theta, x0, delta = sp.symbols("c phi theta x0 delta")
zs = sp.symbols("z1:9")


def ssoe_errors(data, start):
    """z_t = x_{t-1} + e_t, x_t = phi x_{t-1} + (phi+theta) e_t: ARMA(1,1) without a constant."""
    x, errors = start, []
    for zt in data:
        e = zt - x
        errors.append(e)
        x = phi * x + (phi + theta) * e
    return errors


base = ssoe_errors(zs, x0)
shifted = ssoe_errors([zt + c for zt in zs], x0 + delta)
diff = [sp.simplify(s - b) for s, b in zip(shifted, base)]
# derive: change of the state y_t = x'_t - x_t obeys y_t = -theta y_{t-1} + (phi+theta) c, y_0 = delta
y = delta
expected = []
for t in range(len(zs)):
    expected.append(sp.simplify(c - y))
    y = -theta * y + (phi + theta) * c
add("ARMA(1,1) SSOE, change of the errors equals c - y_t with y_t = -theta y_{t-1} + (phi+theta) c, y_0 = delta (symbolic, 8 errors)",
    all(sp.simplify(d - e) == 0 for d, e in zip(diff, expected)))
stationary = sp.simplify(c - c * (phi + theta) / (1 + theta))
add("ARMA(1,1) SSOE, limit of the change of the error, c(1-phi)/(1+theta), symbolic identity", sp.simplify(stationary - c * (1 - phi) / (1 + theta)) == 0)
# no initial-state shift delta removes the change at every t
sol = sp.solve([sp.Eq(expected[2], 0), sp.Eq(expected[3], 0)], [delta, c], dict=True)
add("ARMA(1,1) SSOE, errors unchanged at t=3 and t=4 for c != 0: number of solutions", len([s for s in sol if s.get(c, 1) != 0]))

# regression without an intercept, symbolic with three observations
x1, x2, x3, z1, z2, z3 = sp.symbols("x1 x2 x3 z1 z2 z3")
X = sp.Matrix([x1, x2, x3])
Z = sp.Matrix([z1, z2, z3])
ones = sp.Matrix([1, 1, 1])


def ols_resid(Zv):
    beta = (X.T * X)[0] ** -1 * (X.T * Zv)[0]
    return Zv - X * beta


change = sp.simplify(ols_resid(Z + c * ones) - ols_resid(Z))
claim = sp.simplify(c * (ones - X * (X.T * ones)[0] / (X.T * X)[0]))
add("regression without intercept, change of the errors equals c(1 - x_t sum(x)/sum(x^2)) (symbolic)", sp.simplify(change - claim) == sp.zeros(3, 1))
add("regression without intercept, change vanishes for x_t = k (symbolic residual of the claim at x = k)",
    sp.simplify(claim.subs({x1: sp.Symbol("k"), x2: sp.Symbol("k"), x3: sp.Symbol("k")})) == sp.zeros(3, 1))
# with an intercept, the change is zero
Xi = sp.Matrix([[1, x1], [1, x2], [1, x3]])


def ols_resid_i(Zv):
    return Zv - Xi * ((Xi.T * Xi).inv() * (Xi.T * Zv))


add("regression with an intercept, the errors do not change (symbolic)", sp.simplify(ols_resid_i(Z + c * ones) - ols_resid_i(Z)) == sp.zeros(3, 1))

# the conditional sum of squares of ARMA(1,1): different minimised values and minimisers
rng = np.random.default_rng(3)
e = rng.normal(0, 1, 301)
zser = np.zeros(300)
for t in range(1, 300):
    zser[t] = 0.7 * zser[t - 1] + e[t + 1] + 0.3 * e[t]


def css(par, data):
    p, th = par
    err = np.zeros(len(data))
    for t in range(1, len(data)):
        err[t] = data[t] - p * data[t - 1] - th * err[t - 1]
    return float(np.sum(err[1:] ** 2))


for shift in (0.0, 5.0):
    r = minimize(css, [0.1, 0.1], args=(zser + shift,), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12})
    add("ARMA(1,1) conditional sum of squares, minimum", r.fun, shift=shift)
    add("ARMA(1,1) conditional sum of squares, phi estimate", r.x[0], shift=shift)
    add("ARMA(1,1) conditional sum of squares, theta estimate", r.x[1], shift=shift)

for r in results:
    print(r)
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
