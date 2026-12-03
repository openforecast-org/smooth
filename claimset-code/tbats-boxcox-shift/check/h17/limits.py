"""H17: where the statement's proviso matters. (1) AR(1) with a constant on data whose constant exceeds the
data-dependent bound of the optimiser: BC against SBC with the default bounds and with the bounds of the
initial states and the constant removed. (2) Regression with an intercept through greybox's ALM (model NNN
with regressors): BC against SBC, several densities and losses."""
import json
import os

import numpy as np

from h17common import *  # noqa

results = []


def add(var, val, **cond):
    results.append({"variable": var, "value": float(val), "conditions": cond})


def ar_series(phi, seed, mu=3.0, sd=0.05, n=120):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return np.exp(mu + x)


# (1) the bound of the constant
spec = dict(model="NNN", orders={"ar": 1}, constant=True)
for phi in (-0.9, -0.5, 0.5, 0.9):
    y = ar_series(phi, 3)
    for lam in (0.0, 0.5, 1.0):
        z, zt = bc(y, lam), sbc(y, lam)
        for initial in ("optimal", "backcasting"):
            cond = dict(phi=phi, **{"lambda": lam}, initial=initial)
            for bounded, tight in ((True, False), (True, True), (False, False), (False, True)):
                outs = []
                for d in (z, zt):
                    nl = {"maxeval": 4000, "xtol_rel": 1e-10, "ftol_rel": 1e-12} if tight else {}
                    if not bounded:
                        names = [str(n) for n in fit(spec, initial, d, maxeval=1).coef_names]
                        nl["lb"] = [(-5.0 if n.startswith(("phi", "theta")) else -np.inf) for n in names]
                        nl["ub"] = [(5.0 if n.startswith(("phi", "theta")) else np.inf) for n in names]
                    m = ADAM(initial=initial, h=H, nlopt_kwargs=nl, **spec)
                    m.fit(d)
                    outs.append((float(m.loss_value), np.asarray(m.coef, dtype=float), [str(n) for n in m.coef_names]))
                tag = {"bounds": "default" if bounded else "none on initial states and constant",
                       "optimiser": "tight" if tight else "default"}
                add("loss of the BC fit", outs[0][0], **tag, **cond)
                add("relative difference of the minimum loss, SBC against BC",
                    abs(outs[1][0] - outs[0][0]) / abs(outs[0][0]), **tag, **cond)
                k = outs[0][2].index("phi1[1]")
                add("difference of the AR estimate, SBC minus BC", outs[1][1][k] - outs[0][1][k], **tag, **cond)
                k = outs[0][2].index("constant")
                add("estimated constant, BC", outs[0][1][k], **tag, **cond)
                add("estimated constant, SBC", outs[1][1][k], **tag, **cond)
                add("maximum absolute value of the BC data", np.max(np.abs(z)), **tag, **cond)
                add("maximum absolute value of the SBC data", np.max(np.abs(zt)), **tag, **cond)

# (2) regression with an intercept (greybox ALM)
y, X = series(), xreg()
for dist in ("dnorm", "dlaplace", "ds", "dgnorm"):
    for lam in LAMBDAS:
        out = []
        for d in (bc(y, lam), sbc(y, lam)):
            m = ADAM(model="NNN", distribution=dist, h=H)
            m.fit(d, X)
            out.append((float(m.loss_value), np.asarray(m.coef, dtype=float), np.asarray(m.residuals), np.asarray(m.fitted)))
        cond = dict(distribution=dist, **{"lambda": lam})
        add("relative difference of the loss, SBC against BC", abs(out[1][0] - out[0][0]) / abs(out[0][0]), **cond)
        add("intercept shift minus lambda", out[1][1][0] - out[0][1][0] - lam, **cond)
        add("maximum absolute difference of the slopes", np.max(np.abs(out[1][1][1:] - out[0][1][1:])), **cond)
        add("maximum absolute difference of the errors", np.max(np.abs(out[1][2] - out[0][2])), **cond)
        add("maximum absolute difference of the fitted values less lambda", np.max(np.abs(out[1][3] - out[0][3] - lam)), **cond)

path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
print(len(results), "results")
