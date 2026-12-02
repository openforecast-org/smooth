"""H15: errors, fitted values and point forecasts of TBATS at identical parameters (maxeval=1
at a provided B), with BC and SBC; lambda fixed and estimated; the four initialisations;
and the floor of the inverse at lambda = 1 (a series falling through zero)."""
import itertools
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa
from smooth import TBATS
from smooth.adam_general.core.tbats import structure as st

RNG = np.random.default_rng(7)
H = 12
results = []


def draw(names, scale):
    B = []
    for n in names:
        if n == "alpha": B.append(RNG.uniform(0.02, 0.3))
        elif n == "beta": B.append(RNG.uniform(0.0, 0.02))
        elif n == "phi": B.append(RNG.uniform(0.8, 0.98))
        elif n.startswith("gamma"): B.append(RNG.normal(0, 0.003))
        elif n.startswith("phi") or n.startswith("theta"): B.append(RNG.normal(0.15, 0.1))
        elif n == "lambda": B.append(RNG.uniform(0.1, 0.9))
        elif n == "shape": B.append(1.5)
        else: B.append(RNG.normal(0, 0.02 * scale))
    return np.array(B)


def fit(kind, y, lam, initial, trend, B=None, **extra):
    kw = dict(lags=[1, 12], harmonics=[2], trend=trend, orders={"ar": 1, "ma": 1, "select": False},
              distribution="dnorm", lambda_bc=None if lam == "est" else lam, initial=initial, h=H,
              nlopt_kwargs={"maxeval": 1, **({} if B is None else {"B": list(B)})}, **extra)
    with transform(kind):
        m = TBATS(**kw).fit(y)
        m.out = dict(fitted=np.asarray(m.fitted), forecast=np.asarray(m._forecast), residuals=np.asarray(m.residuals))
    return m, kind


def compare(y, lam, initial, trend, B=None):
    (m0, _), (m1, _) = fit("bc", y, lam, initial, trend, B), fit("sbc", y, lam, initial, trend, B)
    if B is None:
        return m0, m1
    lam_used = m0.lambda_
    assert abs(lam_used - m1.lambda_) < 1e-12
    out = {}
    out["errors"] = rel(m0.out['residuals'], m1.out['residuals'])
    out["fitted in the transformed space, minus lambda"] = rel(m0._best["fitted"]["fitted"], m1._best["fitted"]["fitted"] - lam_used)
    out["forecast in the transformed space, minus lambda"] = rel(m0._best["forecast_bc"], m1._best["forecast_bc"] - lam_used)
    out["fitted in the space of the data"] = rel(m0.out['fitted'], m1.out['fitted'])
    out["forecast in the space of the data"] = rel(m0.out['forecast'], m1.out['forecast'])
    out["loss at the point"] = rel(m0._best["loss_value"], m1._best["loss_value"])
    out["initial states read back, level minus lambda"] = rel(
        m0._best["initial_read"]["states"]["level"], m1._best["initial_read"]["states"]["level"] - lam_used)
    return out


y = series()
rows = []
for initial, trend, lam in itertools.product(["backcasting", "complete", "optimal", "two-stage"],
                                             ["additive", "damped"], [0.0, 0.3, 0.7, 1.0, "est"]):
    m0, _ = fit("bc", y, lam, initial, trend)
    names = m0.coef_names
    for _ in range(3):
        B = draw(names, float(np.std(st.box_cox(y, 0.5))))
        rows.append((initial, trend, str(lam), compare(y, lam, initial, trend, B)))

keys = list(rows[0][3])
for k in keys:
    results.append({"variable": f"maximum relative difference, SBC against BC: {k}",
                    "value": max(r[3][k] for r in rows), "conditions": {"scope": "all", "cases": len(rows)}})
    for initial in ("backcasting", "complete", "optimal", "two-stage"):
        results.append({"variable": f"maximum relative difference, SBC against BC: {k}",
                        "value": max(r[3][k] for r in rows if r[0] == initial),
                        "conditions": {"scope": "initial", "level": initial}})

# The floor: a positive series falling through zero in the forecasts
t = np.arange(1, 61)
fall = 80 - 1.2 * t + np.random.default_rng(5).normal(0, 0.6, 60)
assert fall.min() > 0
for lam in (0.0, 0.5, 1.0):
    kw = dict(lags=[1], trend="additive", orders={"ar": 0, "ma": 0, "select": False}, distribution="dnorm",
              lambda_bc=lam, initial="backcasting", h=60, nlopt_kwargs={"maxeval": 1, "B": [0.01, 0.001]})
    f = {}
    for kind in ("bc", "sbc"):
        with transform(kind):
            f[kind] = TBATS(**kw).fit(fall)
            f[kind].out = np.asarray(f[kind]._forecast)
    z0, z1 = f["bc"]._best["forecast_bc"], f["sbc"]._best["forecast_bc"] - lam
    floored = (lam * z0 + 1) <= 0 if lam > 0 else np.zeros(len(z0), dtype=bool)
    d0, d1 = f["bc"].out, f["sbc"].out
    differ = ~np.isclose(d0, d1, rtol=1e-9, atol=1e-9)
    results += [
        {"variable": "relative difference of the forecasts in the transformed space, SBC minus lambda against BC, falling series",
         "value": rel(z0, z1), "conditions": {"lambda": lam}},
        {"variable": "forecasts where the Box-Cox inverse floors at zero, falling series",
         "value": int(floored.sum()), "conditions": {"lambda": lam}},
        {"variable": "forecasts in the space of the data that differ, SBC against BC, falling series",
         "value": int(differ.sum()), "conditions": {"lambda": lam}},
        {"variable": "forecasts that differ outside the points where BC floors, falling series",
         "value": int((differ & ~floored).sum()), "conditions": {"lambda": lam}},
        {"variable": "smallest SBC forecast, falling series", "value": float(d1.min()), "conditions": {"lambda": lam}},
        {"variable": "smallest BC forecast, falling series", "value": float(d0.min()), "conditions": {"lambda": lam}},
    ]
write(results)
print(max(r[3][k] for r in rows for k in keys))
for r in results[-18:]:
    print(r["variable"][:70], r["value"], r["conditions"])
