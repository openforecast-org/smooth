"""H15: full estimation with BC and with SBC (minimisers, minima, errors, forecasts, each
loss evaluated at the other's minimiser), and the selection of harmonics, trend, ARMA
orders, outliers and distribution."""
import itertools
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa
from smooth import TBATS

y = series()
H = 12
results = []
VAR = "relative difference, SBC against BC: "


def nrel(a, b):
    """The largest absolute difference over the largest absolute value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(a)))


def run(kind, y, **kw):
    with transform(kind):
        m = TBATS(**kw).fit(y)
        m.out = dict(fitted=np.asarray(m.fitted), forecast=np.asarray(m._forecast),
                     residuals=np.asarray(m.residuals), lam=m.lambda_)
    return m


cases = []
for initial in ("backcasting", "complete", "optimal", "two-stage"):
    for lam in (0.0, 0.5, 1.0, "est"):
        for dist in ("dnorm", "dlaplace", "ds", "dgnorm"):
            cases.append((initial, lam, dist, "likelihood"))
    for loss in ("MSE", "MAE", "HAM", "MSEh", "TMSE", "GTMSE", "MSCE", "GPL"):
        cases.append((initial, 0.5, "dnorm", loss))
rows = []
t0 = time.time()
for initial, lam, dist, loss in cases:
    kw = dict(lags=[1, 12], harmonics=[2], trend="additive", orders={"ar": 1, "ma": 1, "select": False},
              distribution=dist, lambda_bc=None if lam == "est" else lam, loss=loss, initial=initial, h=H)
    m0, m1 = run("bc", y, **kw), run("sbc", y, **kw)
    b0, b1 = np.asarray(m0.coef), np.asarray(m1.coef)
    cross0 = m0._best["loss_function"](b1, loss)
    cross1 = m1._best["loss_function"](b0, loss)
    sbc_cross_bc_at_own = m1._best["loss_function"](b1, loss)
    fit0, fit1 = m0._best["loss_value"], m1._best["loss_value"]
    rows.append(dict(
        cond=dict(initial=initial, lam=str(lam), distribution=dist, loss=loss),
        loss_min=rel(fit0, fit1),
        max_param=float(np.max(np.abs(b0 - b1))),
        loss_gain=float(abs(fit0 - fit1)),
        err=nrel(m0.out["residuals"], m1.out["residuals"]),
        fc=nrel(m0.out["forecast"], m1.out["forecast"]),
        fit=nrel(m0.out["fitted"], m1.out["fitted"]),
        lam_diff=abs(m0.out["lam"] - m1.out["lam"]),
        cross=max(rel(fit0, cross0), rel(fit1, cross1)),
    ))
print(len(rows), time.time() - t0)
for key, name in [("loss_min", "loss at the minimiser"), ("max_param", "largest absolute difference of a parameter"),
                  ("err", "errors"), ("fit", "fitted values in the space of the data"),
                  ("fc", "point forecasts in the space of the data"), ("lam_diff", "estimated or fixed lambda (absolute)"),
                  ("cross", "each loss evaluated at the other's minimiser against its own minimum")]:
    results.append({"variable": VAR + name, "value": max(r[key] for r in rows), "conditions": {"scope": "all", "cases": len(rows)}})
    results.append({"variable": VAR + name, "value": float(np.median([r[key] for r in rows])), "conditions": {"scope": "median"}})
    for key2 in ("initial", "lam", "loss"):
        for level in sorted({r["cond"][key2] for r in rows}):
            results.append({"variable": VAR + name, "value": max(r[key] for r in rows if r["cond"][key2] == level),
                            "conditions": {"scope": key2, "level": level}})
results.append({"variable": "cases where the minima of the two losses differ by more than 1e-6 relative",
                "value": sum(r["loss_min"] > 1e-6 for r in rows)})
results.append({"variable": "cases where the minima differ by more than 1e-6 relative, not two-stage",
                "value": sum(r["loss_min"] > 1e-6 and r["cond"]["initial"] != "two-stage" for r in rows)})
results.append({"variable": "cases compared, full estimation", "value": len(rows)})
worst = sorted(rows, key=lambda r: -r["max_param"])[:5]
for r in worst:
    results.append({"variable": "largest absolute difference of a parameter, worst cases", "value": r["max_param"],
                    "conditions": {k: str(v) for k, v in r["cond"].items()}})

# Selection: harmonics, trend, ARMA orders, outliers, distribution, with lambda estimated
rng = np.random.default_rng(11)
t = np.arange(1, 121)
ys = 150 + 1.1 * t + 25 * np.sin(2 * np.pi * t / 12) + 8 * np.cos(2 * np.pi * 2 * t / 12) + rng.normal(0, 4, 120)
ys[[30, 77]] += [60, -55]
sel = []
for initial, outliers in itertools.product(("backcasting", "complete", "optimal", "two-stage"), ("ignore", "use", "select")):
    kw = dict(lags=[1, 12], harmonics=None, trend="auto", orders={"ar": 2, "ma": 2, "select": True},
              distribution="auto", lambda_bc=None, initial=initial, outliers=outliers, h=H)
    m0, m1 = run("bc", ys, **kw), run("sbc", ys, **kw)

    def sig(m):
        spec = m._best["spec"]
        return (tuple(m.harmonics_), m.trend_type_, tuple(int(a) for a in spec["ar_orders"]),
                tuple(int(a) for a in spec["ma_orders"]), m.distribution_,
                tuple(m._best["struct"]["xreg"]["names"]) if m._best["struct"]["xreg"] else ())
    ic0, ic1 = m0.ICs, m1.ICs
    sel.append(dict(initial=initial, outliers=outliers, same=sig(m0) == sig(m1), s0=str(sig(m0)), s1=str(sig(m1)),
                    same_ic_keys=list(ic0) == list(ic1),
                    ic=max(rel(ic0[k], ic1[k]) for k in ic0 if k in ic1), ic_keys=len(ic0),
                    lam=abs(m0.out["lam"] - m1.out["lam"]), fc=nrel(m0.out["forecast"], m1.out["forecast"])))
results += [
    {"variable": "selections compared (harmonics, trend, ARMA orders, distribution, outlier dummies)", "value": len(sel)},
    {"variable": "selections identical between BC and SBC", "value": sum(s["same"] for s in sel)},
    {"variable": "selections with identical candidate information criteria keys", "value": sum(s["same_ic_keys"] for s in sel)},
    {"variable": "maximum relative difference of the information criteria of the candidates, SBC against BC", "value": max(s["ic"] for s in sel)},
    {"variable": "maximum absolute difference of the estimated lambda, selection runs", "value": max(s["lam"] for s in sel)},
    {"variable": "maximum relative difference of the forecasts, selection runs", "value": max(s["fc"] for s in sel)},
]
for initial in ("backcasting", "complete", "optimal", "two-stage"):
    results.append({"variable": "maximum relative difference of the information criteria of the candidates, SBC against BC",
                    "value": max(s["ic"] for s in sel if s["initial"] == initial), "conditions": {"initial": initial}})
    results.append({"variable": "maximum relative difference of the forecasts, selection runs",
                    "value": max(s["fc"] for s in sel if s["initial"] == initial), "conditions": {"initial": initial}})
for s in sel:
    if not s["same"]:
        results.append({"variable": "selection differs", "value": 1.0, "conditions": {"initial": s["initial"], "outliers": s["outliers"], "bc": s["s0"], "sbc": s["s1"]}})
write(results)
print([ (s["initial"], s["outliers"], s["same"], s["s0"]) for s in sel])
