"""H19: greybox's ALM with an intercept, on the BC and on the SBC: the loss, residuals
and fitted values at identical parameters (the intercept moved), and the free fits.
With AR terms the intercept moves by lambda * (1 - sum of AR coefficients)."""

import json
import os
import sys
import warnings

import numpy as np
import greybox as gb

sys.path.insert(0, os.path.dirname(__file__))
from h19_lib import bc, sbc  # noqa: E402

warnings.filterwarnings("ignore")
DISTS = ["dnorm", "dlaplace", "ds", "dgnorm", "dlogis", "dt", "dalaplace"]
LOSSES = ["likelihood", "MSE", "MAE", "HAM", "LASSO", "RIDGE", "ROLE"]


def data(level, n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    y = level * (1 + 0.5 * X[:, 0] - 0.3 * X[:, 1]) + rng.normal(0, 0.06 * level, n)
    return np.column_stack([np.ones(n), X]), np.abs(y) + 0.02 * level


def alm(dist, loss, orders, **kw):
    extra = {"lambda_l1": 0.3} if loss == "LASSO" else {"lambda_l2": 0.3} if loss == "RIDGE" else {}
    return gb.ALM(distribution=dist, loss=loss, orders=orders, **extra, **kw)


def case(dist, loss, orders, lam, level, rows):
    X, y = data(level, 100, 4)
    z, zt = bc(y, lam), sbc(y, lam)
    cond = {"distribution": dist, "loss": loss, "orders": str(orders), "lambda": lam, "level": level}
    try:
        a = alm(dist, loss, orders).fit(X, z)
        b = alm(dist, loss, orders).fit(X, zt)
        ar = np.asarray(a.B_)[-orders[0]:].sum() if orders[0] else 0.0
        rows.append({"variable": "free_loss_diff", "value": abs(float(a.loss_value) - float(b.loss_value)) / (1 + abs(float(a.loss_value))), "conditions": cond})
        rows.append({"variable": "free_intercept_minus_lambda", "value": float(b.intercept_ - a.intercept_), "conditions": cond})
        rows.append({"variable": "free_intercept_expected_lambda_1_minus_sumAR", "value": float(lam * (1 - ar)), "conditions": cond})
        Ba, Bb = np.asarray(a.B_, dtype=float), np.asarray(b.B_, dtype=float)
        k = len(Ba) - 1 - 2 - orders[0]
        rows.append({"variable": "free_others_diff", "value": float(np.max(np.abs(np.delete(Ba, k) - np.delete(Bb, k)))), "conditions": cond})
        rows.append({"variable": "free_B_intercept_diff", "value": float(Bb[k] - Ba[k]), "conditions": cond})
        if loss in ("LASSO", "RIDGE"):
            return
        B = Ba
        for label, delta in (("lambda", lam), ("lambda_1_minus_sumAR", lam * (1 - ar))):
            Bs = B.copy()
            Bs[k] += delta
            fa = alm(dist, loss, orders, parameters=B).fit(X, z)
            fb = alm(dist, loss, orders, parameters=Bs).fit(X, zt)
            for var, v in (("dloss", abs(float(fa.loss_value) - float(fb.loss_value)) / (1 + abs(float(fa.loss_value)))),
                           ("dres", float(np.max(np.abs(np.asarray(fa.residuals_) - np.asarray(fb.residuals_))))),
                           ("dfit", float(np.max(np.abs(np.asarray(fa.fitted_values_) + lam - np.asarray(fb.fitted_values_)))))):
                rows.append({"variable": f"same_params_{var}", "value": v, "conditions": {**cond, "intercept_move": label}})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})


if __name__ == "__main__":
    rows = []
    for dist in DISTS:
        for loss in (["likelihood"] if dist != "dnorm" else LOSSES):
            for orders in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 1, 0)):
                for lam in (0.0, 0.3, 0.7, 1.0):
                    for level in (1.0, 40.0):
                        case(dist, loss, orders, lam, level, rows)
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(rows, f)
    print(len(rows), "results", sum(r["variable"] == "error" for r in rows), "errors")
