"""H18, outside the listed cases: TBATS with regressors (used, adaptive), with
missing values and with an occurrence model, at identical parameters on the BC and SBC."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h18_identical import STRUCT, diffs, evaluate  # noqa: E402
from h18_lib import *  # noqa: E402,F403


def fit_use(cfg, y, X, B, kind):
    use(kind)
    try:
        m = TbatsUse(**cfg, nlopt_kwargs={"B": B}, h=6).fit(y, X)
        m.fit_space = np.asarray(m.fitted)
        return m
    finally:
        use("bc")


rows = []
rng = np.random.default_rng(3)
n = 120
base = make_data("s", 5.0, n, 8)
X = rng.uniform(0, 1, (n + 6, 2))
for label, y, kw in (
    ("xreg_use", base * (1 + 0.3 * X[:n, 0]), dict(regressors="use")),
    ("xreg_adapt", base * (1 + 0.3 * X[:n, 0]), dict(regressors="adapt")),
    ("missing", np.where(np.arange(n) % 17 == 5, np.nan, base), dict()),
    ("occurrence", np.where(rng.uniform(size=n) < 0.25, 0.0, base), dict(occurrence="fixed")),
):
    for lam in (0.3, 1.0, None):
        for ini in ("backcasting", "complete", "optimal"):
            cond = {"case": label, "lambda": "est" if lam is None else lam, "initial": ini}
            cfg = dict(lags=[1, 12], harmonics=[2], trend="additive", lambda_bc=lam, initial=ini,
                       distribution="dnorm", orders={"ar": 0, "ma": 0, "select": False}, **kw)
            Xu = X if label.startswith("xreg") else None
            try:
                use("bc")
                m = TBATS(**cfg, h=6).fit(y, Xu)
                B = np.asarray(m._best["B"], dtype=float)
                a, b = fit_use(cfg, y, Xu, B, "bc"), fit_use(cfg, y, Xu, B, "sbc")
                tmp = []
                diffs(a, b, lam, cond, "optimum", tmp)
                rows += [r for r in tmp if r["variable"] not in ("dspace_fitted",)]
                rows.append({"variable": "dspace_fitted_nan_aware", "value": float(np.nanmax(np.abs(a.fit_space - b.fit_space))), "conditions": cond})
            except Exception as e:
                rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
    json.dump(rows, f)
print(len(rows), "results", sum(r["variable"] == "error" for r in rows), "errors")
