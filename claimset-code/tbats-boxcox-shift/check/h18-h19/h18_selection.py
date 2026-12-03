"""H18: full fits of TBATS with the BC and with the SBC, the structure selected (the
harmonics, the trend, the ARMA orders, the outliers) and lambda estimated."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h18_lib import *  # noqa: E402,F403

CASES = [
    dict(lags=[1, 12], period=12, n=120), dict(lags=[1, 7], period=7, n=140),
    dict(lags=[1, 12], period=12, n=96, kind="outliers"),
]


def fit(kind, cfg, y):
    use(kind)
    try:
        m = TBATS(**cfg, h=6).fit(y)
        return {
            "harmonics": str(m.harmonics_), "trend": m.trend_type_, "orders": str(m.orders),
            "lambda": m.lambda_, "loss": float(m._best["loss_value"]),
            "ics": {k: float(v) for k, v in m.ICs.items()},
            "names": str(m._best["struct"]["xreg"]["names"]) if m._best["struct"]["xreg"] else "[]",
            "level0": m.initial_value["level"], "errors": np.asarray(m.residuals),
            "fitted_bc": np.asarray(m._best["fitted"]["fitted"]),
        }
    finally:
        use("bc")


def run(task):
    ci, lam, ini, level, extra = task
    c = CASES[ci]
    y = make_data(c.get("kind", "s"), level, c["n"], 100 + ci, c["period"])
    cfg = {"lags": c["lags"], "lambda_bc": lam, "initial": ini, "distribution": "dnorm", **extra}
    if c.get("kind") == "outliers":
        cfg["outliers"] = "select"
    cond = {"case": ci, "lambda": "est" if lam is None else lam, "initial": ini, "level": level, **{k: str(v) for k, v in extra.items()}}
    rows = []
    try:
        a, b = fit("bc", cfg, y), fit("sbc", cfg, y)
        for k in ("harmonics", "trend", "orders", "names"):
            rows.append({"variable": f"same_{k}", "value": float(a[k] == b[k]), "conditions": {**cond, "bc": a[k], "sbc": b[k]}})
        rows.append({"variable": "lambda_diff", "value": abs(a["lambda"] - b["lambda"]), "conditions": cond})
        rows.append({"variable": "loss_diff", "value": abs(a["loss"] - b["loss"]) / (1 + abs(a["loss"])), "conditions": cond})
        rows.append({"variable": "ic_max_diff", "value": max(abs(a["ics"][k] - b["ics"][k]) for k in a["ics"]) if a["ics"].keys() == b["ics"].keys() else -1.0, "conditions": cond})
        rows.append({"variable": "same_ic_keys", "value": float(a["ics"].keys() == b["ics"].keys()), "conditions": cond})
        if a["errors"].shape == b["errors"].shape:
            rows.append({"variable": "errors_max_diff", "value": float(np.max(np.abs(a["errors"] - b["errors"]))), "conditions": cond})
            rows.append({"variable": "fitted_bc_shift_diff", "value": float(np.max(np.abs(a["fitted_bc"] + b["lambda"] - b["fitted_bc"]))), "conditions": cond})
        rows.append({"variable": "level0_minus_lambda", "value": abs(b["level0"] - a["level0"] - b["lambda"]), "conditions": cond})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    return rows


if __name__ == "__main__":
    tasks = [(ci, lam, ini, level, {}) for ci in range(len(CASES)) for lam in (None, 0.5, 1.0)
             for ini in ("backcasting", "complete", "optimal", "two-stage") for level in (1.0, 40.0)]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=1) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
