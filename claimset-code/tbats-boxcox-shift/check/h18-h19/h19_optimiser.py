"""H19: backcasting with regressors (their coefficients are in B), evaluated at the
same B on the BC and the SBC (maxeval=1), against the optimiser from its default
start on each."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h19_identical import MODELS  # noqa: E402
from h19_lib import *  # noqa: E402,F403

DISTS = [("likelihood", "dnorm"), ("likelihood", "dlaplace"), ("likelihood", "ds"),
         ("likelihood", "dgnorm"), ("MSE", None), ("MAE", None), ("HAM", None)]
NAMES = ["ANN+X", "AAN+X", "ANN(alpha=0)+X", "AAA+X", "ARIMA111+X", "AAN", "ARIMA111"]


def run(task):
    name, lam, ini, (loss, dist), level = task
    kw, usex = MODELS[name]
    kw = {**kw, "loss": loss}
    if dist:
        kw["distribution"] = dist
    y, X = data("s", level, 96, 11, usex)
    z, zt = bc(y, lam), sbc(y, lam)
    cond = {"model": name, "lambda": lam, "initial": ini, "loss": loss, "distribution": str(dist), "level": level}
    rows = []
    try:
        m = ADAM(**kw, initial=ini).fit(z, X)
        B = list(m.b_value)
        a = ADAM(**kw, initial=ini, nlopt_kwargs={"B": B, "maxeval": 1}).fit(z, X)
        b = ADAM(**kw, initial=ini, nlopt_kwargs={"B": B, "maxeval": 1}).fit(zt, X)
        f = ADAM(**kw, initial=ini).fit(zt, X)
        vals = {
            "same_B_dloss": abs(a.loss_value - b.loss_value) / (1 + abs(a.loss_value)),
            "same_B_dres": float(np.max(np.abs(a.residuals - b.residuals))),
            "same_B_dB": float(np.max(np.abs(np.asarray(a.b_value) - np.asarray(b.b_value)))),
            "free_loss_gap": f.loss_value - m.loss_value,
            "free_dB": float(np.max(np.abs(np.asarray(f.b_value) - np.asarray(m.b_value)))) if len(f.b_value) == len(B) else -1.0,
        }
        for k, v in vals.items():
            rows.append({"variable": k, "value": float(v), "conditions": cond})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    return rows


if __name__ == "__main__":
    tasks = [(n, lam, ini, s, 1.0) for n in NAMES for lam in (0.0, 0.3, 0.7, 1.0)
             for ini in ("backcasting", "complete", "optimal") for s in DISTS]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=2) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
