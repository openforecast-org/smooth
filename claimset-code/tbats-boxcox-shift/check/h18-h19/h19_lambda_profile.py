"""H19, lambda estimated: the profile of the loss of the data y over lambda, with the
Jacobian -(lambda - 1) sum(log y), for ADAM on the BC and on the SBC, and its minimiser."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h19_identical import MODELS  # noqa: E402
from h19_lib import *  # noqa: E402,F403

GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def profile(name, kw, ini, level, seed, loss):
    y, X = data("s", level, 96, seed, MODELS[name][1])
    jac = np.sum(np.log(y))
    out = {}
    for kind, tr in (("bc", bc), ("sbc", sbc)):
        vals = []
        for lam in GRID:
            m = ADAM(**kw, loss=loss, initial=ini).fit(tr(y, lam), X)
            vals.append(m.loss_value - (lam - 1) * jac if loss == "likelihood" else m.loss_value)
        out[kind] = np.array(vals)
    return out


def run(task):
    name, ini, level, loss = task
    kw = MODELS[name][0]
    cond = {"model": name, "initial": ini, "level": level, "loss": loss}
    rows = []
    try:
        p = profile(name, kw, ini, level, 5, loss)
        rows.append({"variable": "profile_max_diff", "value": float(np.max(np.abs(p["bc"] - p["sbc"]))), "conditions": cond})
        rows.append({"variable": "argmin_bc", "value": float(GRID[np.argmin(p["bc"])]), "conditions": cond})
        rows.append({"variable": "argmin_sbc", "value": float(GRID[np.argmin(p["sbc"])]), "conditions": cond})
        rows.append({"variable": "min_diff", "value": float(abs(p["bc"].min() - p["sbc"].min())), "conditions": cond})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    return rows


if __name__ == "__main__":
    tasks = [(n, ini, level, "likelihood") for n in ("AAN", "AAA", "ANN+ARMA11", "ARIMA011", "ARIMA111", "ANN+X", "AAN+X")
             for ini in ("backcasting", "optimal") for level in (1.0, 40.0)]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=1) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
