"""H19: the same identical-parameter check over the distributions and losses of ADAM
(the claimed ones, LASSO and RIDGE, and the distributions that are not location
families as controls)."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h19_identical import H, MODELS, metrics  # noqa: E402
from h19_lib import *  # noqa: E402,F403

SETTINGS = [
    ("likelihood", "dnorm", {}), ("likelihood", "dlaplace", {}), ("likelihood", "ds", {}),
    ("likelihood", "dgnorm", {}), ("MSE", None, {}), ("MAE", None, {}), ("HAM", None, {}),
    ("MSEh", None, {}), ("TMSE", None, {}), ("GTMSE", None, {}), ("MSCE", None, {}),
    ("GPL", None, {}), ("LASSO", None, {"lambda_param": 0.5}),
    ("RIDGE", None, {"lambda_param": 0.5}),
    ("likelihood", "dgamma", {}), ("likelihood", "dlnorm", {}), ("likelihood", "dinvgauss", {}),
]
NAMES = ["AAN", "AAA", "AAdA", "ANN+ARMA11", "ARIMA111", "ARIMA022", "ANN+X", "AAN+X", "ANN+ARIMA011"]


def run(task):
    name, lam, ini, (loss, dist, extra), level = task
    kw, usex = MODELS[name]
    kw = {**kw, "loss": loss, **extra}
    if dist:
        kw["distribution"] = dist
    y, X = data("s", level, 96, 11, usex)
    z, zt = bc(y, lam), sbc(y, lam)
    cond = {"model": name, "lambda": lam, "initial": ini, "loss": loss, "distribution": str(dist),
            "lambda_param": str(extra.get("lambda_param")), "level": level}
    rows = []
    try:
        m = ADAM(**kw, initial=ini, h=H).fit(z, X)
        par0 = extract(m, kw)
        names = list(m.coef_names) if m.coef_names is not None else []
        if "shape" in names:
            par0["gnorm_shape"] = float(m.coef[names.index("shape")])
        rng = np.random.default_rng(2)
        for where, par in (("optimum", par0), ("perturbed", perturb(par0, rng, 0.05 * np.std(z)))):
            mv, rest = moved_initial(kw, z, zt, X, par, lam)
            a = evaluate(kw, z, X, par, ini, h=H)
            b = evaluate(kw, zt, X, par, ini, mv, h=H)
            for k, v in metrics(a, b, lam).items():
                rows.append({"variable": k, "value": v, "conditions": {**cond, "at": where}})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    return rows


if __name__ == "__main__":
    tasks = [(n, lam, ini, s, level) for n in NAMES for lam in (0.0, 0.3, 1.0)
             for ini in ("backcasting", "optimal", "two-stage") for s in SETTINGS for level in (1.0, 40.0)]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=2) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
