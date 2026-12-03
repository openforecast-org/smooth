"""H19: the loss, errors, fitted values and forecasts of ADAM models of the named
classes on the BC and on the SBC at identical parameters (the initial states moved
by lambda*u), at the estimates of the BC fit and at other parameters."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h19_lib import *  # noqa: E402,F403

S12 = dict(lags=[1, 12])
MODELS = {
    "ANN": (dict(model="ANN"), False),
    "AAN": (dict(model="AAN"), False),
    "AAdN": (dict(model="AAdN"), False),
    "ANA": (dict(model="ANA", **S12), False),
    "AAA": (dict(model="AAA", **S12), False),
    "AAdA": (dict(model="AAdA", **S12), False),
    "ANN+ARMA11": (dict(model="ANN", orders={"ar": 1, "i": 0, "ma": 1}), False),
    "AAN+AR2": (dict(model="AAN", orders={"ar": 2, "i": 0, "ma": 0}), False),
    "AAA+MA1": (dict(model="AAA", orders={"ar": 0, "i": 0, "ma": 1}, **S12), False),
    "ARIMA011": (dict(model="NNN", orders={"ar": 0, "i": 1, "ma": 1}), False),
    "ARIMA111": (dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}), False),
    "ARIMA022": (dict(model="NNN", orders={"ar": 0, "i": 2, "ma": 2}), False),
    "ARIMA210": (dict(model="NNN", orders={"ar": 2, "i": 1, "ma": 0}), False),
    "SARIMA011x011": (
        dict(model="NNN", orders={"ar": [0, 0], "i": [1, 1], "ma": [1, 1]}, **S12),
        False,
    ),
    "ANN+ARIMA011": (dict(model="ANN", orders={"ar": 0, "i": 1, "ma": 1}), False),
    "ARIMA111+X": (dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}), True),
    "ANN+X": (dict(model="ANN"), True),
    "ANN(alpha=0)+X": (dict(model="ANN", persistence={"alpha": 0.0}), True),
    "AAN+X": (dict(model="AAN"), True),
    "AAA+X": (dict(model="AAA", **S12), True),
}
LAMS = [0.0, 0.3, 0.7, 1.0]
INITS = ["backcasting", "complete", "optimal", "two-stage", "gradient"]
H = 6


def metrics(a, b, lam):
    fa, fb = a.predict(h=H).mean.to_numpy(), b.predict(h=H).mean.to_numpy()
    ra, rb = a.residuals.to_numpy(), b.residuals.to_numpy()
    sa, sb = a.fitted.to_numpy(), b.fitted.to_numpy()
    scale = 1 + abs(a.loss_value)
    return {
        "dloss": abs(b.loss_value - a.loss_value) / scale,
        "dloglik": abs(b.loglik - a.loglik) / scale,
        "dres": float(np.max(np.abs(ra - rb))),
        "dfit": float(np.max(np.abs(sa + lam - sb))),
        "dfc": float(np.max(np.abs(fa + lam - fb))),
        "dscale": abs(a.scale - b.scale) / (1 + abs(a.scale)),
        "dspace_fit": float(np.max(np.abs(inv_bc(sa, lam) - inv_sbc(sb, lam)))),
        "dspace_fc": float(np.max(np.abs(inv_bc(fa, lam) - inv_sbc(fb, lam)))),
        "floored": float(np.sum(lam * fa + 1 < 0) + np.sum(lam * sa + 1 < 0)),
    }


def run(task):
    name, lam, ini, level, kind, n, seed, extra = task
    kw, usex = MODELS[name]
    kw = {**kw, **extra}
    y, X = data(kind, level, n, seed, usex)
    z, zt = bc(y, lam), sbc(y, lam)
    cond = {"model": name, "lambda": lam, "initial": ini, "level": level,
            "kind": kind, "n": n, **{k: str(v) for k, v in extra.items()}}
    rows = []
    try:
        m = ADAM(**kw, initial=ini, **{k: v for k, v in extra.items() if k != "h"}).fit(z, X)
        par0 = extract(m, kw)
        if m.coef_names is not None and "shape" in list(m.coef_names):
            par0["gnorm_shape"] = float(m.coef[list(m.coef_names).index("shape")])
        rng = np.random.default_rng(seed)
        for where, par in (("optimum", par0), ("perturbed", perturb(par0, rng, 0.05 * np.std(z)))):
            mv, rest = moved_initial(kw, z, zt, X, par, lam)
            a = evaluate(kw, z, X, par, ini, h=H)
            b = evaluate(kw, zt, X, par, ini, mv, h=H)
            for k, v in metrics(a, b, lam).items():
                rows.append({"variable": k, "value": v, "conditions": {**cond, "at": where}})
            rows.append({"variable": "solve_residual", "value": rest, "conditions": {**cond, "at": where}})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    return rows


if __name__ == "__main__":
    tasks = []
    for name in MODELS:
        for lam in LAMS:
            for ini in INITS:
                for level in (0.4, 1.0, 40.0):
                    tasks.append((name, lam, ini, level, "s", 96, int(level * 10) + 7, {}))
    # a declining series, whose forecasts pass below zero in the space of the data
    for name in ("AAN", "AAdN", "ARIMA111", "ANN+X"):
        for lam in LAMS:
            for ini in ("backcasting", "optimal"):
                tasks.append((name, lam, ini, 1.0, "dec", 60, 3, {}))
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=2) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    errs = [r for r in out if r["variable"] == "error"]
    print(len(tasks), "tasks", len(out), "results", len(errs), "errors")
