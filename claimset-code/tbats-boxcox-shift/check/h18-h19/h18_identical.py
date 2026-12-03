"""H18: smooth's TBATS with the BC and with the SBC, at identical parameters
(the loss, errors, transformed fitted values, forecasts and initial states), and
fitted by the optimiser from the default start (the minimum and its parameters)."""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from h18_lib import *  # noqa: E402,F403

H = 6
STRUCT = {
    "S12_none": dict(lags=[1, 12], harmonics=[3], trend="none"),
    "S12_add": dict(lags=[1, 12], harmonics=[2], trend="additive"),
    "S12_damped_arma": dict(lags=[1, 12], harmonics=[2], trend="damped", orders={"ar": 1, "ma": 1, "select": False}),
    "S1_damped_ar2": dict(lags=[1], harmonics=[], trend="damped", orders={"ar": 2, "ma": 0, "select": False}),
    "S7_30": dict(lags=[1, 7, 30], harmonics=[2, 1], trend="additive"),
    "S12p5": dict(lags=[1, 12.5], harmonics=[2], trend="none"),
}
LAMS = [0.0, 0.3, 0.7, 1.0, None]
INITS = ["backcasting", "complete", "optimal", "two-stage"]


def evaluate(cfg, y, B, kind):
    use(kind)
    m = TbatsUse(**cfg, nlopt_kwargs={"B": B}, h=H).fit(y)
    m.fit_space = np.asarray(m.fitted)
    return m


def diffs(a, b, lam, cond, where, rows):
    sa, sb = summary(a, lam), summary(b, lam)
    fa, fb = a.fit_space, b.fit_space
    out = {
        "dloss": abs(sa["loss"] - sb["loss"]) / (1 + abs(sa["loss"])),
        "derrors": np.max(np.abs(sa["errors"] - sb["errors"])),
        "dfitted_bc": np.max(np.abs(sa["fitted_bc"] + sa["lambda"] - sb["fitted_bc"])),
        "dforecast_bc": np.max(np.abs(sa["forecast_bc"] + sa["lambda"] - sb["forecast_bc"])),
        "dlevel0_minus_lambda": abs(sb["level0"] - sa["level0"] - sa["lambda"]),
        "dother_initial": max(abs(sb["trend0"] - sa["trend0"]),
                              np.max(np.abs(sb["sin0"] - sa["sin0"]), initial=0),
                              np.max(np.abs(sb["cos0"] - sa["cos0"]), initial=0)),
        "dscale": abs(sa["scale"] - sb["scale"]) / (1 + abs(sa["scale"])),
        "dspace_fitted": np.max(np.abs(fa - fb)),
        "floored": float(np.sum(sa["lambda"] * sa["fitted_bc"] + 1 < 0)),
        "lambda_used": sa["lambda"],
    }
    for k, v in out.items():
        rows.append({"variable": k, "value": float(v), "conditions": {**cond, "at": where}})


def run(task):
    sname, lam, ini, level, extra = task
    cfg = {**STRUCT[sname], "lambda_bc": lam, "initial": ini, **extra}
    cfg.setdefault("orders", {"ar": 0, "ma": 0, "select": False})
    cfg.setdefault("distribution", "dnorm")
    period = 12.5 if sname == "S12p5" else 12
    y = make_data("s", level, 120, int(level * 10) + 3, period)
    cond = {"structure": sname, "lambda": "est" if lam is None else lam, "initial": ini,
            "level": level, **{k: str(v) for k, v in extra.items()}}
    rows = []
    try:
        use("bc")
        m = TBATS(**cfg, h=H).fit(y)
        B = np.asarray(m._best["B"], dtype=float)
        rng = np.random.default_rng(1)
        Bp = B * 0.8 + 0.01 * rng.normal(size=len(B))
        for where, b in (("optimum", B), ("perturbed", Bp)):
            a, s = evaluate(cfg, y, b, "bc"), None
            sbc = evaluate(cfg, y, b, "sbc")
            diffs(a, sbc, lam, cond, where, rows)
        # the optimiser from the default start on the SBC
        use("sbc")
        ms = TBATS(**cfg, h=H).fit(y)
        use("bc")
        # the optimiser from the same start (B perturbed) on both
        starts = []
        for kind in ("bc", "sbc"):
            use(kind)
            starts.append(TBATS(**cfg, nlopt_kwargs={"B": Bp}, h=H).fit(y))
        use("bc")
        rows.append({"variable": "same_start_min_loss_diff", "value": abs(starts[0]._best["loss_value"] - starts[1]._best["loss_value"]) / (1 + abs(starts[0]._best["loss_value"])), "conditions": cond})
        rows.append({"variable": "same_start_B_max_diff", "value": float(np.max(np.abs(np.asarray(starts[0]._best["B"]) - np.asarray(starts[1]._best["B"])))), "conditions": cond})
        Bs = np.asarray(ms._best["B"], dtype=float)
        rows.append({"variable": "min_loss_diff", "value": abs(ms._best["loss_value"] - m._best["loss_value"]) / (1 + abs(m._best["loss_value"])), "conditions": cond})
        rows.append({"variable": "B_max_diff", "value": float(np.max(np.abs(Bs - B))) if len(Bs) == len(B) else -1.0, "conditions": cond})
        rows.append({"variable": "loss_sbc_fit_at_bc_optimum_gap", "value": float(ms._best["loss_value"] - evaluate(cfg, y, B, "sbc")._best["loss_value"]), "conditions": cond})
    except Exception as e:
        rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:200]}})
    finally:
        use("bc")
    return rows


if __name__ == "__main__":
    tasks = [(s, lam, ini, level, {}) for s in STRUCT for lam in LAMS for ini in INITS for level in (0.4, 1.0, 40.0)]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=1) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
