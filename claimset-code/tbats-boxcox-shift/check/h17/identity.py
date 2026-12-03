"""H17: ADAM at identical parameters on BC data z and SBC data z + lambda, the initial states
(level, ARIMA pre-sample state, constant) moved to the shift that reproduces the errors.
For each case: the shift found by least squares on the errors, its residual, the loss, the errors,
the fitted values and the forecasts, and the state difference against the direction u."""
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np

from h17common import *  # noqa

ARMA = {"ar": 1, "ma": 1}
SPECS = {
    # pure additive ETS
    "ETS(A,N,N)": dict(model="ANN"),
    "ETS(A,A,N)": dict(model="AAN"),
    "ETS(A,Ad,N)": dict(model="AAdN"),
    "ETS(A,A,A)": dict(model="AAA", lags=[1, 12]),
    "ETS(A,Ad,A)": dict(model="AAdA", lags=[1, 12]),
    # ETS with ARMA
    "ETS(A,N,N)+ARMA(1,1)": dict(model="ANN", orders=ARMA),
    "ETS(A,A,N)+AR(1)": dict(model="AAN", orders={"ar": 1}),
    # ARIMA with differencing
    "ARIMA(1,1,1)": dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}),
    "ARIMA(0,2,2)": dict(model="NNN", orders={"i": 2, "ma": 2}),
    "ARIMA(0,1,1) with drift": dict(model="NNN", orders={"i": 1, "ma": 1}, constant=True),
    "SARIMA(1,1,1)(0,1,0)12": dict(model="NNN", lags=[1, 12], orders={"ar": [1, 0], "i": [1, 1], "ma": [1, 0]}),
    # ARMA with a constant
    "AR(1) with constant": dict(model="NNN", orders={"ar": 1}, constant=True),
    "ARMA(1,1) with constant": dict(model="NNN", orders=ARMA, constant=True),
    "AR(2) with constant": dict(model="NNN", orders={"ar": 2}, constant=True),
    # regression with an intercept (the level of ETS(A,N,N) with a fixed zero persistence is not used)
    "ETSX(A,N,N)": dict(model="ANN", X=True),
    "ETSX(A,N,N) adapt": dict(model="ANN", X=True, regressors="adapt"),
    "ARIMAX(1,0,0) with constant": dict(model="NNN", orders={"ar": 1}, constant=True, X=True),
    # outside the statement: additive error, but not additive components
    "ETS(A,N,M)": dict(model="ANM", lags=[1, 12]),
    "ETS(A,A,M)": dict(model="AAM", lags=[1, 12]),
    "ETS(A,M,N)": dict(model="AMN"),
}
LOSSES = ("MSE", "MAE", "HAM", "MSEh", "MAEh", "HAMh", "MSCE", "MACE", "CHAM", "TMSE", "TMAE", "THAM", "GTMSE",
          "GTMAE", "GTHAM", "GPL")
INITIALS = ["backcasting", "complete", "optimal", "two-stage", "gradient"]
EXTRA = {  # distributions and losses, on a subset
    "ETS(A,N,N)": ["dlaplace", "ds", "dgnorm", *LOSSES, "LASSO", "RIDGE"],
    "ETSX(A,N,N)": ["LASSO", "RIDGE"],
    "ETS(A,A,A)": ["dlaplace", "dgnorm", "MAE", "GTMSE", "admissible", "none"],
    "ARMA(1,1) with constant": ["dlaplace", "ds", "MSE", "MAE", "TMSE", "admissible"],
    "ARIMA(1,1,1)": ["dlaplace", "MAE", "GPL", "admissible"],
}


def case_kw(extra):
    if extra is None:
        return {}
    if extra in ("admissible", "none"):
        return dict(bounds=extra)
    if extra in ("LASSO", "RIDGE"):
        return dict(loss=extra, lambda_param=0.5)
    return dict(loss=extra) if extra in LOSSES else dict(distribution=extra)


def shiftable(names):
    return [i for i, n in enumerate(names) if n in ("level", "constant") or n.startswith("ARIMAState")]


def perturb(B, names, rng, scale):
    B = np.array(B, dtype=float)
    for i, n in enumerate(names):
        if n in ("alpha", "beta", "phi") or n.startswith("gamma") or n.startswith("delta"):
            B[i] *= rng.uniform(0.5, 0.9)
        elif n.startswith("phi") or n.startswith("theta"):
            B[i] += rng.normal(0, 0.05)
        elif n != "other":
            B[i] += rng.normal(0, 0.01 * scale)
    return B


def run_case(args):
    spec_name, initial, dataset, extra = args
    spec = SPECS[spec_name]
    ekw = case_kw(extra)
    y = series(dataset)
    X = xreg() if spec.get("X") else None
    ev_init = "optimal" if initial == "two-stage" else initial
    out = []
    for lam in LAMBDAS:
        z, zt = bc(y, lam), sbc(y, lam)
        base = fit(spec, initial, z, X=X, **ekw)
        names = [str(n) for n in base.coef_names]
        sh = shiftable(names)
        rng = np.random.default_rng(11)
        for tag, B in (("fitted", np.asarray(base.coef, dtype=float)),
                       ("perturbed", perturb(base.coef, names, rng, float(np.std(z))))):
            cond = {"model": spec_name, "initial": initial, "lambda": lam, "dataset": dataset,
                    "distribution or loss": extra or "default", "parameters": tag}
            try:
                s_bc = summary(fit(spec, ev_init, z, maxeval=1, B=B, X=X, **ekw))
                if s_bc["loss"] >= 1e99:
                    continue
                s0 = summary(fit(spec, ev_init, zt, maxeval=1, B=B, X=X, **ekw))
                delta = np.zeros(len(B))
                if sh:
                    cols = []
                    for k in sh:
                        Bk = B.copy()
                        Bk[k] += 1.0
                        cols.append(summary(fit(spec, ev_init, zt, maxeval=1, B=Bk, X=X, **ekw))["resid"] - s0["resid"])
                    A = np.column_stack(cols)
                    sol = np.linalg.lstsq(A, s_bc["resid"] - s0["resid"], rcond=None)[0]
                    delta[sh] = sol
                ls_res = float(np.max(np.abs(s0["resid"] + (np.column_stack(cols) @ delta[sh] if sh else 0)
                                             - s_bc["resid"])))
                s_t = summary(fit(spec, ev_init, zt, maxeval=1, B=B + delta, X=X, **ekw))
                r = {
                    "relative difference of the loss": abs(s_t["loss"] - s_bc["loss"]) / abs(s_bc["loss"]),
                    "maximum absolute difference of the errors": float(np.max(np.abs(s_t["resid"] - s_bc["resid"]))),
                    "maximum absolute difference of the fitted values less lambda": float(np.max(np.abs(s_t["fitted"] - s_bc["fitted"] - lam))),
                    "maximum absolute difference of the forecasts less lambda": float(np.max(np.abs(s_t["fc"] - s_bc["fc"] - lam))),
                    "maximum absolute residual of the shift fit": ls_res,
                    "number of shifted parameters": float(len(sh)),
                }
                for k in sh:
                    r[f"shift of {names[k]} minus its prediction"] = float(delta[k] - predicted(spec_name, names, B, k, lam))
                    r[f"shift of {names[k]}"] = float(delta[k])
                # the state difference from the first observation on (the pre-sample column of a model
                # with an unobservable initial state is not determined by the errors)
                D = s_t["states"] - s_bc["states"]
                r["maximum deviation of the state difference from a constant"] = float(np.max(np.abs(D[:, 1:] - D[:, [-1]])))
                if lam > 0:
                    u = D[:, -1] / lam
                    r["maximum |w'u - 1|"] = float(np.max(np.abs(s_t["w"] @ u - 1)))
                    r["maximum |Fu - u|"] = float(np.max(np.abs(s_t["F"] @ u - u)))
                    inv_bc, inv_t = bc_inv(s_bc["fitted"], lam), sbc_inv(s_t["fitted"], lam)
                    r["maximum relative difference of the fitted values in the data space"] = float(
                        np.max(np.abs(inv_t - inv_bc) / np.abs(inv_bc)))
                    inv_bc, inv_t = bc_inv(s_bc["fc"], lam), sbc_inv(s_t["fc"], lam)
                    r["maximum relative difference of the forecasts in the data space"] = float(
                        np.max(np.abs(inv_t - inv_bc) / np.abs(inv_bc)))
                for var, v in r.items():
                    out.append({"variable": var, "value": v, "conditions": cond})
            except Exception as e:  # report, do not hide
                out.append({"variable": "case failed", "value": 1.0, "conditions": {**cond, "error": repr(e)[:150]}})
    return out


def predicted(spec_name, names, B, k, lam):
    """The shift of the cell predicted by u: level by lambda; for AR(1) with a constant, the pre-sample
    state by phi*lambda and the constant by (1 - phi)*lambda (None elsewhere: NaN)."""
    n = names[k]
    if n == "level":
        return lam
    if spec_name == "AR(1) with constant":
        phi = B[names.index("phi1[1]")]
        if n == "constant":
            return (1 - phi) * lam
        if n.startswith("ARIMAState"):
            return phi * lam
    return float("nan")


if __name__ == "__main__":
    tasks = [(s, i, "big", None) for s in SPECS for i in INITIALS]
    tasks += [(s, i, "small", None) for s in ("ETS(A,N,N)", "ETS(A,A,A)", "AR(1) with constant", "ARIMA(1,1,1)",
                                              "ETSX(A,N,N)") for i in INITIALS]
    tasks += [(s, i, "big", e) for s, es in EXTRA.items() for e in es for i in ("backcasting", "optimal")]
    with Pool(4) as p:
        res = p.map(run_case, tasks, chunksize=1)
    results = [r for part in res for r in part]
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
    print(len(results), "results")
