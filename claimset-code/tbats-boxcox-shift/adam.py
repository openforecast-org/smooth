"""ADAM (and greybox's ALM for the regressions) on transformed data: each model fitted to the Box-Cox (BC) and to the shifted Box-Cox (SBC)
transform of a positive series, its fitted values and forecasts transformed back. With `explore`, the toy
check on one series (seed 99, lambda 0.5); otherwise the planned run on seeds 31 to 45.
Results go to $CLAIMSET_RESULTS, the pairs to $CLAIMSET_RUN_DIR/pairs.csv."""

import csv
import itertools
import json
import os
import sys
import warnings
from multiprocessing import Pool

import greybox
import numpy as np
import smooth

sys.path.insert(0, os.path.dirname(__file__))
import compare as cp  # noqa: E402

ARMA = {"ar": 1, "i": 0, "ma": 1}
MODELS = {  # name: (ADAM arguments, or None for an ALM regression; regressor design; H5's direction u)
    "ETS(A,N,N)": ({"model": "ANN"}, None, True),
    "ETS(A,Ad,A)": ({"model": "AAdA", "lags": [1, 12]}, None, True),
    "ARIMA(0,1,1)": ({"model": "NNN", "orders": {"ar": 0, "i": 1, "ma": 1}}, None, True),
    "ARMA(1,1) with a constant": ({"model": "NNN", "orders": ARMA, "constant": True}, None, True),
    "regression with an intercept": (None, "intercept", True),
    "ARMA(1,1) without a constant": ({"model": "NNN", "orders": ARMA, "constant": False}, None, False),
    "AR(1) without a constant": ({"model": "NNN", "orders": {"ar": 1, "i": 0, "ma": 0}, "constant": False},
                                 None, False),
    "regression without an intercept": (None, "no intercept", False),
}
TRANSFORMS = {"BC": (cp.BC, cp.BC_INV), "SBC": (cp.sbc, cp.sbc_inv)}


def regressor(scenario, seed):
    rng = np.random.default_rng(7000 + 1000 * list(cp.SCENARIOS).index(scenario) + seed)
    return rng.normal(size=(cp.N + cp.H, 1))


def fit(scenario, seed, lam, initial, name, transform):
    """One fit; the regressions are ALM fits (by likelihood, normal errors), with or without a column of
    ones, the same for both initialisations, which they do not have."""
    kwargs, design, _ = MODELS[name]
    forward, inverse = TRANSFORMS[transform]
    z = forward(cp.series(scenario, seed), lam)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kwargs is None:
            x = regressor(scenario, seed)
            X = np.column_stack([np.ones(len(x)), x]) if design == "intercept" else x
            model = greybox.ALM(distribution="dnorm").fit(X[:cp.N], z)
            mean = model.predict(X[cp.N:]).mean
        else:
            model = smooth.ADAM(initial=initial, **kwargs).fit(z)
            mean = model.predict(h=cp.H).mean
    return {"loglik": float(model.loglik),
            "fitted": inverse(np.asarray(model.fitted, dtype=float).ravel(), lam),
            "errors": np.asarray(model.residuals, dtype=float).ravel(),
            "forecast": inverse(np.asarray(mean, dtype=float).ravel(), lam)}


def pair(task):
    scenario, seed, lam, initial, name = task
    row = {"scenario": scenario, "seed": seed, "lambda": str(lam), "initial": initial, "model": name,
           "direction": MODELS[name][2]}
    try:
        base, other = (fit(scenario, seed, lam, initial, name, t) for t in TRANSFORMS)
    except Exception as error:  # a failed fit is a result of the pair
        return {**row, "failed": repr(error)}
    d = cp.differences(cp.series(scenario, seed), base, other)
    value = max(d[m] for m in cp.IDENTITY)
    return {**row, "failed": "" if np.isfinite(value) else "values missing in one fit", "difference": value}


def results(rows):
    out = []
    groups = {"with the direction u": True, "without the direction u": False}
    for (label, direction), initial in itertools.product(groups.items(), cp.INITIALS):
        chosen = [r for r in rows if r["direction"] == direction and r["initial"] == initial
                  and (direction or r["lambda"] != "0.0")]
        ok = [r for r in chosen if not r["failed"]]
        cond = {"models": label, "initial": initial}
        out += [{"variable": "maximum relative difference", "value": max(r["difference"] for r in ok),
                 "conditions": cond},
                {"variable": "share of pairs differing by more than 1e-6",
                 "value": float(np.mean([r["difference"] > 1e-6 for r in ok])), "conditions": cond},
                {"variable": "units where only one transform failed", "value": len(chosen) - len(ok),
                 "conditions": cond},
                {"variable": "pairs compared", "value": len(ok), "conditions": cond}]
    for name, initial in itertools.product(MODELS, cp.INITIALS):
        ok = [r for r in rows if r["model"] == name and r["initial"] == initial and not r["failed"]]
        out.append({"variable": "maximum relative difference by model", "value": max(r["difference"] for r in ok),
                    "conditions": {"model": name, "initial": initial}})
    return out


def main(explore):
    if explore:
        tasks = list(itertools.product(["ETS(M,N,M)"], [99], [0.5], cp.INITIALS, MODELS))
    else:
        tasks = list(itertools.product(cp.SCENARIOS, range(31, 46), cp.LAMBDAS, cp.INITIALS, MODELS))
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        rows = pool.map(pair, tasks, chunksize=4)
    with open(os.path.join(os.environ.get("CLAIMSET_RUN_DIR", "."), "pairs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "seed", "lambda", "initial", "model", "direction",
                                               "failed", "difference"])
        writer.writeheader()
        writer.writerows(rows)
    out = rows_to_results(rows, explore)
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    for entry in out:
        print(entry["variable"], entry["conditions"], entry["value"])


def rows_to_results(rows, explore):
    if explore:
        return [{"variable": "maximum relative difference by model", "value": r["difference"],
                 "conditions": {"model": r["model"], "initial": r["initial"]}} for r in rows if not r["failed"]]
    return results(rows)


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "explore")
