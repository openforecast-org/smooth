"""Where the differences between TBATS fitted with the Box-Cox (BC) and the shifted Box-Cox (SBC) transform
arise: each pair is fitted with BC (estimated), with SBC (estimated), and with SBC evaluated once at the BC
estimates. New series: seeds 16 to 30 of the processes of compare.py; fixed structure only.
Results go to $CLAIMSET_RESULTS, the pairs to $CLAIMSET_RUN_DIR/pairs.csv."""

import csv
import itertools
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import smooth
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(__file__))
import compare as cp  # noqa: E402

SEEDS = range(16, 31)
LAMBDAS = cp.LAMBDAS + (None,)


def fit(scenario, seed, lam, initial, transform, at=None):
    """One fit; with `at` (the BC fit), one evaluation at its estimates."""
    cp.st.box_cox, cp.st.box_cox_inverse = cp.TRANSFORMS[transform]
    kwargs = cp.arguments(scenario, lam, initial, "fixed")
    if at is not None:
        kwargs.update(distribution=at["distribution"], nlopt_kwargs={"B": at["coef"], "maxeval": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smooth.TBATS(**kwargs).fit(cp.series(scenario, seed))
        forecast = np.asarray(model.predict(h=cp.H).mean, dtype=float)
    return {"loglik": float(model.loglik), "sigma": float(model.sigma),
            "fitted": np.asarray(model.fitted, dtype=float), "errors": np.asarray(model.residuals, dtype=float),
            "forecast": forecast, "name": model.model_name, "lambda": float(model.lambda_),
            "coef": np.asarray(model.coef, dtype=float), "distribution": model.distribution_}


def pair(task):
    """The two maximum relative differences of a pair: at identical parameters and after estimation."""
    scenario, seed, lam, initial = task
    row = {"scenario": scenario, "seed": seed, "lambda": "estimated" if lam is None else str(lam),
           "initial": initial}
    try:
        base = fit(scenario, seed, lam, initial, "BC")
        estimated = fit(scenario, seed, lam, initial, "SBC")
        identical = fit(scenario, seed, lam, initial, "SBC", at=base)
    except Exception as error:  # a failed fit is a result of the pair
        return {**row, "failed": repr(error)}
    y = cp.series(scenario, seed)
    at_b = max(cp.differences(y, base, identical)[m] for m in cp.IDENTITY)
    after = max(cp.differences(y, base, estimated)[m] for m in cp.IDENTITY)
    failed = "" if np.isfinite(at_b) and np.isfinite(after) else "values missing in one fit"
    return {**row, "failed": failed, "identical parameters": at_b, "after estimation": after}


def log_ratio(after, at_b):
    """log(after / at_b); a zero against a positive value counts as that value's side, two zeros as 0."""
    if after == at_b == 0:
        return 0.0
    if 0 in (after, at_b):
        return np.inf if after > 0 else -np.inf
    return float(np.log(after / at_b))


def sign_test(signs, hypothesis):
    """Exact binomial sign test over the non-zero signs, one-sided each way."""
    positive, negative = sum(s > 0 for s in signs), sum(s < 0 for s in signs)
    n = positive + negative
    out = [{"variable": "series excluded by ties", "value": len(signs) - n,
            "conditions": {"hypothesis": hypothesis}},
           {"variable": "series with a positive sign", "value": positive,
            "conditions": {"hypothesis": hypothesis}},
           {"variable": "series with a negative sign", "value": negative,
            "conditions": {"hypothesis": hypothesis}}]
    for sides in ("greater", "less"):
        p = binomtest(positive, n, 0.5, alternative=sides).pvalue if n else 1.0
        out.append({"variable": "sign test p-value", "value": float(p),
                    "conditions": {"hypothesis": hypothesis, "sides": sides}})
    return out


def results(rows):
    ok = [r for r in rows if not r["failed"]]
    one_failed = len(rows) - len(ok)
    out = [{"variable": "maximum relative difference", "value": max(r["identical parameters"] for r in ok),
            "conditions": {"comparison": "SBC at BC parameters vs BC"}},
           {"variable": "units where only one transform failed", "value": one_failed,
            "conditions": {"comparison": "SBC at BC parameters vs BC"}},
           {"variable": "maximum relative difference", "value": max(r["after estimation"] for r in ok),
            "conditions": {"comparison": "SBC vs BC"}},
           {"variable": "pairs compared", "value": len(ok), "conditions": {"comparison": "SBC vs BC"}}]
    for initial in cp.INITIALS:
        for key in ("identical parameters", "after estimation"):
            values = [r[key] for r in ok if r["initial"] == initial]
            out += [{"variable": f"{stat} relative difference by initialisation", "value": float(f(values)),
                     "conditions": {"initial": initial, "fit": key}}
                    for stat, f in (("maximum", np.max), ("median", np.median))]
            out.append({"variable": "share of pairs identical to the last bit", "value": float(np.mean(
                np.asarray(values) == 0)), "conditions": {"initial": initial, "fit": key}})
    series = {}
    for r in ok:
        series.setdefault((r["scenario"], r["seed"]), []).append(r)
    h9 = [int(np.sign(np.median([log_ratio(r["after estimation"], r["identical parameters"]) for r in rs])))
          for rs in series.values()]
    h10 = [int(np.sign(max(r["after estimation"] for r in rs if r["initial"] == "optimal")
                       - max(r["after estimation"] for r in rs if r["initial"] == "backcasting")))
           for rs in series.values()]
    return out + sign_test(h9, "H9") + sign_test(h10, "H10")


def main():
    tasks = list(itertools.product(cp.SCENARIOS, SEEDS, LAMBDAS, cp.INITIALS))
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        rows = pool.map(pair, tasks, chunksize=2)
    with open(os.path.join(os.environ.get("CLAIMSET_RUN_DIR", "."), "pairs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "seed", "lambda", "initial", "failed",
                                               "identical parameters", "after estimation"])
        writer.writeheader()
        writer.writerows(rows)
    out = results(rows)
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    for entry in out:
        print(entry["variable"], entry["conditions"], entry["value"])


if __name__ == "__main__":
    main()
