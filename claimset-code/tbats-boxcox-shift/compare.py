"""The same TBATS fitted with the Box-Cox transform (BC), the shifted Box-Cox
(SBC: (y^lambda - 1)/lambda + lambda, the identity at lambda=1) and the Box-Cox with
the identity at lambda=1 only (IBC): the differences in the log-likelihood, the
fitted values, the errors and the point forecasts, unit by unit.

A unit is a series, a value of lambda (fixed, or estimated), an initialisation and a
structure (selected by default, or fixed). Results go to $CLAIMSET_RESULTS, the
units to $CLAIMSET_RUN_DIR/units.csv."""

import csv
import itertools
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import smooth
from smooth.adam_general.core.tbats import structure as st

N, H = 120, 12
SEEDS = range(1, 11)
TYPES = ("level", "seasonal", "trend-seasonal")
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
INITIALS = ("backcasting", "optimal")
STRUCTURES = ("selected", "fixed")
MEASURES = ("loglik", "fitted", "errors", "forecast")
BC, BC_INV = st.box_cox, st.box_cox_inverse


def sbc(y, lam):
    return np.array(y, dtype=float) if lam == 1 else BC(y, lam) + lam


def sbc_inv(z, lam):
    return np.array(z, dtype=float) if lam == 1 else BC_INV(np.asarray(z) - lam, lam)


def ibc(y, lam):
    return np.array(y, dtype=float) if lam == 1 else BC(y, lam)


def ibc_inv(z, lam):
    return np.array(z, dtype=float) if lam == 1 else BC_INV(z, lam)


TRANSFORMS = {"BC": (BC, BC_INV), "SBC": (sbc, sbc_inv), "IBC": (ibc, ibc_inv)}


def series(kind, seed):
    """A positive series: a random-walk level in logs, a seasonal pattern of period
    12 and a trend, by kind, times 100."""
    rng = np.random.default_rng(1000 * TYPES.index(kind) + seed)
    t = np.arange(N)
    log_y = np.cumsum(rng.normal(0, 0.03, N)) + rng.normal(0, 0.05, N)
    if kind != "level":
        log_y += 0.3 * np.sin(2 * np.pi * t / 12) + 0.1 * np.cos(4 * np.pi * t / 12)
    if kind == "trend-seasonal":
        log_y += 0.01 * t
    return 100 * np.exp(log_y)


def arguments(kind, lam, initial, structure):
    kwargs = {"lags": [1] if kind == "level" else [1, 12], "lambda_bc": lam}
    kwargs["initial"] = initial
    if structure == "fixed":
        kwargs["trend"] = "additive" if kind == "trend-seasonal" else "none"
        kwargs["orders"] = {"ar": 0, "ma": 0, "select": False}
        kwargs["harmonics"] = None if kind == "level" else [2]
    return kwargs


def fit(task):
    """One fit of a unit with one transform."""
    kind, seed, lam, initial, structure, transform = task
    st.box_cox, st.box_cox_inverse = TRANSFORMS[transform]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smooth.TBATS(**arguments(kind, lam, initial, structure))
            model.fit(series(kind, seed))
            forecast = np.asarray(model.predict(h=H).mean, dtype=float)
        return task, {
            "loglik": float(model.loglik),
            "fitted": np.asarray(model.fitted, dtype=float),
            "errors": np.asarray(model.residuals, dtype=float),
            "forecast": forecast,
            "name": model.model_name,
            "lambda": float(model.lambda_),
        }
    except Exception as error:  # a failed fit is a result of the unit
        return task, {"error": repr(error)}


def gap(a, b):
    """The largest absolute difference; infinite where only one is missing."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    return float(np.nanmax(np.abs(a - b))) if np.any(~np.isnan(a)) else 0.0


def compare(y, base, other):
    """The relative differences of the four measures."""
    scale = np.mean(y)
    return {
        "loglik": abs(other["loglik"] - base["loglik"]) / max(1, abs(base["loglik"])),
        "fitted": gap(other["fitted"], base["fitted"]) / scale,
        "errors": gap(other["errors"], base["errors"]) / np.nanstd(base["errors"]),
        "forecast": gap(other["forecast"], base["forecast"]) / scale,
    }


def tasks():
    fixed = itertools.product(TYPES, SEEDS, LAMBDAS, INITIALS, STRUCTURES, ("BC", "SBC"))
    estimated = itertools.product(
        TYPES, SEEDS, (None,), INITIALS, STRUCTURES, ("BC", "SBC", "IBC")
    )
    return list(fixed) + list(estimated)


def units(fits):
    """One row per unit and compared transform."""
    rows = []
    for task, out in fits.items():
        kind, seed, lam, initial, structure, transform = task
        if transform == "BC":
            continue
        base = fits[task[:5] + ("BC",)]
        row = {"comparison": f"{transform} vs BC", "series": kind, "seed": seed,
               "lambda": "estimated" if lam is None else str(lam),
               "initial": initial, "structure": structure}
        failed = ("error" in out) + ("error" in base)
        row["failed"] = {0: "none", 1: "one", 2: "both"}[failed]
        if failed == 0:
            row.update(compare(series(kind, seed), base, out))
            row["all"] = max(row[m] for m in MEASURES)
            # Values missing in only one fit: a failure of that fit
            row["failed"] = "one" if np.isinf(row["all"]) else "none"
            row["same model"] = out["name"] == base["name"]
            row["lambda difference"] = abs(out["lambda"] - base["lambda"])
            row["lambda BC"] = base["lambda"]
        rows.append(row)
    return rows


def result(variable, value, **conditions):
    keys = {"comparison": "all", "lambda": "all", "initial": "all",
            "structure": "all", "series": "all", "measure": "all"}
    return {"variable": variable, "value": value, "conditions": {**keys, **conditions}}


def summarise(rows, comparison, lam_kind, **conditions):
    """The results of a group of units: by lambda kind and the given conditions."""
    group = [r for r in rows if r["comparison"] == comparison
             and (r["lambda"] == "estimated") == (lam_kind == "estimated")
             and all(r[k] == v for k, v in conditions.items())]
    ok = [r for r in group if r["failed"] == "none"]
    labels = {"comparison": comparison, "lambda": lam_kind, **conditions}
    out = [result("units compared", len(ok), **labels),
           result("units where only one transform failed",
                  sum(r["failed"] == "one" for r in group), **labels),
           result("units excluded by both failed",
                  sum(r["failed"] == "both" for r in group), **labels)]
    if ok:
        out += [result("maximum relative difference", max(r[m] for r in ok),
                       **labels, measure=m) for m in MEASURES]
        out.append(result("maximum relative difference", max(r["all"] for r in ok), **labels))
        out.append(result("units with a different model", sum(not r["same model"] for r in ok), **labels))
        out.append(result("maximum absolute difference in lambda",
                          max(r["lambda difference"] for r in ok), **labels))
    return out


def results(rows):
    out = []
    for comparison, lam_kind in (("SBC vs BC", "fixed"), ("SBC vs BC", "estimated"),
                                 ("IBC vs BC", "estimated")):
        out += summarise(rows, comparison, lam_kind)
        breakdowns = [("initial", INITIALS), ("structure", STRUCTURES), ("series", TYPES)]
        if lam_kind == "fixed":
            breakdowns.append(("lambda", [str(lam) for lam in LAMBDAS]))
        for key, values in breakdowns:
            for value in values:
                out += summarise(rows, comparison, lam_kind, **{key: value})
    return out


def main():
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        fits = dict(pool.map(fit, tasks(), chunksize=4))
    rows = units(fits)
    run_dir = os.environ.get("CLAIMSET_RUN_DIR", ".")
    fields = ["comparison", "series", "seed", "lambda", "initial", "structure", "failed",
              *MEASURES, "all", "same model", "lambda difference", "lambda BC"]
    with open(os.path.join(run_dir, "units.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    out = results(rows)
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    for entry in out:
        if entry["conditions"]["measure"] == "all" and entry["variable"] == "maximum relative difference":
            print(entry["conditions"], entry["value"])


if __name__ == "__main__":
    main()
