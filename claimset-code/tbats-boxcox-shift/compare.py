"""The same TBATS fitted with the Box-Cox transform (BC) and the shifted Box-Cox
(SBC: (y^lambda - 1)/lambda + lambda, the identity at lambda=1): are the fits
identical, and if not, statistically indistinguishable?

A pair is a series, a value of lambda (fixed, or estimated), an initialisation and a
structure (selected by default, or fixed), fitted with BC and with SBC. Results go to
$CLAIMSET_RESULTS, the pairs to $CLAIMSET_RUN_DIR/pairs.csv."""

import csv
import itertools
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import smooth
from scipy import stats
from smooth.adam_general.core.tbats import structure as st

N, BURN, H, SEEDS = 120, 60, 12, range(1, 16)
LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
INITIALS = ("backcasting", "optimal")
STRUCTURES = ("selected", "fixed")
IDENTITY = ("loglik", "fitted", "errors", "forecast")
TESTED = {"loglik": 0.01, "sigma": 0.001, "forecast 1": 0.01}  # the margins delta
ALPHA, PI0 = 0.01, 0.05
SEASON = list(1 + 0.2 * np.sin(2 * np.pi * np.arange(12) / 12))
ETS = {"randomizer": "rlnorm", "meanlog": 0, "sdlog": 0.02, "obs": N, "frequency": 12}
ARMA = {"randomizer": "rnorm", "mean": 0, "sd": 3, "obs": N + BURN, "frequency": 12}
BC, BC_INV = st.box_cox, st.box_cox_inverse


def sbc(y, lam):
    return np.array(y, dtype=float) if lam == 1 else BC(y, lam) + lam


def sbc_inv(z, lam):
    return np.array(z, dtype=float) if lam == 1 else BC_INV(np.asarray(z) - lam, lam)


TRANSFORMS = {"BC": (BC, BC_INV), "SBC": (sbc, sbc_inv)}

# The data-generating processes: (simulator, its arguments, the fixed structure)
SCENARIOS = {
    "ETS(M,N,N)": (smooth.sim_es, {"model": "MNN", "persistence": [0.1], "initial": [100], **ETS},
                   {"lags": [1], "trend": "none"}),
    "ETS(M,Md,N)": (smooth.sim_es, {"model": "MMdN", "persistence": [0.1, 0.01], "phi": 0.95,
                                    "initial": [100, 1.005], **ETS},
                    {"lags": [1], "trend": "damped"}),
    "ETS(M,N,M)": (smooth.sim_es, {"model": "MNM", "persistence": [0.1, 0.05], "initial": [100],
                                   "initial_season": SEASON, **ETS},
                   {"lags": [1, 12], "trend": "none", "harmonics": [1]}),
    "ETS(M,Md,M)": (smooth.sim_es, {"model": "MMdM", "persistence": [0.1, 0.01, 0.05], "phi": 0.95,
                                    "initial": [100, 1.005], "initial_season": SEASON, **ETS},
                    {"lags": [1, 12], "trend": "damped", "harmonics": [1]}),
    "ARMA(1,1)": (smooth.sim_ssarima, {"orders": {"ar": 1, "i": 0, "ma": 1}, "constant": 23.08,
                                       "arma": {"ar": [0.7], "ma": [0.3]}, **ARMA},
                  {"lags": [1], "trend": "none", "orders": {"ar": 1, "ma": 1, "select": False}}),
    "ARMA(2,1)": (smooth.sim_ssarima, {"orders": {"ar": 2, "i": 0, "ma": 1}, "constant": 23.08,
                                       "arma": {"ar": [0.5, 0.2], "ma": [0.3]}, **ARMA},
                  {"lags": [1], "trend": "none", "orders": {"ar": 2, "ma": 1, "select": False}}),
}


def series(scenario, seed):
    """A series of N observations: the ARMA ones after a burn-in of BURN."""
    simulator, kwargs, _ = SCENARIOS[scenario]
    data = simulator(seed=1000 * list(SCENARIOS).index(scenario) + seed, **kwargs).data
    return np.ravel(np.asarray(data, dtype=float))[-N:]


def arguments(scenario, lam, initial, structure):
    fixed = SCENARIOS[scenario][2]
    kwargs = {"lags": fixed["lags"], "lambda_bc": lam, "initial": initial}
    if structure == "fixed":
        kwargs.update(fixed)
        kwargs.setdefault("orders", {"ar": 0, "ma": 0, "select": False})
    return kwargs


def fit(task):
    """One fit of a pair with one transform."""
    scenario, seed, lam, initial, structure, transform = task
    st.box_cox, st.box_cox_inverse = TRANSFORMS[transform]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = smooth.TBATS(**arguments(scenario, lam, initial, structure))
            model.fit(series(scenario, seed))
            forecast = np.asarray(model.predict(h=H).mean, dtype=float)
        return task, {
            "loglik": float(model.loglik),
            "sigma": float(model.sigma),
            "fitted": np.asarray(model.fitted, dtype=float),
            "errors": np.asarray(model.residuals, dtype=float),
            "forecast": forecast,
            "name": model.model_name,
            "lambda": float(model.lambda_),
        }
    except Exception as error:  # a failed fit is a result of the pair
        return task, {"error": repr(error)}


def gap(a, b):
    """The largest absolute difference; infinite where only one is missing."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    return float(np.nanmax(np.abs(a - b))) if np.any(~np.isnan(a)) else 0.0


def differences(y, base, other):
    """The relative differences of the identity check and the signed differences
    of the tests, the data-scale ones standardised by the residual sd of BC."""
    sigma_y = np.sqrt(np.nanmean((y - base["fitted"]) ** 2))
    return {
        "loglik": abs(other["loglik"] - base["loglik"]) / max(1, abs(base["loglik"])),
        "fitted": gap(other["fitted"], base["fitted"]) / sigma_y,
        "errors": gap(other["errors"], base["errors"]) / np.nanstd(base["errors"]),
        "forecast": gap(other["forecast"], base["forecast"]) / sigma_y,
        "d loglik": other["loglik"] - base["loglik"],
        "d sigma": np.log(other["sigma"] / base["sigma"]),
        "d forecast 1": (other["forecast"][0] - base["forecast"][0]) / sigma_y,
    }


def tasks():
    lambdas = LAMBDAS + (None,)
    return list(itertools.product(SCENARIOS, SEEDS, lambdas, INITIALS, STRUCTURES, TRANSFORMS))


def pairs(fits):
    """One row per pair."""
    rows = []
    for task, out in fits.items():
        scenario, seed, lam, initial, structure, transform = task
        if transform == "BC":
            continue
        base = fits[task[:5] + ("BC",)]
        row = {"scenario": scenario, "seed": seed, "lambda": "estimated" if lam is None else str(lam),
               "initial": initial, "structure": structure}
        failed = ("error" in out) + ("error" in base)
        if failed == 0:
            row.update(differences(series(scenario, seed), base, out))
            row["all"] = max(row[m] for m in IDENTITY)
            # Values missing in only one fit: a failure of that fit
            failed = int(not np.isfinite(row["all"]))
            row["same model"] = out["name"] == base["name"]
            row["lambda BC"], row["lambda SBC"] = base["lambda"], out["lambda"]
            row["divergent"] = failed == 1 or any(abs(row["d " + m]) > d for m, d in TESTED.items())
        row["failed"] = ("none", "one", "both")[failed]
        row["divergent"] = row.get("divergent", False) or failed == 1
        rows.append(row)
    return rows


def result(variable, value, interval=None, **conditions):
    keys = {"comparison": "SBC vs BC", "lambda": "all", "initial": "all",
            "structure": "all", "scenario": "all", "measure": "all"}
    entry = {"variable": variable, "value": value, "conditions": {**keys, **conditions}}
    if interval is not None:
        entry["interval"] = {"level": 1 - 2 * ALPHA, "lower": interval[0], "upper": interval[1]}
    return entry


def group(rows, lam_kind, **conditions):
    estimated = lam_kind == "estimated"
    return [r for r in rows if (r["lambda"] == "estimated") == estimated
            and all(r[k] == v for k, v in conditions.items())]


def identity(rows, lam_kind, **conditions):
    """The results of the identity check over a group of pairs."""
    chosen = group(rows, lam_kind, **conditions)
    ok = [r for r in chosen if r["failed"] == "none"]
    labels = {"lambda": lam_kind, **conditions}
    out = [result("pairs compared", len(ok), **labels),
           result("units where only one transform failed",
                  sum(r["failed"] == "one" for r in chosen), **labels),
           result("pairs excluded by both failed", sum(r["failed"] == "both" for r in chosen), **labels)]
    if ok:
        out += [result("maximum relative difference", max(r[m] for r in ok), **labels, measure=m)
                for m in IDENTITY]
        out.append(result("maximum relative difference", max(r["all"] for r in ok), **labels))
        out.append(result("pairs with a different model", sum(not r["same model"] for r in ok), **labels))
        out.append(result("maximum absolute difference in lambda",
                          max(abs(r["lambda SBC"] - r["lambda BC"]) for r in ok), **labels))
    return out


def tost(x, delta):
    """The p-value of the two one-sided t-tests against +-delta and the
    1 - 2*ALPHA confidence interval of the mean."""
    n, mean, se = len(x), float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))
    if se == 0:
        return (0.0 if abs(mean) < delta else 1.0), (mean, mean)
    p = max(stats.t.sf((mean + delta) / se, n - 1), stats.t.cdf((mean - delta) / se, n - 1))
    half = stats.t.ppf(1 - ALPHA, n - 1) * se
    return float(p), (mean - half, mean + half)


def clopper_pearson(k, n):
    """The one-sided 1 - ALPHA lower and upper bounds of a binomial share."""
    lower = 0.0 if k == 0 else float(stats.beta.ppf(ALPHA, k, n - k + 1))
    upper = 1.0 if k == n else float(stats.beta.ppf(1 - ALPHA, k + 1, n - k))
    return lower, upper


def tests(rows, lam_kind):
    """The tests over the series: their mean differences, and divergent series."""
    chosen = [r for r in group(rows, lam_kind) if r["failed"] != "both"]
    by_series = {}
    for r in chosen:
        by_series.setdefault((r["scenario"], r["seed"]), []).append(r)
    out = []
    for m, delta in TESTED.items():
        ok = [[r["d " + m] for r in rs if r["failed"] == "none"] for rs in by_series.values()]
        means = [np.mean(d) for d in ok if d]
        p, ci = tost(np.asarray(means), delta)
        out.append(result("TOST p-value", p, **{"lambda": lam_kind, "measure": m}))
        out.append(result("mean paired difference", float(np.mean(means)), ci,
                          **{"lambda": lam_kind, "measure": m}))
    k, n = sum(any(r["divergent"] for r in rs) for rs in by_series.values()), len(by_series)
    out.append(result("share of divergent series", k / n, clopper_pearson(k, n), **{"lambda": lam_kind}))
    out.append(result("series tested", n, **{"lambda": lam_kind}))
    return out


def results(rows):
    out = []
    for lam_kind in ("fixed", "estimated"):
        out += identity(rows, lam_kind) + tests(rows, lam_kind)
        breakdowns = [("initial", INITIALS), ("structure", STRUCTURES), ("scenario", list(SCENARIOS))]
        if lam_kind == "fixed":
            breakdowns.append(("lambda", [str(lam) for lam in LAMBDAS]))
        for key, values in breakdowns:
            for value in values:
                out += identity(rows, lam_kind, **{key: value})
    return out


def main():
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        fits = dict(pool.map(fit, tasks(), chunksize=4))
    rows = pairs(fits)
    fields = ["scenario", "seed", "lambda", "initial", "structure", "failed", *IDENTITY, "all",
              "d loglik", "d sigma", "d forecast 1", "divergent", "same model", "lambda BC", "lambda SBC"]
    with open(os.path.join(os.environ.get("CLAIMSET_RUN_DIR", "."), "pairs.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    out = results(rows)
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    for entry in out:
        others = {k: v for k, v in entry["conditions"].items() if k not in ("lambda", "measure")}
        if set(others.values()) == {"all", "SBC vs BC"}:
            print(entry["variable"], entry["conditions"]["lambda"], entry["conditions"]["measure"],
                  entry["value"], entry.get("interval", ""))


if __name__ == "__main__":
    main()
