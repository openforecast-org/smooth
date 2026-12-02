"""Independent recomputation of E1's tables and results from pairs.csv."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

PAIRS = "claimset/tbats-boxcox-shift/lab/runs/RN1/pairs.csv"
df = pd.read_csv(PAIRS)
out = []


def add(variable, value, **cond):
    out.append({"variable": variable, "value": float(value), "conditions": cond})


margins = {"d loglik": 0.01, "d sigma": 0.001, "d forecast 1": 0.01}
alpha = 0.01
print("rows", len(df), df["failed"].value_counts().to_dict())
for kind in ("fixed", "estimated"):
    sub = df[(df["lambda"] == "estimated") == (kind == "estimated")]
    ok = sub[sub["failed"] == "none"]
    add("pairs", len(sub), lambda_kind=kind)
    add("pairs failed", (sub["failed"] != "none").sum(), lambda_kind=kind)
    for m in ("loglik", "fitted", "errors", "forecast", "all"):
        add("max relative difference", ok[m].max(), lambda_kind=kind, measure=m)
    add("pairs with different model", (~ok["same model"]).sum(), lambda_kind=kind)
    add("max abs lambda diff", (ok["lambda SBC"] - ok["lambda BC"]).abs().max(), lambda_kind=kind)
    # per-initial maxima (T3)
    for ini in ("backcasting", "optimal"):
        s = ok[ok["initial"] == ini]
        add("max relative difference all by initial", s["all"].max(), lambda_kind=kind, initial=ini, n=len(s))
    # divergence recomputed from the raw differences
    div = (ok["d loglik"].abs() > 0.01) | (ok["d sigma"].abs() > 0.001) | (ok["d forecast 1"].abs() > 0.01)
    ok = ok.assign(div=div)
    add("divergent pairs recomputed", div.sum(), lambda_kind=kind)
    add("divergent flag in csv", sub["divergent"].sum(), lambda_kind=kind)
    per = ok.groupby(["scenario", "seed"])
    k = int((per["div"].any()).sum() + 0)
    n = per.ngroups
    # series with a one-failed pair would also count; none here
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha, k, n - k + 1)
    up = 1.0 if k == n else stats.beta.ppf(1 - alpha, k + 1, n - k)
    add("share divergent", k / n, lambda_kind=kind, n=n, lower=lo, upper=up)
    res = {}
    for m, d in margins.items():
        x = per[m].mean().to_numpy()
        mean, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        p = max(stats.t.sf((mean + d) / se, len(x) - 1), stats.t.cdf((mean - d) / se, len(x) - 1))
        h = stats.t.ppf(1 - alpha, len(x) - 1) * se
        add("mean paired difference", mean, lambda_kind=kind, measure=m, lower=mean - h, upper=mean + h, n=len(x))
        add("TOST p", p, lambda_kind=kind, measure=m)
        res[m] = (p, mean - h, mean + h)
    # decision rules
    m_all = ok["all"].max()
    onefail = (sub["failed"] == "one").sum()
    c_id = m_all <= 1e-6 and onefail == 0
    c_eq = all(res[m][0] < alpha for m in margins) and up < 0.05
    add("rule identity (C1/C2) supported", c_id, lambda_kind=kind)
    add("rule equivalence (C3/C4) supported", c_eq, lambda_kind=kind)
    print(kind, "m_all", m_all, "upper", up, {m: res[m] for m in res})

for r in out:
    print(r["variable"], r["conditions"], r["value"])
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    json.dump(out, open(path, "w"))
