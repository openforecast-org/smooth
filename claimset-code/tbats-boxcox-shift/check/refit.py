"""Independent refit of a random sample of pairs, one per cell of scenario x lambda kind x
initial x structure (48 pairs), compared with pairs.csv."""
import itertools
import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import smooth
from smooth.adam_general.core.tbats import structure as st

ORIG_BC, ORIG_INV = st.box_cox, st.box_cox_inverse
SEASON = 1 + 0.2 * np.sin(2 * np.pi * np.arange(12) / 12)
LN = dict(randomizer="rlnorm", meanlog=0, sdlog=0.02, obs=120, frequency=12)
AR = dict(randomizer="rnorm", mean=0, sd=3, obs=180, frequency=12)
SC = {  # name: (simulator, kwargs, fit kwargs when structure fixed)
    "ETS(M,N,N)": (smooth.sim_es, dict(model="MNN", persistence=[0.1], initial=[100], **LN),
                   dict(lags=[1], trend="none")),
    "ETS(M,Md,N)": (smooth.sim_es, dict(model="MMdN", persistence=[0.1, 0.01], phi=0.95, initial=[100, 1.005], **LN),
                    dict(lags=[1], trend="damped")),
    "ETS(M,N,M)": (smooth.sim_es, dict(model="MNM", persistence=[0.1, 0.05], initial=[100],
                                       initial_season=list(SEASON), **LN),
                   dict(lags=[1, 12], trend="none", harmonics=[1])),
    "ETS(M,Md,M)": (smooth.sim_es, dict(model="MMdM", persistence=[0.1, 0.01, 0.05], phi=0.95, initial=[100, 1.005],
                                        initial_season=list(SEASON), **LN),
                    dict(lags=[1, 12], trend="damped", harmonics=[1])),
    "ARMA(1,1)": (smooth.sim_ssarima, dict(orders=dict(ar=1, i=0, ma=1), constant=23.08,
                                           arma=dict(ar=[0.7], ma=[0.3]), **AR),
                  dict(lags=[1], trend="none", orders=dict(ar=1, ma=1, select=False))),
    "ARMA(2,1)": (smooth.sim_ssarima, dict(orders=dict(ar=2, i=0, ma=1), constant=23.08,
                                           arma=dict(ar=[0.5, 0.2], ma=[0.3]), **AR),
                  dict(lags=[1], trend="none", orders=dict(ar=2, ma=1, select=False))),
}
NAMES = list(SC)


def data(name, seed):
    sim, kw, _ = SC[name]
    y = np.ravel(np.asarray(sim(seed=1000 * NAMES.index(name) + seed, **kw).data, dtype=float))
    return y[-120:]


def shifted(z_or_y, lam, inverse):  # definition D2, written from the claimset
    x = np.asarray(z_or_y, dtype=float)
    if lam == 1:
        return x.copy()
    if lam == 0:
        return np.exp(x) if inverse else np.log(x)
    if inverse:
        return np.maximum(lam * (x - lam) + 1, 0) ** (1 / lam)
    return (x**lam - 1) / lam + lam


def fit(task):
    name, seed, lam, ini, struct, shift = task
    if shift:
        st.box_cox = lambda y, l: shifted(y, l, False)
        st.box_cox_inverse = lambda z, l: shifted(z, l, True)
    else:
        st.box_cox, st.box_cox_inverse = ORIG_BC, ORIG_INV
    fx = SC[name][2]
    kw = dict(lags=fx["lags"], lambda_bc=lam, initial=ini)
    if struct == "fixed":
        kw.update(fx)
        kw.setdefault("orders", dict(ar=0, ma=0, select=False))
    y = data(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smooth.TBATS(**kw).fit(y)
        f = np.asarray(m.predict(h=12).mean, dtype=float)
    return dict(ll=float(m.loglik), sg=float(m.sigma), fit=np.asarray(m.fitted, float),
                err=np.asarray(m.residuals, float), f=f, name=m.model_name, lam=float(m.lambda_), y=y)


def rel(a, b, s):
    return float(np.max(np.abs(a - b)) / s)


def one(task):
    name, seed, lam, ini, struct = task
    b, s = fit(task + (False,)), fit(task + (True,))
    sy = np.sqrt(np.nanmean((b["y"] - b["fit"]) ** 2))
    r = dict(scenario=name, seed=seed, lam=lam, ini=ini, struct=struct,
             loglik=abs(s["ll"] - b["ll"]) / max(1, abs(b["ll"])), fitted=rel(s["fit"], b["fit"], sy),
             errors=rel(s["err"], b["err"], np.nanstd(b["err"])), forecast=rel(s["f"], b["f"], sy),
             dll=s["ll"] - b["ll"], dsg=float(np.log(s["sg"] / b["sg"])), df1=float((s["f"][0] - b["f"][0]) / sy),
             same=s["name"] == b["name"], lamdiff=abs(s["lam"] - b["lam"]))
    r["all"] = max(r["loglik"], r["fitted"], r["errors"], r["forecast"])
    return r


if __name__ == "__main__":
    rng = np.random.default_rng(20261202)
    lams = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    tasks = []
    for name, kind, ini, struct in itertools.product(NAMES, ("fixed", "estimated"),
                                                     ("backcasting", "optimal"), ("selected", "fixed")):
        lam = None if kind == "estimated" else float(rng.choice(lams))
        tasks.append((name, int(rng.integers(1, 16)), lam, ini, struct))
    with Pool(4) as p:
        rows = p.map(one, tasks)
    ref = pd.read_csv("claimset/tbats-boxcox-shift/lab/runs/RN1/pairs.csv")
    out, worst = [], 0.0
    for r in rows:
        lam = "estimated" if r["lam"] is None else str(r["lam"])
        c = ref[(ref.scenario == r["scenario"]) & (ref.seed == r["seed"]) & (ref["lambda"] == lam)
                & (ref.initial == r["ini"]) & (ref.structure == r["struct"])]
        assert len(c) == 1
        c = c.iloc[0]
        # identity: both below 1e-6 and each measure within the magnitude of the csv (same order or both < 1e-6)
        for k in ("loglik", "fitted", "errors", "forecast", "all"):
            assert r[k] < 1e-6 and c[k] < 1e-6, (r, c[k])
        # difference agreement: the differences are of rounding size; compare absolute gap in relative terms
        gap = max(abs(r["all"] - c["all"]), abs(r["dll"] - c["d loglik"]), abs(r["dsg"] - c["d sigma"]),
                  abs(r["df1"] - c["d forecast 1"]))
        worst = max(worst, gap)
        out.append(dict(**{k: v for k, v in r.items()}, csv_all=float(c["all"]), gap=gap))
    df = pd.DataFrame(out)
    print(df.to_string())
    res = [
        {"variable": "pairs refitted", "value": len(df), "conditions": {}},
        {"variable": "maximum relative difference, refit", "value": df["all"].max(), "conditions": {"lambda": "all"}},
        {"variable": "maximum relative difference, pairs.csv same pairs", "value": df["csv_all"].max(), "conditions": {}},
        {"variable": "largest absolute gap, refit vs pairs.csv (all, d loglik, d sigma, d forecast 1)",
         "value": worst, "conditions": {}},
        {"variable": "pairs with a different model, refit", "value": int((~df["same"]).sum()), "conditions": {}},
        {"variable": "largest lambda difference, refit", "value": df["lamdiff"].max(), "conditions": {}},
        {"variable": "pairs with relative difference above 1e-6, refit", "value": int((df["all"] > 1e-6).sum()), "conditions": {}},
        {"variable": "pairs with relative difference above 1e-6, pairs.csv", "value": int((df["csv_all"] > 1e-6).sum()), "conditions": {}},
        {"variable": "lambda fixed pairs", "value": int(df.lam.notna().sum()), "conditions": {}},
        {"variable": "lambda estimated pairs", "value": int(df.lam.isna().sum()), "conditions": {}},
    ]
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        json.dump(res, open(path, "w"), default=float)
