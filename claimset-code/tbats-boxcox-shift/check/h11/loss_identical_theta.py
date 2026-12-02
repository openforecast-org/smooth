"""H11 check: TBATS with the Box-Cox transform (BC) and with the shifted one (SBC = BC + lambda),
fitted in smooth's Python TBATS, with its loss closure evaluated at identical parameter vectors,
over initialisations, built-in losses, lambda fixed or estimated, and some structural variants.
The shifted transform is put in by replacing structure.box_cox and structure.box_cox_inverse."""
import itertools, json, os, sys, time, warnings
import numpy as np
from smooth.adam_general.core import tbats_model as tm
from smooth.adam_general.core.tbats import structure as st

warnings.filterwarnings("ignore")
BC, BCI = st.box_cox, st.box_cox_inverse


def sbc(y, lam):
    return BC(y, lam) + lam


def sbci(z, lam):
    z = np.asarray(z, dtype=float)
    return z if lam == 1 else BCI(z - lam, lam)


def use(shifted):
    st.box_cox, st.box_cox_inverse = (sbc, sbci) if shifted else (BC, BCI)


def series(seed=1, n=84):
    r = np.random.default_rng(seed)
    t = np.arange(n)
    return 100 + 0.4 * t + 15 * np.sin(2 * np.pi * t / 12) + 6 * np.cos(2 * np.pi * t / 6) + r.normal(0, 3, n)


LOSSES = tm.LOSS_OPTIONS
INITS = tm.INITIAL_OPTIONS


def fit_pair(y, X=None, **kw):
    out = []
    for shifted in (False, True):
        use(shifted)
        try:
            m = tm.TBATS(nlopt_kwargs={"maxeval": 400}, h=6, **kw).fit(y, X=X)
            fc = np.asarray(m.predict(h=6, X=None if X is None else X[-6:]).mean, dtype=float) if False else None
        finally:
            use(False)
        out.append(m)
    return out


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a)))) if a.size else 0.0


def evaluate(label, y, results, X=None, **kw):
    mA, mB = fit_pair(y, X, **kw)
    bA, bB = mA._best, mB._best
    same_struct = (mA.harmonics_ == mB.harmonics_ and mA.trend_type_ == mB.trend_type_
                   and bA["names"] == bB["names"])
    names = bA["names"]
    rng = np.random.default_rng(7)
    vecs = [bA["B"], bB["B"]]
    for k in range(4):
        v = bA["B"] + rng.normal(0, 0.02, len(bA["B"])) * (1 + np.abs(bA["B"]))
        if "lambda" in names:
            i = names.index("lambda"); v[i] = rng.uniform(0.05, 0.95)
        vecs.append(v)
    worst = {}
    for loss in LOSSES:
        w = 0.0
        for v in vecs:
            try:
                use(False); fa = bA["loss_function"](v, loss)
                use(True)  # the closure reads structure.box_cox when lambda is estimated
                try:
                    fb = bB["loss_function"](v, loss)
                finally:
                    use(False)
            except Exception as e:  # recorded, not hidden
                fa, fb = np.nan, np.nan
                results.append({"variable": "evaluation errors", "value": 1, "conditions": {"config": label, "loss_eval": loss, "msg": str(e)[:60]}})
            w = max(w, abs(fa - fb) / max(1.0, abs(fa)) if np.isfinite(fa) and np.isfinite(fb) else (0.0 if fa == fb or (np.isnan(fa) and np.isnan(fb)) else np.inf))
        worst[loss] = w
    use(False); fA = mA.fitted; fcA = mA.predict(h=6).mean
    use(True)
    try:
        fB = mB.fitted; fcB = mB.predict(h=6).mean
    finally:
        use(False)
    resid = rel(mA.residuals, mB.residuals)
    lamA = bA["elements"]["lambda"]
    shift_active = float(np.max(np.abs(bB["fitted"]["y_bc"] - bA["fitted"]["y_bc"] - lamA)) if abs(lamA - bB["elements"]["lambda"]) < 1e-12 else np.nan)
    cond = {"config": label, "initial": kw.get("initial", "backcasting"), "loss": kw.get("loss", "likelihood"),
            "lambda": "est" if kw.get("lambda_bc") is None else kw["lambda_bc"]}
    base = dict(cond)
    results += [
        {"variable": "max relative loss difference at identical parameters (all 9 losses, 6 vectors)", "value": max(worst.values()), "conditions": base},
        {"variable": "sanity: max |y_bc(SBC) - y_bc(BC) - lambda| (shift active; NaN if lambda differs)", "value": shift_active, "conditions": base},
        {"variable": "same selected structure (1 yes)", "value": float(same_struct), "conditions": base},
        {"variable": "max relative difference of B at the optimum", "value": rel(bA["B"], bB["B"]) if len(bA["B"]) == len(bB["B"]) else np.inf, "conditions": base},
        {"variable": "max relative difference of errors at the optimum", "value": resid, "conditions": base},
        {"variable": "max relative difference of fitted values (data space)", "value": rel(fA, fB), "conditions": base},
        {"variable": "max relative difference of point forecasts (data space)", "value": rel(fcA, fcB), "conditions": base},
        {"variable": "relative difference of own-loss value at optimum", "value": abs(bA["loss_value"] - bB["loss_value"]) / max(1.0, abs(bA["loss_value"])), "conditions": base},
    ]
    return max(worst.values())


def main():
    results = []
    y = series()
    t0 = time.time()
    base = dict(lags=[1, 12], harmonics=[2], trend="damped", orders={"ar": 1, "ma": 1, "select": False}, distribution="dnorm")
    nfail = 0
    # grid 1: all initialisations x lambda x losses
    for init in INITS:
        for lam in (0.0, 0.35, 1.0, None):
            losses = ("likelihood",) if lam is None else LOSSES
            for loss in losses:
                w = evaluate("grid1", y, results, initial=init, lambda_bc=lam, loss=loss, **base)
                nfail += w > 1e-9
        print(init, "done", round(time.time() - t0), flush=True)
    # grid 2: structural variants, backcasting / optimal / gradient, likelihood and MSE
    variants = {
        "trend-additive-dlaplace": dict(trend="additive", distribution="dlaplace", orders={"ar": 1, "ma": 1, "select": False}),
        "no-trend-noarma": dict(trend="none", orders={"ar": 0, "ma": 0, "select": False}),
        "auto-trend-harmonics-arma-select": dict(trend="auto", harmonics=None, orders={"ar": 2, "ma": 2, "select": True}),
        "multi-seasonal": dict(lags=[1, 6, 12], harmonics=[1, 1], trend="additive", orders={"ar": 1, "ma": 0, "select": False}),
        "outliers-use": dict(outliers="use", trend="additive", orders={"ar": 1, "ma": 1, "select": False}),
        "ds-distribution": dict(distribution="ds", trend="additive", orders={"ar": 1, "ma": 1, "select": False}),
    }
    yo = y.copy(); yo[30] += 60
    for name, extra in variants.items():
        for init in ("backcasting", "optimal", "gradient", "two-stage", "complete"):
            for lam in (0.35, None):
                kw = {**base, **extra}
                data = yo if "outliers" in name else y
                w = evaluate(name, data, results, initial=init, lambda_bc=lam, loss="likelihood", **kw)
                nfail += w > 1e-9
    # grid 3: regressors (xreg) used, with all initialisations
    r = np.random.default_rng(3); X = r.normal(size=(len(y) + 6, 1))
    yx = y + 4 * X[: len(y), 0]
    for init in INITS:
        for reg in ("use", "adapt"):
            w = evaluate("xreg-" + reg, yx, results, X=X[: len(y)], initial=init, lambda_bc=0.35, loss="likelihood", regressors=reg, **{**base, "trend": "additive"})
            nfail += w > 1e-9
    results.append({"variable": "configurations with relative loss difference above 1e-9", "value": nfail, "conditions": {}})
    results.append({"variable": "seconds", "value": time.time() - t0, "conditions": {}})
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        json.dump(results, open(path, "w"))
    worst = [x for x in results if x["variable"].startswith("max relative loss")]
    print("n config", len(worst), "max loss diff", max(x["value"] for x in worst), "nfail", nfail)
    for v in ("same selected structure", "max relative difference of errors", "max relative difference of fitted", "max relative difference of point", "max relative difference of B"):
        xs = [x["value"] for x in results if x["variable"].startswith(v)]
        print(v, "min" if v.startswith("same") else "max", min(xs) if v.startswith("same") else max(xs))


main()
