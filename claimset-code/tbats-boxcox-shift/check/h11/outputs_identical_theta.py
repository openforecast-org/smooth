"""H11 check: errors, fitted values (data space) and point forecasts of TBATS at IDENTICAL parameters
(B provided from the BC fit, maxeval=1, so the optimiser does not move) under BC and SBC, over
initialisations, lambda fixed or estimated; plus the inverse transforms on a grid, including the
floor at lambda = 1."""
import json, os, warnings
import numpy as np
from smooth.adam_general.core import tbats_model as tm
from smooth.adam_general.core.tbats import structure as st

warnings.filterwarnings("ignore")
BC, BCI = st.box_cox, st.box_cox_inverse
sbc = lambda y, lam: BC(y, lam) + lam
sbci = lambda z, lam: np.asarray(z, float) if lam == 1 else BCI(np.asarray(z, float) - lam, lam)


def use(s):
    st.box_cox, st.box_cox_inverse = (sbc, sbci) if s else (BC, BCI)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a))))


def main():
    r = np.random.default_rng(2); t = np.arange(84)
    y = 100 + 0.4 * t + 15 * np.sin(2 * np.pi * t / 12) + r.normal(0, 3, 84)
    res = []
    base = dict(lags=[1, 12], harmonics=[2], trend="damped", orders={"ar": 1, "ma": 1, "select": False}, distribution="dnorm", h=6)
    for init in tm.INITIAL_OPTIONS:
        for lam in (0.0, 0.35, 1.0, None):
            for loss in (("likelihood", "MAE", "TMSE") if lam is not None else ("likelihood",)):
                if init == "gradient" and loss == "MAE":
                    continue  # IRLS solve, treated in gradient_irls_rounding.py
                use(False)
                a = tm.TBATS(initial=init, lambda_bc=lam, loss=loss, nlopt_kwargs={"maxeval": 300}, **base).fit(y)
                B = a._best["B"]
                a1 = tm.TBATS(initial=init, lambda_bc=lam, loss=loss, nlopt_kwargs={"maxeval": 1, "B": B}, **base).fit(y)
                use(True)
                try:
                    b1 = tm.TBATS(initial=init, lambda_bc=lam, loss=loss, nlopt_kwargs={"maxeval": 1, "B": B}, **base).fit(y)
                    fb, pb, eb = b1.fitted, b1.predict(h=6).mean, b1.residuals
                    sb = b1._best["states"]
                finally:
                    use(False)
                fa, pa, ea = a1.fitted, a1.predict(h=6).mean, a1.residuals
                c = {"initial": init, "lambda": "est" if lam is None else lam, "loss": loss}
                lamv = a1.lambda_
                shift = np.zeros(sb.shape[0]); shift[0] = lamv
                for v, x in (("errors", rel(ea, eb)), ("fitted values (data space)", rel(fa, fb)), ("point forecasts (data space)", rel(pa, pb)),
                             ("states minus lambda on the level row", rel(a1._best["states"], sb - shift[:, None])),
                             ("own loss", abs(a1._best["loss_value"] - b1._best["loss_value"]) / max(1, abs(a1._best["loss_value"])))):
                    res.append({"variable": "max relative difference at identical parameters, " + v, "value": x, "conditions": c})
    # inverse transforms
    z = np.linspace(-6, 25, 3001)
    for lam in (0.0, 0.1, 0.5, 0.9, 1.0):
        d = np.abs(sbci(z + lam, lam) - BCI(z, lam))
        ok = (z + 1 >= 0) if lam == 1 else np.ones_like(z, bool)
        res.append({"variable": "inverse transform: max |SBC inverse - BC inverse| where claimed equal", "value": float(np.max(d[ok])), "conditions": {"lambda": lam}})
        if lam == 1:
            res.append({"variable": "inverse transform: max |SBC inverse - BC inverse| where BC inverse floors (z+1<0)", "value": float(np.max(d[~ok])), "conditions": {"lambda": lam}})
    p = os.environ.get("CLAIMSET_RESULTS")
    if p:
        json.dump(res, open(p, "w"))
    for v in sorted({x["variable"] for x in res}):
        print("%.2e" % max(x["value"] for x in res if x["variable"] == v), v)


main()
