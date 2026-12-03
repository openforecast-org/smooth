"""H16 (AC7): ADAM on z and z + k at identical parameters, k in {0.3, 0.7, 1, 25}.

The parameters fitted to z are evaluated on z + k with the level moved by k (the constant of an ARMA by k times
one minus the AR coefficient); nothing is optimised on the shifted data (maxeval = 1). The four differences are the
loss, the errors, the fitted values minus k and the point forecasts minus k."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

KS = (0.3, 0.7, 1.0, 25.0)
INITIALS = ["backcasting", "complete", "optimal", "two-stage", "gradient"]
ZS, ZW = series(), series(kind="stationary")
XR = regressor()
Xfut = pd.DataFrame({"x": np.random.default_rng(8).normal(size=H)})


def cases():
    for initial in INITIALS:
        for model, lags in [("ANN", [1]), ("AAN", [1]), ("AAdN", [1]), ("AAA", [1, 12]), ("AAdA", [1, 12])]:
            yield "meets", dict(model=model, lags=lags, initial=initial), ZS, None
    for dist in ("dlaplace", "ds", "dgnorm"):
        for initial in ("backcasting", "optimal"):
            yield "meets", dict(model="AAN", initial=initial, distribution=dist), ZS, None
    for loss in ("MSE", "MAE", "HAM", "TMSE", "GTMSE", "MSCE", "GPL"):
        for initial in ("backcasting", "optimal"):
            yield "meets", dict(model="AAN", initial=initial, loss=loss), ZS, None
    for initial in ("backcasting", "complete"):
        yield "meets", dict(model="NNN", ar_order=1, i_order=1, ma_order=1, initial=initial), ZS, None
        yield "meets", dict(model="NNN", ar_order=1, i_order=1, ma_order=1, constant=True, initial=initial), ZS, None
        yield "meets", dict(model="NNN", i_order=[1, 1], ma_order=[1, 1], lags=[1, 12], initial=initial), ZS, None
        yield "meets", dict(model="ANN", ar_order=1, ma_order=1, initial=initial), ZS, None
        yield "meets", dict(model="AAN", constant=True, initial=initial), ZS, None
    for initial in ("backcasting", "complete", "optimal", "two-stage"):
        yield "meets", dict(model="ANN", initial=initial), ZS + 3 * XR["x"].to_numpy(), XR
        yield "meets", dict(model="AAN", initial=initial), ZS + 3 * XR["x"].to_numpy(), XR
    for loss in ("LASSO", "RIDGE"):
        for initial in ("backcasting", "optimal"):
            yield "meets", dict(model="AAN", initial=initial, loss=loss, lambda_param=0.5), ZS + 3 * XR["x"].to_numpy(), XR
    for initial in ("backcasting", "optimal"):
        yield "meets", dict(model="ANN", initial=initial, regressors="adapt"), ZS + 3 * XR["x"].to_numpy(), XR
    for initial in ("backcasting", "optimal"):  # ADAM turns NNN with X into a regression with an intercept (b1)
        yield "meets", dict(model="NNN", initial=initial), ZS + 3 * XR["x"].to_numpy(), XR
    # Not meeting the conditions
    for initial in ("backcasting", "optimal"):
        yield "ARIMAX without constant", dict(model="NNN", ar_order=1, initial=initial), ZW + 3 * XR["x"].to_numpy(), XR
    for initial in ("backcasting", "complete", "optimal"):
        yield "ARMA no constant", dict(model="NNN", ar_order=1, ma_order=1, initial=initial), ZW, None
        yield "ARMA with constant", dict(model="NNN", ar_order=1, ma_order=1, constant=True, initial=initial), ZW, None
        yield "multiplicative error", dict(model="MNN", initial=initial), ZS, None
        yield "multiplicative error", dict(model="MAN", initial=initial), ZS, None
        yield "additive error, multiplicative season", dict(model="AAM", lags=[1, 12], initial=initial), ZS, None
        yield "additive error, dgamma", dict(model="AAN", initial=initial, distribution="dgamma"), ZS, None
        yield "additive error, dlnorm", dict(model="AAN", initial=initial, distribution="dlnorm"), ZS, None


results = []
for group, kw, y, X in cases():
    label = {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v) for k, v in kw.items()}
    try:
        a = summary(fit(y, kw, X=X), X=Xfut if X is not None else None)
    except Exception as e:  # recorded, not hidden
        results.append({"variable": "fit failed", "value": 1, "conditions": {"group": group, **label, "error": repr(e)[:120]}})
        continue
    worst = {"loss": 0.0, "errors": 0.0, "fitted": 0.0, "forecasts": 0.0}
    per_k = {}
    for k in KS:
        B = a["B"].copy()
        if "level" in a["names"]:
            B[a["names"].index("level")] += k
        if "b1" in a["names"]:  # the intercept of the regression
            B[a["names"].index("b1")] += k
        if kw.get("constant") is True and kw.get("model") == "NNN" and not kw.get("i_order"):
            phi = B[a["names"].index("phi1[1]")]
            B[a["names"].index("constant")] += k * (1 - phi)
            if "ARIMAState1" in a["names"]:  # the pre-sample state moves by k times the AR coefficient
                B[a["names"].index("ARIMAState1")] += k * phi
        try:
            b = summary(fit(y + k, kw, B=B, X=X), X=Xfut if X is not None else None)
        except Exception as e:
            results.append({"variable": "fit failed", "value": 1, "conditions": {"group": group, **label, "k": k, "error": repr(e)[:120]}})
            continue
        g = gaps(a, b, k)
        per_k[k] = g
        worst = {n: max(worst[n], g[n]) for n in worst}
    for n, v in worst.items():
        results.append({"variable": f"max difference at identical parameters, {n}",
                        "value": v, "conditions": {"group": group, "scale": float(np.std(y)), **label}})
    print(group, label, {n: f"{v:.2e}" for n, v in worst.items()}, flush=True)
write(results)
