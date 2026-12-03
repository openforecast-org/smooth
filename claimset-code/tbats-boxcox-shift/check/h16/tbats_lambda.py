"""H16 (AC7): smooth's TBATS with its Box-Cox transform replaced by the shifted one (own patch of st.box_cox and
st.box_cox_inverse), lambda fixed at 0, 0.3, 0.7, 1 and estimated, four initialisations. (a) at identical parameters
(the B of the BC fit, maxeval = 1): loss, errors, fitted values and forecasts in the space of the data; (b) the full
fits, each from its own start: the minimised loss and the estimate of lambda; (c) a falling series, where the inverse
of the Box-Cox transform floors at zero (lambda = 1)."""
import contextlib
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import write, series  # noqa
from smooth import TBATS
from smooth.adam_general.core.tbats import structure as st

_BC, _BCI = st.box_cox, st.box_cox_inverse
sbc = lambda y, lam: np.asarray(y, float).copy() if lam == 1 else _BC(y, lam) + lam  # noqa: E731
sbci = lambda z, lam: np.asarray(z, float).copy() if lam == 1 else _BCI(np.asarray(z, float) - lam, lam)  # noqa: E731


@contextlib.contextmanager
def transform(kind):
    st.box_cox, st.box_cox_inverse = {"bc": (_BC, _BCI), "sbc": (sbc, sbci)}[kind]
    try:
        yield
    finally:
        st.box_cox, st.box_cox_inverse = _BC, _BCI


def tfit(kind, y, lam, initial, B=None, h=12, maxeval=None, falling=False):
    nl = {}
    if B is not None:
        nl = {"maxeval": 1, "B": list(B)}
    elif maxeval:
        nl = {"maxeval": maxeval}
    with transform(kind):
        base = dict(lags=[1], trend="additive", orders={"ar": 0, "ma": 0, "select": False}) if falling else \
            dict(lags=[1, 12], harmonics=[2], trend="additive", orders={"ar": 1, "ma": 1, "select": False})
        m = TBATS(**base, distribution="dnorm", lambda_bc=None if lam == "est" else lam, initial=initial, h=h,
                  nlopt_kwargs=nl or None).fit(y)
        out = dict(fitted=np.asarray(m.fitted, float), fc=np.asarray(m._forecast, float),
                   res=np.asarray(m.residuals, float))
    return m, out


y = 200 + 1.5 * np.arange(1, 97) + 30 * np.sin(2 * np.pi * np.arange(1, 97) / 12) + np.random.default_rng(3).normal(0, 6, 96)
results = []


def rec(name, v, **c):
    results.append({"variable": name, "value": float(v), "conditions": c})


rel = lambda a, b: float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-8)))  # noqa: E731
for initial in ("backcasting", "complete", "optimal", "two-stage"):
    for lam in (0.0, 0.3, 0.7, 1.0, "est"):
        c = dict(initial=initial, lam=str(lam))
        m0, o0 = tfit("bc", y, lam, initial, maxeval=200)
        B = np.asarray(m0.coef, float)
        m1, o1 = tfit("sbc", y, lam, initial, B=B)
        m0b, o0b = tfit("bc", y, lam, initial, B=B)
        rec("TBATS at identical parameters: relative difference in loss", abs(m0b._best["loss_value"] - m1._best["loss_value"]) / abs(m0b._best["loss_value"]), **c)
        rec("TBATS at identical parameters: relative difference in errors", rel(o0b["res"], o1["res"]), **c)
        rec("TBATS at identical parameters: relative difference in fitted values, space of the data", rel(o0b["fitted"], o1["fitted"]), **c)
        rec("TBATS at identical parameters: relative difference in forecasts, space of the data", rel(o0b["fc"], o1["fc"]), **c)
        # full fits from their own starts
        f0, _ = tfit("bc", y, lam, initial)
        f1, _ = tfit("sbc", y, lam, initial)
        rec("TBATS full fits: relative difference in minimised loss", abs(f0._best["loss_value"] - f1._best["loss_value"]) / abs(f0._best["loss_value"]), **c)
        rec("TBATS full fits: difference in the estimate of lambda", abs(f0.lambda_ - f1.lambda_), **c)
        print(c, results[-6:][0]["value"], results[-1]["value"], results[-2]["value"], flush=True)

t = np.arange(1, 61)
fall = 80 - 1.2 * t + np.random.default_rng(5).normal(0, 0.6, 60)
for lam in (0.0, 0.5, 1.0):
    o, ms = {}, {}
    for kind in ("bc", "sbc"):
        ms[kind], o[kind] = tfit(kind, fall, lam, "backcasting", B=[0.01, 0.001], h=60, falling=True)
    floored = int(np.sum(o["bc"]["fc"] <= 1e-12))
    differ = int(np.sum(~np.isclose(o["bc"]["fc"], o["sbc"]["fc"], rtol=1e-9, atol=1e-9)))
    rec("falling series: forecasts at zero under BC", floored, lam=lam)
    rec("falling series: forecasts that differ, SBC against BC", differ, lam=lam)
    rec("falling series: smallest SBC forecast", float(o["sbc"]["fc"].min()), lam=lam)
    rec("falling series: smallest BC forecast", float(o["bc"]["fc"].min()), lam=lam)
write(results)
for r in results[-12:]:
    print(r)
