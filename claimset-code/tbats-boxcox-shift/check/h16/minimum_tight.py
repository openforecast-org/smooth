"""H16 (AC7): ADAM optimised on z and on z + k with tight tolerances (ftol_rel 1e-13, xtol_rel 1e-10, maxeval 20000),
each from its own starting values, which come from the data. Differences at the minimum between the two fits, and the
same with the default tolerances. The parameters compared are the persistence, damping, AR and MA ones."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

KS = (0.3, 1.0)
ZS, ZW = series(), series(kind="stationary")
STATE = ("level", "trend", "seasonal", "ARIMAState", "constant", "x")


def cases():
    for initial in ("backcasting", "complete", "optimal", "two-stage", "gradient"):
        yield "meets", dict(model="AAN", initial=initial), ZS
        yield "meets", dict(model="AAA", lags=[1, 12], initial=initial), ZS
        yield "meets", dict(model="ANN", ar_order=1, ma_order=1, initial=initial), ZS
    for initial in ("backcasting", "optimal", "two-stage"):
        yield "meets", dict(model="NNN", ar_order=1, i_order=1, ma_order=1, initial=initial), ZS
        yield "meets", dict(model="NNN", ar_order=1, i_order=1, ma_order=1, constant=True, initial=initial), ZS
        yield "meets", dict(model="AAN", constant=True, initial=initial), ZS
    for initial in ("backcasting", "optimal", "two-stage"):
        yield "ARMA with constant", dict(model="NNN", ar_order=1, ma_order=1, constant=True, initial=initial), ZW
        yield "ARMA no constant", dict(model="NNN", ar_order=1, ma_order=1, initial=initial), ZW
        yield "multiplicative error", dict(model="MNN", initial=initial), ZS
    yield "meets, loss MAE", dict(model="AAN", initial="optimal", loss="MAE"), ZS
    yield "meets, dlaplace", dict(model="AAN", initial="optimal", distribution="dlaplace"), ZS


def params(m):
    return {n: b for n, b in zip(m["names"], m["B"]) if not n.startswith(STATE)}


results = []
for group, kw, y in cases():
    label = {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v) for k, v in kw.items()}
    for tight in (True, False):
        try:
            a = summary(fit(y, kw, tight=tight))
            for k in KS:
                b = summary(fit(y + k, kw, tight=tight))
                g = gaps(a, b, k)
                pa, pb = params(a), params(b)
                g["parameters"] = max([abs(pa[n] - pb[n]) for n in pa] or [0.0])
                for n, v in g.items():
                    results.append({"variable": f"difference at the minimum between the fits to z and z + k, {n}", "value": float(v),
                                    "conditions": {"group": group, "k": k, "tolerances": "tight" if tight else "default", **label}})
                print(group, label, k, "tight" if tight else "default", {n: f"{v:.1e}" for n, v in g.items()}, flush=True)
        except Exception as e:
            results.append({"variable": "fit failed", "value": 1, "conditions": {"group": group, **label, "error": repr(e)[:120]}})
            print("FAILED", label, repr(e)[:100])
write(results)
