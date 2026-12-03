"""H16 (AC7): the cases where fits from their own starting values stop at different points (seasonal ETS with optimal
initials, AAN with a constant, two-stage). The z-fit is run from its optimum B, the (z + k)-fit from the same B with
the level moved by k, both with tight tolerances and the same path: the minima, errors and forecasts agree."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

ZS = series()
KS = (0.3, 1.0)
TIGHT = {"maxeval": 20000, "xtol_rel": 1e-10, "ftol_rel": 1e-13, "xtol_abs": 1e-12}
results = []
for kw in [dict(model="AAA", lags=[1, 12], initial="optimal"), dict(model="AAA", lags=[1, 12], initial="two-stage"),
           dict(model="AAN", constant=True, initial="two-stage"), dict(model="AAN", constant=True, initial="optimal")]:
    a0 = summary(fit(ZS, kw, tight=True))
    for k in KS:
        b0 = summary(fit(ZS + k, kw, tight=True))
        B = a0["B"].copy()
        B[a0["names"].index("level")] += k
        a = summary(ADAM(h=H, nlopt_kwargs={"B": list(a0["B"]), **TIGHT}, **kw).fit(ZS))
        b = summary(ADAM(h=H, nlopt_kwargs={"B": list(B), **TIGHT}, **kw).fit(ZS + k))
        for name, g in (("own starts", gaps(a0, b0, k)), ("common start", gaps(a, b, k))):
            for n, v in g.items():
                results.append({"variable": f"difference at the minimum between the fits to z and z + k, {n}", "value": float(v),
                                "conditions": {"start": name, "k": k, **{x: str(y) for x, y in kw.items()}}})
            print(kw, k, name, {n: f"{v:.1e}" for n, v in g.items()}, flush=True)
write(results)
