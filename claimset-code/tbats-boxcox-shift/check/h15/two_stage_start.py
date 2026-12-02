"""H15: is the difference of the two-stage fits a matter of the starting point of the optimiser?
The two-stage start is computed from the complete (backcast) fit, with rounding differences between
the transforms. Run SBC from BC's start and BC from SBC's start."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa
from smooth import TBATS
from smooth.adam_general.core.tbats import fitter as ft

y = series()
results = []
real = ft.deviations_from
captured = []


def spy(*a, **k):
    B = real(*a, **k)
    captured.append(np.array(B))
    return B


def run(kind, B=None, **kw):
    captured.clear()
    ft.deviations_from = spy
    try:
        with transform(kind):
            m = TBATS(**kw, nlopt_kwargs=None if B is None else {"B": list(B)}).fit(y)
    finally:
        ft.deviations_from = real
    return m, (captured[-1].copy() if captured else None)


rows = []
cases = [(lam, dist, "likelihood") for lam in (0.0, 0.5, 1.0, "est") for dist in ("dnorm", "dlaplace", "ds", "dgnorm")]
cases += [(0.5, "dnorm", loss) for loss in ("MSE", "MAE", "HAM", "MSEh", "TMSE", "GTMSE", "MSCE", "GPL")]
for lam, dist, loss in cases:
    kw = dict(lags=[1, 12], harmonics=[2], trend="additive", orders={"ar": 1, "ma": 1, "select": False}, distribution=dist,
              lambda_bc=None if lam == "est" else lam, loss=loss, initial="two-stage", h=12)
    m0, s0 = run("bc", **kw)
    m1, s1 = run("sbc", **kw)
    # a provided B skips the first stage; the optimisation starts at it
    m1b, _ = run("sbc", B=s0, **kw)
    m0b, _ = run("bc", B=s1, **kw)
    b0, b1, b1b, b0b = (np.asarray(m.coef) for m in (m0, m1, m1b, m0b))
    rows.append(dict(
        cond=dict(lam=str(lam), distribution=dist, loss=loss),
        start=float(np.max(np.abs(s0 - s1))),
        free=float(np.max(np.abs(b0 - b1))),
        same_start_sbc=float(np.max(np.abs(b0 - b1b))),
        same_start_bc=float(np.max(np.abs(b1 - b0b))),
        loss_free=rel(m0._best["loss_value"], m1._best["loss_value"]),
        loss_same=max(rel(m0._best["loss_value"], m1b._best["loss_value"]), rel(m1._best["loss_value"], m0b._best["loss_value"])),
    ))
V = "two-stage fits: "
results += [
    {"variable": V + "cases", "value": len(rows)},
    {"variable": V + "largest difference of the starting parameters between the transforms", "value": max(r["start"] for r in rows)},
    {"variable": V + "largest difference of the estimates, each from its own start", "value": max(r["free"] for r in rows)},
    {"variable": V + "largest difference of the estimates from the same start", "value": max(max(r["same_start_sbc"], r["same_start_bc"]) for r in rows)},
    {"variable": V + "largest relative difference of the minimum, each from its own start", "value": max(r["loss_free"] for r in rows)},
    {"variable": V + "largest relative difference of the minimum, from the same start", "value": max(r["loss_same"] for r in rows)},
    {"variable": V + "cases whose estimates differ by more than 1e-6 from their own starts", "value": sum(r["free"] > 1e-6 for r in rows)},
    {"variable": V + "of those, cases that differ by more than 1e-6 from the same start", "value": sum(r["free"] > 1e-6 and max(r["same_start_sbc"], r["same_start_bc"]) > 1e-6 for r in rows)},
]
for r in rows:
    if r["free"] > 1e-6:
        results.append({"variable": V + "start difference, estimates differ", "value": r["start"], "conditions": {**r["cond"], "free": r["free"], "same_start": max(r["same_start_sbc"], r["same_start_bc"])}})
write(results)
for r in rows:
    print(r["cond"], r["start"], r["free"], r["same_start_sbc"], r["same_start_bc"])
