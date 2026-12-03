"""H19: the minimum with tight optimiser settings, ALM and ADAM, BC against SBC."""

import json
import os
import sys
import warnings

import numpy as np
import greybox as gb

sys.path.insert(0, os.path.dirname(__file__))
from h19_alm import data as alm_data  # noqa: E402
from h19_identical import MODELS  # noqa: E402
from h19_lib import ADAM, bc, sbc, data  # noqa: E402

warnings.filterwarnings("ignore")
rows = []
TIGHT = {"maxeval": 20000, "ftol_rel": 1e-13, "xtol_rel": 1e-10, "xtol_abs": 1e-12}
for dist, loss in (("dlaplace", "likelihood"), ("ds", "likelihood"), ("dgnorm", "likelihood"), ("dlogis", "likelihood"), ("dnorm", "MAE"), ("dnorm", "HAM")):
    for lam in (0.0, 0.3, 1.0):
        X, y = alm_data(1.0, 100, 4)
        z, zt = bc(y, lam), sbc(y, lam)
        cond = {"model": "ALM", "distribution": dist, "loss": loss, "lambda": lam}
        try:
            a = gb.ALM(distribution=dist, loss=loss, nlopt_kargs=TIGHT).fit(X, z)
            b = gb.ALM(distribution=dist, loss=loss, nlopt_kargs=TIGHT).fit(X, zt)
            Ba, Bb = np.asarray(a.B_), np.asarray(b.B_)
            Bb = Bb.copy(); Bb[-3] -= lam
            rows.append({"variable": "tight_loss_diff", "value": abs(a.loss_value - b.loss_value), "conditions": cond})
            rows.append({"variable": "tight_B_diff", "value": float(np.max(np.abs(Ba - Bb))), "conditions": cond})
        except Exception as e:
            rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:150]}})
for name in ("AAN", "ANN+ARMA11", "ARIMA111", "ANN+X", "AAN+X"):
    kw, usex = MODELS[name]
    for dist in ("dlaplace", "ds"):
        for lam in (0.3, 1.0):
            y, X = data("s", 1.0, 96, 11, usex)
            z, zt = bc(y, lam), sbc(y, lam)
            cond = {"model": name, "distribution": dist, "lambda": lam, "initial": "backcasting"}
            try:
                a = ADAM(**kw, distribution=dist, initial="backcasting", nlopt_kwargs=TIGHT).fit(z, X)
                b = ADAM(**kw, distribution=dist, initial="backcasting", nlopt_kwargs=TIGHT).fit(zt, X)
                rows.append({"variable": "tight_loss_diff", "value": abs(a.loss_value - b.loss_value), "conditions": cond})
                rows.append({"variable": "tight_B_diff", "value": float(np.max(np.abs(np.asarray(a.b_value) - np.asarray(b.b_value)))), "conditions": cond})
            except Exception as e:
                rows.append({"variable": "error", "value": 1.0, "conditions": {**cond, "message": repr(e)[:150]}})
with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
    json.dump(rows, f)
print(len(rows), "results")
