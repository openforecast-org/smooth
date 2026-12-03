"""H20 check (AC10): the data-space inverses of the BC and the SBC where the BC inverse floors at zero."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smooth import ADAM

t = np.arange(60)
Y = 20 * np.exp(-0.05 * t) + 0.5
bc = lambda y, lam: np.log(y) if lam == 0 else (y ** lam - 1) / lam
inv_bc = lambda z, lam: np.exp(z) if lam == 0 else np.maximum(lam * z + 1, 0) ** (1 / lam)
inv_sbc = lambda zt, lam: zt if lam == 1 else (np.exp(zt) if lam == 0 else np.maximum(lam * (zt - lam) + 1, 0) ** (1 / lam))
out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})
for model, kw in [("AAN", dict(model="AAN", persistence={"alpha": 0.5, "beta": 0.3})), ("AAdN", dict(model="AAdN", persistence={"alpha": 0.5, "beta": 0.3}, phi=0.99)), ("ARIMA(0,2,1)", dict(model="NNN", orders={"i": 2, "ma": 1}, arma={"ma": [0.3]}))]:
    for lam in [0.0, 0.3, 0.7, 1.0]:
        z = bc(Y, lam)
        a = ADAM(h=80, initial="backcasting", **kw).fit(z); b = ADAM(h=80, initial="backcasting", **kw).fit(z + lam)
        fa = np.asarray(a.predict(h=80).mean, dtype=float).ravel(); fb = np.asarray(b.predict(h=80).mean, dtype=float).ravel()
        ia, ib = inv_bc(fa, lam), inv_sbc(fb, lam)
        cond = dict(model=model, lam=lam)
        floored = (lam * fa + 1 <= 0) if lam > 0 else np.zeros(len(fa), bool)
        rec("number of forecasts floored by the BC inverse", floored.sum(), **cond)
        rec("max abs difference of the forecasts in the space of z (SBC minus BC minus lambda)", np.max(abs(fb - fa - lam)), **cond)
        rec("max abs difference of the data-space forecasts, all horizons", np.max(abs(ia - ib)), **cond)
        rec("max abs difference of the data-space forecasts, horizons where BC is not floored", np.max(abs(ia - ib)[~floored]) if (~floored).any() else 0.0, **cond)
        rec("max abs difference of the data-space forecasts, horizons where BC is floored", np.max(abs(ia - ib)[floored]) if floored.any() else 0.0, **cond)
        rec("minimum of the SBC inverse over horizons", ib.min(), **cond)
p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
