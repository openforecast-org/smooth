"""H20 check (AC10): ADAM initialisation types with the smoothing parameters fixed, BC vs SBC data."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smooth import ADAM

rng = np.random.default_rng(24)
n = 72
t = np.arange(n)
Y = np.abs(60 + np.cumsum(rng.normal(0.2, 1.5, n)) + 6 * np.sin(2 * np.pi * t / 4)) + 5
bc = lambda y, lam: np.log(y) if lam == 0 else (y ** lam - 1) / lam
CASES = {
    "ANN": dict(model="ANN", persistence={"alpha": 0.3}),
    "AAN": dict(model="AAN", persistence={"alpha": 0.3, "beta": 0.05}),
    "AAA": dict(model="AAA", lags=[1, 4], persistence={"alpha": 0.3, "beta": 0.05, "gamma": 0.1}),
    "ANN+ARMA(1,1)": dict(model="ANN", orders={"ar": 1, "ma": 1}, arma={"ar": [0.4], "ma": [0.2]}, persistence={"alpha": 0.3}),
    "ARIMA(1,1,1)": dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}, arma={"ar": [0.4], "ma": [0.2]}),
}
out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})
for cname, kw in CASES.items():
    for ini in ["backcasting", "complete", "two-stage", "optimal"]:
        for lam in [0.0, 0.3, 0.7, 1.0]:
            cond = dict(model=cname, initial=ini, lam=lam)
            try:
                z = bc(Y, lam)
                a = ADAM(h=6, initial=ini, **kw).fit(z); b = ADAM(h=6, initial=ini, **kw).fit(z + lam)
                rec("relative loss difference SBC vs BC", abs(float(a.loss_value) - float(b.loss_value)) / abs(float(a.loss_value)), **cond)
                rec("max abs error difference", np.max(abs(np.asarray(a.residuals).ravel() - np.asarray(b.residuals).ravel())), **cond)
                rec("max abs fitted shift deviation", np.max(abs(np.asarray(b.fitted).ravel() - np.asarray(a.fitted).ravel() - lam)), **cond)
                if "level" in a.initial_value:
                    rec("initial level shift minus lambda", float(b.initial_value["level"] - a.initial_value["level"]) - lam, **cond)
            except Exception as e:
                rec("failed fit", 1, error=repr(e)[:100], **cond)
p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
