"""H20 check (AC10): ADAM estimated on BC and SBC data (lambda fixed), and the profile over lambda."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smooth import ADAM

rng = np.random.default_rng(21)
n = 72
t = np.arange(n)
Y = np.abs(60 + np.cumsum(rng.normal(0.2, 1.5, n)) + 6 * np.sin(2 * np.pi * t / 4)) + 5

def bc(y, lam):
    return np.log(y) if lam == 0 else (y ** lam - 1) / lam

CASES = {
    "ANN": dict(model="ANN"),
    "AAN": dict(model="AAN"),
    "AAdN": dict(model="AAdN"),
    "AAA": dict(model="AAA", lags=[1, 4]),
    "ANN+ARMA(1,1)": dict(model="ANN", orders={"ar": 1, "ma": 1}),
    "ARIMA(1,1,1)": dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}),
    "ARIMA(0,1,1)": dict(model="NNN", orders={"i": 1, "ma": 1}),
    "ARIMA(1,0,1)+const": dict(model="NNN", orders={"ar": 1, "ma": 1}, constant=True),
}
out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})

def est(kw, ini, loss, dist, yy):
    k = dict(kw); k["initial"] = ini; k["loss"] = loss
    if loss == "likelihood":
        k["distribution"] = dist
    return ADAM(h=6, **k).fit(yy)

def params(m):
    d = {}
    for k, v in dict(m.persistence_vector).items():
        d["pers_" + k] = float(v)
    if getattr(m, "phi_", None) is not None and np.ndim(m.phi_) == 0:
        d["phi"] = float(m.phi_)
    ap = getattr(m, "arma_parameters_", None) or {}
    for g in ap.values():
        for k, v in g.items():
            d[k] = float(v)
    if getattr(m, "constant_value", None) is not None:
        d["constant"] = float(m.constant_value)
    return d

LAMS = [0.0, 0.3, 0.7, 1.0]
jac = lambda lam: (lam - 1) * np.log(Y).sum()
for cname, kw in CASES.items():
    for ini in ["backcasting", "optimal"]:
        for loss, dist in [("likelihood", "dnorm"), ("likelihood", "dlaplace"), ("MSE", None)]:
            for lam in LAMS:
                cond = dict(model=cname, initial=ini, loss=loss, distribution=dist or "none", lam=lam)
                try:
                    z = bc(Y, lam)
                    m1, m2 = est(kw, ini, loss, dist, z), est(kw, ini, loss, dist, z + lam)
                    L1, L2 = float(m1.loss_value), float(m2.loss_value)
                    rec("relative difference of the minimised loss", abs(L1 - L2) / max(abs(L1), 1e-12), **cond)
                    rec("minimised loss of the BC fit", L1, **cond)
                    rec("minimised loss of the SBC fit minus BC fit", L2 - L1, **cond)
                    p1, p2 = params(m1), params(m2)
                    rec("max abs difference of the parameter estimates", max([abs(p1[k] - p2[k]) for k in p1 if k in p2] + [0.0]), **cond)
                    rec("max abs error difference", np.max(abs(np.asarray(m1.residuals).ravel() - np.asarray(m2.residuals).ravel())), **cond)
                    rec("max abs fitted shift deviation", np.max(abs(np.asarray(m2.fitted).ravel() - np.asarray(m1.fitted).ravel() - lam)), **cond)
                    if "level" in m1.initial_value:
                        rec("initial level shift minus lambda", float(m2.initial_value["level"] - m1.initial_value["level"]) - lam, **cond)
                    if ini == "optimal" and "trend" in m1.initial_value:
                        rec("initial trend difference", float(m2.initial_value["trend"] - m1.initial_value["trend"]), **cond)
                except Exception as e:
                    rec("failed fit", 1, error=repr(e)[:100], **cond)

# profile over lambda, BC vs SBC, Jacobian added (the likelihood of y)
GRID = np.round(np.arange(0, 1.0001, 0.1), 2)
for cname, ini in [("AAN", "optimal"), ("ANN", "backcasting"), ("ARIMA(0,1,1)", "backcasting"), ("AAdN", "backcasting"), ("AAA", "backcasting")]:
    kw = CASES[cname]
    P1, P2 = [], []
    for lam in GRID:
        z = bc(Y, lam)
        a = est(kw, ini, "likelihood", "dnorm", z); b = est(kw, ini, "likelihood", "dnorm", z + lam)
        P1.append(float(a.loss_value) - jac(lam)); P2.append(float(b.loss_value) - jac(lam))
        rec("profile negative log-likelihood of y, BC", P1[-1], model=cname, initial=ini, lam=float(lam))
        rec("profile negative log-likelihood of y, SBC", P2[-1], model=cname, initial=ini, lam=float(lam))
    P1, P2 = np.array(P1), np.array(P2)
    rec("max abs difference of the profiles", np.max(abs(P1 - P2)), model=cname, initial=ini)
    rec("argmin lambda of the BC profile", GRID[int(np.argmin(P1))], model=cname, initial=ini)
    rec("argmin lambda of the SBC profile", GRID[int(np.argmin(P2))], model=cname, initial=ini)

p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
