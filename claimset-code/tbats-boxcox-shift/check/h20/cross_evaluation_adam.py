"""H20 check (AC10): the optimum found on BC data, moved by lambda*u, evaluated on the SBC data, and the reverse (initial="optimal")."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings
import numpy as np
warnings.filterwarnings("ignore")
from smooth import ADAM

rng = np.random.default_rng(22)
n = 72
t = np.arange(n)
Y = np.abs(60 + np.cumsum(rng.normal(0.2, 1.5, n)) + 6 * np.sin(2 * np.pi * t / 4)) + 5
bc = lambda y, lam: np.log(y) if lam == 0 else (y ** lam - 1) / lam
H = 6
CASES = {
    "ANN": dict(model="ANN"), "AAN": dict(model="AAN"), "AAdN": dict(model="AAdN"),
    "AAA": dict(model="AAA", lags=[1, 4]),
    "ANN+ARMA(1,1)": dict(model="ANN", orders={"ar": 1, "ma": 1}),
    "ARIMA(0,1,1)": dict(model="NNN", orders={"i": 1, "ma": 1}),
    "ARIMA(1,1,1)": dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}),
}
out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})

def fixed_kwargs(m, kw):
    k = dict(kw)
    k["persistence"] = {a: float(b) for a, b in dict(m.persistence_vector).items()} if len(dict(m.persistence_vector)) else None
    if k["persistence"] is None:
        del k["persistence"]
    if getattr(m, "phi_", None) is not None and np.ndim(m.phi_) == 0 and "d" in kw["model"]:
        k["phi"] = float(m.phi_)
    ap = getattr(m, "arma_parameters_", None) or {}
    if ap:
        k["arma"] = {g: [float(v) for v in ap[g].values()] for g in ap}
    return k

def evaluate(yy, kw, m, shift):
    """loss of the model with the parameters of m and its initial states moved by shift (a dict of arrays)."""
    k = fixed_kwargs(m, kw)
    ini = {a: (np.asarray(b, dtype=float) + shift.get(a, 0.0)).tolist() if np.ndim(b) else float(b) + shift.get(a, 0.0) for a, b in m.initial_value.items()}
    return float(ADAM(h=H, initial=ini, loss="likelihood", distribution="dnorm", **k).fit(yy).loss_value)

def arima_u(kw, m, z):
    nst = len(m.initial_value["arima"])
    k = fixed_kwargs(m, kw)
    def go(ini, yy):
        mm = ADAM(h=H, initial={"arima": list(ini)}, loss="MSE", **k).fit(yy)
        return np.asarray(mm.fitted, dtype=float).ravel()
    f0 = go(np.zeros(nst), z)
    B = np.array([go(np.eye(nst)[j], z) - f0 for j in range(nst)]).T
    a = (go(np.zeros(nst), z + 1) - f0) - 1
    d = np.linalg.lstsq(B, -a, rcond=None)[0]
    return d, float(np.abs(B @ d + a).max())

for cname, kw in CASES.items():
    for lam in [0.0, 0.3, 0.7, 1.0]:
        cond = dict(model=cname, lam=lam)
        try:
            z = bc(Y, lam)
            k0 = dict(kw)
            m1 = ADAM(h=H, initial="optimal", loss="likelihood", distribution="dnorm", **k0).fit(z)
            m2 = ADAM(h=H, initial="optimal", loss="likelihood", distribution="dnorm", **k0).fit(z + lam)
            L1, L2 = float(m1.loss_value), float(m2.loss_value)
            if "arima" in m1.initial_value and "level" not in m1.initial_value:
                u1, r1 = arima_u(kw, m1, z); u2, r2 = arima_u(kw, m2, z)
                sh1, sh2 = {"arima": lam * u1}, {"arima": lam * u2}
                rec("max residual of the solve for u", max(r1, r2), **cond)
            else:
                sh1 = sh2 = {"level": lam}
            # the BC optimum, moved to SBC data; the SBC optimum, moved back to BC data
            L1_on_sbc = evaluate(z + lam, kw, m1, sh1)
            L2_on_bc = evaluate(z, kw, m2, {a: -b for a, b in sh2.items()})
            L1_on_bc = evaluate(z, kw, m1, {})
            L2_on_sbc = evaluate(z + lam, kw, m2, {})
            rec("difference: BC estimates on SBC data at states moved by lambda*u minus the same estimates on BC data", L1_on_sbc - L1_on_bc, **cond)
            rec("difference: SBC estimates on BC data at states moved back by lambda*u minus the same estimates on SBC data", L2_on_bc - L2_on_sbc, **cond)
            rec("reported loss, BC fit", L1, **cond)
            rec("reported loss, SBC fit", L2, **cond)
            rec("loss of BC estimates re-evaluated on SBC data at states moved by lambda*u, minus reported BC loss", L1_on_sbc - L1, **cond)
            rec("loss of SBC estimates re-evaluated on BC data at states moved back by lambda*u, minus reported SBC loss", L2_on_bc - L2, **cond)
            rec("reported loss of BC fit minus reported loss of SBC fit", L1 - L2, **cond)
        except Exception as e:
            rec("failed fit", 1, error=repr(e)[:100], **cond)

p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
