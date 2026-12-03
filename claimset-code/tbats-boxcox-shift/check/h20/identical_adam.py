"""H20 check (AC10): ADAM at identical parameters, BC data vs SBC data with initial states moved by lambda*u."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings, itertools
import numpy as np
warnings.filterwarnings("ignore")
from smooth import ADAM

LAMS = [0.0, 0.3, 0.7, 1.0]
rng = np.random.default_rng(20)
n = 72
t = np.arange(n)
Y_UP = 60 + np.cumsum(rng.normal(0.2, 1.5, n)) + 6 * np.sin(2 * np.pi * t / 4)
Y_UP = np.abs(Y_UP) + 5
Y_DOWN = 6 * np.exp(-0.045 * t) * np.exp(rng.normal(0, 0.03, n)) + 0.2  # decays towards ~0.4

def bc(y, lam):
    return np.log(y) if lam == 0 else (y ** lam - 1) / lam

def inv_bc(z, lam):
    return np.exp(z) if lam == 0 else np.maximum(lam * z + 1, 0) ** (1 / lam)

def inv_sbc(zt, lam):
    if lam == 1:
        return zt
    return np.exp(zt) if lam == 0 else np.maximum(lam * (zt - lam) + 1, 0) ** (1 / lam)

H = 8
# name: (kwargs, initial builder at BC (None = backcasting), u builder)
CASES = {
    "ANN": (dict(model="ANN", persistence={"alpha": 0.3}), {"level": 1.0}, {"level": 1.0}),
    "AAN": (dict(model="AAN", persistence={"alpha": 0.4, "beta": 0.1}), {"level": 1.0, "trend": 0.1}, {"level": 1.0, "trend": 0.0}),
    "AAdN": (dict(model="AAdN", persistence={"alpha": 0.4, "beta": 0.1}, phi=0.9), {"level": 1.0, "trend": 0.1}, {"level": 1.0, "trend": 0.0}),
    "AAA": (dict(model="AAA", lags=[1, 4], persistence={"alpha": 0.3, "beta": 0.05, "gamma": 0.1}), {"level": 1.0, "trend": 0.1, "seasonal": [0.5, -0.2, 0.3, -0.6]}, {"level": 1.0, "trend": 0.0, "seasonal": [0, 0, 0, 0]}),
    "ANN+ARMA(1,1)": (dict(model="ANN", orders={"ar": 1, "ma": 1}, arma={"ar": [0.4], "ma": [0.2]}, persistence={"alpha": 0.3}), {"level": 1.0, "arima": [0.3]}, {"level": 1.0, "arima": [0.0]}),
    "AAN+ARMA(2,0)": (dict(model="AAN", orders={"ar": 2}, arma={"ar": [0.3, 0.1]}, persistence={"alpha": 0.4, "beta": 0.1}), {"level": 1.0, "trend": 0.1, "arima": [0.3, 0.1]}, {"level": 1.0, "trend": 0.0, "arima": [0.0, 0.0]}),
    "ARIMA(1,1,1)": (dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}, arma={"ar": [0.4], "ma": [0.2]}), "arima", "eig"),
    "ARIMA(0,1,1)": (dict(model="NNN", orders={"i": 1, "ma": 1}, arma={"ma": [0.3]}), "arima", "eig"),
    "ARIMA(2,2,0)": (dict(model="NNN", orders={"ar": 2, "i": 2}, arma={"ar": [0.3, 0.1]}), "arima", "eig"),
    "ARIMA(1,0,1)+const": (dict(model="NNN", orders={"ar": 1, "ma": 1}, arma={"ar": [0.4], "ma": [0.2]}, constant=2.0), None, None),
}
LOSSES = [("likelihood", "dnorm"), ("likelihood", "dlaplace"), ("likelihood", "ds"), ("likelihood", "dgnorm"),
          ("MSE", None), ("MAE", None), ("HAM", None), ("GTMSE", None), ("MSEh", None)]

def fit(y, kw, ini, loss, dist):
    k = dict(kw)
    k["initial"] = ini
    if loss == "likelihood":
        k["distribution"] = dist
        if dist == "dgnorm":
            k["gnorm_shape"] = 1.5
    k["loss"] = loss
    return ADAM(h=H, **k).fit(y)

def arima_u(kw, n, z):
    """u found from the definition: the shift d of the ARIMA initial states that keeps the errors when the data move by 1."""
    def go(ini, yy):
        m = ADAM(h=H, initial={"arima": list(ini)}, loss="MSE", **kw).fit(yy)
        return np.asarray(m.fitted, dtype=float).ravel(), np.asarray(m.residuals, dtype=float).ravel()
    f0, e0 = go(np.zeros(n), z)
    B = np.array([go(np.eye(n)[j], z)[0] - f0 for j in range(n)]).T
    f1, e1 = go(np.zeros(n), z + 1)
    a = (f1 - f0) - 1
    d = np.linalg.lstsq(B, -a, rcond=None)[0]
    return d, float(np.abs(B @ d + a).max())

out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})

def fvec(m):
    return np.asarray(m.fitted, dtype=float).ravel()
def rvec(m):
    return np.asarray(m.residuals, dtype=float).ravel()
def fc(m):
    return np.asarray(m.predict(h=H)).ravel() if not hasattr(m.predict(h=H), "mean") else np.asarray(m.predict(h=H).mean).ravel()

nfail = 0
for (cname, (kw, ini_spec, u_spec)), (loss, dist), lam, (ds_name, Y) in itertools.product(
        CASES.items(), LOSSES, LAMS, [("up", Y_UP), ("down", Y_DOWN)]):
    if cname == "AAA" and ds_name == "down":
        pass
    try:
        z = bc(Y, lam)
        zt = z + lam
        modes = ["backcasting"] + (["fixed"] if ini_spec is not None else [])
        for mode in modes:
            cond = dict(model=cname, loss=loss, distribution=dist or "none", lam=lam, data=ds_name, initial=mode)
            if mode == "backcasting":
                ini_bc = ini_sbc = "backcasting"
                kw2 = dict(kw)
                if cname.endswith("+const"):
                    kw2["constant"] = 2.0
                    kw2s = dict(kw)
                    kw2s["constant"] = 2.0 + lam * (1 - 0.4)
                else:
                    kw2s = kw2
            else:
                kw2 = kw2s = kw
                if ini_spec == "arima":
                    nst = len(ADAM(h=H, initial="backcasting", **kw).fit(z).initial_value["arima"])
                    u = arima_u(kw, nst, z)
                    rec("max residual of the solve for u", u[1], model=cname, lam=lam, data=ds_name)
                    u = u[0]
                    base = np.array([0.7 * z[0], -0.3 * z[0], 0.2, -0.1][:nst])
                    ini_bc = {"arima": list(base)}
                    ini_sbc = {"arima": list(base + lam * u)}
                else:
                    base = {k: (np.array(v) if isinstance(v, list) else v) for k, v in ini_spec.items()}
                    base["level"] = float(z[:4].mean()) if "level" in base else None
                    ini_bc = {k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in base.items()}
                    ini_sbc = {k: ((list(np.array(v) + lam * np.array(u_spec[k]))) if isinstance(v, np.ndarray) else v + lam * u_spec[k]) for k, v in base.items()}
            m1 = fit(z, kw2, ini_bc, loss, dist)
            m2 = fit(zt, kw2s, ini_sbc, loss, dist)
            lj = (lam - 1) * np.log(Y).sum()
            L1, L2 = float(m1.loss_value), float(m2.loss_value)
            rec("abs loss difference SBC vs BC", abs(L1 - L2), **cond)
            rec("relative loss difference SBC vs BC", abs(L1 - L2) / max(abs(L1), 1e-12), **cond)
            rec("loss of BC fit", L1, **cond)
            rec("max abs error difference", np.max(abs(rvec(m1) - rvec(m2))), **cond)
            rec("max abs fitted shift deviation", np.max(abs((fvec(m2) - fvec(m1)) - lam)), **cond)
            f1, f2 = fc(m1), fc(m2)
            rec("max abs forecast shift deviation", np.max(abs((f2 - f1) - lam)), **cond)
            y1, y2 = inv_bc(f1, lam), inv_sbc(f2, lam)
            rec("max abs data-space forecast difference", np.max(abs(y1 - y2)), **cond)
            rec("forecasts floored by BC inverse", np.sum(lam * f1 + 1 <= 0) if lam > 0 else 0, **cond)
            rec("sigma difference", abs(float(m1.sigma) - float(m2.sigma)), **cond)
    except Exception as e:
        nfail += 1
        rec("failed fit", 1, model=cname, loss=loss, distribution=dist or "none", lam=lam, data=ds_name, error=repr(e)[:120])
rec("number of failed fits", nfail)
p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
else:
    print(len(out), nfail)
