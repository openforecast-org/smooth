"""H20 check (AC10): greybox ALM on BC and SBC data, at identical parameters, estimated, and the profile over lambda."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, warnings, itertools
import numpy as np
warnings.filterwarnings("ignore")
from greybox import ALM

rng = np.random.default_rng(23)
n = 120
x = np.column_stack([rng.normal(size=n), rng.uniform(size=n)])
Y = np.exp(2.5 + 0.4 * x[:, 0] - 0.5 * x[:, 1] + rng.normal(0, 0.25, n))  # positive
bc = lambda y, lam: np.log(y) if lam == 0 else (y ** lam - 1) / lam
inv_bc = lambda z, lam: np.exp(z) if lam == 0 else np.maximum(lam * z + 1, 0) ** (1 / lam)
inv_sbc = lambda zt, lam: zt if lam == 1 else (np.exp(zt) if lam == 0 else np.maximum(lam * (zt - lam) + 1, 0) ** (1 / lam))
X1 = np.column_stack([np.ones(n), x])
X0 = x
out = []
def rec(var, val, **cond):
    out.append({"variable": var, "value": float(val), "conditions": cond})

MODELS = {  # name: (design, orders, sum of AR coefficients used at identical parameters, B at identical parameters)
    "intercept + 2 regressors": (X1, (0, 0, 0), None),
    "intercept + AR(1)": (X1, (1, 0, 0), None),
    "intercept + AR(2)": (X1, (2, 0, 0), None),
    "intercept + I(1) + AR(1)": (X1, (1, 1, 0), None),
    "no intercept (outside C1)": (X0, (0, 0, 0), None),
}
DL = [("dnorm", "likelihood"), ("dlaplace", "likelihood"), ("ds", "likelihood"), ("dgnorm", "likelihood"),
      ("dnorm", "MSE"), ("dnorm", "MAE"), ("dnorm", "HAM")]
LAMS = [0.0, 0.3, 0.7, 1.0]

def mk(dist, loss, orders, **kw):
    extra = {"shape": 1.5} if dist == "dgnorm" else {}
    return ALM(distribution=dist, loss=loss, orders=orders, **extra, **kw)

for (mname, (X, orders, _)), (dist, loss), lam in itertools.product(MODELS.items(), DL, LAMS):
    cond = dict(model=mname, distribution=dist, loss=loss, lam=lam)
    try:
        z = bc(Y, lam)
        m1 = mk(dist, loss, orders).fit(X, z)
        m2 = mk(dist, loss, orders).fit(X, z + lam)
        B1, B2 = np.asarray(m1.B_, dtype=float), np.asarray(m2.B_, dtype=float)
        has_int = X is X1
        p = orders[0]
        phis = B1[len(B1) - p:] if p else np.array([])
        du = lam * (1 - phis.sum()) if (has_int and orders[1] == 0) else 0.0
        exp = np.zeros_like(B1); 
        if has_int:
            off = len(B1) - (X.shape[1] + p)
            exp[off] = du
        # estimated: the minimiser
        rec("max abs difference of coefficients SBC minus BC, from intercept moved by lambda*(1 - sum AR)", np.max(abs((B2 - B1) - exp)), **cond)
        rec("difference of minimised loss SBC minus BC", float(m2.loss_value) - float(m1.loss_value), **cond)
        rec("max abs error difference", np.max(abs(np.asarray(m1.residuals).ravel() - np.asarray(m2.residuals).ravel())), **cond)
        rec("max abs fitted shift deviation", np.max(abs(np.asarray(m2.fitted).ravel() - np.asarray(m1.fitted).ravel() - lam)), **cond)
        # identical parameters: evaluate BC at B1 and SBC at B1 + exp (no estimation)
        e1 = mk(dist, loss, orders, parameters=B1).fit(X, z)
        e2 = mk(dist, loss, orders, parameters=B1 + exp).fit(X, z + lam)
        rec("identical parameters: loss difference SBC minus BC", float(e2.loss_value) - float(e1.loss_value), **cond)
        rec("identical parameters: max abs error difference", np.max(abs(np.asarray(e1.residuals).ravel() - np.asarray(e2.residuals).ravel())), **cond)
        rec("identical parameters: max abs fitted shift deviation", np.max(abs(np.asarray(e2.fitted).ravel() - np.asarray(e1.fitted).ravel() - lam)), **cond)
        rec("identical parameters: max abs data-space fitted difference (floor excluded at lambda=1)", np.max(abs(inv_bc(np.asarray(e1.fitted).ravel(), lam) - inv_sbc(np.asarray(e2.fitted).ravel(), lam))[(lam * np.asarray(e1.fitted).ravel() + 1 > 0) | (lam < 1)]), **cond)
    except Exception as ex:
        rec("failed fit", 1, error=repr(ex)[:100], **cond)

# profile over lambda (dnorm likelihood, intercept + AR(1) and intercept + 2 regressors): BC vs SBC, Jacobian added
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
for mname in ["intercept + 2 regressors", "intercept + AR(1)"]:
    X, orders, _ = MODELS[mname]
    P1, P2 = [], []
    for lam in GRID:
        z = bc(Y, lam)
        a = mk("dnorm", "likelihood", orders).fit(X, z); b = mk("dnorm", "likelihood", orders).fit(X, z + lam)
        jac = (lam - 1) * np.log(Y).sum()
        P1.append(float(a.loss_value) - jac); P2.append(float(b.loss_value) - jac)
    P1, P2 = np.array(P1), np.array(P2)
    rec("max abs difference of the profiles", np.max(abs(P1 - P2)), model=mname)
    rec("argmin lambda of the BC profile", GRID[int(np.argmin(P1))], model=mname)
    rec("argmin lambda of the SBC profile", GRID[int(np.argmin(P2))], model=mname)
    rec("minimum of the BC profile", P1.min(), model=mname)

# polished minimum: the same optimiser (Nelder-Mead with an absolute initial simplex) started at the reported BC estimate and at the same point moved by the shift
from scipy.optimize import minimize
for mname in ["intercept + 2 regressors", "intercept + AR(1)"]:
    X, orders, _ = MODELS[mname]
    for (dist, loss), lam in itertools.product([("dlaplace", "likelihood"), ("ds", "likelihood"), ("dnorm", "MAE"), ("dnorm", "HAM")][: (2 if orders[0] else 4)], LAMS):
        cond = dict(model=mname, distribution=dist, loss=loss, lam=lam)
        try:
            z = bc(Y, lam)
            m1 = mk(dist, loss, orders).fit(X, z); m2 = mk(dist, loss, orders).fit(X, z + lam)
            B1 = np.asarray(m1.B_, dtype=float); B2 = np.asarray(m2.B_, dtype=float)
            p = orders[0]; off = len(B1) - (X.shape[1] + p)
            exp = np.zeros_like(B1); exp[off] = lam * (1 - B1[len(B1) - p:].sum())
            MAXF = 400 if p else 2000
            f = lambda B, yy: float(mk(dist, loss, orders, parameters=B).fit(X, yy).loss_value)
            simplex = lambda x0: np.vstack([x0] + [x0 + 0.1 * np.eye(len(x0))[j] for j in range(len(x0))])
            r1 = minimize(f, B1, args=(z,), method="Nelder-Mead", options=dict(initial_simplex=simplex(B1), xatol=1e-7, fatol=1e-10, maxiter=MAXF, maxfev=MAXF))
            r2 = minimize(f, B1 + exp, args=(z + lam,), method="Nelder-Mead", options=dict(initial_simplex=simplex(B1 + exp), xatol=1e-7, fatol=1e-10, maxiter=MAXF, maxfev=MAXF))
            rec("polished minimum, SBC minus BC", r2.fun - r1.fun, **cond)
            rec("polished minimiser, max abs difference SBC minus BC minus lambda*u shift", np.max(abs((r2.x - r1.x) - exp)), **cond)
            rec("reported ALM loss minus polished minimum, BC", float(m1.loss_value) - r1.fun, **cond)
            rec("reported ALM loss minus polished minimum, SBC", float(m2.loss_value) - r2.fun, **cond)
        except Exception as ex:
            rec("failed fit", 1, error=repr(ex)[:100], **cond)

p = os.environ.get("CLAIMSET_RESULTS")
if os.environ.get("DBG"):
    json.dump(out, open(os.environ["DBG"], "w"))
if p:
    json.dump(out, open(p, "w"))
