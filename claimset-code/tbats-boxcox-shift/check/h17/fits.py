"""H17: ADAM fitted end to end (default optimiser and starting values) to BC data z and SBC data z + lambda;
and lambda estimated as the minimiser of the likelihood of y (the Jacobian added), BC against SBC."""
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar

from h17common import *  # noqa
from identity import SPECS, INITIALS, predicted

FIT_SPECS = [s for s in SPECS if s not in ("ETS(A,N,M)", "ETS(A,A,M)", "ETS(A,M,N)")]
EST_SPECS = ["ETS(A,N,N)", "ETS(A,A,N)", "AR(1) with constant", "ARIMA(1,1,1)", "ETS(A,N,N)+ARMA(1,1)"]


def fits_case(args):
    spec_name, initial = args
    spec, y = SPECS[spec_name], series()
    X = xreg() if spec.get("X") else None
    out = []
    for (lam, opt) in itertools.product(LAMBDAS, ("default", "tight")):
        z, zt = bc(y, lam), sbc(y, lam)
        nl = TIGHT if opt == "tight" else None
        a = fit(spec, initial, z, maxeval=None, X=X, nl_extra=nl)
        b = fit(spec, initial, zt, maxeval=None, X=X, nl_extra=nl)
        names = [str(n) for n in a.coef_names]
        assert names == [str(n) for n in b.coef_names]
        Ba, Bb = np.asarray(a.coef, dtype=float), np.asarray(b.coef, dtype=float)
        cond = {"model": spec_name, "initial": initial, "lambda": lam, "optimiser": opt}
        sh = [i for i, n in enumerate(names) if n in ("level", "constant") or n.startswith("ARIMAState")]
        other = [i for i in range(len(names)) if i not in sh]
        sa, sb = summary(a), summary(b)
        r = {
            "relative difference of the minimum loss": abs(sa["loss"] - sb["loss"]) / abs(sa["loss"]),
            "maximum absolute difference of the estimates other than the shifted ones":
                float(np.max(np.abs(Ba[other] - Bb[other]))) if other else 0.0,
            "maximum absolute difference of the errors": float(np.max(np.abs(sa["resid"] - sb["resid"]))),
            "maximum absolute difference of the fitted values less lambda": float(np.max(np.abs(sb["fitted"] - sa["fitted"] - lam))),
            "maximum absolute difference of the forecasts less lambda": float(np.max(np.abs(sb["fc"] - sa["fc"] - lam))),
            "loss of BC fit": sa["loss"],
        }
        ev_init = "optimal" if initial == "two-stage" else initial
        delta = match_shift(spec, ev_init, z, zt, Ba, names, X=X)
        at_bc = summary(fit(spec, ev_init, zt, maxeval=1, B=Ba + delta, X=X))["loss"]
        r["relative difference of the SBC loss at the BC estimates (shift matched) from the BC loss"] = abs(at_bc - sa["loss"]) / abs(sa["loss"])
        r["relative excess of the SBC fit loss over the BC fit loss"] = (sb["loss"] - sa["loss"]) / abs(sa["loss"])
        for k in sh:
            r[f"estimated shift of {names[k]} minus its prediction"] = float(Bb[k] - Ba[k] - predicted(spec_name, names, Ba, k, lam))
        for var, v in r.items():
            out.append({"variable": var, "value": float(v), "conditions": cond})
    return out


def jac(y, lam):
    return -(lam - 1) * np.sum(np.log(y))


def profile(args):
    spec_name, initial, dataset, opt = args
    spec = SPECS[spec_name]
    y = series() if dataset == "log-normal" else series_lambda()
    nl = TIGHT if opt == "tight" else None
    out = []

    def J(kind, lam):
        d = bc(y, lam) if kind == "bc" else sbc(y, lam)
        return fit(spec, initial, d, maxeval=None, nl_extra=nl).loss_value + jac(y, lam)

    grid = np.linspace(0, 1, 11)
    Jb, Js = np.array([J("bc", l) for l in grid]), np.array([J("sbc", l) for l in grid])
    cond = {"model": spec_name, "initial": initial, "dataset": dataset, "optimiser": opt}
    out.append({"variable": "maximum relative difference of the loss of y over the grid of lambda",
                "value": float(np.max(np.abs(Jb - Js) / np.abs(Jb))), "conditions": cond})
    out.append({"variable": "grid lambda minimising the loss, BC minus SBC", "value": float(grid[Jb.argmin()] - grid[Js.argmin()]),
                "conditions": cond})
    rb = minimize_scalar(lambda l: J("bc", l), bounds=(0, 1), method="bounded", options={"xatol": 1e-5})
    rs = minimize_scalar(lambda l: J("sbc", l), bounds=(0, 1), method="bounded", options={"xatol": 1e-5})
    out.append({"variable": "estimated lambda, BC", "value": float(rb.x), "conditions": cond})
    out.append({"variable": "estimated lambda, SBC", "value": float(rs.x), "conditions": cond})
    out.append({"variable": "difference of the estimated lambda, SBC minus BC", "value": float(rs.x - rb.x), "conditions": cond})
    out.append({"variable": "relative difference of the loss of y at the estimated lambda", "value": float(abs(rb.fun - rs.fun) / abs(rb.fun)),
                "conditions": cond})
    # the fits at the BC estimate: BC against SBC, parameters other than the shifted ones
    a = fit(spec, initial, bc(y, rb.x), maxeval=None, nl_extra=nl)
    b = fit(spec, initial, sbc(y, rb.x), maxeval=None, nl_extra=nl)
    names = [str(n) for n in a.coef_names]
    other = [i for i, n in enumerate(names) if not (n in ("level", "constant") or n.startswith("ARIMAState"))]
    Ba, Bb = np.asarray(a.coef, dtype=float), np.asarray(b.coef, dtype=float)
    out.append({"variable": "maximum absolute difference of the estimates other than the shifted ones at the BC estimate of lambda",
                "value": float(np.max(np.abs(Ba[other] - Bb[other]))), "conditions": cond})
    return out


if __name__ == "__main__":
    with Pool(4) as p:
        r1 = p.map(fits_case, [(s, i) for s in FIT_SPECS for i in INITIALS], chunksize=1)
        r2 = p.map(profile, [(s, i, d, o) for s in EST_SPECS for i in ("backcasting", "optimal") for d in ("log-normal", "lambda 0.5")
                             for o in ("default", "tight")], chunksize=1)
    results = [r for part in r1 + r2 for r in part]
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
    print(len(results), "results")
