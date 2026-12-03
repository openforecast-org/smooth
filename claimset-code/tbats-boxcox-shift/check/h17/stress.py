"""H17: the equivariance of the initial states of backcasting in ARMA with a constant. At identical parameters
(constant moved by the least-squares shift), the errors of BC and SBC data against the MA parameter and the
sample size, for backcasting and for optimal initials; and the same for ETS with ARMA and ARIMA with differencing."""
import json
import os

import numpy as np

from h17common import *  # noqa

results = []
SPECS = {
    "ARMA(1,1) with constant": (dict(model="NNN", orders={"ar": 1, "ma": 1}, constant=True), "constant"),
    "AR(1) with constant": (dict(model="NNN", orders={"ar": 1}, constant=True), "constant"),
    "ETS(A,N,N)+ARMA(1,1)": (dict(model="ANN", orders={"ar": 1, "ma": 1}), "level"),
    "ARIMA(1,1,1)": (dict(model="NNN", orders={"ar": 1, "i": 1, "ma": 1}), None),
}
for name, (spec, shift_name) in SPECS.items():
    for n in (30, 60, 120, 240):
        y = series(n=n)
        for theta in (-0.99, -0.95, -0.9, -0.5, 0.0, 0.5, 0.9):
            if "ma" not in str(spec.get("orders")) and theta != 0.0:
                continue
            for initial in ("backcasting", "optimal"):
                for lam in (0.5, 1.0):
                    z, zt = bc(y, lam), sbc(y, lam)
                    phi = 0.8
                    base = fit(spec, initial, z, maxeval=1)
                    names = [str(k) for k in base.coef_names]
                    B = np.asarray(base.coef, dtype=float).copy()
                    c0 = float(np.mean(z) * (1 - phi))
                    for i, k in enumerate(names):
                        B[i] = {"phi1[1]": phi, "theta1[1]": theta, "constant": c0}.get(k, B[i] if k != "level" else float(np.mean(z)))
                        if k == "alpha":
                            B[i] = 0.3
                    ev = lambda d, b: summary(fit(spec, initial, d, maxeval=1, B=b))
                    a, s0 = ev(z, B), ev(zt, B)
                    if a["loss"] >= 1e99:  # outside the admissible region: a penalty, not a loss
                        continue
                    sh = [i for i, k in enumerate(names) if k in ("level", "constant") or k.startswith("ARIMAState")]
                    delta = np.zeros(len(B))
                    if sh:
                        cols = []
                        for k in sh:
                            Bk = B.copy(); Bk[k] += 1.0
                            cols.append(ev(zt, Bk)["resid"] - s0["resid"])
                        delta[sh] = np.linalg.lstsq(np.column_stack(cols), a["resid"] - s0["resid"], rcond=None)[0]
                    t = ev(zt, B + delta)
                    cond = {"model": name, "initial": initial, "lambda": lam, "MA parameter": theta, "observations": n}
                    d = float(np.max(np.abs(t["resid"] - a["resid"])))
                    results.append({"variable": "maximum absolute difference of the errors", "value": d, "conditions": cond})
                    results.append({"variable": "relative difference of the loss", "value": abs(t["loss"] - a["loss"]) / abs(a["loss"]),
                                    "conditions": cond})
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
print(len(results), "results")
