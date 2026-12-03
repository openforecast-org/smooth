"""H17 (at identical parameters, the level moved by lambda): the inverse of BC floors at zero, the inverse of SBC does so for 0 < lambda < 1 only: forecasts of a declining
ETS(A,A,N) and ETS(A,Ad,N) that cross below the floor (data space, BC against SBC)."""
import json
import os

import numpy as np

from h17common import *  # noqa

results = []
HH = 40
t = np.arange(80)
rng = np.random.default_rng(5)
y = 100 - 1.2 * t + rng.normal(0, 1.0, 80)
y = np.maximum(y, 1.0)  # positive data
for model in ("AAN", "AAdN"):
    for lam in (0.0, 0.3, 0.7, 1.0):
        z, zt = bc(y, lam), sbc(y, lam)
        m = ADAM(model=model, initial="optimal", h=HH)
        m.fit(z)
        B = np.asarray(m.coef, dtype=float)
        names = [str(n) for n in m.coef_names]
        Bt = B.copy()
        Bt[names.index("level")] += lam  # the initial level moved by lambda, the other parameters identical
        outs = []
        for d, b in ((z, B), (zt, Bt)):
            m = ADAM(model=model, initial="optimal", h=HH, nlopt_kwargs={"maxeval": 1, "B": list(b)})
            m.fit(d)
            outs.append((np.asarray(m.coef, dtype=float), np.asarray(m.predict(h=HH).mean, dtype=float)))
        fb, fs = outs[0][1], outs[1][1]
        db, ds = bc_inv(fb, lam), sbc_inv(fs, lam)
        cond = {"model": model, "lambda": lam}
        results.append({"variable": "maximum absolute difference of the forecasts in the transformed space less lambda",
                        "value": float(np.max(np.abs(fs - fb - lam))), "conditions": cond})
        results.append({"variable": "maximum absolute difference of the forecasts in the data space",
                        "value": float(np.max(np.abs(ds - db))), "conditions": cond})
        results.append({"variable": "horizons with a negative forecast in the data space, SBC",
                        "value": float(np.sum(ds < 0)), "conditions": cond})
        results.append({"variable": "horizons with a zero forecast in the data space, BC",
                        "value": float(np.sum(db == 0)), "conditions": cond})
        results.append({"variable": "horizons with a transformed BC forecast below -1/lambda (floor active)" if lam > 0
                        else "horizons below the floor (none at lambda = 0)",
                        "value": float(np.sum(lam * fb + 1 < 0)) if lam > 0 else 0.0, "conditions": cond})
        results.append({"variable": "maximum difference of the data-space forecasts where the BC forecast is not floored",
                        "value": float(np.max(np.abs((ds - db)[lam * fb + 1 >= 0]))) if np.any(lam * fb + 1 >= 0) else 0.0,
                        "conditions": cond})
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
print(len(results), "results")
