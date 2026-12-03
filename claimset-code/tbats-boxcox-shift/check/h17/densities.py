"""H17: smooth's log-density of additive-error ADAM (calculate_likelihood, the greybox densities) at the data and fitted
values of BC against SBC (both moved by lambda): the location-family distributions the likelihood can take."""
import json
import os

import numpy as np

from h17common import *  # noqa
from smooth.adam_general.core.utils.utils import calculate_likelihood

results = []
rng = np.random.default_rng(3)
y = series()
fitted = y * (1 + rng.normal(0, 0.03, len(y)))  # any fitted values: the identity is algebraic
for dist, other in (("dnorm", None), ("dlaplace", None), ("ds", None), ("dgnorm", 1.5), ("dgnorm", 3.0), ("dlogis", None)):
    for lam in LAMBDAS:
        zb, fb = bc(y, lam), bc(fitted, lam)
        e = zb - fb
        scale = {"dnorm": float(np.mean(e ** 2)), "dlaplace": float(np.mean(np.abs(e))), "ds": float(np.mean(np.sqrt(np.abs(e))) / 2),
                 "dgnorm": float(np.mean(np.abs(e) ** (other or 2)) ** (1 / (other or 2))), "dlogis": float(np.std(e))}[dist]
        l_bc = calculate_likelihood(dist, "A", zb, fb.reshape(-1, 1), scale, other)
        l_sbc = calculate_likelihood(dist, "A", zb + lam, (fb + lam).reshape(-1, 1), scale, other)
        results.append({"variable": "maximum absolute difference of the log-density, SBC against BC",
                        "value": float(np.max(np.abs(l_sbc - l_bc))),
                        "conditions": {"distribution": dist, "shape": other or 0.0, "lambda": lam}})
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
print(len(results), "results")
