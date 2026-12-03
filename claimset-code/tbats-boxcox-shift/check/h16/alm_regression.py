"""H16 (AC7): greybox ALM, a regression of z and z + k with and without an intercept, location distributions.
(a) identical parameters (the intercept moved by k, through `parameters=`), (b) tight optimisation of both from their own
starts, (c) the control without an intercept, at its own optimum on each."""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa
from greybox import ALM

rng = np.random.default_rng(5)
n = 100
x, w = rng.normal(size=n), rng.normal(size=n)
z = 20 + 2 * x + 0.5 * w + rng.normal(0, 1, n)
TIGHT = {"maxeval": 50000, "xtol_rel": 1e-12, "ftol_rel": 1e-14, "xtol_abs": 1e-12}
results = []


def rec(name, v, **c):
    results.append({"variable": name, "value": float(v), "conditions": c})


for dist in ["dnorm", "dlaplace", "ds", "dgnorm", "dlogis", "dt"]:
    for intercept in (True, False):
        M = np.column_stack(([np.ones(n)] if intercept else []) + [x, w])
        for k in (0.3, 1.0):
            c = dict(distribution=dist, intercept=intercept, k=k)
            a = ALM(distribution=dist).fit(M, z)
            B = np.array(a.B_, dtype=float)
            if intercept:
                B[len(B) - M.shape[1]] += k  # the distribution's own parameter, if any, comes first in B_
            b = ALM(distribution=dist, parameters=B).fit(M, z + k)
            rec("regression, identical parameters: difference in loss", abs(a.loss_value - b.loss_value), **c)
            rec("regression, identical parameters: largest difference in residuals",
                np.max(np.abs(np.asarray(a.residuals, float) - np.asarray(b.residuals, float))), **c)
            at = ALM(distribution=dist, nlopt_kargs=TIGHT).fit(M, z)
            bt = ALM(distribution=dist, nlopt_kargs=TIGHT).fit(M, z + k)
            rec("regression, tight optimisation: difference in minimised loss", abs(at.loss_value - bt.loss_value), **c)
            rec("regression, tight optimisation: largest difference in residuals",
                np.max(np.abs(np.asarray(at.residuals, float) - np.asarray(bt.residuals, float))), **c)
            print(c, f"{abs(a.loss_value - b.loss_value):.1e} {abs(at.loss_value - bt.loss_value):.1e}", flush=True)
write(results)
