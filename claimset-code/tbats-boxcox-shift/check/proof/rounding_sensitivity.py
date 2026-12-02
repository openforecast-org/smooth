"""Is the difference of two-stage fits under a shift the shift, or the sensitivity of the
optimiser to rounding? The same TBATS (Box-Cox only, no shift) is fitted to the data and
to the data perturbed by relative noise of 1e-14 (rounding size), for each initialisation;
the log-likelihoods at the estimates are compared. Same series and structure as
shift_at_identical_theta.py (damped trend, one period-12 harmonic pair x2, ARMA(1,1))."""

import json
import os
import warnings

import numpy as np
import smooth

N = 120
T = np.arange(1, N + 1)
RNG = np.random.default_rng(20261203)
Y = 50 + 0.1 * T + 5 * np.sin(2 * np.pi * T / 12) + RNG.normal(0, 1.5, N)
SPEC = dict(lags=[1, 12], harmonics=[2], trend="damped", orders=dict(ar=1, ma=1, select=False))
results = []
for initial in ("backcasting", "optimal", "two-stage"):
    for lam in (0.4, None):
        fits = []
        for k in range(6):
            noise = np.random.default_rng(100 + k).normal(0, 1e-14, N) if k else np.zeros(N)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smooth.TBATS(lambda_bc=lam, initial=initial, **SPEC).fit(Y * (1 + noise))
            fits.append((float(m.loglik), float(m.lambda_)))
        ll = np.array([f[0] for f in fits])
        la = np.array([f[1] for f in fits])
        cond = {"initial": initial, "lambda": "estimated" if lam is None else lam}
        results.append({"variable": "perturbed fits, range of the log-likelihood", "value": float(ll.max() - ll.min()), "conditions": cond})
        results.append({"variable": "perturbed fits, range of lambda", "value": float(la.max() - la.min()), "conditions": cond})
        results.append({"variable": "perturbed fits, log-likelihood of the unperturbed fit", "value": float(ll[0]), "conditions": cond})
for r in results:
    print(r["conditions"], r["variable"], f"{r['value']:.3g}")
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
