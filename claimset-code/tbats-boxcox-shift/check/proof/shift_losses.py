"""The shift property at identical parameters for other losses, distributions, outliers and
missing values of smooth's TBATS (the likelihood of the normal distribution is in
shift_at_identical_theta.py). Each variant is fitted with BC and with BC + lambda (SBC)
and with BC + 1000; the loss is then evaluated at the same random parameter vectors."""

import json
import os
import warnings

import numpy as np
import smooth
from smooth.adam_general.core.tbats import structure as st

BC, BCI = st.box_cox, st.box_cox_inverse
N = 120
T = np.arange(1, N + 1)
RNG = np.random.default_rng(11)
Y = 50 + 0.1 * T + 5 * np.sin(2 * np.pi * T / 12) + RNG.normal(0, 1.5, N)
Y_OUT = Y.copy()
Y_OUT[[30, 77]] += [25, -20]
Y_NAN = Y.copy()
Y_NAN[[20, 21, 60]] = np.nan
BASE = dict(lags=[1, 12], harmonics=[1], trend="damped", orders=dict(ar=1, ma=1, select=False), lambda_bc=0.4)
VARIANTS = {
    "likelihood, dlaplace": (Y, dict(distribution="dlaplace")),
    "likelihood, ds": (Y, dict(distribution="ds")),
    "likelihood, dgnorm": (Y, dict(distribution="dgnorm")),
    "MSE": (Y, dict(loss="MSE")),
    "MAE": (Y, dict(loss="MAE")),
    "HAM": (Y, dict(loss="HAM")),
    "TMSE": (Y, dict(loss="TMSE", h=6)),
    "GTMSE": (Y, dict(loss="GTMSE", h=6)),
    "MSEh": (Y, dict(loss="MSEh", h=6)),
    "outliers used": (Y_OUT, dict(outliers="use", outliers_level=0.95)),
    "missing values": (Y_NAN, dict()),
}
SHIFTS = {"BC": None, "SBC": "lambda", "+1000": 1000.0}


def patch(shift):
    if shift is None:
        st.box_cox, st.box_cox_inverse = BC, BCI
        return
    c = (lambda lam: lam) if shift == "lambda" else (lambda lam: shift)
    st.box_cox = lambda y, lam: BC(y, lam) + c(lam)
    st.box_cox_inverse = lambda z, lam: BCI(np.asarray(z) - c(lam), lam)


results = []
for name, (data, extra) in VARIANTS.items():
    fits = {}
    for label, shift in SHIFTS.items():
        patch(shift)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits[label] = smooth.TBATS(**{**BASE, **extra}).fit(data)
    patch(None)  # the reference is evaluated with the Box-Cox transform in place
    base = fits["BC"]._best
    loss = "likelihood" if name.startswith("likelihood") or "outliers" in name or "missing" in name else extra["loss"]
    rng = np.random.default_rng(5)
    scale = 0.02 * np.maximum(np.abs(base["B"]), 0.1)
    draws = []
    while len(draws) < 6:
        theta = base["B"] + rng.normal(0, 1, len(base["B"])) * scale
        if base["loss_function"](theta, loss) < 1e50:
            draws.append(theta)
    ref = np.array([base["loss_function"](t, loss) for t in draws])
    for label, shift in SHIFTS.items():
        patch(shift)
        best = fits[label]._best
        same = best["names"] == base["names"]
        values = np.array([best["loss_function"](t, loss) for t in draws]) if same else np.full(6, np.nan)
        results.append({"variable": "loss at identical theta, max relative difference",
                        "value": float(np.max(np.abs(values - ref) / np.abs(ref))),
                        "conditions": {"variant": name, "transform": label}})
        results.append({"variable": "same parameter names",
                        "value": float(same), "conditions": {"variant": name, "transform": label}})
        results.append({"variable": "loss at the BC estimate, BC",
                        "value": float(ref[0]), "conditions": {"variant": name, "transform": label}})
patch(None)
for r in results:
    if r["variable"] != "loss at the BC estimate, BC":
        print(r["conditions"], r["variable"], f"{r['value']:.3g}")
path = os.environ.get("CLAIMSET_RESULTS")
if path:
    with open(path, "w") as f:
        json.dump(results, f)
