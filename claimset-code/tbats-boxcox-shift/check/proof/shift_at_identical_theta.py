"""Independent check of the shift property through smooth's TBATS internals.

For several structures and all five initialisations, TBATS is fitted with the Box-Cox
transform, with the shifted Box-Cox (+lambda) and with arbitrary constant shifts
(+1000, -7). The log-likelihood and the pointwise log-densities are then evaluated
at the SAME parameter vectors (random draws around the BC estimate) with every fitted
object, and the errors, the fitted values (in the transformed space, less the shift) and
the initial level are compared at the estimates. Written from the claim, not from the
author's scripts."""

import json
import os
import warnings
from multiprocessing import Pool

import numpy as np
import smooth
from smooth.adam_general.core.tbats import structure as st

BC, BCI = st.box_cox, st.box_cox_inverse
N = 120
T = np.arange(1, N + 1)
RNG = np.random.default_rng(20261203)
Y = 50 + 0.1 * T + 5 * np.sin(2 * np.pi * T / 12) + RNG.normal(0, 1.5, N)
XREG = np.column_stack([RNG.normal(0, 1, N + 12)])
XREG[:N, 0] += 0.02 * Y - Y.mean() * 0.02

CONFIGS = {
    "level": dict(lags=[1], trend="none", orders=dict(ar=0, ma=0, select=False)),
    "additive trend": dict(lags=[1], trend="additive", orders=dict(ar=0, ma=0, select=False)),
    "damped, harmonics, ARMA(1,1)": dict(
        lags=[1, 12], harmonics=[2], trend="damped", orders=dict(ar=1, ma=1, select=False)
    ),
    "damped, harmonics, regressor": dict(
        lags=[1, 12], harmonics=[1], trend="damped", orders=dict(ar=0, ma=0, select=False), X=True
    ),
}
INITIALS = ("backcasting", "complete", "optimal", "two-stage", "gradient")
SHIFTS = {"BC": None, "SBC": "lambda", "+1000": 1000.0, "-7": -7.0}


def patch(shift):
    """Install the transform; the shift is a number, 'lambda' or None."""
    if shift is None:
        st.box_cox, st.box_cox_inverse = BC, BCI
        return
    c = (lambda lam: lam) if shift == "lambda" else (lambda lam: shift)
    st.box_cox = lambda y, lam: BC(y, lam) + c(lam)
    st.box_cox_inverse = lambda z, lam: BCI(np.asarray(z) - c(lam), lam)


def fit(config, initial, shift, lam, head):
    patch(shift)
    spec = dict(CONFIGS[config])
    use_x = spec.pop("X", False)
    kwargs = dict(lambda_bc=lam, initial=initial, head_length=head, **spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smooth.TBATS(**kwargs)
        model.fit(Y, X=XREG[:N] if use_x else None)
    return model


def thetas(best, n=6):
    """Random parameter vectors around the estimate that the bounds accept."""
    rng = np.random.default_rng(7)
    scale = 0.02 * np.maximum(np.abs(best["B"]), 0.1)
    draws = []
    while len(draws) < n:
        theta = best["B"] + rng.normal(0, 1, len(best["B"])) * scale
        if best["loss_function"](theta, "likelihood") < 1e50:
            draws.append(theta)
    return draws


def case(args):
    config, initial, lam, head = args
    out = {}
    models = {name: fit(config, initial, shift, lam, head) for name, shift in SHIFTS.items()}
    patch(None)  # the reference is evaluated with the Box-Cox transform in place
    base = models["BC"]._best
    draws = thetas(base)
    ref_loss = np.array([base["loss_function"](t, "likelihood") for t in draws])
    ref_lik = [base["point_lik"](t) for t in draws]
    for name, model in models.items():
        shift = SHIFTS[name]
        patch(shift)
        best = model._best
        same_names = best["names"] == base["names"]
        lam_hat = best["elements"]["lambda"]
        c = {"lambda": lam_hat, None: 0.0}.get(shift, shift)
        loss = np.array([best["loss_function"](t, "likelihood") for t in draws])
        lik = [best["point_lik"](t) for t in draws]
        out[name] = {
            "same names": same_names,
            "loss at identical theta, max relative difference": float(
                np.max(np.abs(loss - ref_loss) / np.abs(ref_loss))
            ),
            "log-density at identical theta, max absolute difference": float(
                max(np.max(np.abs(a - b)) for a, b in zip(lik, ref_lik))
            ),
            "errors at the estimates, max absolute difference": float(
                np.max(np.abs(best["fitted"]["errors"] - base["fitted"]["errors"]))
            ),
            "fitted less shift, max absolute difference": float(
                np.max(np.abs(best["fitted"]["fitted"] - c - base["fitted"]["fitted"]))
            ),
            "initial level less shift, difference": float(
                best["initial_read"]["states"]["level"]
                - c
                - base["initial_read"]["states"]["level"]
            ),
            "loglik difference": float(best["loglik"] - base["loglik"]),
            "lambda difference": float(lam_hat - base["elements"]["lambda"]),
            "estimated B difference (max abs)": float(np.max(np.abs(best["B"] - base["B"])))
            if same_names
            else float("nan"),
            "scale relative difference": float(best["scale"] / base["scale"] - 1),
            "loss at own estimate": float(best["loss_value"]),
        }
    patch(None)
    return args, out


if __name__ == "__main__":
    tasks = [
        (config, initial, lam, None)
        for config in CONFIGS
        for initial in INITIALS
        for lam in (0.4, None)
    ]
    tasks += [("damped, harmonics, ARMA(1,1)", "backcasting", 0.4, 12)]
    tasks += [("damped, harmonics, ARMA(1,1)", "complete", None, 12)]
    with Pool(4) as pool:
        rows = pool.map(case, tasks)
    results = []
    for (config, initial, lam, head), out in rows:
        for name, values in out.items():
            for variable, value in values.items():
                results.append(
                    {
                        "variable": variable,
                        "value": float(value),
                        "conditions": {
                            "structure": config,
                            "initial": initial,
                            "lambda": "estimated" if lam is None else lam,
                            "head_length": "default" if head is None else head,
                            "transform": name,
                        },
                    }
                )
    worst = {}
    for r in results:
        v = r["variable"]
        if v in ("same names", "loss at own estimate"):
            continue
        worst[v] = max(worst.get(v, 0.0), abs(r["value"]) if np.isfinite(r["value"]) else np.inf)
    for v, w in worst.items():
        print(f"{v}: {w:.3g}")
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
