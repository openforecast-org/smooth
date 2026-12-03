"""Shared pieces of the H16 check (AC7): ADAM fits of a series and its shifted copy."""
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from smooth import ADAM  # noqa: E402

H = 12


def series(n=96, seed=1, kind="seasonal"):
    """A positive series on the scale of z (the Box-Cox transform): trend, season, noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    if kind == "seasonal":
        return 50 + 0.3 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, n)
    if kind == "stationary":  # a mean-reverting series: AR(1) around 20 with phi = 0.6
        e, x = rng.normal(0, 1, n), np.zeros(n)
        for i in range(1, n):
            x[i] = 0.6 * x[i - 1] + e[i]
        return 20 + x
    raise ValueError(kind)


def regressor(n=96, seed=7):
    return pd.DataFrame({"x": np.random.default_rng(seed).normal(size=n)})


def fit(y, kw, B=None, tight=False, X=None):
    """One ADAM fit. B (with maxeval=1) evaluates the model at that parameter vector."""
    nl = {}
    if B is not None:
        nl = {"B": [float(b) for b in B], "maxeval": 1}
    elif tight:
        nl = {"maxeval": 20000, "xtol_rel": 1e-10, "ftol_rel": 1e-13, "xtol_abs": 1e-12}
    return ADAM(h=H, nlopt_kwargs=nl or None, **kw).fit(y, X) if X is not None else ADAM(h=H, nlopt_kwargs=nl or None, **kw).fit(y)


def summary(m, X=None):
    r = lambda v: np.asarray(v, dtype=float).ravel()  # noqa: E731
    p = m.predict(h=H) if X is None else m.predict(h=H, X=X)
    return {"loss": float(m.loss_value), "res": r(m.residuals), "fit": r(m.fitted), "fc": r(p.mean),
            "B": r(m.coef), "names": [str(n) for n in m.coef_names]}


def gaps(a, b, k):
    """Largest absolute differences between the fit on z (a) and on z + k (b)."""
    return {"loss": abs(a["loss"] - b["loss"]), "errors": float(np.max(np.abs(a["res"] - b["res"]))),
            "fitted": float(np.max(np.abs(a["fit"] + k - b["fit"]))), "forecasts": float(np.max(np.abs(a["fc"] + k - b["fc"])))}


def write(results):
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
