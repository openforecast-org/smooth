"""Helpers of the H19 checks: BC and SBC, a data generator, and a model of ADAM
evaluated at provided parameters."""

import warnings

import numpy as np

from smooth import ADAM

warnings.filterwarnings("ignore")


def bc(y, lam):
    return np.log(y) if lam == 0 else (y**lam - 1) / lam


def sbc(y, lam):
    return bc(y, lam) + lam


def series(kind, n, seed, level, seasonal=12):
    """A positive series around `level` with trend, seasonality and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    if kind == "rw":
        y = level + np.cumsum(rng.normal(0, 0.06 * level, n))
    else:
        y = (
            level * (1 + 0.003 * t)
            + 0.15 * level * np.sin(2 * np.pi * t / seasonal)
            + np.cumsum(rng.normal(0, 0.01 * level, n))
            + rng.normal(0, 0.05 * level, n)
        )
    return np.abs(y) + 0.02 * level


def extract(m, kw):
    """The estimated parameters of a fitted model, as provided arguments."""
    out = {}
    pv = m.persistence_vector or {}
    pers = {k: float(v) for k, v in pv.items() if k in ("alpha", "beta", "gamma")}
    if pers:
        out["persistence"] = pers
    if m.phi_ is not None and kw.get("model", "")[1:3] == "Ad":
        out["phi"] = float(m.phi_)
    arma = m.arma_parameters_
    if arma:
        out["arma"] = {
            k: [float(v) for v in d.values()] for k, d in arma.items() if len(d)
        }
    out["initial_dict"] = {
        k: (v if isinstance(v, dict) else np.array(v, dtype=float))
        for k, v in m.initial_value.items()
    }
    out["constant"] = float(m.constant_value) if kw.get("constant") else None
    return out


def evaluate(kw, z, X, par, ini, moved=None, h=6, **extra):
    """The model at provided parameters on z, the initial states `moved` (a dict
    of arrays added to the provided initial states) or backcast or solved."""
    kw = dict(kw)
    iv = dict(par["initial_dict"])
    for k, d in (moved or {}).items():
        iv[k] = np.asarray(iv[k], dtype=float) + d
    kw["initial"] = ini if ini in ("backcasting", "complete", "gradient") else iv
    for key in ("persistence", "phi", "arma"):
        if key in par:
            kw[key] = par[key]
    if "gnorm_shape" in par:
        kw["gnorm_shape"] = par["gnorm_shape"]
    if kw.get("constant"):
        kw["constant"] = par["constant"] + (moved or {}).get("constant", 0.0)
    return ADAM(**kw, h=h, **extra).fit(z, X)


def moved_initial(kw, z, zt, X, par, lam):
    """The move of the provided initial states that gives on the shifted data the
    errors of the original data: the level by lam when there is one, otherwise the
    solution of the linear equations (the errors are affine in the initial states)
    for the ARIMA vector. Returns the move and the largest remaining difference."""
    iv = par["initial_dict"]
    if kw.get("constant"):
        return {"constant": lam}, 0.0
    if "level" in iv:
        return {"level": lam}, 0.0
    x = iv["arima"]
    r0 = evaluate(kw, z, X, par, "optimal", h=0).residuals.to_numpy()
    r1 = evaluate(kw, zt, X, par, "optimal", h=0).residuals.to_numpy()
    cols = []
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = 1e-3
        ri = evaluate(kw, zt, X, par, "optimal", {"arima": e}, h=0).residuals.to_numpy()
        cols.append((ri - r1) / 1e-3)
    A = np.column_stack(cols)
    d = np.linalg.lstsq(A, r0 - r1, rcond=None)[0]
    r2 = evaluate(kw, zt, X, par, "optimal", {"arima": d}, h=0).residuals.to_numpy()
    return {"arima": d}, float(np.max(np.abs(r2 - r0)))


def inv_bc(z, lam):
    z = np.asarray(z, dtype=float)
    return np.exp(z) if lam == 0 else np.maximum(lam * z + 1, 0) ** (1 / lam)


def inv_sbc(zt, lam):
    zt = np.asarray(zt, dtype=float)
    if lam == 0:
        return np.exp(zt)
    if lam == 1:
        return zt
    return np.maximum(lam * (zt - lam) + 1, 0) ** (1 / lam)


def data(kind, level, n, seed, x=False):
    """A positive series (and regressors) of the given kind."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    if x:
        y = level * (1 + 0.5 * X[:, 0] - 0.3 * X[:, 1]) + rng.normal(0, 0.06 * level, n)
        return np.abs(y) + 0.02 * level, X
    if kind == "dec":
        t = np.arange(n)
        y = level * (1 - 0.9 * t / n) + rng.normal(0, 0.03 * level, n)
        return np.abs(y) + 0.02 * level, None
    return series(kind, n, seed, level), None


def perturb(par, rng, scale):
    """Other parameters, the same on both data: persistence, ARMA and initial
    states moved."""
    out = dict(par)
    if "persistence" in par:
        out["persistence"] = {k: v * 0.7 for k, v in par["persistence"].items()}
    if "arma" in par:
        out["arma"] = {k: [v * 0.8 for v in vs] for k, vs in par["arma"].items()}
    out["initial_dict"] = {
        k: (v if isinstance(v, dict) else v + scale * rng.normal(size=np.shape(v)))
        for k, v in par["initial_dict"].items()
    }
    return out
