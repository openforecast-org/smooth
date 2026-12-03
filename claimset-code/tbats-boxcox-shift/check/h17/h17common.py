"""Helpers of the H17 checks: ADAM evaluated at given parameters on BC and SBC data."""
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from smooth import ADAM  # noqa: E402

H = 6
LAMBDAS = [0.0, 0.3, 0.7, 1.0]
TIGHT = {"maxeval": 5000, "xtol_rel": 1e-10, "ftol_rel": 1e-12}
SHIFTABLE = ("level", "constant", "ARIMAState")


def series(kind="big", n=120, seed=1):
    """Positive monthly series; "big" has y > 1 throughout, "small" has y < 1."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = np.exp(4 + 0.004 * t + 0.15 * np.sin(2 * np.pi * t / 12)
               + 0.015 * np.cumsum(rng.normal(0, 0.1, n)) + rng.normal(0, 0.05, n))
    return y if kind == "big" else y / 200.0


def series_lambda(lam=0.5, n=120, seed=4):
    """Positive series whose Box-Cox transform at lam is a local level plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    z = 3 + np.cumsum(rng.normal(0, 0.1, n)) + rng.normal(0, 0.6, n)
    return (1 + lam * z) ** (1 / lam)


def xreg(n=120, seed=7):
    rng = np.random.default_rng(seed)
    return np.column_stack([np.sin(np.arange(n) / 5.0) + 0.3 * rng.normal(size=n),
                            rng.normal(size=n)])


def bc(y, lam):
    return np.log(y) if lam == 0 else (y ** lam - 1) / lam


def bc_inv(z, lam):
    return np.exp(z) if lam == 0 else np.maximum(lam * z + 1, 0) ** (1 / lam)


def sbc(y, lam):
    return bc(y, lam) + lam


def sbc_inv(zt, lam):
    if lam == 0:
        return np.exp(zt)
    if lam == 1:
        return zt
    return np.maximum(lam * (zt - lam) + 1, 0) ** (1 / lam)


def build(spec, initial, maxeval, B=None, nl_extra=None, **extra):
    kw = dict(spec)
    kw.pop("X", None)
    nl = {} if maxeval is None else {"maxeval": maxeval}
    if B is not None:
        nl["B"] = list(B)
    nl.update(nl_extra or {})
    return ADAM(initial=initial, h=H, nlopt_kwargs=nl, **kw, **extra)


def fit(spec, initial, data, maxeval=300, B=None, X=None, nl_extra=None, **extra):
    m = build(spec, initial, maxeval, B, nl_extra, **extra)
    if spec.get("X", False):
        m.fit(data, X)
    else:
        m.fit(data)
    return m


def summary(m):
    st = np.asarray(m.states, dtype=float)
    return dict(loss=float(m.loss_value), resid=np.asarray(m.residuals, dtype=float),
                fitted=np.asarray(m.fitted, dtype=float),
                fc=np.asarray(m.predict(h=H).mean, dtype=float), states=st,
                F=np.asarray(m.transition, dtype=float), w=np.asarray(m.measurement, dtype=float),
                B=np.asarray(m.coef, dtype=float), names=list(m.coef_names))


def match_shift(spec, initial, z, zt, B, names, X=None, **ekw):
    """The shift of the initial states and the constant in B (least squares on the errors, which are affine in them)
    that makes the errors of zt at B + shift those of z at B; returns the shift and the worst residual."""
    ev = lambda d, b: summary(fit(spec, initial, d, maxeval=1, B=b, X=X, **ekw))
    r_bc, r0 = ev(z, B)["resid"], ev(zt, B)["resid"]
    sh = [i for i, n in enumerate(names) if n in ("level", "constant") or n.startswith("ARIMAState")]
    delta = np.zeros(len(B))
    if sh:
        cols = []
        for k in sh:
            Bk = np.array(B, dtype=float)
            Bk[k] += 1.0
            cols.append(ev(zt, Bk)["resid"] - r0)
        A = np.column_stack(cols)
        delta[sh] = np.linalg.lstsq(A, r_bc - r0, rcond=None)[0]
    return delta
