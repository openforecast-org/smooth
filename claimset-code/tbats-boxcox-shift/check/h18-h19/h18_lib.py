"""Helpers of the H18 checks: smooth's TBATS with the Box-Cox transform (BC) or the
shifted one (SBC), by replacing box_cox and box_cox_inverse of its structure module."""

import warnings

import numpy as np

from smooth.adam_general.core.tbats import structure as st
from smooth.adam_general.core.tbats_model import TBATS
from smooth.adam_general.core.utils.utils import _exp_r, _pow_r

warnings.filterwarnings("ignore")
_BC, _BC_INV = st.box_cox, st.box_cox_inverse


def _sbc(y, lam):
    return _BC(y, lam) + lam


def _sbc_inverse(z, lam):
    z = np.asarray(z, dtype=float)
    if lam == 0:
        return _exp_r(z)
    if lam == 1:
        return z
    return _pow_r(np.maximum(lam * (z - lam) + 1, 0), 1 / lam)


def use(kind):
    """Switch the transform of TBATS: "bc" or "sbc"."""
    st.box_cox, st.box_cox_inverse = (_BC, _BC_INV) if kind == "bc" else (_sbc, _sbc_inverse)


class TbatsUse(TBATS):
    """TBATS evaluated at the provided parameters nlopt_kwargs["B"] (not estimated)."""

    def _settings(self):
        s = super()._settings()
        s["model_do"] = "use"
        return s


def make_data(kind, level, n, seed, period=12):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = (
        level * (1 + 0.004 * t)
        + 0.15 * level * np.sin(2 * np.pi * t / period)
        + 0.05 * level * np.cos(4 * np.pi * t / period)
        + np.cumsum(rng.normal(0, 0.01 * level, n))
        + rng.normal(0, 0.04 * level, n)
    )
    if kind == "outliers":
        idx = rng.choice(np.arange(10, n - 5), 3, replace=False)
        y[idx] += rng.choice([-1, 1], 3) * 0.6 * level
    return np.abs(y) + 0.02 * level


def summary(m, lam_used):
    b = m._best
    f = b["fitted"]
    init = b["initial_read"]["states"]
    return {
        "loss": float(b["loss_value"]),
        "errors": np.asarray(f["errors"], dtype=float),
        "fitted_bc": np.asarray(f["fitted"], dtype=float),
        "forecast_bc": None if b["forecast_bc"] is None else np.asarray(b["forecast_bc"], dtype=float),
        "level0": float(init["level"]),
        "trend0": float(init["trend"]) if "trend" in init and init["trend"] is not None else 0.0,
        "sin0": np.asarray(init["sin"], dtype=float),
        "cos0": np.asarray(init["cos"], dtype=float),
        "B": np.asarray(b["B"], dtype=float),
        "names": list(b["names"]),
        "lambda": float(b["elements"]["lambda"]),
        "scale": float(b["scale"]),
        "fitted": np.asarray(m.fitted, dtype=float),
    }
