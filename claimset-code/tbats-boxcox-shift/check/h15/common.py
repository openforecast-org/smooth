"""Shared pieces of the H15 check: the two transforms and a seasonal test series."""
import contextlib
import json
import os
import warnings

import numpy as np

from smooth.adam_general.core.tbats import structure as st

warnings.filterwarnings("ignore")
_BC = st.box_cox
_BCI = st.box_cox_inverse


def sbc(y, lam):
    """TM9: (y^lam - 1)/lam + lam for 0 < lam < 1, y for lam = 1, log(y) for lam = 0."""
    y = np.asarray(y, dtype=float)
    return y.copy() if lam == 1 else _BC(y, lam) + lam


def sbc_inverse(z, lam):
    """TM9: max(lam (z - lam) + 1, 0)^(1/lam), z for lam = 1 (no floor), exp(z) for lam = 0."""
    z = np.asarray(z, dtype=float)
    return z.copy() if lam == 1 else _BCI(z - lam, lam)


def scaled(y, lam):
    """Negative control: the Box-Cox transform times 1.01 (not a shift)."""
    return 1.01 * _BC(y, lam)


def scaled_inverse(z, lam):
    return _BCI(np.asarray(z, dtype=float) / 1.01, lam)


@contextlib.contextmanager
def transform(kind):
    """Put the Box-Cox ('bc'), the shifted Box-Cox ('sbc') or a scaled control into TBATS."""
    pair = {"bc": (_BC, _BCI), "sbc": (sbc, sbc_inverse), "scaled": (scaled, scaled_inverse)}[kind]
    st.box_cox, st.box_cox_inverse = pair
    try:
        yield
    finally:
        st.box_cox, st.box_cox_inverse = _BC, _BCI


def series(n=96, seed=3):
    """A positive seasonal series, period 12, with a trend and noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(1, n + 1)
    return 200 + 1.5 * t + 30 * np.sin(2 * np.pi * t / 12) + 10 * np.cos(4 * np.pi * t / 12) + rng.normal(0, 6, n) * (1 + t / n)


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1e-8)))


def write(results):
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(results, f)
