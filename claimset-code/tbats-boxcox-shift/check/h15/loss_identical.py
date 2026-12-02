"""H15: the loss of TBATS at identical parameter vectors with BC and with SBC.
Four initialisations, lambda fixed and estimated, the built-in losses, the four densities."""
import itertools
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa
from smooth import TBATS
from smooth.adam_general.core.tbats import structure as st

y = series()
RNG = np.random.default_rng(2024)
NDRAW = 6
INITIALS = ["backcasting", "complete", "optimal", "two-stage"]
LAMBDAS = [0.0, 0.3, 0.7, 1.0, "est"]
LOSSES_ALL = ["likelihood", "MSE", "MAE", "HAM", "MSEh", "TMSE", "GTMSE", "MSCE", "GPL"]
DISTS = ["dnorm", "dlaplace", "ds", "dgnorm"]
TRENDS = ["additive", "damped"]
results, rows = [], []


def model(trend, lam, loss, dist, initial):
    return TBATS(lags=[1, 12], harmonics=[2], trend=trend,
                 orders={"ar": 1, "ma": 1, "select": False}, distribution=dist,
                 lambda_bc=None if lam == "est" else lam, loss=loss, initial=initial,
                 h=6, nlopt_kwargs={"maxeval": 1})


def draw(names, lam_scale):
    B = {}
    for n in names:
        if n == "alpha": B[n] = RNG.uniform(0.02, 0.3)
        elif n == "beta": B[n] = RNG.uniform(0.0, 0.02)
        elif n == "phi": B[n] = RNG.uniform(0.8, 0.98)
        elif n.startswith("gamma"): B[n] = RNG.normal(0, 0.003)
        elif n.startswith("phi") or n.startswith("theta"): B[n] = RNG.normal(0.15, 0.1)
        elif n == "lambda": B[n] = RNG.uniform(0.1, 0.9)
        elif n == "shape": B[n] = RNG.uniform(0.7, 2.5)
        else: B[n] = RNG.normal(0, 0.02 * lam_scale)
    return B


for initial, trend, loss, dist, lam in itertools.product(INITIALS, TRENDS, LOSSES_ALL, DISTS, LAMBDAS):
    if loss != "likelihood" and (dist != "dnorm" or lam == "est"):
        continue
    if lam == "est" and loss != "likelihood":
        continue
    fits = {}
    for kind in ("bc", "sbc"):
        with transform(kind):
            fits[kind] = model(trend, lam, loss, dist, initial).fit(y)
    names = fits["bc"].coef_names
    assert names == fits["sbc"].coef_names
    lam_used = 0.5 if lam == "est" else lam
    scale = float(np.std(_ := st.box_cox(y, lam_used))) if lam != "est" else float(np.std(y))
    diffs, values, ok, tries = [], [], 0, 0
    while ok < NDRAW and tries < 60:
        tries += 1
        Bd = draw(names, scale)
        B = np.array([Bd[n] for n in names])
        v = {}
        for kind in ("bc", "sbc"):
            with transform(kind):
                v[kind] = fits[kind]._best["loss_function"](B, loss)
        diffs.append(rel(v["bc"], v["sbc"]))
        if v["bc"] < 1e90:
            ok += 1
            values.append(v["bc"])
    cond = dict(initial=initial, trend=trend, loss=loss, distribution=dist, lam=str(lam))
    rows.append((cond, max(diffs), ok, float(np.ptp(values)) if values else 0.0, tries))


# Negative control: a scaled (not shifted) transform must show a difference
control = []
for initial in INITIALS:
    for loss in ("likelihood", "MSE"):
        fits = {}
        for kind in ("bc", "scaled"):
            with transform(kind):
                fits[kind] = model("additive", 0.5, loss, "dnorm", initial).fit(y)
        names = fits["bc"].coef_names
        for _try in range(60):
            Bd = draw(names, float(np.std(st.box_cox(y, 0.5))))
            B = np.array([Bd[n] for n in names])
            v = {}
            for kind in ("bc", "scaled"):
                with transform(kind):
                    v[kind] = fits[kind]._best["loss_function"](B, loss)
            if v["bc"] < 1e90:
                break
        control.append(rel(v["bc"], v["scaled"]))
results.append({"variable": "smallest relative difference of the loss, scaled control against BC",
                "value": min(control), "conditions": {"cases": len(control)}})
results.append({"variable": "control cases with a feasible draw", "value": sum(c > 0 for c in control)})

worst = max(r[1] for r in rows)
n_eval = sum(r[2] for r in rows)
results += [
    {"variable": "maximum relative difference of the loss, SBC against BC, at identical parameters", "value": worst,
     "conditions": {"scope": "all cases"}},
    {"variable": "cases compared", "value": len(rows)},
    {"variable": "loss evaluations without a boundary penalty", "value": int(n_eval)},
    {"variable": "loss evaluations", "value": sum(r[4] for r in rows)},
    {"variable": "cases with fewer than the planned feasible draws", "value": sum(r[2] < NDRAW for r in rows)},
]
for key in ("initial", "loss", "lam", "distribution", "trend"):
    for level in sorted({r[0][key] for r in rows}):
        sub = [r for r in rows if r[0][key] == level]
        results.append({"variable": "maximum relative difference of the loss, SBC against BC, at identical parameters",
                        "value": max(r[1] for r in sub), "conditions": {"scope": key, "level": level,
                                                                       "cases": len(sub)}})
# power: the loss varies across draws far more than the difference
results.append({"variable": "smallest spread of the BC loss across the draws of a case",
                "value": min(r[3] for r in rows if r[2] > 1)})
write(results)
print(worst, len(rows), n_eval)
