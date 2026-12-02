"""H11 check, the gradient initialisation with the losses solved by IRLS (MAE, HAM, dlaplace and ds
likelihoods): is the difference of the loss between BC and SBC at identical parameters a systematic
non-equivariance, or the sensitivity of the inner IRLS solve to rounding? The loss of BC is compared with
(i) SBC, (ii) BC whose transformed data carry relative noise 1e-14 (no shift at all), (iii) SBC with the
same noise. Also the same for non-IRLS combinations (MSE; backcasting; optimal) as a baseline."""
import json, os, warnings
import numpy as np
from smooth.adam_general.core import tbats_model as tm
from smooth.adam_general.core.tbats import structure as st

warnings.filterwarnings("ignore")
BC, BCI = st.box_cox, st.box_cox_inverse


def make(shift, eps, seed=11):
    def f(y, lam):
        z = BC(y, lam) + (lam if shift else 0.0)
        if eps:
            z = z * (1 + eps * np.random.default_rng(seed + len(z)).standard_normal(len(z)))
        return z
    return f


def fit(y, f, **kw):
    st.box_cox = f
    try:
        return tm.TBATS(nlopt_kwargs={"maxeval": 400}, h=6, **kw).fit(y)._best
    finally:
        st.box_cox = BC


def main():
    r = np.random.default_rng(1); t = np.arange(84)
    y = 100 + 0.4 * t + 15 * np.sin(2 * np.pi * t / 12) + 6 * np.cos(2 * np.pi * t / 6) + r.normal(0, 3, 84)
    base = dict(lags=[1, 12], harmonics=[2], trend="damped", orders={"ar": 1, "ma": 1, "select": False})
    res = []
    cases = [("gradient", "MAE", "dnorm"), ("gradient", "HAM", "dnorm"), ("gradient", "likelihood", "dlaplace"),
             ("gradient", "likelihood", "ds"), ("gradient", "MSE", "dnorm"), ("gradient", "likelihood", "dnorm"),
             ("backcasting", "MAE", "dnorm"), ("optimal", "MAE", "dnorm")]
    for init, loss, dist in cases:
        for lam in (0.35, 0.7, 1.0):
            kw = dict(base, initial=init, loss=loss, distribution=dist, lambda_bc=lam)
            ref = fit(y, make(False, 0), **kw)
            variants = {"SBC vs BC": make(True, 0), "BC+noise vs BC": make(False, 1e-14), "SBC+noise vs BC": make(True, 1e-14)}
            fits = {k: fit(y, f, **kw) for k, f in variants.items()}
            rng = np.random.default_rng(5)
            vecs = [ref["B"]] + [ref["B"] + rng.normal(0, 0.003, len(ref["B"])) * (1 + np.abs(ref["B"])) for _ in range(9)]
            for k, m in fits.items():
                w = 0.0
                for v in vecs:
                    a, b = ref["loss_function"](v, loss), m["loss_function"](v, loss)
                    if a < 1e99 and b < 1e99:
                        w = max(w, abs(a - b) / max(1.0, abs(a)))
                res.append({"variable": "max relative loss difference over 10 identical parameter vectors", "value": w,
                            "conditions": {"initial": init, "loss": loss, "distribution": dist, "lambda": lam, "comparison": k}})
    p = os.environ.get("CLAIMSET_RESULTS")
    if p:
        json.dump(res, open(p, "w"))
    for x in res:
        c = x["conditions"]; print(c["initial"], c["loss"], c["distribution"], c["lambda"], c["comparison"], "%.2e" % x["value"])


main()
