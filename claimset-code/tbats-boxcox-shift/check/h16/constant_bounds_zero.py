"""H16 (AC7): (a) the data-dependent bound of the constant of an ARMA (plus or minus the largest absolute value of the
data, or 1.01 times its starting value): AR(1) series with phi in {-0.9, -0.5, 0.5, 0.9}, mean in {0.2, 1, 5}, sd in
{0.05, 0.5}, k in {0.3, 1}, tight fits on z and z + k, difference of the minimised loss; whether the constant at the
optimum lies above the largest absolute value of the data. (b) A zero in the data (BC of y = 1): ADAM with
occurrence 'none' keeps it, loss at identical parameters."""
import itertools
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa

rng = np.random.default_rng(11)
n = 80
results = []
for phi, mu, sd in itertools.product([-0.9, -0.5, 0.5, 0.9], [0.2, 1.0, 5.0], [0.05, 0.5]):
    e, x = rng.normal(0, sd, n), np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    y = mu + x
    kw = dict(model="NNN", ar_order=1, constant=True, initial="backcasting")
    a = summary(fit(y, kw, tight=True))
    for k in (0.3, 1.0):
        b = summary(fit(y + k, kw, tight=True))
        c = dict(phi=phi, mean=mu, sd=sd, k=k)
        results.append({"variable": "ARMA constant: difference in the minimised loss, z and z + k", "value": abs(a["loss"] - b["loss"]), "conditions": c})
        results.append({"variable": "ARMA constant: constant at the optimum of z + k above the largest absolute value of the data (1 = yes)",
                        "value": float(b["B"][b["names"].index("constant")] > np.max(np.abs(y + k))), "conditions": c})
        results.append({"variable": "ARMA constant: moved constant minus k times (1 - phi)",
                        "value": float(b["B"][b["names"].index("constant")] - a["B"][a["names"].index("constant")] - k * (1 - a["B"][0])), "conditions": c})

z = series()
z[40] = 0.0
for initial in ("backcasting", "optimal"):
    kw = dict(model="AAN", initial=initial)
    a = summary(fit(z, kw))
    for k in (0.3, 1.0):
        B = a["B"].copy()
        if "level" in a["names"]:
            B[a["names"].index("level")] += k
        b = summary(fit(z + k, kw, B=B))
        for name, v in gaps(a, b, k).items():
            results.append({"variable": f"series with a zero at t = 41, identical parameters: difference in {name}", "value": v,
                            "conditions": {"initial": initial, "k": k}})
write(results)
for r in results:
    if r["value"] > 1e-8 or "zero" in r["variable"]:
        print(r)
