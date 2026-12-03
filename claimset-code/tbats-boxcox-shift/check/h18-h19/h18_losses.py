"""H18: the identical-parameter check over the losses and distributions of TBATS."""

import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from h18_identical import run  # noqa: E402

EXTRAS = [{"loss": l} for l in ("MSE", "MAE", "HAM", "MSEh", "TMSE", "GTMSE", "MSCE", "GPL")] + [
    {"distribution": d} for d in ("dlaplace", "ds", "dgnorm")
]

if __name__ == "__main__":
    tasks = [(s, lam, ini, 1.0, e) for s in ("S12_add", "S12_damped_arma") for lam in (0.3, None)
             for ini in ("backcasting", "optimal") for e in EXTRAS]
    with Pool(4) as pool:
        out = [r for rows in pool.imap_unordered(run, tasks, chunksize=1) for r in rows]
    with open(os.environ["CLAIMSET_RESULTS"], "w") as f:
        json.dump(out, f)
    print(len(tasks), "tasks", len(out), "results", sum(r["variable"] == "error" for r in out), "errors")
