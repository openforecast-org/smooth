"""Exploratory reanalysis of the identity measure, measure by measure, with the log-likelihood difference
absolute (not divided by |logLik|): RN1 from its pairs (lab/runs/RN1/pairs.csv); RN2's pairs refitted
(seeds 16 to 30, the code of optimiser.py) keeping each measure. Usage: python reanalysis.py <study folder>.
Results go to $CLAIMSET_RESULTS, RN2's refitted pairs to $CLAIMSET_RUN_DIR/pairs-rn2.csv."""

import csv
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import compare as cp  # noqa: E402
import optimiser as op  # noqa: E402

SCALED = ("fitted", "errors", "forecast")


def measures(y, base, other):
    """The absolute log-likelihood difference and the three scaled differences."""
    d = cp.differences(y, base, other)
    return {"loglik": abs(other["loglik"] - base["loglik"]), **{m: d[m] for m in SCALED}}


def pair(task):
    scenario, seed, lam, initial = task
    row = {"scenario": scenario, "seed": seed, "lambda": "estimated" if lam is None else str(lam),
           "initial": initial}
    try:
        base = op.fit(scenario, seed, lam, initial, "BC")
        estimated = op.fit(scenario, seed, lam, initial, "SBC")
        identical = op.fit(scenario, seed, lam, initial, "SBC", at=base)
    except Exception as error:  # a failed fit is a result of the pair
        return {**row, "failed": repr(error)}
    y = cp.series(scenario, seed)
    out = {**row, "failed": ""}
    for fit, other in (("identical parameters", identical), ("after estimation", estimated)):
        out.update({f"{fit}: {m}": v for m, v in measures(y, base, other).items()})
    return out


def summary(rows, run, groups, key=lambda r, m: float(r[m])):
    """The maximum of each measure, and which measure gives the overall maximum of the scaled ones."""
    out = []
    for label, chosen in groups:
        for m in ("loglik",) + SCALED:
            name = "maximum absolute log-likelihood difference" if m == "loglik" else "maximum scaled difference"
            out.append({"variable": name, "value": max(key(r, m) for r in chosen),
                        "conditions": {"run": run, "group": label, "measure": m}})
        top = max(SCALED, key=lambda m: max(key(r, m) for r in chosen))
        out.append({"variable": "measure giving the maximum scaled difference", "value": SCALED.index(top),
                    "conditions": {"run": run, "group": label, "codes": "0 fitted, 1 errors, 2 forecast"}})
    return out


def main(study):
    rn1 = [r for r in csv.DictReader(open(study / "lab/runs/RN1/pairs.csv")) if r["failed"] == "none"]
    for r in rn1:
        r["loglik"] = abs(float(r["d loglik"]))
    groups1 = [(f"lambda {kind}", [r for r in rn1 if (r["lambda"] == "estimated") == (kind == "estimated")])
               for kind in ("fixed", "estimated")]
    out = summary(rn1, "RN1", groups1)
    tasks = list(itertools.product(cp.SCENARIOS, op.SEEDS, op.LAMBDAS, cp.INITIALS))
    with Pool(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        rn2 = pool.map(pair, tasks, chunksize=2)
    with open(os.path.join(os.environ.get("CLAIMSET_RUN_DIR", "."), "pairs-rn2.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rn2[0].keys()) if not rn2[0]["failed"] else
                                ["scenario", "seed", "lambda", "initial", "failed"])
        writer.writeheader()
        writer.writerows(rn2)
    ok = [r for r in rn2 if not r["failed"]]
    for fit in ("identical parameters", "after estimation"):
        groups2 = [(f"{fit}, initial {ini}", [r for r in ok if r["initial"] == ini]) for ini in cp.INITIALS]
        out += summary(ok, "RN2 refitted", groups2, key=lambda r, m, f=fit: r[f"{f}: {m}"])
    out.append({"variable": "pairs where only one fit failed", "value": len(rn2) - len(ok),
                "conditions": {"run": "RN2 refitted"}})
    path = os.environ.get("CLAIMSET_RESULTS")
    if path:
        with open(path, "w") as f:
            json.dump(out, f)
    for entry in out:
        print(entry["variable"], entry["conditions"], entry["value"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
