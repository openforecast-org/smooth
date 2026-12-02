"""Completes the claimset exported from the lab record of tbats-boxcox-shift:
references, definitions, one evidence object with its tables, claims, assumptions,
limitations, contributors and paper metadata. Run from the code checkout after
`claimset lab export`; it rewrites claimset/tbats-boxcox-shift/tbats-boxcox-shift.claimset.json."""

import json
import math
import sys
from pathlib import Path

STUDY = Path("claimset/tbats-boxcox-shift")
FILE = STUDY / "tbats-boxcox-shift.claimset.json"
RECORD_COMMIT = "9bc4d126fcd43f09ccd79bca0ab36bf65209c87d"
CODE_COMMIT = "a76ec4f8e9c932018b7a1bd58839ce066dd0b72d"
REPO = "https://github.com/openforecast-org/smooth"
ALL = {"comparison": "SBC vs BC", "initial": "all", "structure": "all", "scenario": "all"}


def sig(x, n=4):
    """A value to n significant digits."""
    if x == 0 or not isinstance(x, float):
        return x
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))


def results():
    """The results of RN1, keyed by variable and conditions."""
    out = {}
    for r in json.loads((STUDY / "lab/runs/RN1/results.json").read_text()):
        out[(r["variable"], json.dumps(r["conditions"], sort_keys=True))] = r
    return out


RESULTS = results()


def get(variable, **conditions):
    cond = {**ALL, "lambda": "all", "measure": "all", **conditions}
    return RESULTS[(variable, json.dumps(cond, sort_keys=True))]


REFERENCES = [
    ("B1", "10.1111/j.2517-6161.1964.tb00553.x"),
    ("B2", "10.1198/jasa.2011.tm09771"),
    ("B3", "10.1007/978-3-540-71918-2"),
    ("B4", "10.1201/9781003452652"),
    ("B5", "10.1007/BF01068419"),
    ("B6", "10.1214/ss/1032280304"),
    ("B7", "10.1093/biomet/26.4.404"),
]

DEFINITIONS = [
    {"id": "D8", "term": "Box-Cox transform", "short": "BC", "kind": "method", "source": "B1",
     "definition": "The transform of the data that TBATS is fitted to, as smooth implements it "
     "(python/src/smooth/adam_general/core/tbats/structure.py): for a positive observation $y_t$ and "
     "the Box-Cox parameter $\\lambda \\in [0, 1]$,\n\n"
     "$$z_t = \\begin{cases} \\frac{y_t^{\\lambda} - 1}{\\lambda}, & 0 < \\lambda \\le 1, \\\\ "
     "\\log y_t, & \\lambda = 0, \\end{cases} \\qquad "
     "y_t = \\begin{cases} \\max(\\lambda z_t + 1, 0)^{\\frac{1}{\\lambda}}, & 0 < \\lambda \\le 1, \\\\ "
     "\\exp(z_t), & \\lambda = 0, \\end{cases}$$\n\n"
     "the second being the inverse applied to fitted values, forecasts and their bounds. The Jacobian "
     "$\\frac{\\partial z_t}{\\partial y_t} = y_t^{\\lambda - 1}$ enters the likelihood."},
    {"id": "D9", "term": "shifted Box-Cox transform", "short": "SBC", "kind": "method",
     "definition": "The [[D8:Box-Cox transform]] moved by the constant $\\lambda$, so that it is the "
     "identity at $\\lambda = 1$ and the logarithm at $\\lambda = 0$:\n\n"
     "$$z_t = \\begin{cases} \\frac{y_t^{\\lambda} - 1}{\\lambda} + \\lambda, & 0 < \\lambda < 1, \\\\ "
     "y_t, & \\lambda = 1, \\\\ \\log y_t, & \\lambda = 0, \\end{cases} \\qquad "
     "y_t = \\begin{cases} \\max(\\lambda (z_t - \\lambda) + 1, 0)^{\\frac{1}{\\lambda}}, & 0 < \\lambda < 1, \\\\ "
     "z_t, & \\lambda = 1, \\\\ \\exp(z_t), & \\lambda = 0. \\end{cases}$$\n\n"
     "It is continuous in $\\lambda$ on $[0, 1]$, and its Jacobian is that of the Box-Cox transform, "
     "$y_t^{\\lambda - 1}$. In the study it replaces the two functions `box_cox` and `box_cox_inverse` "
     "of smooth's TBATS (claimset-code/tbats-boxcox-shift/compare.py), with nothing else changed."},
    {"id": "D10", "term": "TBATS", "kind": "method", "source": "B2",
     "definition": "smooth's Python TBATS (version 1.3.0 at the code commit of the run), built on the "
     "[[D18:ADAM framework]]: ETS level and trend, trigonometric seasonality "
     "and ARMA errors fitted to the transformed data by likelihood with NLopt. Its initial states are "
     "the coefficients of a global regression with an intercept on the transformed data plus estimated "
     "deviations (`initial=\"optimal\"`), or are found by backcasting (`initial=\"backcasting\"`, the "
     "default)."},
    {"id": "D11", "term": "simulated positive series", "kind": "data",
     "definition": "90 series of 120 monthly observations, 15 (seeds 1 to 15) from each of six "
     "data-generating processes, simulated by claimset-code/tbats-boxcox-shift/compare.py with smooth's "
     "`sim_es()` and `sim_ssarima()`: ETS(M,N,N) with $\\alpha = 0.1$ and level 100; ETS(M,Md,N) with "
     "$\\alpha = 0.1$, $\\beta = 0.01$, $\\phi = 0.95$, level 100 and trend 1.005; ETS(M,N,M) with "
     "$\\alpha = 0.1$, $\\gamma = 0.05$ and seasonal indices $1 + 0.2 \\sin\\frac{2 \\pi j}{12}$; "
     "ETS(M,Md,M) combining the two; all [[D19:multiplicative ETS]] with log-normal errors of standard "
     "deviation 0.02 on the log scale; ARMA(1,1) with AR "
     "0.7 and MA 0.3, and ARMA(2,1) with AR 0.5 and 0.2 and MA 0.3, both with constant 23.08 (mean "
     "100) and normal errors of standard deviation 3, keeping the last 120 of 180 observations. Every "
     "value is positive."},
    {"id": "D12", "term": "paired transform comparison", "kind": "design",
     "definition": "Each pair (a series of the [[D11:simulated positive series]], a value of "
     "$\\lambda$, an initialisation and a structure) is fitted once with the [[D8:Box-Cox transform]] "
     "and once with the [[D9:shifted Box-Cox transform]], all other settings equal: $\\lambda$ fixed "
     "at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1 (28 pairs per series, 2520 in all) or estimated (4 pairs "
     "per series, 360 in all); initialisation backcasting or optimal; structure selected (trend, "
     "harmonics and ARMA orders chosen by AICc, the defaults) or fixed at the generating process's "
     "own (trend none or damped, one harmonic of period 12 for the seasonal processes, the ARMA orders "
     "of the ARMA processes); point forecasts 12 steps ahead from the end of each series."},
    {"id": "D13", "term": "maximum relative difference", "kind": "variable",
     "definition": "For a pair, the largest of four relative differences between its fit with the "
     "[[D9:shifted Box-Cox transform]] ($S$) and with the [[D8:Box-Cox transform]] ($B$):\n\n"
     "$$\\max\\left( \\frac{|\\ell_S - \\ell_B|}{\\max(1, |\\ell_B|)}, "
     "\\frac{\\max_t |\\hat{y}_{S,t} - \\hat{y}_{B,t}|}{\\sigma_y}, "
     "\\frac{\\max_t |e_{S,t} - e_{B,t}|}{\\mathrm{sd}(e_B)}, "
     "\\frac{\\max_{h \\le 12} |\\hat{y}_{S,T+h} - \\hat{y}_{B,T+h}|}{\\sigma_y} \\right),$$\n\n"
     "with $\\ell$ the log-likelihood, $\\hat{y}_t$ the fitted values, $e_t$ the errors (the residuals "
     "in the transformed space), $\\mathrm{sd}(e_B)$ their standard deviation with divisor $T$, "
     "$\\hat{y}_{T+h}$ the point forecasts, $T = 120$ and "
     "$\\sigma_y = \\sqrt{\\frac{1}{T} \\sum_t (y_t - \\hat{y}_{B,t})^2}$; then the maximum over the "
     "pairs of a group. A pair where only one fit fails, or where values are missing in only one fit, "
     "is counted apart, among the units where only one transform failed."},
    {"id": "D14", "term": "paired differences", "kind": "variable",
     "definition": "For a pair, the differences of the fit with the [[D9:shifted Box-Cox transform]] "
     "from that with the [[D8:Box-Cox transform]]: of the log-likelihood, $d_{\\ell} = \\ell_S - "
     "\\ell_B$; of the scale, $d_{\\sigma} = \\log \\frac{\\sigma_S}{\\sigma_B}$, $\\sigma$ being "
     "TBATS's standard deviation of the transformed-space residuals; and of the one-step-ahead point "
     "forecast, $d_f = \\frac{\\hat{y}_{S,T+1} - \\hat{y}_{B,T+1}}{\\sigma_y}$, with $\\sigma_y$ as in "
     "[[D13:maximum relative difference]]. Each series contributes the mean of each over its pairs."},
    {"id": "D15", "term": "share of divergent series", "kind": "variable",
     "definition": "The share of the [[D11:simulated positive series]] with at least one pair where "
     "$|d_{\\ell}| > 0.01$, $|d_{\\sigma}| > 0.001$ or $|d_f| > 0.01$ ([[D14:paired differences]]), or "
     "where only one transform failed, with its [[D17:Clopper-Pearson bounds]]."},
    {"id": "D16", "term": "two one-sided tests", "short": "TOST", "kind": "method", "source": "B5",
     "definition": "The test of equivalence of a mean to zero within margins $\\pm \\delta$: two "
     "one-sided t-tests of the null hypotheses $\\mu \\le -\\delta$ and $\\mu \\ge \\delta$, each at "
     "level $\\alpha$, the p-value being the larger of the two; equivalence is shown when it is below "
     "$\\alpha$, that is, when the $1 - 2\\alpha$ confidence interval of the mean lies inside "
     "$(-\\delta, \\delta)$. Here it is applied to the 90 per-series means of each of the "
     "[[D14:paired differences]], at $\\alpha = 0.01$ (98% intervals), with margins 0.01 for $d_{\\ell}$, "
     "0.001 for $d_{\\sigma}$ and 0.01 for $d_f$; equivalence on all three is required, as an "
     "[[D20:intersection-union test]], with no multiplicity correction."},
    {"id": "D17", "term": "Clopper-Pearson bounds", "kind": "method", "source": "B7",
     "definition": "Exact confidence bounds for a binomial share; here the one-sided 99% lower and "
     "upper bounds (the 98% interval) of a share among the 90 series."},
]


DEFINITIONS += [
    {"id": "D18", "term": "ADAM framework", "kind": "theory", "source": "B4",
     "definition": "The single-source-of-error state-space framework of smooth, in which TBATS is "
     "implemented and from which `sim_es()` and `sim_ssarima()` simulate ETS and ARIMA data."},
    {"id": "D19", "term": "multiplicative ETS", "kind": "method", "source": "B3",
     "definition": "Exponential smoothing state-space models with multiplicative errors, used here only "
     "as data-generating processes."},
    {"id": "D20", "term": "intersection-union test", "kind": "method", "source": "B6",
     "definition": "A test of a hypothesis that holds only if each of several component hypotheses "
     "holds, rejecting when every component test rejects at level $\\alpha$, with no multiplicity "
     "correction."},
]
ORDER = ["D8", "D9", "D18", "D10", "D19", "D11", "D12", "D13", "D14", "D20", "D16", "D17", "D15"]
DEFINITIONS.sort(key=lambda x: ORDER.index(x["id"]))


def table_identity():
    measures = ["loglik", "fitted", "errors", "forecast", "all"]
    columns = [{"variable": "pairs compared", "conditions": {"measure": "all"}},
               {"variable": "units where only one transform failed", "conditions": {"measure": "all"}},
               {"variable": "pairs excluded by both failed", "conditions": {"measure": "all"}}]
    columns += [{"variable": "D13", "conditions": {"measure": m}, "statistic": "max"} for m in measures]
    columns += [{"variable": "pairs with a different model", "conditions": {"measure": "all"}},
                {"variable": "maximum absolute difference in lambda", "conditions": {"measure": "all"},
                 "statistic": "max"}]
    rows = []
    for i, lam in enumerate(("fixed", "estimated"), 1):
        values = [get(c["variable"] if c["variable"] != "D13" else "maximum relative difference",
                      **{"lambda": lam, **c["conditions"]})["value"] for c in columns]
        rows.append({"id": f"r{i}", "label": [lam], "values": [sig(float(v)) if isinstance(v, float) else v
                                                                for v in values]})
    return {"id": "T1", "artefact": "A1", "conditions": dict(ALL), "row_labels": ["lambda"],
            "description": "The identity check of the [[D12:paired transform comparison]] of the "
            "[[D9:shifted Box-Cox transform]] against the [[D8:Box-Cox transform]] on the 90 "
            "[[D11:simulated positive series]], over all initialisations, structures and processes: for "
            "$\\lambda$ fixed (2520 pairs) and estimated (360 pairs), the pairs compared, the pairs where "
            "only one or both transforms failed, the [[D13:maximum relative difference]] of each measure "
            "and of all four, the pairs whose selected model differs and the largest difference in the "
            "estimated $\\lambda$.",
            "columns": columns, "rows": rows}


def table_tost():
    names = ("loglik", "sigma", "forecast 1")
    columns = [{"variable": "TOST p-value", "conditions": {"measure": m}, "statistic": "p_value"}
               for m in names]
    rows = [{"id": f"r{i}", "label": [lam],
             "values": [sig(float(get("TOST p-value", **{"lambda": lam, "measure": m})["value"]))
                        for m in names]}
            for i, lam in enumerate(("fixed", "estimated"), 1)]
    return {"id": "T2", "artefact": "A1", "conditions": dict(ALL), "row_labels": ["lambda"],
            "description": "The p-values of the [[D16:two one-sided tests]] of the 90 per-series means "
            "of the [[D14:paired differences]] of the log-likelihood, sigma and the one-step-ahead point "
            "forecast, for $\\lambda$ fixed and estimated.",
            "columns": columns, "rows": rows}


def table_initial():
    columns = [{"variable": "D13", "conditions": {"lambda": lam, "measure": "all"}, "statistic": "max"}
               for lam in ("fixed", "estimated")]
    rows = [{"id": f"r{i}", "label": [ini],
             "values": [sig(float(get("maximum relative difference", **{"lambda": lam, "initial": ini})
                                  ["value"])) for lam in ("fixed", "estimated")]}
            for i, ini in enumerate(("backcasting", "optimal"), 1)]
    cond = {k: v for k, v in ALL.items() if k != "initial"}
    return {"id": "T3", "artefact": "A1", "conditions": cond, "row_labels": ["initial"],
            "description": "The [[D13:maximum relative difference]] over all four measures by "
            "initialisation of [[D10:TBATS]], for $\\lambda$ fixed (1260 pairs each) and estimated "
            "(180 pairs each), over all structures and processes.",
            "columns": columns, "rows": rows}


def result_entries():
    out, i = [], 0
    for lam in ("fixed", "estimated"):
        for m in ("loglik", "sigma", "forecast 1"):
            r = get("mean paired difference", **{"lambda": lam, "measure": m})
            i += 1
            out.append({"id": f"R{i}", "variable": "D14", "value": sig(r["value"]), "statistic": "mean",
                        "n": 90, "artefact": "A1",
                        "conditions": {**ALL, "lambda": lam, "measure": m},
                        "interval": {"level": 0.98, "lower": sig(r["interval"]["lower"]),
                                     "upper": sig(r["interval"]["upper"]), "kind": "confidence"}})
        r = get("share of divergent series", **{"lambda": lam})
        i += 1
        out.append({"id": f"R{i}", "variable": "D15", "value": r["value"], "n": 90, "artefact": "A1",
                    "conditions": {**ALL, "lambda": lam, "measure": "all"},
                    "interval": {"level": 0.98, "lower": r["interval"]["lower"],
                                 "upper": sig(r["interval"]["upper"]), "kind": "confidence"}})
    return out


def evidence(lab_runs, execution):
    return {
        "id": "E1", "profile": "simulation",
        "description": "Each of the 90 [[D11:simulated positive series]] was fitted with smooth's "
        "[[D10:TBATS]] twice in every setting of the [[D12:paired transform comparison]], once with the "
        "[[D8:Box-Cox transform]] and once with the [[D9:shifted Box-Cox transform]] (5760 fits, one "
        "run, 4 worker processes). Every pair gives its [[D13:maximum relative difference]] and "
        "[[D14:paired differences]]; the per-series means of the paired differences are tested by the "
        "[[D16:two one-sided tests]], and the [[D15:share of divergent series]] is bounded by the "
        "[[D17:Clopper-Pearson bounds]]. The per-pair values are in A4.",
        "setup": {"studied": ["D8", "D9"], "cases": ["D11"], "procedure": ["D12", "D10"],
                  "lens": ["D13", "D14", "D15", "D16", "D17"]},
        "model": "TBATS fitted to each simulated series with the Box-Cox and with the shifted Box-Cox "
                 "transform, all other settings equal",
        "parameters": "A3", "runs": 1,
        "seeds": "1000 k + s for the k-th process (k = 0 to 5) and s = 1 to 15",
        "availability": {"level": "public"}, "lab_runs": lab_runs, "artefacts": ["A1", "A3", "A4"],
        "execution": execution,
        "tables": [table_identity(), table_tost(), table_initial()],
        "results": result_entries(),
    }


SCOPE = {"population": "smooth's Python TBATS (version 1.3.0)",
         "data_type": "simulated positive monthly series of 120 observations from multiplicative ETS and "
                      "ARMA processes",
         "excludes": ["series with zero or negative values", "R's `tbats()` in smooth",
                      "initialisations two-stage, complete and gradient",
                      "occurrence models, explanatory variables and losses other than the likelihood"]}


def statement_identity(lam_text):
    return (f"With $\\lambda$ {lam_text}, [[D10:TBATS]] fitted with the [[D9:shifted Box-Cox transform]] "
            "gives the same log-likelihood, fitted values, errors and point forecasts as with the "
            "[[D8:Box-Cox transform]] on the [[D11:simulated positive series]]: the "
            "[[D13:maximum relative difference]] is at most $10^{-6}$ and no pair fails with only one "
            "of them.")


def statement_equivalence(lam_text):
    return (f"With $\\lambda$ {lam_text}, [[D10:TBATS]] fitted with the [[D9:shifted Box-Cox transform]] "
            "is statistically indistinguishable from the [[D8:Box-Cox transform]] on the "
            "[[D11:simulated positive series]]: the mean "
            "[[D14:paired differences]] of the log-likelihood, sigma and the one-step-ahead point forecast "
            "are each equivalent to zero within their margins, and the [[D15:share of divergent series]] "
            "is below 5%.")


FIXED = "fixed at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1"
CLAIMS = {
    "C1": {"statement": statement_identity(FIXED), "role": "principal",
           "name": "Identical fits with lambda fixed",
           "summary": "With the Box-Cox parameter fixed at any of seven values, shifting the transform by "
                      "that parameter leaves TBATS's likelihood, fitted values, errors and forecasts "
                      "unchanged up to rounding.",
           "results": ["E1.T1.r1"], "assumptions": ["C6", "C9"],
           "strength": "moderate",
           "rationale": "The planned test was met with the largest difference two orders of magnitude "
                        "below its tolerance, in one run on simulated positive series of smooth's Python "
                        "TBATS only (L1, L2, L3, L4)."},
    "C2": {"statement": statement_identity("estimated"), "role": "principal",
           "name": "Identical fits with lambda estimated",
           "summary": "When TBATS estimates the Box-Cox parameter, the shifted transform gives the same "
                      "likelihood, fitted values, errors and forecasts as the original, up to rounding.",
           "results": ["E1.T1.r2"], "assumptions": ["C6", "C9"],
           "strength": "moderate",
           "rationale": "The planned test was met with the largest difference four orders of magnitude "
                        "below its tolerance and identical estimates of lambda, in one run on simulated "
                        "positive series of smooth's Python TBATS only (L1, L2, L3, L4)."},
    "C3": {"statement": statement_equivalence(FIXED), "role": "secondary",
           "name": "Statistically equivalent fits with lambda fixed",
           "summary": "With the Box-Cox parameter fixed, the log-likelihood, sigma and one-step forecast "
                      "of the two transforms are statistically equivalent, and no series diverges.",
           "results": ["E1.T2.r1"],
           "assumptions": ["C6", "C7", "C8", "C9"], "strength": "moderate",
           "rationale": "All three equivalence tests and the bound on divergent series met the planned "
                        "rule, the bound only just, with 90 simulated series (L5, L2)."},
    "C4": {"statement": statement_equivalence("estimated"), "role": "secondary",
           "name": "Statistically equivalent fits with lambda estimated",
           "summary": "With the Box-Cox parameter estimated, the log-likelihood, sigma and one-step "
                      "forecast of the two transforms are statistically equivalent, and no series "
                      "diverges.",
           "results": ["E1.T2.r2"],
           "assumptions": ["C6", "C7", "C8", "C9"], "strength": "moderate",
           "rationale": "All three equivalence tests and the bound on divergent series met the planned "
                        "rule, the bound only just, with 90 simulated series (L5, L2)."},
}

C5 = {
    "id": "C5",
    "statement": "The [[D13:maximum relative difference]] between the fits of [[D10:TBATS]] with the "
                 "[[D9:shifted Box-Cox transform]] and with the [[D8:Box-Cox transform]] on the "
                 "[[D11:simulated positive series]] is larger when the initial states are estimated by "
                 "the optimiser than when they are found by backcasting, both with $\\lambda$ fixed and "
                 "with $\\lambda$ estimated.",
    "name": "Rounding differences are larger with optimised initial states",
    "summary": "The tiny differences between the two transforms are largest when TBATS optimises its "
               "initial states, and smallest with backcasting.",
    "about": {"subject": "optimised initial states", "relation": "give a larger difference than",
              "object": "D13", "comparator": "backcasting", "conditions": ["D11"]},
    "type": "descriptive", "role": "secondary", "novelty": "not_applicable",
    "support": [{"kind": "simulation", "evidence": "E1", "artefacts": ["A3"],
                 "results": ["E1.T3.r1", "E1.T3.r2"]}],
    "planning": "exploratory", "provenance": "author_stated",
    "scope": {**SCOPE, "conditions": ["initialisation backcasting or optimal"]},
    "assumptions": ["C6"],
    "relations": [{"type": "refines", "target": "C1", "id_type": "local",
                   "note": "Locates where the rounding-level differences behind the identity are largest."}],
    "assessments": [{"by": "author", "strength": "moderate",
                     "rationale": "An exploratory reading of one run's breakdown, not planned in "
                                  "advance; the differences compared are all below $10^{-7}$."}],
}

ASSUMPTIONS = [
    ("C6", "methodological",
     "Replacing the functions `box_cox` and `box_cox_inverse` of the module structure.py of smooth's "
     "Python TBATS replaces the transform everywhere [[D10:TBATS]] uses it."),
    ("C7", "statistical",
     "The 90 [[D11:simulated positive series]] are independent of one another."),
    ("C8", "statistical",
     "The per-series means of the [[D14:paired differences]] are close enough to normally distributed "
     "for the one-sample t-tests of the [[D16:two one-sided tests]]."),
    ("C9", "data",
     "Positive series from multiplicative ETS and ARMA processes with a mean near 100 represent the series "
     "to which [[D10:TBATS]] applies the [[D8:Box-Cox transform]]."),
]

LIMITATIONS = [
    ("L1", "sampling", "Only smooth's Python TBATS was fitted; R's `tbats()` in the same package was not run.",
     ["C1", "C2", "C3", "C4", "C5"], "reduces_transferability"),
    ("L2", "sampling", "All series are simulated, positive, monthly and 120 observations long, from six "
     "processes with a mean near 100 and small noise; no real series was fitted.",
     ["C1", "C2", "C3", "C4", "C5"], "reduces_transferability"),
    ("L3", "model_specification", "Of the five initialisations of TBATS only backcasting and optimal "
     "were run.", ["C1", "C2", "C3", "C4", "C5"], "reduces_transferability"),
    ("L4", "model_specification", "Every fit used TBATS's default error distribution and the likelihood "
     "loss, with no occurrence model and no explanatory variables.",
     ["C1", "C2", "C3", "C4", "C5"], "reduces_transferability"),
    ("L5", "sample_size", "With 90 series the bound on the share of divergent series is just below its "
     "threshold when no series diverges, so a single divergent series would have left the equivalence "
     "rule unmet.", ["C3", "C4"], "reduces_precision"),
]


SUMMARY = (
    "TBATS forecasts a time series after a Box-Cox transform with parameter lambda between 0 and 1. At "
    "lambda = 1 the usual Box-Cox formula subtracts 1 from the data instead of leaving it unchanged. "
    "This study asks whether a shifted version of the formula, which adds lambda back and so becomes the "
    "identity at lambda = 1 and stays continuous in lambda, changes anything in smooth's TBATS. On 90 "
    "simulated positive series from multiplicative exponential smoothing and ARMA processes, fitted with "
    "both transforms over seven fixed values of lambda, estimated lambda, two initialisations and two "
    "structures (5760 fits), the two transforms gave the same log-likelihood, fitted values, "
    "errors and point forecasts up to rounding (relative differences below one in ten million), the same "
    "estimated lambda and the same selected models. Planned equivalence tests confirmed that the two "
    "cannot be told apart statistically. The constant in the transform only moves the origin of the "
    "model's level, so it can be chosen freely, for instance to make lambda = 1 the untransformed data. "
    "The tests used simulated positive data and the Python implementation only."
)


def complete(d):
    old = d["evidence"][0]
    d["references"] = [{"id": b, "target": doi, "id_type": "doi"} for b, doi in REFERENCES]
    d["definitions"] = DEFINITIONS
    d["evidence"] = [evidence(old["lab_runs"], old["execution"])]
    claims = []
    for c in d["claims"]:
        extra = CLAIMS[c["id"]]
        c["statement"] = extra["statement"]
        c["name"], c["summary"], c["role"] = extra["name"], extra["summary"], extra["role"]
        c["support"] = [{"kind": "simulation", "evidence": "E1", "artefacts": ["A3"],
                         "results": extra["results"]}]
        c["novelty"] = "no_prior_found"
        c["relations"] = [] if c["id"] in ("C3", "C4") else [{"type": "addresses", "reference": "B1",
                           "note": "The Box-Cox family is defined up to a constant for each lambda; the "
                                   "claim measures that the shifted member leaves a TBATS fit unchanged."}]
        lam = "fixed at 0, 0.1, 0.25, 0.5, 0.75, 0.9 or 1" if c["id"] in ("C1", "C3") else "estimated in [0, 1]"
        c["scope"] = {**SCOPE, "conditions": [f"Box-Cox parameter lambda {lam}"]}
        if c["id"] in ("C3", "C4"):
            c["relations"].append({"type": "supports", "target": "C1" if c["id"] == "C3" else "C2",
                                   "id_type": "local", "note": "Equivalence follows from identity; the "
                                   "test was planned for the case where identity failed."})
        c["assumptions"] = extra["assumptions"]
        c["assessments"] = [{"by": "author", "strength": extra["strength"], "rationale": extra["rationale"]}]
        c["about"]["subject"], c["about"]["comparator"], c["about"]["object"] = "D9", "D8", \
            "D13" if c["id"] in ("C1", "C2") else "D14"
        c["about"]["conditions"] = ["D11", c["about"]["conditions"][0]]
        for q in c["test"]["quantities"].values():
            if q["variable"] in ("maximum relative difference", "D13"):
                q["variable"] = "D13"
            elif q["variable"] == "mean paired difference":
                q["variable"] = "D14"
            elif q["variable"] == "share of divergent series":
                q["variable"] = "D15"
        claims.append(c)
    claims.append(C5)
    claims += [{"id": i, "statement": s, "type": "descriptive", "role": "supporting",
                "support": [{"kind": "assumption"}], "assumption_category": cat, "check": "unchecked",
                "role": "secondary" if i in ("C7", "C8") else "supporting",
                "provenance": "author_stated"} for i, cat, s in ASSUMPTIONS]
    d["claims"] = claims
    d["limitations"] = [{"id": i, "category": cat, "statement": s, "affects": a, "impact": imp,
                         "mitigation": "none"} for i, cat, s, a, imp in LIMITATIONS]
    d["open_questions"] = [{"id": "O1", "question": "Whether the shifted and the original Box-Cox "
                            "transforms give the same TBATS fits for series with zeros, under the losses "
                            "other than the likelihood, is not established.", "claims": ["C1", "C2"]}]
    for a in d["artefacts"]:
        a["licence"] = "CC-BY-4.0"
    d["artefacts"] += [
        {"id": "A3", "kind": "code", "licence": "LGPL-2.1-only", "availability": {"level": "public"},
         "uri": f"{REPO}/tree/{CODE_COMMIT}/claimset-code/tbats-boxcox-shift",
         "version": CODE_COMMIT,
         "description": "The study's script compare.py, which simulates the series, fits each pair, and "
                        "computes the differences and the tests, at the commit of the run, with smooth's "
                        "Python package in the same repository."},
        {"id": "A4", "kind": "data", "licence": "CC-BY-4.0", "availability": {"level": "public"},
         "uri": f"{REPO}/blob/{RECORD_COMMIT}/lab/runs/RN1/pairs.csv", "version": RECORD_COMMIT,
         "description": "One row per pair of run RN1 (2880 rows): the process, seed, lambda, initialisation "
                        "and structure, whether a fit failed, the four relative differences and their "
                        "maximum, the three paired differences, whether the pair diverges, whether the "
                        "selected models agree, and the lambda of each fit."},
    ]
    for m in d["models"]:
        m["weights"] = "api_only"
        m.setdefault("accessed", "2026-12-02")
    for p in d["contributors"]:
        if p["type"] == "agent" and p["models"][0]["model"] != "M1":
            p.update({"positions": ["contributor"], "label": "independent check",
                      "credit_roles": ["validation"], "ai_tasks": [{"task": "review", "extent": "full"}],
                      "tools": ["code_execution", "file_access"]})
        elif p["type"] == "human":
            p["positions"] = ["supervisor", "guarantor"]
            p["credit_roles"] = ["conceptualization", "supervision", "validation"]
        else:
            p["label"] = "research and drafting"
            p["credit_roles"] = ["methodology", "software", "formal_analysis", "investigation",
                                 "writing_original_draft"]
            p["ai_tasks"] = [{"task": "analysis", "extent": "full"}, {"task": "writing", "extent": "full"},
                             {"task": "json_preparation", "extent": "full"}]
            p["tools"] = ["code_execution", "file_access", "web_search"]
    paper = d["paper"]
    paper.update({
        "licence": "CC-BY-4.0", "contributions": ["C1", "C2"], "autonomy": "human_supervised",
        "summary": SUMMARY,
        "classification": {"subfield": "openalex:subfields/2613",
                           "keywords": ["Box-Cox transformation", "TBATS", "exponential smoothing",
                                        "state space models", "equivalence testing", "time series forecasting"]},
        "declarations": {"funding": [], "competing_interests":
                         "Ivan Svetunkov develops and maintains the smooth package whose TBATS is studied."},
    })
    return d


def add_checks(d):
    """The checks of the independent checker (not an author) on the claims of the hypotheses
    they target, written after renumbering, as their notes use the final IDs."""
    checker = next(p["id"] for p in d["contributors"] if "independent check" == p.get("label"))
    claims = {c.get("hypothesis", {}).get("lab_event"): c for c in d["claims"]}
    for line in (STUDY / "lab/lab.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["type"] == "check" and e["body"]["target"] in claims:
            b = e["body"]
            claims[b["target"]].setdefault("checks", []).append(
                {"by": checker, "outcome": b["outcome"], "extent": b["extent"], "notes": b["notes"]})
    return d


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "checks":
    FILE.write_text(json.dumps(add_checks(json.loads(FILE.read_text())), indent=1, ensure_ascii=False) + "\n")
elif __name__ == "__main__":
    data = complete(json.loads(FILE.read_text()))
    FILE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
